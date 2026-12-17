"""Unit tests for OpenAI/Anthropic tool-calling normalization, parsing, and stream filtering."""

from __future__ import annotations

import json
import unittest

from tensormmu.tool_parser import (
    ToolAwareStreamFilter,
    anthropic_messages_to_openai,
    normalize_openai_tools,
    parse_tool_calls_from_output,
)


class TestToolNormalization(unittest.TestCase):
    def test_normalize_openai_and_anthropic_tools(self) -> None:
        raw = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            },
        ]
        tools, forced = normalize_openai_tools(raw, tool_choice="auto")
        self.assertIsNotNone(tools)
        assert tools is not None
        self.assertEqual([t["function"]["name"] for t in tools], ["get_weather", "read_file"])
        self.assertIsNone(forced)

    def test_tool_choice_none_disables_tools(self) -> None:
        raw = [{"name": "ping", "input_schema": {"type": "object", "properties": {}}}]
        tools, forced = normalize_openai_tools(raw, tool_choice="none")
        self.assertIsNone(tools)
        self.assertIsNone(forced)

        tools2, forced2 = normalize_openai_tools(raw, tool_choice={"type": "none"})
        self.assertIsNone(tools2)
        self.assertIsNone(forced2)

    def test_tool_choice_required_and_forced_function(self) -> None:
        raw = [
            {"name": "alpha", "input_schema": {"type": "object", "properties": {}}},
            {"name": "beta", "input_schema": {"type": "object", "properties": {}}},
        ]
        tools_req, instr_req = normalize_openai_tools(raw, tool_choice="required")
        self.assertEqual(len(tools_req or []), 2)
        self.assertIn("MUST invoke", instr_req or "")

        tools_forced, instr_forced = normalize_openai_tools(
            raw, tool_choice={"type": "function", "function": {"name": "beta"}}
        )
        self.assertEqual([t["function"]["name"] for t in (tools_forced or [])], ["beta"])
        self.assertIn("`beta`", instr_forced or "")

    def test_anthropic_messages_to_openai(self) -> None:
        msgs = [
            {"role": "user", "content": "Check repo status"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me run git status."},
                    {"type": "text", "text": "Checking now."},
                    {"type": "tool_use", "id": "toolu_123", "name": "run_cmd", "input": {"cmd": "git status"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_123", "content": "clean", "is_error": False},
                    {"type": "text", "text": "Thanks"},
                ],
            },
        ]
        out = anthropic_messages_to_openai("You are helpful.", msgs)
        self.assertEqual(out[0], {"role": "system", "content": "You are helpful."})
        self.assertEqual(out[2]["role"], "assistant")
        self.assertEqual(out[2]["reasoning_content"], "Let me run git status.")
        self.assertEqual(out[2]["tool_calls"][0]["function"]["name"], "run_cmd")
        self.assertEqual(out[2]["tool_calls"][0]["function"]["arguments"], {"cmd": "git status"})
        self.assertEqual(out[3]["role"], "tool")
        self.assertEqual(out[3]["name"], "run_cmd")
        self.assertEqual(out[3]["content"], "clean")
        self.assertEqual(out[4], {"role": "user", "content": "Thanks"})


class TestToolParsing(unittest.TestCase):
    def test_parse_qwen_json_tool_call(self) -> None:
        text = 'Sure, calling now.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Denver"}}</tool_call>'
        cleaned, calls = parse_tool_calls_from_output(text)
        self.assertEqual(cleaned, "Sure, calling now.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments_dict, {"city": "Denver"})
        self.assertEqual(json.loads(calls[0].to_openai_dict()["function"]["arguments"]), {"city": "Denver"})
        self.assertEqual(calls[0].to_anthropic_block()["type"], "tool_use")

    def test_parse_qwen_xml_tool_call_with_schema_coercion(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer"},
                            "case_sensitive": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        text = (
            "<tool_call><function=search>"
            "<parameter=query>tensormmu</parameter>"
            "<parameter=limit>15</parameter>"
            "<parameter=case_sensitive>true</parameter>"
            "</function></tool_call>"
        )
        cleaned, calls = parse_tool_calls_from_output(text, tools=tools)
        self.assertEqual(cleaned, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "search")
        self.assertEqual(calls[0].arguments_dict, {"query": "tensormmu", "limit": 15, "case_sensitive": True})

    def test_parse_truncated_qwen_tool_call(self) -> None:
        text = '<tool_call>{"name": "ping", "arguments": {"host": "127.0.0.1"}}'
        cleaned, calls = parse_tool_calls_from_output(text)
        self.assertEqual(cleaned, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "ping")
        self.assertEqual(calls[0].arguments_dict, {"host": "127.0.0.1"})

    def test_parse_gemma4_typed_tool_call(self) -> None:
        raw = '<|tool_call>call:read_file{path:<|"|>/etc/hosts<|"|>,lines:42,raw:false,meta:{a:1}}<tool_call|>'
        cleaned, calls = parse_tool_calls_from_output(raw, raw_with_special=raw)
        self.assertEqual(cleaned, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(
            calls[0].arguments_dict,
            {"path": "/etc/hosts", "lines": 42, "raw": False, "meta": {"a": 1}},
        )

    def test_strict_unwrapped_json_recovery(self) -> None:
        text = '{"name": "lookup", "arguments": {"id": 7}}'
        cleaned, calls = parse_tool_calls_from_output(text, allowed_tool_names=["lookup"])
        self.assertEqual(cleaned, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "lookup")
        self.assertEqual(calls[0].arguments_dict, {"id": 7})

        # Disallowed tool name should NOT be recovered as a tool call
        cleaned2, calls2 = parse_tool_calls_from_output(text, allowed_tool_names=["other_tool"])
        self.assertEqual(calls2, [])
        self.assertEqual(cleaned2, text)


class TestToolAwareStreamFilter(unittest.TestCase):
    def test_holds_back_split_marker_and_suppresses_tool_markup(self) -> None:
        flt = ToolAwareStreamFilter(active=True)
        emitted = []
        for chunk in ["Hello ", "<to", "ol_ca", "ll>", '{"name":"x"}', "</tool_call>"]:
            emitted.append(flt.push_delta(chunk))
        emitted.append(flt.flush())
        self.assertEqual("".join(emitted), "Hello ")
        self.assertTrue(flt.suppressed)

    def test_flushes_benign_angle_bracket_text(self) -> None:
        flt = ToolAwareStreamFilter(active=True)
        out = flt.push_delta("a < b and ") + flt.push_delta("<to") + flt.flush()
        self.assertEqual(out, "a < b and <to")
        self.assertFalse(flt.suppressed)


if __name__ == "__main__":
    unittest.main()
