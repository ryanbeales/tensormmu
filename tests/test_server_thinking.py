"""Unit tests for thinking/reasoning block splitting across Gemma 4 and Qwen4."""

from __future__ import annotations

import unittest

from runtime.openai_server import _AdaptiveDFlashController, _split_thinking_and_answer, _strip_known_special


class _StubTokenizer:
    def __init__(self, vocab: dict[int, str], special_ids: set[int] | None = None) -> None:
        self._id_to_tok = dict(vocab)
        self._tok_to_id = {v: k for k, v in vocab.items()}
        self._special = set(special_ids or ())
        self.unk_token_id = -1

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self._tok_to_id.get(tok_str, -1)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        parts = []
        for i in ids:
            if skip_special_tokens and i in self._special:
                continue
            parts.append(self._id_to_tok.get(int(i), ""))
        return "".join(parts)


class TestThinkingSplitting(unittest.TestCase):
    def test_strip_known_special(self) -> None:
        self.assertEqual(_strip_known_special("<bos>hello<turn|><|im_end|>"), "hello")

    def test_gemma4_non_empty_and_empty_thought_blocks(self) -> None:
        tok = _StubTokenizer(
            {
                1: "<|channel>thought",
                2: "step 1: add",
                3: "<channel|>",
                4: "\n42",
                5: "\n",
            },
            special_ids={1, 3},
        )

        # Non-empty Gemma 4 thought block
        reasoning, answer, _ = _split_thinking_and_answer([1, 2, 3, 4], tok)
        self.assertEqual(reasoning, "step 1: add")
        self.assertEqual(answer, "42")

        # Empty Gemma 4 `<|channel>thought\n<channel|>` block stripped cleanly
        reasoning_e, answer_e, _ = _split_thinking_and_answer([1, 5, 3, 4], tok)
        self.assertIsNone(reasoning_e)
        self.assertEqual(answer_e, "42")

    def test_qwen4_think_block_and_unclosed_tool_call(self) -> None:
        tok = _StubTokenizer(
            {
                10: "<think>",
                11: "checking weather",
                12: "</think>",
                13: "\nIt is sunny.",
                14: "<tool_call>",
                15: '{"name":"get_weather","arguments":{}}',
            },
            special_ids={10, 12, 14},
        )

        reasoning, answer, _ = _split_thinking_and_answer([10, 11, 12, 13], tok)
        self.assertEqual(reasoning, "checking weather")
        self.assertEqual(answer, "It is sunny.")

        # Unclosed <think> interrupted directly by <tool_call>
        reasoning_tc, _, raw_tc = _split_thinking_and_answer([10, 11, 14, 15], tok)
        self.assertEqual(reasoning_tc, "checking weather")
        self.assertIn("<tool_call>", raw_tc)


class TestAdaptiveDFlashController(unittest.TestCase):
    def test_block_16_ladder_adapts_down_and_up(self) -> None:
        ctrl = _AdaptiveDFlashController(max_block_size=16)
        self.assertEqual(ctrl.ladder, (6, 8, 10, 12, 14, 16))
        self.assertEqual(ctrl.b_cur, 8)

        # Repeated low acceptance steps down from 8 -> 6
        for _ in range(5):
            ctrl.record_step(k_requested=ctrl.current_k, k_verified=ctrl.current_k, n_accepted=1)
        self.assertEqual(ctrl.b_cur, 6)

        # Exiting thinking immediately restores B=8
        ctrl.on_exit_thinking()
        self.assertEqual(ctrl.b_cur, 8)

        # Repeated full acceptance surges up to B=16
        for _ in range(15):
            k = ctrl.current_k
            ctrl.record_step(k_requested=k, k_verified=k, n_accepted=k)
        self.assertEqual(ctrl.b_cur, 16)


if __name__ == "__main__":
    unittest.main()
