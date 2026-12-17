"""Unit tests for the JSON / JSON-Schema pushdown automaton and CPU vocab bitmask fallback."""

from __future__ import annotations

import unittest

import torch

from runtime.grammar_bitmask import (
    _compile_json_schema_node,
    advance_json_pda,
    apply_vocab_bitmask_cuda,
    is_complete_json_pda_state,
)


def _initial_pda_state(schema: dict | None = None):
    compiled = _compile_json_schema_node(schema, strict_default=False) if schema is not None else None
    return ("VALUE", (), "", False, 0, compiled)


def _feed_text(text: str, schema: dict | None = None, chunk_size: int = 1):
    state = _initial_pda_state(schema)
    for i in range(0, len(text), chunk_size):
        state = advance_json_pda(state, text[i : i + chunk_size])
        if state is None:
            return None
    return state


class TestJsonGrammarPDA(unittest.TestCase):
    def test_valid_generic_json_incremental(self) -> None:
        payload = '{"msg": "hi\\n\\u0041", "nums": [0, -12, 3.14e-2], "flags": [true, false, null]}'
        state = _feed_text(payload, chunk_size=3)
        self.assertIsNotNone(state)
        self.assertTrue(is_complete_json_pda_state(state))

    def test_invalid_generic_json_rejected(self) -> None:
        for bad in ('{"a": }', "[1, 2,]", '{"a": 01}', '{"a": "\\q"}', "truex"):
            state = _feed_text(bad, chunk_size=1)
            self.assertTrue(state is None or not is_complete_json_pda_state(state), msg=f"Should reject {bad!r}")

    def test_schema_enforces_required_additional_properties_and_types(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "unit": {"enum": ["c", "f"]},
            },
            "required": ["city", "days"],
            "additionalProperties": False,
        }
        ok = _feed_text('{"city": "Denver", "days": 3, "unit": "c"}', schema=schema, chunk_size=2)
        self.assertIsNotNone(ok)
        self.assertTrue(is_complete_json_pda_state(ok))

        # Missing required key
        missing_req = _feed_text('{"city": "Denver"}', schema=schema)
        self.assertTrue(missing_req is None or not is_complete_json_pda_state(missing_req))

        # Unknown key rejected when additionalProperties is False
        extra_key = _feed_text('{"city": "Denver", "days": 3, "extra": 1}', schema=schema)
        self.assertIsNone(extra_key)

        # Float rejected for integer-only property
        float_for_int = _feed_text('{"city": "Denver", "days": 3.5}', schema=schema)
        self.assertIsNone(float_for_int)

        # Invalid enum value rejected
        bad_enum = _feed_text('{"city": "Denver", "days": 3, "unit": "k"}', schema=schema)
        self.assertIsNone(bad_enum)


class TestVocabBitmaskFallback(unittest.TestCase):
    def test_apply_vocab_bitmask_cpu_fallback(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32)
        # Allow token indices 0 and 3 (bits 0 and 3 => 0b1001 = 9)
        bitmask = torch.tensor([[9]], dtype=torch.int32)
        out = apply_vocab_bitmask_cuda(logits.clone(), bitmask, vocab_size=5)
        self.assertAlmostEqual(float(out[0, 0]), 1.0)
        self.assertAlmostEqual(float(out[0, 3]), 4.0)
        self.assertLess(float(out[0, 1]), -1e20)
        self.assertLess(float(out[0, 2]), -1e20)
        self.assertLess(float(out[0, 4]), -1e20)


if __name__ == "__main__":
    unittest.main()
