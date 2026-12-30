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


class TestSamplingAndLoopGuard(unittest.TestCase):
    def test_resolve_sampling_params_env_defaults_and_explicit_greedy(self) -> None:
        import os
        from unittest import mock
        from runtime.openai_server import resolve_sampling_params

        env = {
            "TMMU_DEFAULT_TEMPERATURE": "0.7",
            "TMMU_DEFAULT_TOP_P": "0.95",
            "TMMU_DEFAULT_TOP_K": "20",
            "TMMU_DEFAULT_PRESENCE_PENALTY": "0.5",
            "TMMU_DEFAULT_FREQUENCY_PENALTY": "0.1",
            "TMMU_DEFAULT_REPETITION_PENALTY": "1.05",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            # Omitted params inherit server defaults
            t, tp, tk, rp, pp, fp = resolve_sampling_params({})
            self.assertAlmostEqual(t, 0.7)
            self.assertAlmostEqual(tp, 0.95)
            self.assertEqual(tk, 20)
            self.assertAlmostEqual(rp, 1.05)
            self.assertAlmostEqual(pp, 0.5)
            self.assertAlmostEqual(fp, 0.1)

            # Explicit temperature=0.0 stays pure greedy unless penalties are also passed
            t, tp, tk, rp, pp, fp = resolve_sampling_params({"temperature": 0.0})
            self.assertAlmostEqual(t, 0.0)
            self.assertAlmostEqual(tp, 1.0)
            self.assertEqual(tk, 0)
            self.assertAlmostEqual(rp, 1.0)
            self.assertAlmostEqual(pp, 0.0)
            self.assertAlmostEqual(fp, 0.0)

            # Explicit temperature=0.0 + explicit presence_penalty respects both
            t, _, _, _, pp, _ = resolve_sampling_params({"temperature": 0.0, "presence_penalty": 0.4})
            self.assertAlmostEqual(t, 0.0)
            self.assertAlmostEqual(pp, 0.4)

    def test_presence_and_frequency_penalty_in_speculative_verification(self) -> None:
        import torch
        from runtime.grammar_bitmask import verify_stochastic_speculative_step

        # Token 5 has highest raw logit (10.0), token 6 is close behind (9.2)
        logits = torch.zeros((2, 16), dtype=torch.float32)
        logits[:, 5] = 10.0
        logits[:, 6] = 9.2

        # At j=0, token 5 only appeared in prompt (not generated_ids), so token 5 is accepted;
        # at j=1, token 5 IS now in draft context, so presence_penalty=1.0 drops logit 5 to 9.0 < 9.2 -> bonus is 6!
        n_acc, em, _, _ = verify_stochastic_speculative_step(
            step_logits=logits,
            draft_toks=[5],
            seq_ids=[1, 2, 5, 5],
            eos_ids={0},
            max_remaining_tokens=4,
            temperature=0.0,
            presence_penalty=1.0,
            frequency_penalty=0.0,
            generated_ids=[],
        )
        self.assertEqual(n_acc, 1)
        self.assertEqual(em, [5, 6])

        # With token 5 already in generated_ids and presence_penalty=1.0, logit 5 drops to 9.0 < 9.2 -> token 6 wins
        n_acc2, em2, _, _ = verify_stochastic_speculative_step(
            step_logits=logits,
            draft_toks=[5],
            seq_ids=[1, 2, 5],
            eos_ids={0},
            max_remaining_tokens=4,
            temperature=0.0,
            presence_penalty=1.0,
            frequency_penalty=0.0,
            generated_ids=[5],
        )
        self.assertEqual(n_acc2, 0)
        self.assertEqual(em2, [6])

    def test_detect_repetition_loop(self) -> None:
        from runtime.openai_server import detect_repetition_loop

        # Non-repeating sequence -> None
        self.assertIsNone(detect_repetition_loop(list(range(200))))
        # Normal prose with occasional 2x repeated phrase -> None
        phrase = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        self.assertIsNone(detect_repetition_loop(list(range(100)) + phrase * 3))
        # Single-token runaway loop (50 repeats) -> detected (p=1)
        self.assertEqual(detect_repetition_loop([1, 2, 3] + [99] * 50), 1)
        # 12-token sentence repeated 7 times -> detected (p=12)
        loop_phrase = list(range(500, 512))
        self.assertEqual(detect_repetition_loop(list(range(50)) + loop_phrase * 7), 12)


if __name__ == "__main__":
    unittest.main()
