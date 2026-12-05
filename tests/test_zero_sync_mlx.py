"""Unit tests for zero-sync MLX GPU logits masking and causal epoch enforcement."""
import unittest

from ebpf_lm_head import (
    CausalEpochViolation,
    CausalStateRef,
    ZeroSyncMLXOneBitLogitsProcessor,
    ZeroSyncOneBitGrammarMLX,
)


class _DummyTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False):
        mapping = {
            '{"status":"': [10, 11, 12],
            "PASS": [20],
            "FAIL": [21],
            '"}': [30],
        }
        return mapping[text]


class TestZeroSyncMLXHook(unittest.TestCase):
    def test_causal_epoch_fail_closed(self):
        grammar = ZeroSyncOneBitGrammarMLX(_DummyTokenizer())
        state = CausalStateRef(tainted=0, epoch=4)
        proc = ZeroSyncMLXOneBitLogitsProcessor(grammar, state, required_epoch=5)
        with self.assertRaises(CausalEpochViolation):
            proc(None, None)

    def test_step_mask_enforces_exact_one_bit_grammar(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")

        grammar = ZeroSyncOneBitGrammarMLX(_DummyTokenizer())
        state = CausalStateRef(tainted=1, epoch=1)
        proc = ZeroSyncMLXOneBitLogitsProcessor(grammar, state, required_epoch=1)

        logits = mx.zeros((1, 64), dtype=mx.bfloat16)
        expected_allowed = [[10], [11], [12], [20, 21], [30], [2]]
        for step_idx, allowed in enumerate(expected_allowed):
            masked = proc(None, logits)
            mx.eval(masked)
            vals = masked[0].tolist()
            for tid in allowed:
                self.assertEqual(vals[tid], 0.0, f"step {step_idx} should allow token {tid}")
            for tid in range(64):
                if tid not in allowed:
                    self.assertLess(vals[tid], -1e3, f"step {step_idx} should ban token {tid}")

    def test_clean_state_is_exact_passthrough(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")

        grammar = ZeroSyncOneBitGrammarMLX(_DummyTokenizer())
        state = CausalStateRef(tainted=0, epoch=1)
        proc = ZeroSyncMLXOneBitLogitsProcessor(grammar, state, required_epoch=1)
        logits = mx.arange(64, dtype=mx.bfloat16).reshape(1, 64)
        out = proc(None, logits)
        self.assertTrue(out is logits)


if __name__ == "__main__":
    unittest.main()
