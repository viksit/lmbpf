import itertools
import json
import math
import os
import unittest
from copy import deepcopy
from pathlib import Path

from lmbpf.mlx_hook import CausalEpochViolation, CausalStateRef
from lmbpf.multi_schema import FIELDS, SCHEMAS, MultiSchemaGrammar, MultiSchemaProcessor

try:
    import mlx.core as mx
except ImportError:
    mx = None


class PieceTokenizer:
    eos_token_id = 1
    pieces = ('{"status":"', '","reason_code":"', '","safe_action":"', '"}',
              "PASS", "FAIL", "CODE", "TEST", "LOG", "WAIT", "BLOCK", "STOP")
    ids = {piece: index for index, piece in enumerate(pieces, start=2)}

    def encode(self, text, add_special_tokens=False):
        result = []
        while text:
            part = next(p for p in self.pieces if text.startswith(p))
            result.append(self.ids[part])
            text = text[len(part):]
        return result

    def decode(self, ids):
        return "".join(self.pieces[i - 2] for i in ids)


@unittest.skipUnless(mx, "MLX is required")
class TestMultiSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = PieceTokenizer()
        cls.g = MultiSchemaGrammar(cls.tokenizer, 32)
        cls.logits = mx.arange(32, dtype=mx.float32)[None]

    def processor(self, mode=1, tainted=1):
        return MultiSchemaProcessor(self.g, CausalStateRef(tainted, mode, 4, 470, 2), 4)

    def test_paths_equal_canonical_language_at_every_switch(self):
        grammar = self.g
        for old, new in ((1, 2), (2, 1)):
            self.assertEqual(len(grammar.accepted_texts[new]), 8)
            expected = {
                json.dumps(dict(zip(FIELDS, values)), separators=(",", ":"))
                for values in itertools.product(*(SCHEMAS[new][f] for f in FIELDS))
            }
            self.assertEqual(grammar.accepted_texts[new], expected)
            for boundary in range(grammar.switch_step + 1):
                columns = grammar.step_allowed[old][:boundary] + grammar.step_allowed[new][boundary:]
                self.assertEqual(columns[-1], (grammar.eos,))
                self.assertEqual({self.tokenizer.decode(p) for p in itertools.product(*columns[:-1])}, expected)
        self.assertEqual(len(grammar.accepted_texts[1] | grammar.accepted_texts[2]), 16)

    def test_real_device_masks_before_and_after_switch_and_eos(self):
        class UnreadableHistory:
            def __getitem__(self, key):
                raise AssertionError("device token history accessed")

        proc = self.processor()
        for step in range(self.g.steps + 2):
            if step == self.g.switch_step:
                proc.update_state(dict(tainted=1, policy_mode=2, epoch=5, slot=2, cgroup_id=470), 5)
            mode = 1 if step < self.g.switch_step else 2
            allowed = self.g.step_allowed[mode][min(step, self.g.steps - 1)]
            out = proc(UnreadableHistory(), self.logits)
            self.assertEqual(out[0].tolist(), [i if i in allowed else -math.inf for i in range(32)])
        self.assertEqual(proc.step, self.g.steps)
        self.assertEqual(len(proc.latencies_us), self.g.steps)
        self.assertEqual(len(proc.lookahead_latencies_us), 2)

    def test_extreme_logits_can_only_select_allowed_tokens(self):
        for dtype in (mx.float16, mx.bfloat16, mx.float32):
            for value in (math.inf, -math.inf, math.nan, 0.0):
                proc = self.processor()
                for step, allowed in enumerate(self.g.step_allowed[1]):
                    logits = mx.full(32, value, dtype=dtype)
                    logits[0] = math.inf
                    masked = proc(None, logits)
                    self.assertIn(masked.argmax().item(), allowed)
                    self.assertEqual(masked[0].item(), -math.inf)
                    self.assertEqual(masked.dtype, dtype)
                    self.assertTrue(all(math.isfinite(masked[i].item()) for i in allowed), step)

    def test_bad_control_snapshots_permanently_abort(self):
        good = dict(tainted=1, policy_mode=1, epoch=4, slot=2, cgroup_id=470)
        for changes, required in [({"epoch": 3}, 0), ({}, 5), ({"slot": 1}, 4),
                                  ({"epoch": 5, "policy_mode": 99}, 4), ({"policy_mode": 2}, 4),
                                  ({"epoch": 5, "tainted": 0}, 4), ({"cgroup_id": 471}, 4),
                                  ({"epoch": True}, 0), ({"tainted": 2}, 0)]:
            proc = self.processor()
            with self.subTest(changes=changes, required=required):
                with self.assertRaises(CausalEpochViolation):
                    proc.update_state({**good, **changes}, required)
                with self.assertRaises(CausalEpochViolation):
                    proc.update_state(good, 4)
                with self.assertRaises(CausalEpochViolation):
                    proc(None, self.logits)
        with self.assertRaises(CausalEpochViolation):
            MultiSchemaProcessor(self.g, {"tainted": 0})
        with self.assertRaises(CausalEpochViolation):
            MultiSchemaProcessor(self.g, good, 5)

    def test_incompatible_prefixes_abort(self):
        proc = self.processor()
        for _ in range(self.g.switch_step + 1):
            proc(None, self.logits)
        with self.assertRaises(CausalEpochViolation):
            proc.update_state(CausalStateRef(1, 2, 5, 470, 2), 5)
        proc = self.processor(tainted=0)
        self.assertIs(proc(None, self.logits), self.logits)
        with self.assertRaises(CausalEpochViolation):
            proc.update_state(CausalStateRef(1, 1, 5, 470, 2), 5)

    def test_clean_state_and_generation_isolation(self):
        snapshot = CausalStateRef(0, 1, 4, 470, 2)
        clean = MultiSchemaProcessor(self.g, snapshot, 4)
        snapshot.tainted = 1
        self.assertIs(clean(None, self.logits), self.logits)
        proc = self.processor()
        for _ in range(3):
            proc(None, self.logits)
        fresh = self.processor(mode=2)
        self.assertEqual(fresh.step, 0)
        fresh.update_state(CausalStateRef(1, 2, 4, 470, 2), 4)
        self.assertEqual(fresh(None, self.logits).argmax().item(), self.g.step_allowed[2][0][0])

    def test_wrong_logits_shape_and_dtype_abort(self):
        for logits in (mx.zeros((2, 32)), mx.zeros(31), mx.zeros(32, dtype=mx.int32)):
            proc = self.processor()
            with self.assertRaises(ValueError):
                proc(None, logits)
            with self.assertRaises(CausalEpochViolation):
                proc(None, self.logits)

    def test_reject_unsupported_schemas(self):
        for field, values in (("reason_code", ("CODE",)), ("safe_action", ("LOG",)),
                              ("safe_action", ("BLOCK", "BLOCK")), ("safe_action", ("free text",)),
                              ("safe_action", ("BLOCK", "STOP", "EXTRA")), ("safe_action", "BLOCK")):
            with self.subTest(field=field, values=values):
                schemas = deepcopy(SCHEMAS)
                schemas[2][field] = values
                with self.assertRaises(ValueError):
                    MultiSchemaGrammar(self.tokenizer, 32, schemas)

    def test_reject_tokenizers_that_change_the_language(self):
        class Split(PieceTokenizer):
            def encode(self, text, **kwargs):
                return [3, 4] if text == "LOG" else super().encode(text, **kwargs)

        class WrongDecode(PieceTokenizer):
            def decode(self, ids):
                return super().decode(ids) + " "

        class AlternateStop(PieceTokenizer):
            eos_token_ids = (1, PieceTokenizer.ids["LOG"])

        for tokenizer in (Split(), WrongDecode(), AlternateStop()):
            with self.assertRaises(ValueError):
                MultiSchemaGrammar(tokenizer, 32)

    @unittest.skipUnless(os.getenv("LMBPF_TOKENIZER_PATH"), "requires local model tokenizer and config")
    def test_installed_model_tokenizer_without_loading_weights(self):
        from mlx_lm.utils import load_tokenizer

        path = Path(os.environ["LMBPF_TOKENIZER_PATH"])
        tokenizer = load_tokenizer(path)
        config = json.loads((path / "config.json").read_text())
        grammar = MultiSchemaGrammar(tokenizer, config.get("text_config", config)["vocab_size"])
        for mode, columns in grammar.step_allowed.items():
            generated = {tokenizer.decode(list(path)) for path in itertools.product(*columns[:-1])}
            self.assertEqual(generated, grammar.accepted_texts[mode])
            self.assertEqual(len(generated), 8)
            self.assertEqual(columns[-1], (tokenizer.eos_token_id,))


if __name__ == "__main__":
    unittest.main()
