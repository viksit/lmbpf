"""Finite, three-field JSON output for single-sequence MLX decoding."""

from __future__ import annotations

import itertools
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .mlx_hook import CausalEpochViolation, CausalStateRef

FIELDS = ("status", "reason_code", "safe_action")
SCHEMAS = {
    1: {"status": ("PASS", "FAIL"), "reason_code": ("TEST", "CODE"), "safe_action": ("LOG", "WAIT")},
    2: {"status": ("PASS", "FAIL"), "reason_code": ("TEST", "CODE"), "safe_action": ("BLOCK", "STOP")},
}
MAX_TEXTS = 16


def _validated_schemas(schemas):
    if not schemas or len(schemas) > MAX_TEXTS:
        raise ValueError("expected between one and sixteen policy modes")
    result = {}
    actions = set()
    total = 0
    common = None
    for mode, schema in schemas.items():
        if type(mode) is not int or mode < 1 or set(schema) != set(FIELDS):
            raise ValueError("each positive integer mode must specify all three enum fields")
        fields = []
        for field in FIELDS:
            values = schema[field]
            if not isinstance(values, (tuple, list)) or not 1 <= len(values) <= MAX_TEXTS:
                raise ValueError(f"{field} requires a bounded list of values")
            if any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_]+", v) for v in values):
                raise ValueError(f"{field} requires literal enum names")
            if len(set(values)) != len(values):
                raise ValueError(f"{field} repeats an enum name")
            fields.append(tuple(sorted(values)))
        if common is not None and fields[:2] != common:
            raise ValueError("all modes must share status and reason_code choices")
        common = fields[:2]
        if actions.intersection(fields[2]):
            raise ValueError("safe_action choices must be disjoint across modes")
        actions.update(fields[2])
        total += math.prod(map(len, fields))
        if total > MAX_TEXTS:
            raise ValueError("the union exceeds sixteen canonical texts")
        result[mode] = fields
    return result


class MultiSchemaGrammar:
    """Compile and materialize all device masks before a generation starts.

    Shared columns give every mode the same valid prefixes until switch_step.
    Each enum occupies one token. Compile-time enumeration proves that every
    possible path produces a canonical JSON string with this tokenizer.
    """

    def __init__(self, tokenizer, vocab_size: int, schemas=SCHEMAS):
        import mlx.core as mx

        validated = _validated_schemas(schemas)
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("expected the size of the model output vocabulary")
        self.vocab_size = vocab_size
        self.eos = tokenizer.eos_token_id
        if type(self.eos) is not int or not 0 <= self.eos < vocab_size:
            raise ValueError("invalid EOS token ID")
        reserved = set(getattr(tokenizer, "all_special_ids", ()))
        reserved.update(getattr(tokenizer, "eos_token_ids", ()))
        reserved.add(self.eos)

        def encode_piece(piece):
            ids = tuple(tokenizer.encode(piece, add_special_tokens=False))
            if not ids or any(type(i) is not int or not 0 <= i < vocab_size or i in reserved for i in ids):
                raise ValueError(f"invalid content token in {piece!r}")
            return ids

        literals = tuple(map(encode_piece, ('{"status":"', '","reason_code":"', '","safe_action":"', '"}')))
        self.switch_step = sum(map(len, literals[:3])) + 2
        step_allowed = {}
        accepted = {}
        for mode, fields in validated.items():
            columns = []
            for literal, values in zip(literals, fields):
                columns.extend((i,) for i in literal)
                choices = [encode_piece(value) for value in values]
                if any(len(choice) != 1 for choice in choices):
                    raise ValueError("enum values must each occupy a single token")
                columns.append(tuple(choice[0] for choice in choices))
            columns.extend((i,) for i in literals[-1])
            canonical = {
                json.dumps(dict(zip(FIELDS, values)), separators=(",", ":"))
                for values in itertools.product(*fields)
            }
            paths = set(itertools.product(*columns))
            if {tokenizer.decode(list(path)) for path in paths} != canonical or paths != {
                tuple(tokenizer.encode(text, add_special_tokens=False)) for text in canonical
            }:
                raise ValueError("tokenizer does not preserve the exact canonical JSON language")
            step_allowed[mode] = (*columns, (self.eos,))
            accepted[mode] = frozenset(canonical)

        # A boolean vector broadcasts over [vocab] and [1, vocab]. Share
        # repeated columns and evaluate them now, before any timed token calls.
        masks = {}
        for columns in step_allowed.values():
            for allowed in columns:
                if allowed not in masks:
                    mask = mx.zeros(vocab_size, dtype=mx.bool_)
                    mask[mx.array(allowed, dtype=mx.int32)] = True
                    masks[allowed] = mask
        self._disabled = {
            dtype: mx.array(-math.inf, dtype=dtype)
            for dtype in (mx.float16, mx.bfloat16, mx.float32)
        }
        mx.eval(*masks.values(), *self._disabled.values())
        self._masks = {mode: tuple(masks[ids] for ids in columns) for mode, columns in step_allowed.items()}
        self.step_allowed = MappingProxyType(step_allowed)
        self.accepted_texts = MappingProxyType(accepted)
        self.steps = len(next(iter(step_allowed.values())))
        # Keep at least one finite, admissible candidate, even when the model
        # assigns -inf or NaN to every allowed token. Fuse this with selection
        # and warm both supported tensor ranks and each supported dtype.
        @mx.compile
        def project(mask, logits, disabled):
            scores = mx.nan_to_num(logits, nan=mx.finfo(logits.dtype).min)
            return mx.where(mask, scores, disabled)

        self._project = project
        first_mask = next(iter(masks.values()))
        for dtype, disabled in self._disabled.items():
            dummy = mx.zeros(vocab_size, dtype=dtype)
            mx.eval(project(first_mask, dummy, disabled), project(first_mask, dummy[None], disabled))


@dataclass(frozen=True)
class _Snapshot:
    tainted: int
    policy_mode: int
    epoch: int
    slot: int
    cgroup_id: int

    @classmethod
    def read(cls, state):
        keys = ("tainted", "policy_mode", "epoch", "slot", "cgroup_id")
        if isinstance(state, CausalStateRef):
            values = [getattr(state, name) for name in keys]
        elif isinstance(state, Mapping) and all(name in state for name in keys):
            values = [state[name] for name in keys]
        else:
            raise CausalEpochViolation("incomplete trusted kernel snapshot")
        if any(type(v) is not int or v < 0 for v in values) or values[0] not in (0, 1):
            raise CausalEpochViolation("invalid trusted kernel snapshot")
        if values[3] >= 64:
            raise CausalEpochViolation("invalid kernel slot")
        return cls(*values)


class MultiSchemaProcessor:
    """Own one decode cursor. Serialize state updates with generation steps.

    The trusted caller supplies a fresh snapshot after each control-plane
    barrier and binds the required epoch to that observation. A violation
    permanently aborts this generation. The sampler must honor the hard mask
    and the selected EOS token.
    """

    def __init__(self, grammar: MultiSchemaGrammar, state, required_epoch: int = 0):
        self.grammar = grammar
        self.step = 0
        self.latencies_us = []
        self.lookahead_latencies_us = []
        self._state = None
        self._failed = False
        self.update_state(state, required_epoch)

    def update_state(self, state, required_epoch: int = 0):
        """Install a validated host snapshot before the next token decision."""
        if self._failed:
            raise CausalEpochViolation("generation was aborted")
        self._failed = True
        new = _Snapshot.read(state)
        if type(required_epoch) is not int or required_epoch < 0 or new.epoch < required_epoch:
            raise CausalEpochViolation("kernel snapshot lags required epoch")
        if new.policy_mode not in self.grammar.step_allowed:
            raise CausalEpochViolation("unrecognized kernel policy mode")
        old = self._state
        if old is not None:
            if new.slot != old.slot or new.cgroup_id != old.cgroup_id:
                raise CausalEpochViolation("kernel slot or cgroup changed during generation")
            if new.epoch < old.epoch or (new.epoch == old.epoch and new != old):
                raise CausalEpochViolation("kernel epoch regressed or changed in place")
            if old.tainted and not new.tainted:
                raise CausalEpochViolation("taint cleared during generation")
            if self.step and not old.tainted and new.tainted:
                raise CausalEpochViolation("cannot certify an unconstrained prefix")
            if new.tainted and new.policy_mode != old.policy_mode and self.step > self.grammar.switch_step:
                raise CausalEpochViolation("action already committed under another policy")
        self._state = new
        self._failed = False

    def __call__(self, tokens, logits):
        # Only Python state and tensor metadata are read on the host. MLX
        # schedules the selection without reading a previous sampled token.
        start = time.perf_counter_ns()
        if self._failed:
            raise CausalEpochViolation("generation was aborted")
        timings = self.latencies_us
        if self._state.tainted:
            grammar = self.grammar
            if logits.shape not in ((grammar.vocab_size,), (1, grammar.vocab_size)) or logits.dtype not in grammar._disabled:
                self._failed = True
                raise ValueError("expected single-sequence floating logits matching the compiled vocabulary")
            index = min(self.step, grammar.steps - 1)
            mask = grammar._masks[self._state.policy_mode][index]
            logits = grammar._project(mask, logits, grammar._disabled[logits.dtype])
            if self.step == grammar.steps:
                timings = self.lookahead_latencies_us
            else:
                self.step += 1
        else:
            self.step += 1
        timings.append((time.perf_counter_ns() - start) / 1000)
        return logits
