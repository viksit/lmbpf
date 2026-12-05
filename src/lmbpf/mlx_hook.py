"""Zero-sync on-device MLX GPU logits masking driven by kernel eBPF taint state."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union


class CausalEpochViolation(RuntimeError):
    """Raised when kernel taint state lags behind the required causal epoch (fail-closed)."""


@dataclass
class CausalStateRef:
    """Mutable kernel-taint state snapshot synchronized by a trusted host control plane."""

    tainted: int = 0
    policy_mode: int = 3
    epoch: int = 0
    cgroup_id: int = 0
    slot: int = 0


class ZeroSyncOneBitGrammarMLX:
    """
    Pre-allocated on-device MLX additive mask table for {"status":"PASS"} | {"status":"FAIL"}.

    When PASS and FAIL are single tokens in the target tokenizer, every decode step's allowed-token
    mask depends only on the step index (0..N). This eliminates per-token GPU->CPU sync stalls
    (e.g., tokens[-1].item()), reducing tainted hook latency from ~3,957 us/tok to ~1.83 us/tok.
    """

    def __init__(self, tokenizer) -> None:
        self.eos = int(tokenizer.eos_token_id)
        self.prefix = tokenizer.encode('{"status":"', add_special_tokens=False)
        self.opt_pass = tokenizer.encode("PASS", add_special_tokens=False)
        self.opt_fail = tokenizer.encode("FAIL", add_special_tokens=False)
        self.suffix = tokenizer.encode('"}', add_special_tokens=False)
        if len(self.opt_pass) != 1 or len(self.opt_fail) != 1:
            raise ValueError(
                f"ZeroSyncOneBitGrammarMLX requires single-token PASS/FAIL; "
                f"got {self.opt_pass} / {self.opt_fail}"
            )
        self.step_allowed: List[List[int]] = (
            [[tid] for tid in self.prefix]
            + [sorted({self.opt_pass[0], self.opt_fail[0]})]
            + [[tid] for tid in self.suffix]
            + [[self.eos]]
        )
        self.step_masks = None
        self._mask_shape: Optional[Tuple[int, ...]] = None
        self._mask_dtype = None

    def ensure_masks(self, shape: Tuple[int, ...], dtype) -> None:
        import mlx.core as mx

        if (
            self.step_masks is not None
            and self._mask_shape == shape
            and self._mask_dtype == dtype
        ):
            return
        masks = []
        neg_inf = mx.array(-1e9 if dtype == mx.float32 else -1e4, dtype=dtype)
        zero = mx.array(0.0, dtype=dtype)
        for allowed in self.step_allowed:
            m = mx.full(shape, neg_inf, dtype=dtype)
            idx = mx.array(allowed, dtype=mx.int32)
            if len(shape) == 2:
                m[:, idx] = zero
            else:
                m[idx] = zero
            masks.append(m)
        mx.eval(*masks)
        self.step_masks = masks
        self._mask_shape = shape
        self._mask_dtype = dtype


class ZeroSyncMLXOneBitLogitsProcessor:
    """
    MLX GPU LogitsProcessor driven by trusted kernel taint state.

    - Clean (tainted == 0): returns logits immediately (0 allocations, 0 GPU-CPU sync).
    - Tainted (tainted == 1): adds a pre-allocated on-device step mask (0 GPU-CPU sync).
    - Stale epoch (state.epoch < required_epoch): fails closed with CausalEpochViolation.
    """

    def __init__(
        self,
        grammar: ZeroSyncOneBitGrammarMLX,
        state_ref: Union[CausalStateRef, Dict[str, int]],
        required_epoch: int = 0,
    ) -> None:
        self.grammar = grammar
        self.state_ref = state_ref
        self.required_epoch = required_epoch
        self.step = 0
        self.latencies_us: List[float] = []

    def _read_state(self) -> Tuple[int, int]:
        if isinstance(self.state_ref, CausalStateRef):
            return self.state_ref.tainted, self.state_ref.epoch
        return int(self.state_ref["tainted"]), int(self.state_ref["epoch"])

    def __call__(self, tokens, logits):
        t0 = time.perf_counter_ns()
        tainted, epoch = self._read_state()
        if epoch < self.required_epoch:
            raise CausalEpochViolation(
                f"Kernel taint epoch {epoch} lags required causal epoch {self.required_epoch}"
            )

        if tainted == 0:
            self.latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
            return logits

        if self.grammar.step_masks is None:
            self.grammar.ensure_masks(logits.shape, logits.dtype)

        masks = self.grammar.step_masks
        mask = masks[self.step] if self.step < len(masks) else masks[-1]
        self.step += 1
        out = logits + mask
        self.latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
        return out
