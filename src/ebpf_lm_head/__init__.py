"""ebpf-lm-head: Kernel-coupled decoding for autonomous coding agents."""

from .mlx_hook import (
    CausalEpochViolation,
    CausalStateRef,
    ZeroSyncMLXOneBitLogitsProcessor,
    ZeroSyncOneBitGrammarMLX,
)

__version__ = "0.2.0"

__all__ = [
    "CausalEpochViolation",
    "CausalStateRef",
    "ZeroSyncOneBitGrammarMLX",
    "ZeroSyncMLXOneBitLogitsProcessor",
    "__version__",
]
