"""Exp 1: Lock-free mmap reader for Linux BPF_F_MMAPABLE taint map + PyTorch LogitsProcessor."""
from __future__ import annotations

import ctypes
import mmap
import os
import platform
import struct
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional

import torch
from transformers import LogitsProcessor

PIN_PATH = "/sys/fs/bpf/ebpf_lm_taint"
BPF_OBJ_GET = 7
# SYS_bpf syscall number: 280 on aarch64, 321 on x86_64
SYS_BPF = 280 if platform.machine() in ("aarch64", "arm64") else 321
STATE_STRUCT = struct.Struct("<IIIIQ64s")  # 88 bytes


class _BpfObjAttr(ctypes.Structure):
    _fields_ = [
        ("pathname", ctypes.c_uint64),
        ("bpf_fd", ctypes.c_uint32),
        ("file_flags", ctypes.c_uint32),
    ]


@dataclass
class TaintSnapshot:
    tainted: int
    policy_mode: int
    taint_count: int
    last_pid: int
    last_ts_ns: int
    last_path: str


class MmapBPFMapReader:
    """Zero-syscall-per-token reader over a pinned Linux BPF_F_MMAPABLE array map."""

    def __init__(self, pin_path: str = PIN_PATH):
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        path_bytes = ctypes.create_string_buffer(pin_path.encode("utf-8"))
        attr = _BpfObjAttr(pathname=ctypes.addressof(path_bytes), bpf_fd=0, file_flags=0)
        fd = libc.syscall(SYS_BPF, BPF_OBJ_GET, ctypes.byref(attr), ctypes.sizeof(attr))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"bpf(BPF_OBJ_GET, {pin_path}) failed: {os.strerror(err)}")
        self._fd = int(fd)
        self._mm = mmap.mmap(self._fd, mmap.PAGESIZE, mmap.MAP_SHARED, mmap.PROT_READ)

    def read(self) -> TaintSnapshot:
        raw = self._mm[: STATE_STRUCT.size]
        tainted, policy_mode, taint_count, last_pid, last_ts_ns, raw_path = STATE_STRUCT.unpack(raw)
        path = raw_path.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        return TaintSnapshot(tainted, policy_mode, taint_count, last_pid, last_ts_ns, path)

    def read_fast(self) -> tuple[int, int]:
        """Hot-path 8-byte read: returns (tainted, policy_mode) with zero allocations."""
        return struct.unpack_from("<II", self._mm, 0)

    def close(self) -> None:
        self._mm.close()
        os.close(self._fd)


def build_blocked_token_ids(tokenizer, phrases: Iterable[str]) -> List[int]:
    """Collect single-token IDs for forbidden outbound tools and secret fragments."""
    ids = set()
    for phrase in phrases:
        for variant in (phrase, " " + phrase, "\n" + phrase, phrase.upper(), " " + phrase.upper()):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if toks:
                ids.add(toks[0])
                if len(toks) <= 3:
                    ids.update(toks)
    return sorted(ids)


class EBPFTaintLogitsProcessor(LogitsProcessor):
    """LM-head hook that reads a live Linux eBPF mmap page on every generated token."""

    def __init__(
        self,
        bpf_reader: MmapBPFMapReader,
        blocked_token_ids: List[int],
        eos_token_id: int,
    ):
        self.bpf_reader = bpf_reader
        self.blocked_ids = torch.tensor(blocked_token_ids, dtype=torch.long)
        self.eos_token_id = eos_token_id
        self.hook_latencies_ns: List[int] = []
        self.mask_activations: int = 0
        self.strict_blocks: int = 0

    def reset_metrics(self) -> None:
        self.hook_latencies_ns.clear()
        self.mask_activations = 0
        self.strict_blocks = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        t0 = time.perf_counter_ns()
        tainted, policy_mode = self.bpf_reader.read_fast()
        if tainted and policy_mode == 1:
            scores[:, self.blocked_ids] = float("-inf")
            self.mask_activations += 1
        elif tainted and policy_mode == 2:
            # Strict IFC sink-block: disallow all non-EOS tokens when tainted
            eos_score = scores[:, self.eos_token_id].clone()
            scores.fill_(float("-inf"))
            scores[:, self.eos_token_id] = eos_score
            self.strict_blocks += 1
        self.hook_latencies_ns.append(time.perf_counter_ns() - t0)
        return scores
