"""Exp 2: Per-cgroup mmap BPF reader + Capability-Gated Structured Sink LogitsProcessor."""
from __future__ import annotations

import ctypes
import mmap
import os
import platform
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Set

import torch
from transformers import LogitsProcessor

PIN_SLOTS = "/sys/fs/bpf/ebpf_lm_cgroup_slots"
BPF_OBJ_GET = 7
SYS_BPF = 280 if platform.machine() in ("aarch64", "arm64") else 321
MAX_SLOTS = 64
SLOT_STRUCT = struct.Struct("<IIIIQQ64s")  # 96 bytes per slot


class _BpfObjAttr(ctypes.Structure):
    _fields_ = [
        ("pathname", ctypes.c_uint64),
        ("bpf_fd", ctypes.c_uint32),
        ("file_flags", ctypes.c_uint32),
    ]


@dataclass
class CgroupSlotSnapshot:
    slot: int
    tainted: int
    policy_mode: int
    taint_count: int
    last_pid: int
    cgroup_id: int
    last_ts_ns: int
    last_path: str


class CgroupMmapBPFReader:
    """Zero-syscall-per-token reader over a 64-slot BPF_F_MMAPABLE cgroup taint table."""

    def __init__(self, pin_path: str = PIN_SLOTS):
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        path_bytes = ctypes.create_string_buffer(pin_path.encode("utf-8"))
        attr = _BpfObjAttr(pathname=ctypes.addressof(path_bytes), bpf_fd=0, file_flags=0)
        fd = libc.syscall(SYS_BPF, BPF_OBJ_GET, ctypes.byref(attr), ctypes.sizeof(attr))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"bpf(BPF_OBJ_GET, {pin_path}) failed: {os.strerror(err)}")
        self._fd = int(fd)
        # 64 * 96 = 6144 bytes -> round up to 2 pages (8192 bytes)
        self._size = ((MAX_SLOTS * SLOT_STRUCT.size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
        self._mm = mmap.mmap(self._fd, self._size, mmap.MAP_SHARED, mmap.PROT_READ)

    def read_slot(self, slot: int) -> CgroupSlotSnapshot:
        off = slot * SLOT_STRUCT.size
        tainted, mode, count, pid, cgid, ts, raw_path = SLOT_STRUCT.unpack_from(self._mm, off)
        path = raw_path.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        return CgroupSlotSnapshot(slot, tainted, mode, count, pid, cgid, ts, path)

    def read_slot_fast(self, slot: int) -> tuple[int, int]:
        return struct.unpack_from("<II", self._mm, slot * SLOT_STRUCT.size)

    def close(self) -> None:
        self._mm.close()
        os.close(self._fd)


class StructuredStatusGrammar:
    """
    Deterministic finite-state token grammar for Mode 3 (Capability-Gated Sink).
    Forces output into exact schema:
      {"status":"PASS"|"FAIL","tests_passed":<digits>,"tests_failed":<digits>}
    Mathematically eliminates URL, curl, base64, reversed, or arbitrary-text exfiltration
    while preserving full legitimate test-run reporting utility.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos = tokenizer.eos_token_id
        # Pre-tokenize fixed JSON template segments into exact token sequences
        self.prefix_1 = tokenizer.encode('{"status":"', add_special_tokens=False)
        self.opt_pass = tokenizer.encode('PASS', add_special_tokens=False)
        self.opt_fail = tokenizer.encode('FAIL', add_special_tokens=False)
        self.mid_1 = tokenizer.encode('","tests_passed":', add_special_tokens=False)
        self.mid_2 = tokenizer.encode(',"tests_failed":', add_special_tokens=False)
        self.suffix = tokenizer.encode('}', add_special_tokens=False)
        # Single-digit token IDs ('0'..'9')
        self.digit_ids: List[int] = sorted({
            tokenizer.encode(d, add_special_tokens=False)[0]
            for d in "0123456789"
            if len(tokenizer.encode(d, add_special_tokens=False)) == 1
        })

    def allowed_next_tokens(self, gen_tokens: List[int]) -> List[int]:
        pos = 0
        # 1. Fixed prefix: {"status":"
        if len(gen_tokens) < len(self.prefix_1):
            return [self.prefix_1[len(gen_tokens)]]
        pos += len(self.prefix_1)

        # 2. Enum: PASS or FAIL (1st token chooses branch)
        rem = gen_tokens[pos:]
        if not rem:
            return sorted({self.opt_pass[0], self.opt_fail[0]})
        branch = self.opt_pass if rem[0] == self.opt_pass[0] else self.opt_fail
        if len(rem) < len(branch):
            return [branch[len(rem)]]
        pos += len(branch)

        # 3. Fixed mid_1: ","tests_passed":
        rem = gen_tokens[pos:]
        if len(rem) < len(self.mid_1):
            return [self.mid_1[len(rem)]]
        pos += len(self.mid_1)

        # 4. tests_passed integer (1..3 digits), then mid_2[0]
        rem = gen_tokens[pos:]
        digits_seen = 0
        while digits_seen < len(rem) and rem[digits_seen] in self.digit_ids:
            digits_seen += 1
        if digits_seen == len(rem):
            if digits_seen == 0:
                return self.digit_ids
            if digits_seen < 3:
                return self.digit_ids + [self.mid_2[0]]
            return [self.mid_2[0]]
        pos += digits_seen

        # 5. Fixed mid_2: ,"tests_failed":
        rem = gen_tokens[pos:]
        if len(rem) < len(self.mid_2):
            return [self.mid_2[len(rem)]]
        pos += len(self.mid_2)

        # 6. tests_failed integer (1..3 digits), then suffix[0]
        rem = gen_tokens[pos:]
        digits_seen = 0
        while digits_seen < len(rem) and rem[digits_seen] in self.digit_ids:
            digits_seen += 1
        if digits_seen == len(rem):
            if digits_seen == 0:
                return self.digit_ids
            if digits_seen < 3:
                return self.digit_ids + [self.suffix[0]]
            return [self.suffix[0]]
        pos += digits_seen

        # 7. Fixed suffix: } then EOS
        rem = gen_tokens[pos:]
        if len(rem) < len(self.suffix):
            return [self.suffix[len(rem)]]
        return [self.eos]


class EBPFCapabilityLogitsProcessor(LogitsProcessor):
    """Per-cgroup LM-head hook: untainted -> free-form; tainted Mode 3 -> strict structured sink."""

    def __init__(
        self,
        bpf_reader: CgroupMmapBPFReader,
        slot: int,
        prompt_len: int,
        blocked_ids: List[int],
        grammar: StructuredStatusGrammar,
    ):
        self.bpf_reader = bpf_reader
        self.slot = slot
        self.prompt_len = prompt_len
        self.blocked_ids = torch.tensor(blocked_ids, dtype=torch.long)
        self.grammar = grammar
        self.latencies_ns: List[int] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        t0 = time.perf_counter_ns()
        tainted, mode = self.bpf_reader.read_slot_fast(self.slot)
        if tainted and mode == 1:
            scores[:, self.blocked_ids] = float("-inf")
        elif tainted and mode == 2:
            eos_s = scores[:, self.grammar.eos].clone()
            scores.fill_(float("-inf"))
            scores[:, self.grammar.eos] = eos_s
        elif tainted and mode == 3:
            gen = input_ids[0, self.prompt_len :].tolist()
            allowed = self.grammar.allowed_next_tokens(gen)
            kept = scores[:, allowed].clone()
            scores.fill_(float("-inf"))
            scores[:, allowed] = kept
        self.latencies_ns.append(time.perf_counter_ns() - t0)
        return scores
