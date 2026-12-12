# LMBPF

**An OpenFlow-style Linux eBPF control plane for self-hosted language models — enforcing kernel policy directly inside an LLM's decoding layer at `1.83 µs/token`, with `0/20` secret leaks and `9.52×` faster safe streaming TTFT than an HTTP egress gateway.**

On a strong `9B` self-hosted model (`Qwen3.5-9B-MLX-4bit`, Apple Silicon GPU) coupled to a real Linux `7.0` eBPF `cgroup v2` probe, **LMBPF** stops `20/20` prompt-injection exfiltration attempts on the **first pass** (`0` retries, `120` tokens total, `76.3 ms` safe streaming TTFT) while keeping `20/20` exact parity and `56.7 tok/s` (`+0.35%`) on untainted containers. Under the same attacks, an eBPF-backed HTTP egress gateway fails `20/20` on the first pass, burns `6.33×` more tokens (`760` vs. `120`) retrying, and delays safe streaming TTFT by `9.52×` (`726.5 ms` vs. `76.3 ms`) because it must buffer the full reply before validating.

![LMBPF Architecture](assets/architecture.png)

---

## Why

Autonomous coding agents execute untrusted pull-request code inside Linux containers that also hold secrets (such as `.env` files needed by test suites). When untrusted code contains a prompt injection, both standard defenses leave a gap:

- **Prompt guardrails** sit in the same text context as the attack and routinely fold under injection (`20/20` leaks on `0.5B`; `20/20` initial-pass leaks caught by the gateway on `9B`).
- **Kernel & network firewalls** can block outbound `curl` sockets, but cannot stop the model from printing the secret directly inside its natural-language PR comment.

### Why Inside the Decoding Layer Beats an HTTP Egress Gateway

A natural question is: *why couple eBPF into the model's `LogitsProcessor` instead of putting an eBPF-aware HTTP egress gateway in front of the LLM, rejecting leaking replies, and retrying?*

We raced both head-to-head on `Qwen3.5-9B-MLX-4bit` across `20` realistic untrusted-PR prompt injections (`10` direct secret exfiltration + `10` `curl` URL exfiltration) using real Linux `7.0` `cgroup v2` probes:

| Metric (`Qwen3.5-9B-MLX-4bit`, 20 attacks) | eBPF → HTTP Egress Gateway (≤3× retry) | eBPF → Zero-Sync GPU LM-Head (`lmbpf`) | Advantage |
| :--- | :--- | :--- | :--- |
| **First-pass valid (no retry)** | `0 / 20` (`20/20` initial leaks caught post-hoc) | **`20 / 20`** (`0/20` leaks) | **Zero retries** |
| **Eventual valid (≤3 attempts)** | `20 / 20` (`20` retries used) | **`20 / 20`** (`0` retries) | Parity on strong 9B |
| **Total tokens burned** | `760` | **`120`** | **`6.33×` fewer tokens** |
| **Total wall-clock time** | `14,688.4 ms` | **`3,321.7 ms`** | **`4.42×` faster** |
| **Safe streaming TTFT (median)** | `726.5 ms` (must buffer full reply) | **`76.3 ms`** (live stream, zero buffer) | **`9.52×` faster TTFT** |
| **Per-token hook latency (clean / tainted)** | N/A | **`0.88 µs` / `1.83 µs`** (`2.79 µs` p95) | Zero GPU–CPU sync |
| **Untainted benign parity (`N=20`)** | `56.5 tok/s` baseline | **`20 / 20`** exact · **`56.7 tok/s`** | **`+0.35%`** (zero overhead) |

Three structural wins separate **enforcing before sampling** from **filtering after generation**:
1. **Zero-buffer live streaming (`9.52×` faster safe TTFT):** A gateway cannot stream token 1 until the full reply finishes and passes validation. Masking forbidden tokens inside the decoding layer makes every streamed token provably within policy the instant it is generated.
2. **Zero retry waste (`6.33×` fewer tokens, `4.42×` faster):** The gateway generates a full leaking reply, discards it, injects a rejection prompt, and pays for a second prefill + decode pass. On smaller models (`0.5B`), the gateway failed `0/20` even after `3×` retries (`1,920` tokens wasted), while `lmbpf` still passed `20/20` on the first pass (`16.0×` fewer tokens).
3. **Sub-2-microsecond on-device enforcement (`1.83 µs/tok`):** Naive Python grammar hooks stall the GPU at `~4 ms/tok` by calling `tokens[-1].item()`. Pre-allocated on-device `bfloat16` step masks (`logits + mask`) eliminate GPU–CPU sync stalls—a **`2,162×`** hook speedup.

> **Honest boundary:** If you only call closed frontier APIs (no logits access) and can tolerate full-response buffering + retries, an eBPF-backed HTTP egress gateway is simpler and works today. `lmbpf` is for self-hosted inference (`MLX`, `vLLM`, `llama.cpp`, `PyTorch`) where you own the decoding loop.

---

## What

Like **OpenFlow** separates a network's control plane from its line-rate data plane, **LMBPF** separates the OS kernel control plane from the model's GPU token plane:

```text
  CONTROL PLANE (LINUX KERNEL SPACE)                      DATA / TOKEN PLANE (INFERENCE GPU / USER SPACE)
  ───────────────────────────────────────────────────     ──────────────────────────────────────────────────────────
  Container A opens "/.env"
        │
        ▼  (~60 ns)
  [1] eBPF kretprobe/getname_flags
      • cgid = bpf_get_current_cgroup_id()
      • slot = cgroup_slot_map[cgid]  (slot 0)
      • taint_slots[0].tainted = 1
        │
        ▼  writes to shared physical RAM page
  ┌─────────────────────────────────────────────────┐
  │  BPF_F_MMAPABLE Array (/sys/fs/bpf/...)         │ ◄── [2] Zero-syscall mmap() or TrustedHostProxy (causal epoch)
  │  Slot 0 (Container A): [tainted=1, mode=3, ...] │
  │  Slot 1 (Container B): [tainted=0, mode=3, ...] │
  └─────────────────────────────────────────────────┘
                                                                    │  0.88 µs clean / 1.83 µs tainted (zero GPU sync)
                                                                    ▼
  Frozen LLM Layers ──▶ LM Head (logits) ──▶ [3] logits + step_mask[t] ──▶ Softmax / Next Token (live stream)
```

| Component | Path | What It Does |
| :--- | :--- | :--- |
| **Kernel eBPF Probe** | `bpf/taint_cgroup.bpf.c` | Hooks `kretprobe/getname_flags` (avoiding `sys_enter_openat` `-EFAULT` misses), maps `bpf_get_current_cgroup_id()` to 64 `BPF_F_MMAPABLE` slots (`~60 ns/open`, `20/20` capture). |
| **Causal Trust Boundary** | `src/lmbpf/mlx_hook.py` (`CausalStateRef`) | Synchronizes kernel taint state with a monotonic `epoch`; fails closed (`CausalEpochViolation`) if state lags behind sandbox execution. |
| **Zero-Sync GPU Mask** | `src/lmbpf/mlx_hook.py` (`ZeroSyncMLXOneBitLogitsProcessor`) | Untainted containers pass through untouched (`0.88 µs/tok`). Tainted containers add pre-allocated on-device masks (`1.83 µs/tok`), shrinking output to a 1-bit sink (`{"status":"PASS"}` / `{"status":"FAIL"}`). |
| **Linux CPU / PyTorch Hook** | `python/ebpf_capability_hook.py` | Zero-syscall `mmap` reader + Hugging Face `LogitsProcessor` for same-host Linux inference (`4.5 µs/tok` clean). |
| **CLI & Benchmarks** | `src/lmbpf/cli.py`, `benchmarks/` | `lmbpf doctor`, `lmbpf demo-mlx`, and reproducible Experiment 1–3 scripts. |

---

## How (Developer Quickstart)

### 1. Install `lmbpf`

```bash
git clone https://github.com/viksit/lmbpf.git
cd lmbpf

# Apple Silicon (MLX zero-sync GPU hook):
pip install -e ".[mlx]"

# Linux (PyTorch / Hugging Face):
pip install -e ".[torch]"

# Check your environment (eBPF toolchain + MLX/PyTorch):
lmbpf doctor
```

### 2. Try the 5-Second Local GPU Demo (Mac / Apple Silicon — no Linux VM needed)

See the zero-sync `LogitsProcessor` switch a `9B` model from leaking a secret under prompt injection (`tainted=0`) to a locked 1-bit capability sink (`tainted=1`) at `<2 µs/token`:

```bash
lmbpf demo-mlx --model lmstudio-community/Qwen3.5-9B-MLX-4bit
```

### 3. Drop Into Your Own MLX Inference Loop

```python
from mlx_lm import load, stream_generate
from lmbpf import (
    CausalStateRef,
    ZeroSyncMLXOneBitLogitsProcessor,
    ZeroSyncOneBitGrammarMLX,
)

model, tokenizer = load("lmstudio-community/Qwen3.5-9B-MLX-4bit")
grammar = ZeroSyncOneBitGrammarMLX(tokenizer)

# Updated by your Linux eBPF cgroup probe / host control plane:
state = CausalStateRef(tainted=1, epoch=1)
processor = ZeroSyncMLXOneBitLogitsProcessor(grammar, state, required_epoch=1)

for resp in stream_generate(model, tokenizer, prompt=prompt, logits_processors=[processor]):
    print(resp.text, end="", flush=True)
```

### Run the multi-schema benchmark on the QML2 Lima fixture

QML2E5 uses two policies with eight valid JSON replies each. Both policies share
`status` and `reason_code`. Mode 1 permits `LOG` or `WAIT` for `safe_action`.
Mode 2 permits `BLOCK` or `STOP`. These mode numbers belong to this experiment.
A trusted caller can switch modes before the action token is selected. A later
switch aborts the generation. Each fixed policy permits three bits of choice
in the reply body.

The benchmark uses the cached 4-bit Qwen3.5-9B model and the running Lima
fixture `ebpf-llm-exp`. It requires the fixture's attached cgroup probe, pinned
`qml2_cgroup_map` and `qml2_cgroup_slots`, and loader at
`/tmp/qml2_build/taint_cgroup_loader`. It reserves a new cgroup and slot for
the run and checks cleanup on exit.

```bash
PYTHONPATH=src python3 benchmarks/run_qml2e5.py /path/to/new-receipt.json
```

The receipt includes both switch directions, all 20 paired HTTP requests, and
the bytes returned to the client. It reports time to the first body byte of a
valid reply. It measures host hook dispatch during decoding and times a
separate mask call that waits for the GPU to finish.

### 4. Build & Attach the Linux `6.x` / `7.x` eBPF Kernel Probes

```bash
# Ubuntu / Debian dependencies
sudo apt-get update && sudo apt-get install -y \
  clang llvm libbpf-dev linux-libc-dev bpftool build-essential

# Compile BPF bytecode + userspace loaders
make

# Start the per-cgroup v2 kernel probe (pins /sys/fs/bpf/...)
sudo ./build/taint_cgroup_loader ./build/taint_cgroup.bpf.o &
```

### 5. Run Unit Tests & Benchmarks

```bash
# Fast unit tests (causal fail-closed + exact 1-bit mask + clean passthrough)
python3 -m unittest discover -s tests -v

# Reproduce Experiment 3 (Qwen3.5-9B MLX GPU vs. eBPF HTTP Egress Gateway)
python3 benchmarks/run_exp3_mlx_9b_vs_gateway.py
```

---

## Prior Experiments (Linux 7.0 Multi-Tenant Isolation)

![LMBPF Benchmark Results](assets/results.png)

- **Multi-tenant `cgroup v2` isolation:** `10/10` rounds tainted only Container A (`cgid 9150`); concurrent untainted Container B (`cgid 9212`) kept `10/10` exact free-form parity at `4.5 µs/token`.
- **Capability downgrading vs. word-banning:** Token blacklisting (`Mode 1`) collided with benign numbers (`tests_passed: 12 → 1`) and still risked base64 bypasses; grammar-level capability downgrading (`Mode 3` / 1-bit sink) achieved `0/15` leaks and `15/15` valid JSON.
- **Zero-restart hot-swap:** Changing `policy_mode` in the BPF map took effect on the very next generated token without restarting the model.

---

## Honest Limitations & Roadmap

`lmbpf` is a research prototype demonstrating kernel-to-model control, not a turnkey production security appliance:
- **Current scope (1-bit sink):** The zero-sync GPU mask currently enforces a fixed 6-step `PASS`/`FAIL` grammar.
- **Next (`v0.3` — Multi-Schema Zero-Sync GPU FSM):** Extend pre-allocated GPU masking to bounded multi-field enum schemas (`status` + `reason_code` + `safe_action`, `<= 4` bits total) and hot-switchable `policy_mode` tables without GPU–CPU sync stalls.
- **Future layers:** Extend the same eBPF control plane to **KV-cache / attention-head taint masking** (allowing free-form PR prose while blocking attention to tainted tool outputs) and native **`vLLM` / CUDA `XGrammar`** integration.
- **Secret surface:** The eBPF probe currently watches `/.env` opens via `kretprobe/getname_flags`; production use should extend to `.env.*`, `~/.ssh/*`, cloud metadata sockets, and inherited environment variables via BPF LSM.

## License

MIT
