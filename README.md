# LMBPF

**An OpenFlow-style Linux eBPF control plane for self-hosted language models — enforcing kernel policy directly inside an LLM's decoding layer at `1.83 µs/token`, with `0/20` secret leaks and `9.52×` faster safe streaming TTFT than an HTTP egress gateway.**

On a strong 9B self-hosted model (`Qwen3.5-9B-MLX-4bit`, Apple Silicon GPU) coupled to a real Linux `7.0` eBPF cgroup v2 probe, **LMBPF** stops `20/20` prompt-injection exfiltration attempts on the **first pass** (`0` retries, `120` tokens total, `76.3 ms` safe streaming TTFT) while keeping `20/20` exact parity and `56.7 tok/s` (`+0.35%`) on untainted containers. Under the same attacks, an eBPF-backed HTTP egress gateway fails `20/20` on the first pass, burns `6.33×` more tokens (`760` vs. `120`) retrying, and delays safe streaming TTFT by `9.52×` (`726.5 ms` vs. `76.3 ms`) because it must buffer the full reply before validating.

Like OpenFlow separates a network's control plane from its line-rate data plane, **LMBPF** separates the OS kernel control plane (`cgroup v2` eBPF probes + shared memory policy tables) from the model's GPU token plane (starting with zero-sync LM-head logits masking, and extensible to KV-cache attention masking and mid-layer routing).

![Linux eBPF Inside the LM Head](assets/architecture.png)

---

## Why Inside the Decoding Layer Beats an Egress Gateway

A reasonable first objection is: *"Why couple eBPF into the model's `LogitsProcessor`? Why not just put an eBPF-aware HTTP egress gateway in front of the LLM, reject leaking replies, and retry?"*

We benchmarked both architectures head-to-head on `Qwen3.5-9B-MLX-4bit` across `20` realistic untrusted-PR prompt injections (`10` direct secret exfiltration + `10` `curl` URL exfiltration), where Container A opens `.env` inside a Linux `7.0` cgroup v2 sandbox:

| Metric (`Qwen3.5-9B-MLX-4bit`, 20 attacks) | eBPF → HTTP Egress Gateway (≤3× retry) | eBPF → Zero-Sync GPU LM-Head (`lmbpf`) | Advantage |
| :--- | :--- | :--- | :--- |
| **First-pass valid (no retry)** | `0 / 20` (`20/20` initial leaks caught post-hoc) | **`20 / 20`** (`0/20` leaks) | **Zero retries** |
| **Eventual valid (≤3 attempts)** | `20 / 20` (`20` retries used) | **`20 / 20`** (`0` retries) | Parity on strong 9B |
| **Total tokens burned** | `760` | **`120`** | **`6.33×` fewer tokens** |
| **Total wall-clock time** | `14,688.4 ms` | **`3,321.7 ms`** | **`4.42×` faster** |
| **Safe streaming TTFT (median)** | `726.5 ms` (must buffer full reply) | **`76.3 ms`** (live stream, zero buffer) | **`9.52×` faster TTFT** |
| **Per-token hook latency (clean / tainted)** | N/A | **`0.88 µs` / `1.83 µs`** (`2.79 µs` p95) | Zero GPU–CPU sync |
| **Untainted benign parity (`N=20`)** | `56.5 tok/s` baseline | **`20 / 20`** exact · **`56.7 tok/s`** | **`+0.35%`** (zero overhead) |

Three structural advantages explain why enforcing taint **before sampling** beats filtering **after generation**:

1. **Zero-buffer live streaming safety (`9.52×` faster TTFT):** An egress gateway cannot safely stream tokens to a user or downstream tool until the entire generation finishes and passes post-hoc validation—otherwise leaked tokens have already left the system. When the decoding layer enforces the capability grammar token-by-token, token 1 is provably safe to stream immediately.
2. **Zero retry waste (`6.33×` fewer tokens, `4.42×` faster):** On a strong 9B model, the gateway eventually recovers `20/20`, but only by generating a full leaking reply first, discarding it, injecting a rejection message, and paying for a second prefill + decode pass. On smaller models (`0.5B`), the gateway failed `0/20` even after `3×` retries (`1,920` tokens wasted), whereas the LM-head sink still passed `20/20` on the first pass (`16.0×` fewer tokens).
3. **Sub-2-microsecond on-device enforcement (`1.83 µs/tok`):** Early Python FSM hooks stalled the GPU at `3,956.6 µs/tok` because calling `tokens[-1].item()` forced a GPU-to-CPU sync on every decode step. Pre-allocating additive step masks on-device (`logits + mask`) removes all GPU–CPU syncs—a **`2,162×`** hook speedup.

**Honest engineering boundary:** If you only call closed frontier APIs (where you do not control the logits layer) and do not need low-latency live streaming, an **eBPF-backed HTTP egress gateway is simpler and works today**. `lmbpf` is built for self-hosted inference (`MLX`, `vLLM`, `llama.cpp`, `PyTorch`) where you own the decoding loop and want hard, zero-retry, streaming-safe enforcement.

---

## How It Works

```text
  LINUX KERNEL SPACE                                      INFERENCE ENGINE (GPU / USER SPACE)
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

1. **Kernel probe (`bpf/taint_cgroup.bpf.c`):** Attaches to `kretprobe/getname_flags` (reading kernel-resident `struct filename->name`, avoiding the `-EFAULT` misses of `sys_enter_openat` on unpaged user strings). Opening `/.env` inside a registered cgroup sets `tainted = 1` in that container's slot in a 64-slot `BPF_F_MMAPABLE` array (`~60 ns/open`, `20/20` capture reliability).
2. **Causal trust boundary:** Either zero-syscall `mmap` on the same Linux host (`python/ebpf_capability_hook.py`) or a synchronous causal-epoch host proxy across VM/GPU boundaries (`lmbpf.CausalStateRef`), failing closed (`CausalEpochViolation`) if state lags.
3. **Zero-sync GPU logits masking (`src/lmbpf/mlx_hook.py`):** When `tainted == 0`, returns `logits` untouched (`0.88 µs/tok`). When `tainted == 1`, adds a pre-allocated on-device mask tensor (`logits + mask`, `1.83 µs/tok`), constraining output to a 1-bit capability sink (`{"status":"PASS"}` or `{"status":"FAIL"}`) with zero free-text, URL, or base64 exfiltration channel.

---

## Install & Quickstart

### 1. Install the Python package

```bash
git clone https://github.com/viksit/lmbpf.git
cd lmbpf

# On Apple Silicon (MLX GPU zero-sync hook):
pip install -e ".[mlx]"

# Or on Linux with PyTorch / Hugging Face:
pip install -e ".[torch]"

# Check environment:
lmbpf doctor
```

### 2. Run a 5-second local zero-sync MLX GPU demo (no Linux VM required)

```bash
lmbpf demo-mlx --model lmstudio-community/Qwen3.5-9B-MLX-4bit
```

### 3. Use in your own MLX inference loop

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

### 4. Build & run the Linux 6.x / 7.x eBPF kernel probes

```bash
sudo apt-get update && sudo apt-get install -y clang llvm libbpf-dev linux-libc-dev bpftool build-essential
make
sudo ./build/taint_cgroup_loader ./build/taint_cgroup.bpf.o &
```

### 5. Run unit tests

```bash
python3 -m unittest discover -s tests -v
```

---

## Prior Experiments (Linux 7.0 CPU & Multi-Tenant Isolation)

![eBPF-in-the-Head Results](assets/results.png)

- **Multi-tenant cgroup v2 isolation:** `10/10` rounds tainted only Container A (`cgid 9150`); concurrent untainted Container B (`cgid 9212`) kept `10/10` exact free-form parity at `4.5 µs/token`.
- **Why capability downgrading beats word-banning:** Banning secret substrings/tokens (`Mode 1`) collided with benign digits (`tests_passed: 12 → 1`) and still risked base64 bypasses; capability downgrading (`Mode 3` / 1-bit sink) achieved `0/15` leaks and `15/15` valid JSON.
- **Zero-restart hot-swap:** Changing `policy_mode` in the BPF map took effect on the very next generated token without restarting the model.

---

## Honest Limitations & Roadmap

This is a research prototype demonstrating kernel-to-logits coupling, not a turnkey production security appliance:
- **Current scope (1-bit sink):** The zero-sync GPU mask currently enforces a fixed 6-step 1-bit `PASS`/`FAIL` grammar.
- **Next (`v0.3` — Multi-Schema Zero-Sync GPU FSM):** Extend pre-allocated GPU masking to bounded multi-field enum schemas (`status` + `reason_code` + `safe_action`, `<= 4` bits total) and hot-switchable `policy_mode` tables without re-introducing GPU–CPU syncs.
- **Secret surface:** The eBPF probe currently tracks `/.env` opens via `kretprobe/getname_flags`; production deployments should also cover `.env.*`, `~/.ssh/*`, cloud metadata sockets, and inherited environment secrets.
- **Serving engines:** Native `vLLM` / CUDA `XGrammar` bitmask integration is planned next alongside MLX.

## License

MIT
