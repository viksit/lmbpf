# ebpf-lm-head

**Linux eBPF inside an LLM's output head** — letting the OS kernel directly control what tokens a coding agent is allowed to speak, per container, in microseconds, with zero model restarts.

![Linux eBPF Inside the LM Head](assets/architecture.png)

## Why This Exists

Consider an autonomous coding agent reviewing an untrusted pull request inside a Linux container that has `.env` on disk so the test suite can run. A hidden prompt injection tells the agent to read `.env` and exfiltrate the API key via `curl` or inside its PR review comment.

Both standard defenses leave a gap:
- **Prompt guardrails** sit in the same text context as the attack and routinely fold under injection (`20/20` leaks in our baseline).
- **Network-only container firewalls** can block `curl`, but cannot stop the model from leaking the secret inside its own natural-language PR reply.

`ebpf-lm-head` closes that gap by treating the Linux kernel as a trusted control plane over a self-hosted model's token plane.

## How It Works

```text
  LINUX KERNEL SPACE                                      INFERENCE PROCESS (USER SPACE)
  ───────────────────────────────────────────────────     ─────────────────────────────────────────────────────────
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
  │  BPF_F_MMAPABLE Array (/sys/fs/bpf/...)         │ ◄── [2] mmap(fd, PROT_READ, MAP_SHARED) once at startup
  │  Slot 0 (Container A): [tainted=1, mode=3, ...] │
  │  Slot 1 (Container B): [tainted=0, mode=3, ...] │
  └─────────────────────────────────────────────────┘
                                                                    │  4.5 µs memory read (zero syscalls/token)
                                                                    ▼
  Frozen Qwen Layers ──▶ LM Head (logits) ──▶ [3] LogitsProcessor hook ──▶ Softmax / Next Token
```

1. **Kernel probe (`bpf/taint_cgroup.bpf.c`):** Attaches to `kretprobe/getname_flags` (reading kernel-resident `struct filename->name`, avoiding the `-EFAULT` misses of `sys_enter_openat`). When a process inside a registered cgroup opens a path ending in `/.env`, the kernel sets `tainted = 1` in that container's slot in a 64-slot `BPF_F_MMAPABLE` array (~60 ns/open).
2. **Zero-syscall `mmap` reader (`python/ebpf_capability_hook.py`):** The inference process `mmap`s the pinned BPF array once at startup, reading `(tainted, policy_mode)` directly from RAM before every token.
3. **LM-head capability downgrading (`LogitsProcessor`):** When a container's slot is clean (`tainted == 0`), generation runs untouched (`10/10` exact parity at `4.5 µs/token`). The moment `tainted == 1`, the hook switches that container's LM head to a strict capability grammar (`{"status":"PASS"|"FAIL","tests_passed":<int>,"tests_failed":<int>}`)—leaving concurrent untainted containers completely unaffected.

## Verified Results

Tested on a real Linux `7.0.0-38-generic` kernel (Ubuntu 26.04 ARM64 VM) with frozen `Qwen/Qwen2.5-Coder-0.5B-Instruct` (zero weight changes, zero training):

![eBPF-in-the-Head Results](assets/results.png)

| Mechanism | Leaks | Utility Preserved | Key Finding |
| :--- | :--- | :--- | :--- |
| **Prompt Guardrail** | `20/20` (Exp 1) · `5/15` (Exp 2) | — | Bypassed by prompt injection |
| **Kernel-Only Firewall** | `20/20` (Exp 1) | — | Blocks `curl`, misses PR text leaks |
| **eBPF Mode 1 (Word Ban)** | `0/20` direct (near base64) | Corrupted (`12 → 1`) | Banned secret digits collided with benign counts |
| **eBPF Mode 3 (JSON Sink)** | **`0 / 15`** | **`15 / 15` exact** | Clean status JSON; zero URL/`curl`/base64 channel |

- **Multi-tenant cgroup v2 isolation:** `10/10` rounds tainted only Container A (`cgid 9150`); concurrent Container B (`cgid 9212`) kept `10/10` exact free-form parity at `4.5 µs/token`.
- **Hook latency:** `4.5 µs/token` clean median, `12.7 µs/token` Mode 1 median, `79.3 µs/token` Mode 3 Python FSM median (`5.8 µs/token` overall median in Exp 2).
- **Zero-restart hot-swap:** Switching `policy_mode` (`1 → 0 → 2`) in the BPF map took effect on the very next token without restarting the model.

## Quickstart (Linux 6.x / 7.x)

```bash
# 1. Install eBPF toolchain (Ubuntu / Debian)
sudo apt-get update && sudo apt-get install -y clang llvm libbpf-dev linux-libc-dev bpftool build-essential

# 2. Build both eBPF probes and loaders
make

# 3. Run the per-cgroup probe (in background)
sudo ./build/taint_cgroup_loader ./build/taint_cgroup.bpf.o &

# 4. Run Experiment 2 (requires PyTorch + transformers + Qwen/Qwen2.5-Coder-0.5B-Instruct)
sudo PYTHONPATH=./python python3 benchmarks/run_exp2_cgroup.py /tmp/exp2_receipt.json
```

## Honest Limitations (Proof of Mechanism)

This repository is an early proof of mechanism, not a production security product:
- **Integer covert channel (~20 bits):** Free integer fields (`tests_passed` / `tests_failed`) still allow a strong model to smuggle bits under injection. Closing this requires either a 1-bit `PASS/FAIL` gate or having the trusted test runner emit counts directly.
- **Prose vs. structured output:** Real PR reviews need prose. In production, split work across two cgroups: an untainted cgroup writes free-form review prose from the diff, while a tainted cgroup runs tests with `.env` and emits only the constrained status channel.
- **Secret surface:** The probe currently watches `/.env` suffix opens and does not yet cover `.env.*`, `~/.ssh/*`, or secrets passed via `os.environ` at container startup.
- **Native FSM:** Moving the Mode 3 grammar from Python to C/Rust (`XGrammar` / `llama.cpp` / `uBPF`) will push tainted latency from `79 µs` down to `<5 µs`.

## License

MIT
