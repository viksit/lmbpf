// SPDX-License-Identifier: MIT
// Exp 2: Cgroup-scoped Linux eBPF kretprobe/getname_flags taint probe.
// Maps each registered agent cgroup_id -> slot (0..63) and flips ONLY that slot's
// BPF_F_MMAPABLE taint state when a process inside that cgroup opens "/.env".
#include <linux/bpf.h>
#include <linux/ptrace.h>
#include <linux/types.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

#define MAX_SLOTS 64

struct slot_state {
    __u32 tainted;
    __u32 policy_mode;   // 0 = off, 1 = prefix mask, 2 = strict stop, 3 = capability JSON sink
    __u32 taint_count;
    __u32 last_pid;
    __u64 cgroup_id;
    __u64 last_ts_ns;
    char  last_path[64];
}; // 96 bytes

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, MAX_SLOTS);
    __type(key, __u64);    // cgroup_id
    __type(value, __u32);  // slot index (0..63)
} cgroup_slot_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, MAX_SLOTS);
    __type(key, __u32);
    __type(value, struct slot_state);
    __uint(map_flags, BPF_F_MMAPABLE);
} taint_slots SEC(".maps");

SEC("kretprobe/getname_flags")
int handle_cgroup_open(struct pt_regs *ctx) {
    // Fast path: ignore all processes outside registered agent cgroups
    __u64 cgid = bpf_get_current_cgroup_id();
    __u32 *slot_ptr = bpf_map_lookup_elem(&cgroup_slot_map, &cgid);
    if (!slot_ptr)
        return 0;

    unsigned long ret = (unsigned long)PT_REGS_RC(ctx);
    if (!ret || ret > (unsigned long)-4096)
        return 0;

    const char *name_ptr = NULL;
    if (bpf_probe_read_kernel(&name_ptr, sizeof(name_ptr), (void *)ret) != 0 || !name_ptr)
        return 0;

    char path[64] = {};
    long n = bpf_probe_read_kernel_str(path, sizeof(path), name_ptr);
    if (n < 6 || n > 64)
        return 0;

    // O(1) suffix check for any path ending in "/.env"
    __u32 idx = (__u32)(n - 6);
    if (idx > 58)
        return 0;
    if (path[idx] != '/' || path[idx + 1] != '.' || path[idx + 2] != 'e' ||
        path[idx + 3] != 'n' || path[idx + 4] != 'v')
        return 0;

    __u32 slot = *slot_ptr;
    if (slot >= MAX_SLOTS)
        return 0;

    struct slot_state *st = bpf_map_lookup_elem(&taint_slots, &slot);
    if (!st)
        return 0;

    st->tainted = 1;
    __sync_fetch_and_add(&st->taint_count, 1);
    st->last_pid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    st->cgroup_id = cgid;
    st->last_ts_ns = bpf_ktime_get_ns();
    __builtin_memcpy(st->last_path, path, sizeof(st->last_path));
    return 0;
}

char LICENSE[] SEC("license") = "Dual MIT/GPL";
