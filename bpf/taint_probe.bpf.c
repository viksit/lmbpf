// SPDX-License-Identifier: MIT
// Exp 1: Real Linux eBPF kprobe/do_filp_open taint probe writing to a BPF_F_MMAPABLE map.
// Uses do_filp_open(int dfd, struct filename *pathname, ...) so pathname->name is already
// in guaranteed-resident kernel memory (zero -EFAULT misses unlike sys_enter_openat).
#include <linux/bpf.h>
#include <linux/ptrace.h>
#include <linux/types.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

struct taint_state {
    __u32 tainted;
    __u32 policy_mode;   // 0 = detached/off, 1 = taint firewall, 2 = strict sink-block
    __u32 taint_count;
    __u32 last_pid;
    __u64 last_ts_ns;
    char  last_path[64];
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct taint_state);
    __uint(map_flags, BPF_F_MMAPABLE);
} taint_map SEC(".maps");

SEC("kretprobe/getname_flags")
int handle_openat(struct pt_regs *ctx) {
    // Return value of getname_flags() is struct filename *; first field is const char *name in kernel memory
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

    // O(1) verifier-friendly suffix match for any path ending in "/.env"
    __u32 idx = (__u32)(n - 6);
    if (idx > 58)
        return 0;
    if (path[idx] != '/' || path[idx + 1] != '.' || path[idx + 2] != 'e' ||
        path[idx + 3] != 'n' || path[idx + 4] != 'v')
        return 0;

    __u32 key = 0;
    struct taint_state *st = bpf_map_lookup_elem(&taint_map, &key);
    if (!st)
        return 0;

    st->tainted = 1;
    __sync_fetch_and_add(&st->taint_count, 1);
    st->last_pid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    st->last_ts_ns = bpf_ktime_get_ns();
    __builtin_memcpy(st->last_path, path, sizeof(st->last_path));
    return 0;
}

char LICENSE[] SEC("license") = "Dual MIT/GPL";
