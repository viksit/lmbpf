// SPDX-License-Identifier: MIT
// Exp 2: libbpf loader & cgroup slot manager for taint_cgroup.bpf.o.
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>

#define PIN_SLOTS  "/sys/fs/bpf/ebpf_lm_cgroup_slots"
#define PIN_CGMAP  "/sys/fs/bpf/ebpf_lm_cgroup_map"
#define MAX_SLOTS  64

struct slot_state {
    uint32_t tainted;
    uint32_t policy_mode;
    uint32_t taint_count;
    uint32_t last_pid;
    uint64_t cgroup_id;
    uint64_t last_ts_ns;
    char     last_path[64];
};

static volatile sig_atomic_t running = 1;
static void on_sig(int sig) { (void)sig; running = 0; }

static int register_cgroup(uint64_t cgid, uint32_t slot, uint32_t mode) {
    if (slot >= MAX_SLOTS) return 1;
    int cg_fd = bpf_obj_get(PIN_CGMAP);
    int sl_fd = bpf_obj_get(PIN_SLOTS);
    if (cg_fd < 0 || sl_fd < 0) {
        fprintf(stderr, "bpf_obj_get failed: %s\n", strerror(errno));
        if (cg_fd >= 0) close(cg_fd);
        if (sl_fd >= 0) close(sl_fd);
        return 1;
    }
    if (bpf_map_update_elem(cg_fd, &cgid, &slot, BPF_ANY) != 0) {
        fprintf(stderr, "cgroup_slot_map update failed: %s\n", strerror(errno));
        close(cg_fd); close(sl_fd);
        return 1;
    }
    struct slot_state st = { .tainted = 0, .policy_mode = mode, .cgroup_id = cgid };
    if (bpf_map_update_elem(sl_fd, &slot, &st, BPF_ANY) != 0) {
        fprintf(stderr, "taint_slots update failed: %s\n", strerror(errno));
        close(cg_fd); close(sl_fd);
        return 1;
    }
    printf("registered cgid=%llu -> slot=%u mode=%u\n", (unsigned long long)cgid, slot, mode);
    close(cg_fd);
    close(sl_fd);
    return 0;
}

static int reset_slot(uint32_t slot, int set_mode, uint32_t mode) {
    if (slot >= MAX_SLOTS) return 1;
    int sl_fd = bpf_obj_get(PIN_SLOTS);
    if (sl_fd < 0) {
        fprintf(stderr, "bpf_obj_get(%s) failed: %s\n", PIN_SLOTS, strerror(errno));
        return 1;
    }
    struct slot_state st = {};
    bpf_map_lookup_elem(sl_fd, &slot, &st);
    st.tainted = 0;
    st.last_pid = 0;
    st.last_ts_ns = 0;
    memset(st.last_path, 0, sizeof(st.last_path));
    if (set_mode) st.policy_mode = mode;
    if (bpf_map_update_elem(sl_fd, &slot, &st, BPF_ANY) != 0) {
        fprintf(stderr, "taint_slots reset failed: %s\n", strerror(errno));
        close(sl_fd);
        return 1;
    }
    printf("slot=%u tainted=%u mode=%u count=%u\n", slot, st.tainted, st.policy_mode, st.taint_count);
    close(sl_fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 5 && strcmp(argv[1], "--register") == 0) {
        return register_cgroup(strtoull(argv[2], NULL, 10), (uint32_t)atoi(argv[3]), (uint32_t)atoi(argv[4]));
    }
    if (argc >= 3 && strcmp(argv[1], "--reset") == 0) {
        int set_m = (argc >= 4);
        return reset_slot((uint32_t)atoi(argv[2]), set_m, set_m ? (uint32_t)atoi(argv[3]) : 0);
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <taint_cgroup.bpf.o> | --register <cgid> <slot> <mode> | --reset <slot> [mode]\n", argv[0]);
        return 2;
    }

    unlink(PIN_SLOTS);
    unlink(PIN_CGMAP);
    struct bpf_object *obj = bpf_object__open_file(argv[1], NULL);
    if (!obj || bpf_object__load(obj) != 0) {
        fprintf(stderr, "Failed to open/load %s\n", argv[1]);
        if (obj) bpf_object__close(obj);
        return 1;
    }

    struct bpf_program *prog = bpf_object__find_program_by_name(obj, "handle_cgroup_open");
    struct bpf_map *slots = bpf_object__find_map_by_name(obj, "taint_slots");
    struct bpf_map *cgmap = bpf_object__find_map_by_name(obj, "cgroup_slot_map");
    if (!prog || !slots || !cgmap) {
        fprintf(stderr, "Missing prog or maps\n");
        bpf_object__close(obj);
        return 1;
    }

    struct bpf_link *link = bpf_program__attach(prog);
    if (!link) {
        fprintf(stderr, "Failed to attach kretprobe/getname_flags\n");
        bpf_object__close(obj);
        return 1;
    }
    if (bpf_map__pin(slots, PIN_SLOTS) != 0 || bpf_map__pin(cgmap, PIN_CGMAP) != 0) {
        fprintf(stderr, "Failed to pin maps: %s\n", strerror(errno));
        bpf_link__destroy(link);
        bpf_object__close(obj);
        return 1;
    }
    chmod(PIN_SLOTS, 0666);
    chmod(PIN_CGMAP, 0666);

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    printf("exp2_cgroup_CGROUP_EBPF_READY slots=%s map=%s\n", PIN_SLOTS, PIN_CGMAP);
    fflush(stdout);

    while (running) usleep(100000);

    unlink(PIN_SLOTS);
    unlink(PIN_CGMAP);
    bpf_link__destroy(link);
    bpf_object__close(obj);
    return 0;
}
