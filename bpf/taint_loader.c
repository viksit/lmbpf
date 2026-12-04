// SPDX-License-Identifier: MIT
// Exp 1: Minimal libbpf loader, pinner, and live control tool for taint_probe.bpf.o.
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

#define PIN_PATH "/sys/fs/bpf/ebpf_lm_taint"

struct taint_state {
    uint32_t tainted;
    uint32_t policy_mode;
    uint32_t taint_count;
    uint32_t last_pid;
    uint64_t last_ts_ns;
    char     last_path[64];
};

static volatile sig_atomic_t running = 1;
static void on_sig(int sig) { (void)sig; running = 0; }

static int update_pinned(int reset_taint, int set_mode, uint32_t new_mode) {
    int fd = bpf_obj_get(PIN_PATH);
    if (fd < 0) {
        fprintf(stderr, "bpf_obj_get(%s) failed: %s\n", PIN_PATH, strerror(errno));
        return 1;
    }
    uint32_t key = 0;
    struct taint_state st = {};
    if (bpf_map_lookup_elem(fd, &key, &st) != 0) {
        fprintf(stderr, "bpf_map_lookup_elem failed: %s\n", strerror(errno));
        close(fd);
        return 1;
    }
    if (reset_taint) {
        st.tainted = 0;
        st.last_pid = 0;
        st.last_ts_ns = 0;
        memset(st.last_path, 0, sizeof(st.last_path));
    }
    if (set_mode) {
        st.policy_mode = new_mode;
    }
    if (bpf_map_update_elem(fd, &key, &st, BPF_ANY) != 0) {
        fprintf(stderr, "bpf_map_update_elem failed: %s\n", strerror(errno));
        close(fd);
        return 1;
    }
    printf("updated: tainted=%u policy_mode=%u taint_count=%u\n",
           st.tainted, st.policy_mode, st.taint_count);
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--reset") == 0) {
        return update_pinned(1, 0, 0);
    }
    if (argc >= 3 && strcmp(argv[1], "--mode") == 0) {
        return update_pinned(0, 1, (uint32_t)atoi(argv[2]));
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <taint_probe.bpf.o> | --reset | --mode <0|1|2>\n", argv[0]);
        return 2;
    }

    unlink(PIN_PATH);
    struct bpf_object *obj = bpf_object__open_file(argv[1], NULL);
    if (!obj) {
        fprintf(stderr, "Failed to open BPF object %s\n", argv[1]);
        return 1;
    }
    if (bpf_object__load(obj) != 0) {
        fprintf(stderr, "Failed to load BPF object\n");
        bpf_object__close(obj);
        return 1;
    }

    struct bpf_program *prog = bpf_object__find_program_by_name(obj, "handle_openat");
    struct bpf_map *map = bpf_object__find_map_by_name(obj, "taint_map");
    if (!prog || !map) {
        fprintf(stderr, "Missing handle_openat or taint_map\n");
        bpf_object__close(obj);
        return 1;
    }

    struct bpf_link *link = bpf_program__attach(prog);
    if (!link) {
        fprintf(stderr, "Failed to attach tracepoint/syscalls/sys_enter_openat\n");
        bpf_object__close(obj);
        return 1;
    }

    if (bpf_map__pin(map, PIN_PATH) != 0) {
        fprintf(stderr, "Failed to pin map at %s: %s\n", PIN_PATH, strerror(errno));
        bpf_link__destroy(link);
        bpf_object__close(obj);
        return 1;
    }
    chmod(PIN_PATH, 0666);

    // Initialize policy_mode = 1 (active taint firewall), tainted = 0
    uint32_t key = 0;
    struct taint_state init = { .tainted = 0, .policy_mode = 1, .taint_count = 0 };
    bpf_map_update_elem(bpf_map__fd(map), &key, &init, BPF_ANY);

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    printf("EBPF_TAINT_READY pin=%s\n", PIN_PATH);
    fflush(stdout);

    while (running) {
        usleep(100000);
    }

    unlink(PIN_PATH);
    bpf_link__destroy(link);
    bpf_object__close(obj);
    return 0;
}
