ARCH := $(shell uname -m | sed 's/aarch64/arm64/;s/x86_64/x86/')
BPF_INC := -I/usr/include/$(shell uname -m)-linux-gnu

.PHONY: all clean

all: build/taint_probe.bpf.o build/taint_loader build/taint_cgroup.bpf.o build/taint_cgroup_loader

build:
	mkdir -p build

build/taint_probe.bpf.o: bpf/taint_probe.bpf.c | build
	clang -O2 -g -target bpf -D__TARGET_ARCH_$(ARCH) $(BPF_INC) -c $< -o $@

build/taint_loader: bpf/taint_loader.c | build
	gcc -O2 $< -o $@ -lbpf -lelf -lz

build/taint_cgroup.bpf.o: bpf/taint_cgroup.bpf.c | build
	clang -O2 -g -target bpf -D__TARGET_ARCH_$(ARCH) $(BPF_INC) -c $< -o $@

build/taint_cgroup_loader: bpf/taint_cgroup_loader.c | build
	gcc -O2 $< -o $@ -lbpf -lelf -lz

clean:
	rm -rf build
