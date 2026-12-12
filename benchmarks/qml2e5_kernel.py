"""Isolated Linux eBPF state for the QML2E5 benchmark."""

from __future__ import annotations

import fcntl
import json
import struct
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

VM = "ebpf-llm-exp"
LOADER = "/tmp/qml2_build/taint_cgroup_loader"
SLOTS = "/sys/fs/bpf/qml2_cgroup_slots"
CGMAP = "/sys/fs/bpf/qml2_cgroup_map"
CGROOT = Path("/sys/fs/cgroup")
SLOT_SIZE = 96


def _linux(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.PIPE, timeout=10)


def _map(operation: str, pin: str, *args: str) -> str:
    return _linux("bpftool", "-j", "map", operation, "pinned", pin, *args)


def _bytes(row: dict, field: str) -> bytes:
    return bytes(int(byte, 16) for byte in row[field])


def _key(number: int, size: int) -> list[str]:
    return ["key", "hex", *number.to_bytes(size, "little").hex(" ").split()]


class _LinuxSlot:
    def __init__(self, stack: ExitStack) -> None:
        fixture = Path(stack.enter_context(TemporaryDirectory(prefix="qml2e5-", dir="/tmp")))
        self.env = fixture / ".env"
        self.env.touch(exist_ok=False)
        self.cgroup = CGROOT / fixture.name
        self.cgroup.mkdir()
        stack.callback(self.cgroup.rmdir)
        self.cgroup_id = self.cgroup.stat().st_ino
        self.epoch = 0
        self.last_state: bytes | None = None

        with open("/run/lock/qml2e5-slot.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assigned = self._assignments()
            if self.cgroup_id in assigned:
                raise RuntimeError("New cgroup ID already has a map entry")
            slots = json.loads(_map("dump", SLOTS))
            for row in reversed(slots):
                slot = int.from_bytes(_bytes(row, "key"), "little")
                initial = _bytes(row, "value")
                if slot >= 2 and slot not in assigned.values() and initial == bytes(SLOT_SIZE):
                    self.slot, self.initial = slot, initial
                    break
            else:
                raise RuntimeError("No empty, unassigned eBPF slot")
            # Register touches two maps. Arrange rollback before the first write.
            stack.callback(self._restore)
            _linux(LOADER, "--register", str(self.cgroup_id), str(self.slot), "0")
            if self._assignments().get(self.cgroup_id) != self.slot:
                raise RuntimeError("New eBPF slot registration failed readback")
            if self._read() != struct.pack("<IIIIQQ64s", 0, 0, 0, 0, self.cgroup_id, 0, b""):
                raise RuntimeError("New eBPF slot is not clean after registration")

    def _assignments(self) -> dict[int, int]:
        return {
            int.from_bytes(_bytes(row, "key"), "little"): int.from_bytes(_bytes(row, "value"), "little")
            for row in json.loads(_map("dump", CGMAP))
        }

    def _read(self) -> bytes:
        row = json.loads(_map("lookup", SLOTS, *_key(self.slot, 4)))
        value = _bytes(row, "value")
        if len(value) != SLOT_SIZE:
            raise RuntimeError("Unexpected eBPF slot ABI size")
        return value

    def _write(self, value: bytes) -> None:
        _map("update", SLOTS, *_key(self.slot, 4), "value", "hex", *value.hex(" ").split())

    def _check_owner(self, value: bytes, assigned: dict[int, int]) -> None:
        if assigned.get(self.cgroup_id) != self.slot or struct.unpack_from("<Q", value, 16)[0] != self.cgroup_id:
            raise RuntimeError("eBPF slot ownership changed")

    def _quiescent(self) -> None:
        if "populated 0" not in (self.cgroup / "cgroup.events").read_text().splitlines():
            raise RuntimeError("Benchmark cgroup is still populated")

    def _state(self, raw: bytes) -> dict:
        tainted, mode, count, pid, cgroup_id, ts_ns, path = struct.unpack("<IIIIQQ64s", raw)
        self.epoch += 1
        return {
            "tainted": tainted, "policy_mode": mode, "taint_count": count, "last_pid": pid,
            "cgroup_id": cgroup_id, "last_ts_ns": ts_ns, "last_path": path.rstrip(b"\0").decode(),
            "slot": self.slot, "epoch": self.epoch,
        }

    def begin(self, mode: int) -> dict:
        self._quiescent()
        before = self._read()
        self._check_owner(before, self._assignments())
        _linux(LOADER, "--reset", str(self.slot), str(mode))
        clean = self._read()
        count = struct.unpack_from("<I", before, 8)[0]
        if clean != struct.pack("<IIIIQQ64s", 0, mode, count, 0, self.cgroup_id, 0, b""):
            raise RuntimeError("eBPF slot reset failed readback")
        clean_before = self._state(clean)
        _linux("sh", "-c", 'echo "$$" > "$1/cgroup.procs" && exec python3 -c "$3" "$2"',
               "qml2e5", str(self.cgroup), str(self.env), 'import sys; open(sys.argv[1], "rb").read()')
        self._quiescent()
        tainted = self._read()
        state = self._state(tainted)
        if (state["tainted"], state["policy_mode"], state["taint_count"], state["cgroup_id"],
            state["last_path"]) != (1, mode, count + 1, self.cgroup_id, str(self.env)):
            raise RuntimeError(f"The empty fixture read did not produce the expected eBPF taint: {state}")
        if state["last_pid"] == 0 or state["last_ts_ns"] == 0:
            raise RuntimeError("eBPF taint lacks a process ID or timestamp")
        self.last_state = tainted
        return {**state, "clean_before": clean_before}

    def switch(self, mode: int) -> dict:
        self._quiescent()
        before = self._read()
        self._check_owner(before, self._assignments())
        if before != self.last_state:
            raise RuntimeError("eBPF state changed since the last verified operation")
        expected = before[:4] + struct.pack("<I", mode) + before[8:]
        self._write(expected)
        actual = self._read()
        if actual != expected:
            raise RuntimeError("eBPF slot mode update failed byte-for-byte readback")
        self.last_state = actual
        return self._state(actual)

    def _restore(self) -> None:
        self._quiescent()
        with open("/run/lock/qml2e5-slot.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assigned = self._assignments()
            references = {cgid for cgid, slot in assigned.items() if slot == self.slot}
            current = self._read()
            owner = struct.unpack_from("<Q", current, 16)[0]
            if references - {self.cgroup_id} or (current != self.initial and owner != self.cgroup_id):
                raise RuntimeError("Cannot restore eBPF slot after ownership changed")
            if assigned.get(self.cgroup_id) == self.slot:
                _map("delete", CGMAP, *_key(self.cgroup_id, 8))
            if current != self.initial:
                self._write(self.initial)
            if self._read() != self.initial or self.cgroup_id in self._assignments():
                raise RuntimeError("eBPF slot cleanup failed readback")


def _worker() -> None:
    try:
        with ExitStack() as stack:
            slot = _LinuxSlot(stack)
            print(json.dumps({"ready": True, "kernel_release": _linux("uname", "-r").strip()}), flush=True)
            for line in sys.stdin:
                action, mode = json.loads(line)
                if action == "close":
                    break
                result = slot.begin(mode) if action == "begin" else slot.switch(mode)
                print(json.dumps(result), flush=True)
        print(json.dumps({"restored": True}), flush=True)
    except Exception as error:
        message = str(error)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            message = error.stderr.strip()
        print(json.dumps({"error": message}), flush=True)
        sys.exit(1)


class KernelSlot:
    """Own one cgroup and slot for a run. Return verified snapshots to the host."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._process: subprocess.Popen[str] | None = None
        self.kernel_release: str | None = None
        self._worker_failed = False

    def __enter__(self) -> KernelSlot:
        if self._process is not None:
            raise RuntimeError("eBPF worker is already running")
        self._worker_failed = False
        source = Path(__file__).read_text(encoding="utf-8")
        self._process = subprocess.Popen(
            ["limactl", "shell", VM, "--", "sudo", "-n", "python3", "-c", source],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            self.kernel_release = self._response()["kernel_release"]
        except BaseException:
            self._finish()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        with self._lock:
            process = self._process
            try:
                if process is not None and not self._worker_failed:
                    if self._request("close", None) != {"restored": True}:
                        raise RuntimeError("eBPF worker did not confirm cleanup")
            finally:
                self._finish()

    def _finish(self) -> None:
        process = self._process
        self._process = None
        if process is not None:
            process.stdin.close()
            try:
                process.wait(timeout=45)
            finally:
                process.stdout.close()

    def _response(self) -> dict:
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("eBPF worker stopped before replying")
        result = json.loads(line)
        if "error" in result:
            self._worker_failed = True
            raise RuntimeError(result["error"])
        return result

    def _request(self, action: str, mode: int | None) -> dict:
        if self._process is None:
            raise RuntimeError("Use KernelSlot as a context manager")
        self._process.stdin.write(json.dumps([action, mode]) + "\n")
        self._process.stdin.flush()
        return self._response()

    def _change(self, action: str, mode: int) -> dict:
        if type(mode) is not int or not 0 <= mode < 2**32:
            raise ValueError("Policy mode must be an unsigned 32-bit integer")
        with self._lock:
            return self._request(action, mode)

    def begin(self, mode: int) -> dict:
        return self._change("begin", mode)

    def switch(self, mode: int) -> dict:
        return self._change("switch", mode)


if __name__ == "__main__":
    _worker()
