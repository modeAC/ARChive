"""Memory checks for imports and a process-group watchdog for standalone benchmarks."""

import ctypes
import os
import signal
import subprocess
import sys
from pathlib import Path

import psutil

from config import config

MIB = 1024**2

_list_children = None
if sys.platform == "darwin":
    # macOS charges compressed and Metal allocations to the task's physical footprint.
    # rusage_info_v0 layout from <sys/resource.h>.
    class _MacUsage(ctypes.Structure):
        _fields_ = [
            ("uuid", ctypes.c_uint8 * 16),
            ("counters", ctypes.c_uint64 * 5),
            ("wired", ctypes.c_uint64),
            ("resident", ctypes.c_uint64),
            ("footprint", ctypes.c_uint64),
            ("timestamps", ctypes.c_uint64 * 2),
        ]

    _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    _get_usage = _libproc.proc_pid_rusage
    _get_usage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_MacUsage))
    _list_children = getattr(_libproc, "proc_listchildpids", None)
    if _list_children is not None:
        _list_children.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        _list_children.restype = ctypes.c_int


def descendants(process):
    """Account for helpers without scanning the entire Mac process table every 50 ms."""
    if _list_children is None or not isinstance(process.pid, int):
        return process.children(recursive=True)
    result = []
    stack = [process.pid]
    seen = {process.pid}
    buffer = (ctypes.c_int * 128)()
    while stack:
        pid = stack.pop()
        try:
            count = _list_children(pid, buffer, ctypes.sizeof(buffer))
            # A full buffer may be truncated. Never return a partial tree on error.
            if count < 0 or count >= len(buffer):
                return process.children(recursive=True)
            for child in buffer[:count]:
                if child <= 0 or child in seen:
                    continue
                try:
                    candidate = psutil.Process(child)
                    if candidate.ppid() != pid:
                        continue
                except psutil.NoSuchProcess:
                    continue
                seen.add(child)
                result.append(candidate)
                stack.append(child)
        except (OSError, psutil.AccessDenied):
            return process.children(recursive=True)
    return result


def process_bytes(process):
    if sys.platform == "darwin":
        usage = _MacUsage()
        if _get_usage(process.pid, 0, ctypes.byref(usage)) == 0:
            return usage.footprint
    return process.memory_info().rss


def workload_limit(total):
    if config.memory_limit_mib is None:
        return total // 2
    if config.memory_limit_mib < 1:
        raise ValueError("ARCHIVE_MEMORY_LIMIT_MIB must be a positive integer")
    return config.memory_limit_mib * MIB


def check_memory(process=None, *, include_children=False, reserve_extra=0, limit_margin=0):
    """Return the additional bytes available within both limits."""
    memory = psutil.virtual_memory()
    reserve = min(memory.total // 4, 4096 * MIB) + reserve_extra
    if memory.available <= reserve:
        raise MemoryError(
            f"{memory.available // MIB} MiB available, {reserve // MIB} MiB reserved for the system."
        )
    process = psutil.Process() if process is None else process
    used = process_bytes(process)
    if include_children:
        for child in descendants(process):
            try:
                used += process_bytes(child)
            except psutil.NoSuchProcess:
                continue
    limit = workload_limit(memory.total) - limit_margin
    if used >= limit:
        raise MemoryError(f"Workload uses {used // MIB} MiB, memory limit is {limit // MIB} MiB.")
    return min(memory.available - reserve, limit - used)


def kill_worker(pid):
    try:
        worker = psutil.Process(pid)
        children = worker.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    except (psutil.AccessDenied, PermissionError):
        # Killing our own child can be allowed even when the sandbox hides its tree.
        children = []
    for process in reversed(children):
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
            pass
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _shed_archive_workers(process):
    """Give Flask a chance to recover before applying the process-group kill."""
    renderer = Path(__file__).resolve().parents[1] / "frontend/docx-editor/export-pages.mjs"
    try:
        children = process.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
        return False
    stopped = False
    for child in children:
        try:
            args = child.cmdline()
            if (
                args[1:3] == ["-m", "archive_app.embedding_worker"]
                or str(renderer) in args[1:]
            ):
                kill_worker(child.pid)
                stopped = True
        except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
            continue
    return stopped


def run_guarded(command):
    """Monitor from outside the workload so native calls cannot block the checks."""
    check_memory()
    child = subprocess.Popen(command, start_new_session=True)
    try:
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                check_memory(process, include_children=True)
            except MemoryError:
                if not _shed_archive_workers(process):
                    raise
                try:
                    return child.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    check_memory(process, include_children=True)
            except psutil.NoSuchProcess:
                return child.wait()
            try:
                return child.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                continue
        return child.returncode
    finally:
        # Stop helpers as well, even if the group leader has exited.
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m archive_app.memory_guard COMMAND [ARG ...]")
    # Unwind run_guarded so stopping the launcher also stops its process group.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda signum, frame: sys.exit(128 + signum))
    try:
        status = run_guarded(sys.argv[1:])
    except (MemoryError, psutil.Error, OSError, ValueError) as exc:
        sys.exit(f"Workload stopped by memory guard. {exc}")
    sys.exit(status if status >= 0 else 128 - status)
