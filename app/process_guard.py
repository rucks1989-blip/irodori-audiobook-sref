from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil

_EXCLUDE_LOCK = threading.Lock()
_EXCLUDED_PIDS: set[int] = {os.getpid()}
_JOB_LOCK = threading.Lock()
_CHILD_JOB_HANDLE: int | None = None

if os.name == "nt":
    from ctypes import wintypes

    _ERROR_ALREADY_EXISTS = 183
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    _KERNEL32.CreateMutexW.restype = wintypes.HANDLE
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL
    _KERNEL32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    _KERNEL32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL


def _get_or_create_child_job() -> int | None:
    global _CHILD_JOB_HANDLE
    if os.name != "nt":
        return None
    with _JOB_LOCK:
        if _CHILD_JOB_HANDLE:
            return _CHILD_JOB_HANDLE
        handle = _KERNEL32.CreateJobObjectW(None, None)
        if not handle:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _KERNEL32.SetInformationJobObject(
            handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFO,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            _KERNEL32.CloseHandle(handle)
            return None
        _CHILD_JOB_HANDLE = int(handle)
        return _CHILD_JOB_HANDLE


def assign_child_to_kill_on_exit_job(pid: int | None) -> bool:
    """Attach a spawned child process to a Job Object that kills children when parent exits."""
    if os.name != "nt" or pid is None or int(pid) <= 0:
        return False
    try:
        job_handle = _get_or_create_child_job()
        if not job_handle:
            return False
        proc_handle = _KERNEL32.OpenProcess(
            _PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, int(pid)
        )
        if not proc_handle:
            return False
        try:
            return bool(_KERNEL32.AssignProcessToJobObject(wintypes.HANDLE(job_handle), proc_handle))
        finally:
            _KERNEL32.CloseHandle(proc_handle)
    except Exception:
        return False


class SingleInstanceLock:
    """OS-backed single-instance lock that auto-releases on hard process termination."""

    def __init__(
        self,
        *,
        acquired: bool,
        info_path: Path,
        mutex_handle: int | None = None,
        posix_fd: int | None = None,
    ) -> None:
        self.acquired = acquired
        self.info_path = info_path
        self._mutex_handle = mutex_handle
        self._posix_fd = posix_fd
        self._released = False
        if self.acquired:
            atexit.register(self.release)

    def write_info(self, *, url: str, host: str, port: int) -> None:
        if not self.acquired:
            return
        self.info_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "url": url,
            "host": host,
            "port": int(port),
        }
        tmp_path = self.info_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.info_path)

    def read_existing_info(self) -> dict[str, Any] | None:
        if not self.info_path.is_file():
            return None
        try:
            data = json.loads(self.info_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        pid = data.get("pid")
        try:
            if pid is not None and psutil.pid_exists(int(pid)):
                return data
        except Exception:
            pass
        return None

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self.acquired:
            try:
                if self.info_path.is_file():
                    data = json.loads(self.info_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and int(data.get("pid") or -1) == os.getpid():
                        self.info_path.unlink(missing_ok=True)
            except Exception:
                pass
        if os.name == "nt" and self._mutex_handle:
            try:
                _KERNEL32.CloseHandle(wintypes.HANDLE(self._mutex_handle))
            except Exception:
                pass
            self._mutex_handle = None
        if self._posix_fd is not None:
            try:
                os.close(self._posix_fd)
            except Exception:
                pass
            self._posix_fd = None


def acquire_single_instance_lock(root_dir: Path, info_path: Path) -> SingleInstanceLock:
    """Acquire an OS-level lock scoped to root_dir so duplicate server launches are prevented."""
    digest = hashlib.sha256(str(root_dir.resolve()).lower().encode("utf-8")).hexdigest()[:16]
    if os.name == "nt":
        mutex_name = f"Local\\koe-seed-{digest}"
        ctypes.set_last_error(0)
        handle = _KERNEL32.CreateMutexW(None, False, mutex_name)
        err = ctypes.get_last_error()
        if not handle:
            return SingleInstanceLock(acquired=False, info_path=info_path)
        if err == _ERROR_ALREADY_EXISTS:
            _KERNEL32.CloseHandle(handle)
            return SingleInstanceLock(acquired=False, info_path=info_path)
        return SingleInstanceLock(
            acquired=True, info_path=info_path, mutex_handle=int(handle)
        )

    import fcntl

    lock_file = info_path.with_suffix(".lock")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return SingleInstanceLock(acquired=False, info_path=info_path)
    return SingleInstanceLock(acquired=True, info_path=info_path, posix_fd=fd)


def register_excluded_pid(pid: int | None) -> None:
    if pid is None or pid <= 0:
        return
    with _EXCLUDE_LOCK:
        _EXCLUDED_PIDS.add(int(pid))


def unregister_excluded_pid(pid: int | None) -> None:
    if pid is None:
        return
    with _EXCLUDE_LOCK:
        _EXCLUDED_PIDS.discard(int(pid))


def get_excluded_pids() -> set[int]:
    with _EXCLUDE_LOCK:
        return set(_EXCLUDED_PIDS) | {os.getpid()}


def _normalize_proc_name(name: str) -> str:
    return name.strip().lower()


def _matches_target(proc_name: str, targets: list[str]) -> bool:
    p_low = _normalize_proc_name(proc_name)
    p_stem = p_low[:-4] if p_low.endswith(".exe") else p_low
    for raw in targets:
        t = _normalize_proc_name(raw)
        if not t:
            continue
        t_stem = t[:-4] if t.endswith(".exe") else t
        if p_low == t or p_stem == t_stem:
            return True
    return False


def find_conflict_processes(target_names: list[str]) -> list[dict[str, Any]]:
    if not target_names:
        return []
    excluded = get_excluded_pids()
    matches: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        try:
            pid = int(proc.info["pid"])
            if pid in excluded:
                continue
            name = proc.info.get("name") or ""
            if not name:
                continue
            if _matches_target(name, target_names):
                cmdline = proc.info.get("cmdline") or []
                matches.append(
                    {
                        "pid": pid,
                        "name": name,
                        "exe": proc.info.get("exe") or "",
                        "cmdline": " ".join(cmdline[:6]),
                    }
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return matches


def kill_processes(
    pids: list[int],
    wait_after_sec: float = 0.8,
) -> dict[str, Any]:
    excluded = get_excluded_pids()
    wait_after = max(0.5, min(float(wait_after_sec), 5.0))
    targets: list[psutil.Process] = []
    skipped: list[int] = []
    not_found: list[int] = []

    for pid in pids:
        pid_int = int(pid)
        if pid_int in excluded:
            skipped.append(pid_int)
            continue
        try:
            proc = psutil.Process(pid_int)
            if proc.is_running():
                targets.append(proc)
            else:
                not_found.append(pid_int)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            not_found.append(pid_int)

    terminated: list[int] = []
    for proc in targets:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    gone, alive = psutil.wait_procs(targets, timeout=3.0)
    terminated.extend(p.pid for p in gone)

    if alive:
        for proc in alive:
            try:
                proc.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        gone2, still_alive = psutil.wait_procs(alive, timeout=2.5)
        terminated.extend(p.pid for p in gone2)
    else:
        still_alive = []

    # Wait after process disappearance so CUDA/Vulkan driver finishes freeing VRAM
    if terminated:
        time.sleep(wait_after)

    return {
        "terminated_pids": terminated,
        "still_alive_pids": [p.pid for p in still_alive],
        "skipped_pids": skipped,
        "not_found_pids": not_found,
        "waited_sec": wait_after if terminated else 0.0,
    }


def get_gpu_status() -> dict[str, Any]:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return {"available": False, "error": res.stderr.strip() or "nvidia-smi failed"}
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if not lines:
            return {"available": False, "error": "No GPU reported by nvidia-smi"}
        parts = [p.strip() for p in lines[0].split(",")]
        return {
            "available": True,
            "name": parts[0],
            "memory_total_mb": int(float(parts[1])),
            "memory_used_mb": int(float(parts[2])),
            "memory_free_mb": int(float(parts[3])),
            "utilization_gpu": int(float(parts[4])) if len(parts) > 4 and parts[4].isdigit() else None,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def get_gpu_processes(monitored_names: list[str]) -> list[dict[str, Any]]:
    excluded = get_excluded_pids()
    by_pid: dict[int, dict[str, Any]] = {}

    # 1. Query compute apps (CUDA/compute VRAM users)
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            for ln in res.stdout.splitlines():
                ln = ln.strip()
                if not ln or ln.lower().startswith("[not supported]"):
                    continue
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) < 3 or not parts[0].isdigit():
                    continue
                pid = int(parts[0])
                raw_name = parts[1]
                exe_name = Path(raw_name).name if raw_name else ""
                try:
                    mem_mb: int | None = int(float(parts[2]))
                except ValueError:
                    mem_mb = None
                by_pid[pid] = {
                    "pid": pid,
                    "name": exe_name,
                    "exe": raw_name,
                    "used_vram_mb": mem_mb,
                    "kind": "compute",
                }
    except Exception:
        pass

    # 2. Query pmon to also include Vulkan/graphics GPU processes with VRAM usage
    try:
        res = subprocess.run(
            ["nvidia-smi", "pmon", "-c", "1", "-s", "m"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            for ln in res.stdout.splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                cols = ln.split()
                # Format: gpu pid type fb ccpm command
                if len(cols) >= 6 and cols[1].isdigit():
                    pid = int(cols[1])
                    proc_type = cols[2]
                    fb_str = cols[3]
                    cmd = cols[-1]
                    mem_mb = int(fb_str) if fb_str.isdigit() else None
                    if pid not in by_pid:
                        by_pid[pid] = {
                            "pid": pid,
                            "name": cmd,
                            "exe": "",
                            "used_vram_mb": mem_mb,
                            "kind": "compute" if proc_type == "C" else "graphics",
                        }
                    elif by_pid[pid]["used_vram_mb"] is None and mem_mb is not None:
                        by_pid[pid]["used_vram_mb"] = mem_mb
    except Exception:
        pass

    # Enrich with psutil process name / exe path
    results: list[dict[str, Any]] = []
    for pid, entry in by_pid.items():
        try:
            proc = psutil.Process(pid)
            pname = proc.name()
            pexe = proc.exe()
            entry["name"] = pname or entry["name"]
            entry["exe"] = pexe or entry["exe"]
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            if entry["name"] and not entry["name"].lower().endswith(".exe"):
                entry["name"] = entry["name"]
        entry["is_self"] = pid in excluded
        entry["already_monitored"] = _matches_target(entry["name"], monitored_names)
        results.append(entry)

    results.sort(key=lambda x: (x["used_vram_mb"] or 0, x["pid"]), reverse=True)
    return results
