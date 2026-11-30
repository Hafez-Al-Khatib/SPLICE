"""Shared helpers for SPLICE experiments: run directories, provenance metadata, JSON telemetry.

Every experiment writes:
  * large / frequent artifacts (traces, logs) to the *run dir* (``$SPLICE_RUN_DIR`` or
    ``<system temp>/splice_runs``; on Linux this is ``/tmp/splice_runs``), and
  * one compact JSON summary to ``results/raw/`` (git-tracked) via :func:`write_summary`.

Privacy: summaries never contain user names, host names or absolute home-directory paths, because
``results/raw`` is meant to be published with the paper artifact.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_RAW = REPO_ROOT / "results" / "raw"
SCHEMA_VERSION = "splice-telemetry/1"


def run_dir(sub: str | None = None) -> Path:
    base = Path(os.environ.get("SPLICE_RUN_DIR", Path(tempfile.gettempdir()) / "splice_runs"))
    d = base / sub if sub else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def scrub(obj: Any) -> Any:
    """Replace the user's home directory in strings with '~' (recursively)."""
    home = str(Path.home())
    homes = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
    if isinstance(obj, str):
        for h in homes:
            obj = obj.replace(h, "~")
        return obj
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    return obj


def _run(cmd: list[str], timeout: float = 20.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO_ROOT)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def git_info(paths: list[Path] | None = None) -> dict:
    """Commit hash + dirty flag, plus sha256 of the given source files (provenance even before
    the first commit exists)."""
    info: dict[str, Any] = {"commit": _run(["git", "rev-parse", "HEAD"]),
                            "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])}
    status = _run(["git", "status", "--porcelain"])
    info["dirty"] = None if status is None else bool(status)
    if info["commit"] is None:
        info["note"] = "no commit yet (repository bootstrapped without an initial commit); see source_sha256"
    if paths:
        info["source_sha256"] = {}
        for p in paths:
            try:
                info["source_sha256"][str(Path(p).resolve().relative_to(REPO_ROOT)).replace("\\", "/")] = \
                    hashlib.sha256(Path(p).read_bytes()).hexdigest()
            except Exception:
                pass
    return info


_HW_CACHE: dict | None = None


def _powershell_json(script: str) -> Any:
    out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                script.strip() + " | ConvertTo-Json -Depth 4 -Compress"], timeout=60)
    if not out:
        return None
    try:
        return json.loads(out)
    except Exception:
        return None


def hardware_info(refresh: bool = False) -> dict:
    """Static hardware/driver inventory. Cached per process and in the run dir (it is slow on Windows)."""
    global _HW_CACHE
    if _HW_CACHE is not None and not refresh:
        return _HW_CACHE
    cache_file = run_dir() / "hardware_info_cache.json"
    if cache_file.exists() and not refresh and time.time() - cache_file.stat().st_mtime < 6 * 3600:
        try:
            _HW_CACHE = json.loads(cache_file.read_text())
            return _HW_CACHE
        except Exception:
            pass
    hw: dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine(),
                          "cpu_count_logical": os.cpu_count()}
    if sys.platform == "win32":
        ps = r"""
$o = [ordered]@{}
$cs = Get-CimInstance Win32_ComputerSystem
$o.system_model = $cs.Model; $o.system_vendor = $cs.Manufacturer; $o.ram_bytes = [int64]$cs.TotalPhysicalMemory
$os = Get-CimInstance Win32_OperatingSystem; $o.os = $os.Caption; $o.os_build = $os.BuildNumber
$o.bios = (Get-CimInstance Win32_BIOS).SMBIOSBIOSVersion
$p = Get-CimInstance Win32_Processor; $o.cpu = $p.Name.Trim(); $o.cpu_cores = $p.NumberOfCores; $o.cpu_threads = $p.NumberOfLogicalProcessors
$m = @(Get-CimInstance Win32_PhysicalMemory); $o.ram_part = $m[0].PartNumber.Trim(); $o.ram_rated_mts = $m[0].Speed; $o.ram_configured_mts = $m[0].ConfiguredClockSpeed
$o.gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object { [ordered]@{name=$_.Name; driver=$_.DriverVersion} })
$o.npus = @(Get-PnpDevice -PresentOnly -Class ComputeAccelerator -ErrorAction SilentlyContinue | ForEach-Object { [ordered]@{name=$_.FriendlyName; driver=(Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_DriverVersion).Data; pci=($_.InstanceId -split '\\')[1]} })
$o.disks = @(Get-PhysicalDisk | ForEach-Object { [ordered]@{model=$_.FriendlyName; bus=[string]$_.BusType; media=[string]$_.MediaType; size_bytes=[int64]$_.Size; firmware=$_.FirmwareVersion} })
$zl = Join-Path $env:WINDIR 'System32\ze_loader.dll'; if (Test-Path $zl) { $o.level_zero_loader = (Get-Item $zl).VersionInfo.FileVersion } else { $o.level_zero_loader = $null }
[pscustomobject]$o
"""
        res = _powershell_json(ps)
        if isinstance(res, dict):
            hw.update(res)
    elif sys.platform.startswith("linux"):
        hw["kernel"] = platform.release()
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text()
            m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
            hw["cpu"] = m.group(1).strip() if m else None
            mem = Path("/proc/meminfo").read_text()
            m = re.search(r"MemTotal:\s*(\d+) kB", mem)
            hw["ram_bytes"] = int(m.group(1)) * 1024 if m else None
        except Exception:
            pass
        hw["disks"] = [{"model": Path(p).read_text().strip()} for p in map(str, Path("/sys/class/nvme").glob("nvme*/model"))]
        hw["gpus_lspci"] = _run(["bash", "-lc", "lspci | grep -iE 'vga|display|processing accelerators'"])
    try:
        cache_file.write_text(json.dumps(hw, indent=1))
    except Exception:
        pass
    _HW_CACHE = hw
    return hw


def software_info(extra_modules: tuple[str, ...] = ()) -> dict:
    sw: dict[str, Any] = {"python": sys.version.split()[0], "python_impl": platform.python_implementation()}
    for mod in ("numpy", "torch", "transformers", "safetensors", "huggingface_hub", "openvino", *extra_modules):
        try:
            m = __import__(mod)
            sw[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            sw[mod] = None
    try:
        import torch  # noqa: F401
        sw["torch_threads"] = torch.get_num_threads()
        sw["torch_mkl"] = bool(torch.backends.mkl.is_available())
        sw["torch_xpu_available"] = bool(getattr(torch, "xpu", None) and torch.xpu.is_available())
    except Exception:
        pass
    return sw


def _peak_working_set_win32() -> int | None:
    """Peak working set of this process via psapi.GetProcessMemoryInfo (no psutil needed)."""
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return None
    return int(pmc.PeakWorkingSetSize)


def peak_rss_bytes() -> int | None:
    """Peak resident set of this process in bytes (psutil, then OS fallbacks); None if unknown."""
    try:
        import psutil
        p = psutil.Process()
        mi = p.memory_info()
        return int(getattr(mi, "peak_wset", 0) or getattr(mi, "rss", 0))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            return _peak_working_set_win32()
        except Exception:
            return None
    try:
        import resource
        maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return maxrss if sys.platform == "darwin" else maxrss * 1024  # macOS reports bytes, Linux KiB
    except Exception:
        return None


def write_summary(kind: str, payload: dict, sources: list[Path] | None = None, tag: str | None = None) -> Path:
    """Attach provenance and write a compact JSON summary to results/raw/."""
    RESULTS_RAW.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": SCHEMA_VERSION,
        "kind": kind,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(sources),
        "hardware": hardware_info(),
        "software": software_info(),
        "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
        **payload,
    }
    name = f"{kind}_{tag + '_' if tag else ''}{utc_stamp()}.json"
    # portable file names only (a ':' on NTFS would silently create an alternate data stream)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    out = RESULTS_RAW / name
    out.write_text(json.dumps(scrub(doc), indent=1, default=_json_default), newline="\n")  # LF, as in git
    return out


def _json_default(o: Any):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def s(self) -> float:
        return time.perf_counter() - self.t0


def log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)
