#!/usr/bin/env python3
"""Record what the testbed has installed vs. missing (hardware, drivers, runtimes, toolchains).

Writes results/raw/env_inventory_<utc>.json (provenance-stamped) and prints a markdown table for
docs/ARTIFACT_APPENDIX.md.  Read-only: queries versions, never installs or changes anything.
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from splice_common import hardware_info, log, write_summary  # noqa: E402


def run(cmd: list[str], timeout: float = 30) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or p.stderr).strip()
        return out if p.returncode == 0 and out else None
    except Exception:
        return None


def file_version(path: Path) -> str | None:
    if not path.exists():
        return None
    ps = f"(Get-Item '{path}').VersionInfo.FileVersion"
    return run(["powershell", "-NoProfile", "-Command", ps])


def python_env(exe: str) -> dict:
    code = ("import json,importlib\nout={}\nfor m in ['torch','transformers','safetensors','huggingface_hub','numpy',"
            "'openvino','optimum','accelerate','datasets','pyarrow','threadpoolctl']:\n"
            "  try:\n    out[m]=importlib.import_module(m).__version__\n  except Exception:\n    out[m]=None\n"
            "import sys; out['python']=sys.version.split()[0]\nprint(json.dumps(out))")
    o = run([exe, "-c", code], timeout=120)
    try:
        return json.loads(o.splitlines()[-1]) if o else {"error": "failed"}
    except Exception:
        return {"error": "unparseable"}


def ioring_caps() -> dict | None:
    if sys.platform != "win32":
        return None

    class Caps(ctypes.Structure):
        _fields_ = [("MaxVersion", ctypes.c_int), ("MaxSubmissionQueueSize", ctypes.c_uint32),
                    ("MaxCompletionQueueSize", ctypes.c_uint32), ("FeatureFlags", ctypes.c_int)]
    try:
        fn = ctypes.WinDLL("kernelbase").QueryIoRingCapabilities
        c = Caps()
        hr = fn(ctypes.byref(c))
        return {"hr": hr, "max_version": c.MaxVersion, "max_sq": c.MaxSubmissionQueueSize,
                "max_cq": c.MaxCompletionQueueSize, "feature_flags": c.FeatureFlags}
    except Exception as e:
        return {"error": str(e)}


def main() -> int:
    inv: dict = {}
    hw = hardware_info(refresh=True)
    inv["hardware"] = hw
    win = Path(os.environ.get("WINDIR", "C:/Windows"))
    store = win / "System32" / "DriverStore" / "FileRepository"
    drv = {}
    for name in ("ze_loader.dll", "OpenCL.dll", "vulkan-1.dll", "dstorage.dll", "dstoragecore.dll"):
        drv[name] = file_version(win / "System32" / name)
    for pat in ("ze_intel_gpu64.dll", "npu_level_zero_umd.dll", "npu_driver_compiler.dll", "openvino_intel_npu_plugin.dll"):
        hits = list(store.glob(f"*/{pat}")) if store.exists() else []
        drv[pat] = file_version(hits[0]) if hits else None
    inv["drivers_and_runtimes"] = drv
    inv["windows_ioring"] = ioring_caps()
    vs = Path("C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools")
    sdk = Path("C:/Program Files (x86)/Windows Kits/10/Include")
    tools = {
        "msvc_toolsets": sorted(p.name for p in (vs / "VC/Tools/MSVC").glob("*")) if vs.exists() else [],
        "cmake_vs_bundled": run([str(vs / "Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"), "--version"]),
        "windows_sdks": sorted(p.name for p in sdk.glob("10.*")) if sdk.exists() else [],
        "ioringapi_h": any(sdk.glob("*/um/ioringapi.h")) if sdk.exists() else False,
        "git": run(["git", "--version"]),
        "uv": run(["uv", "--version"]),
        "ollama": run(["ollama", "--version"]),
    }
    for t in ("cmake", "ninja", "cl", "gcc", "g++", "clang++", "icx", "icpx", "nvcc"):
        tools[f"on_path:{t}"] = shutil.which(t) is not None
    oneapi = [p for p in (Path("C:/Program Files (x86)/Intel/oneAPI"), Path("C:/Program Files/Intel/oneAPI")) if p.exists()]
    tools["oneapi_installed"] = bool(oneapi)
    tools["level_zero_headers"] = any(Path(p).glob("**/ze_api.h") for p in oneapi) if oneapi else False
    inv["toolchain"] = tools
    pys = {}
    for v in ("3.11", "3.13"):
        exe = run(["py", f"-{v}", "-c", "import sys;print(sys.executable)"])
        if exe:
            pys[v] = {"executable_name": Path(exe).name, **python_env(exe)}
    inv["python_environments"] = pys
    wsl = run(["wsl.exe", "-l", "-v"])
    inv["wsl"] = {"distributions": wsl.replace("\x00", "") if wsl else None,
                  "ubuntu_kernel": (run(["wsl.exe", "-d", "Ubuntu-24.04", "--", "uname", "-r"]) or "").replace("\x00", "") or None,
                  "ubuntu_has_gpp": bool((run(["wsl.exe", "-d", "Ubuntu-24.04", "--", "bash", "-lc", "command -v g++"]) or "").strip()),
                  "ubuntu_has_liburing_headers": bool((run(["wsl.exe", "-d", "Ubuntu-24.04", "--", "bash", "-lc", "ls /usr/include/liburing.h"]) or "").strip())}
    out = write_summary("env_inventory", {"status": "ok", "inventory": inv}, sources=[Path(__file__)])
    log(f"inventory -> {out}")
    print(json.dumps(inv, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
