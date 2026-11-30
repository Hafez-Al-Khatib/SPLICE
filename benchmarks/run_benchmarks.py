#!/usr/bin/env python3
"""Run / collect SPLICE Phase 2 benchmarks and write provenance-stamped summaries to results/raw/.

The C++ binaries emit raw JSON (large, into the run dir); this wrapper adds git/hardware/software
metadata (profiling/splice_common.py), derives the headline metrics used by the paper, and writes
one compact JSON per experiment to results/raw/.

  python -I benchmarks/run_benchmarks.py --all                      # build dir: build/bench/Release
  python -I benchmarks/run_benchmarks.py --nvme-json <raw.json>      # summarise an existing sweep
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "profiling"))
from splice_common import log, run_dir, utc_stamp, write_summary  # noqa: E402

SOURCES = [HERE / "bench_nvme_usm.cpp", HERE / "bench_control_plane.cpp", HERE / "sycl_usm_probe.cpp",
           HERE / "l0_usm_kernel_probe.cpp", HERE / "l0_verify_spirv.hpp", HERE / "l0_verify_kernel.cl",
           HERE / "gen_l0_verify_spirv.py", HERE / "CMakeLists.txt",
           ROOT / "runtime/include/splice/platform.hpp", ROOT / "runtime/include/splice/async_io.hpp",
           ROOT / "runtime/include/splice/level_zero_dyn.hpp", Path(__file__)]


def exe(build: Path, name: str) -> Path:
    for cand in (build / "Release" / f"{name}.exe", build / name, build / f"{name}.exe"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{name} not built under {build}")


def derive_nvme(d: dict) -> dict:
    S = [r for r in d.get("stream", []) if "GBps" in r]
    out: dict = {}
    if S:
        peak = max(r["GBps"] for r in S)
        out["peak_GBps"] = peak
        # QD needed to reach 95% of peak, per (backend, dest, block, pattern)
        qd95 = {}
        grp = defaultdict(list)
        for r in S:
            grp[(r["backend"], r["dest"], r["block_bytes"], r["pattern"])].append(r)
        for key, rows in grp.items():
            rows.sort(key=lambda r: r["qd"])
            hit = next((r["qd"] for r in rows if r["GBps"] >= 0.95 * peak), None)
            qd95["/".join(map(str, key))] = hit
        out["min_qd_for_95pct_peak"] = qd95
        qd1 = defaultdict(dict)
        for r in S:
            if r["qd"] == 1 and r["pattern"] == "rand":
                qd1[f"{r['backend']}/{r['dest']}"][str(r["block_bytes"])] = {
                    "GBps": r["GBps"], "p50_us": r["latency_us"]["p50"], "p99_us": r["latency_us"]["p99"]}
        out["qd1_random"] = qd1
        spikes = [r for r in S if r["latency_us"]["p99"] > 10 * max(r["latency_us"]["p50"], 1)]
        out["tail_spikes"] = {"configs_with_p99_gt_10x_p50": len(spikes), "configs": len(S),
                              "max_latency_us": max(r["latency_us"]["max"] for r in S)}
        by_dest = defaultdict(list)
        for r in S:
            if r["qd"] >= 4:
                by_dest[r["dest"]].append(r["GBps"])
        out["mean_GBps_qd_ge_4_by_dest"] = {k: sum(v) / len(v) for k, v in by_dest.items()}
        by_be = defaultdict(list)
        for r in S:
            if r["qd"] >= 4:
                by_be[r["backend"]].append(r["GBps"])
        out["mean_GBps_qd_ge_4_by_backend"] = {k: sum(v) / len(v) for k, v in by_be.items()}
        temps = [r.get("nvme_temp_c_after") for r in S if r.get("nvme_temp_c_after", -1000) > -1000]
        out["nvme_temp_c_max_during_stream"] = max(temps) if temps else None
        out["errors_total"] = sum(r["errors"] + r["verify_fail_words"] for r in S)
    rounds = d.get("miss_rounds", [])
    if rounds:
        out["miss_round_latency_us_p50"] = {f"{r['layout']}/M{r['M']}": r["round_latency_us"]["p50"] for r in rounds}
        real = {r["M"]: r for r in rounds if r["layout"] == "real_checkpoint_layout"}
        packed = {r["M"]: r for r in rounds if r["layout"].endswith(str(real[min(real)]["expert_bytes"]))} if real else {}
        if real and packed:
            out["packed_vs_real_layout_p50_speedup"] = {
                f"M{m}": real[m]["round_latency_us"]["p50"] / packed[m]["round_latency_us"]["p50"]
                for m in sorted(real) if m in packed}
    zc = d.get("zero_copy_validation", {})
    out["zero_copy_status"] = zc.get("status")
    return out


def summarize_nvme(raw: Path, layout_json: Path | None, tag: str | None) -> Path:
    d = json.loads(raw.read_text())
    payload = {"status": d.get("status"), "bench_raw_file": raw.name, "derived": derive_nvme(d), "bench": d}
    if layout_json and layout_json.exists():
        payload["real_checkpoint_layout"] = json.loads(layout_json.read_text())
    out = write_summary("phase2_nvme_usm", payload, sources=SOURCES, tag=tag)
    log(f"nvme summary -> {out}")
    return out


def summarize_linux_functional(raw: Path, tag: str | None) -> Path:
    d = json.loads(raw.read_text())
    derived = derive_nvme(d)
    os_str = str(d.get("hardware", {}).get("os", ""))
    is_wsl = ("WSL" in os_str) or ("microsoft" in os_str.lower())
    backends = sorted({r.get("backend") for r in d.get("bench", d).get("stream", []) if "backend" in r})
    if not backends:
        backends = sorted({r.get("backend") for r in d.get("stream", []) if "backend" in r})
    payload = {
        "status": d.get("status"),
        "bench_raw_file": raw.name,
        "virtualized_io": is_wsl,
        "paper_timing_eligible": not is_wsl,
        "backends_tested": backends,
        "derived": derived,
        "bench": d,
    }
    out = write_summary("phase2_linux_iouring_functional", payload, sources=SOURCES, tag=tag or ("wsl2" if is_wsl else "linux"))
    log(f"linux functional summary -> {out}")
    return out


def run_json_stdout(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode not in (0,) or not line:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}): {p.stderr[-500:]}")
    return json.loads(line[-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=str(ROOT / "build" / "bench"))
    ap.add_argument("--all", action="store_true", help="control plane + L0 probes + bounded NVMe sweep")
    ap.add_argument("--control-plane", action="store_true")
    ap.add_argument("--l0-probes", action="store_true")
    ap.add_argument("--nvme", action="store_true", help="run the NVMe/USM sweep (bounded)")
    ap.add_argument("--nvme-args", default="--file-gib 4 --bytes-per-cfg-gib 0.5 --max-secs 2")
    ap.add_argument("--nvme-json", default=None, help="summarise an existing raw sweep JSON")
    ap.add_argument("--linux-functional-json", default=None,
                    help="summarise a Linux/WSL2 io_uring functional JSON without colliding with phase2_nvme_usm_*")
    ap.add_argument("--sycl-json", default=None, help="summarise raw JSON emitted by sycl_usm_probe")
    ap.add_argument("--l0-kernel-json", default=None, help="summarise raw JSON emitted by l0_usm_kernel_probe")
    ap.add_argument("--layout-json", default=None, help="gguf_expert_extents.py --summary-json output")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    build = Path(args.build)

    if args.all or args.control_plane:
        d = run_json_stdout([str(exe(build, "bench_control_plane")), "400"])
        out = write_summary("phase2_control_plane_cpp", {"status": "ok", "bench": d}, sources=SOURCES, tag=args.tag)
        log(f"control-plane summary -> {out}")

    if args.all or args.l0_probes:
        b = exe(build, "bench_nvme_usm")
        rd = run_dir()
        probes = {}
        for name, extra in (("gpu_default_zeInit", ["--probe-only", "--usm-probe-max-gib", "8"]),
                            ("npu_vpu_only", ["--npu-probe"]),
                            ("gpu_npu_zeInitDrivers", ["--npu-probe", "--init-drivers"])):
            jp = rd / f"l0_probe_{name}_{utc_stamp()}.json"
            subprocess.run([str(b), *extra, "--json", str(jp)], capture_output=True, timeout=300)
            probes[name] = json.loads(jp.read_text()) if jp.exists() else {"error": "no output"}
        devices = {}
        for name, v in probes.items():
            lz = v.get("level_zero", {})
            devs = lz.get("devices") or lz.get("npu_probe", {}).get("devices", [])
            devices[name] = [f"{d['type']}: {d['name']} (L0 API {d['api_version']}, maxAlloc {d['max_mem_alloc_bytes']/2**30:.2f} GiB)" for d in devs]
        out = write_summary("phase2_level_zero_probe", {"status": "ok", "devices_by_init_mode": devices, "probes": probes},
                            sources=SOURCES, tag=args.tag)
        log(f"L0 probe summary -> {out}")

    if args.nvme:
        jp = run_dir() / f"bench_nvme_usm_{utc_stamp()}.json"
        subprocess.run([str(exe(build, "bench_nvme_usm")), *args.nvme_args.split(), "--json", str(jp)], timeout=7200)
        summarize_nvme(jp, Path(args.layout_json) if args.layout_json else None, args.tag)
    if args.nvme_json:
        summarize_nvme(Path(args.nvme_json), Path(args.layout_json) if args.layout_json else None, args.tag)
    if args.linux_functional_json:
        summarize_linux_functional(Path(args.linux_functional_json), args.tag)
    if args.sycl_json:
        raw = Path(args.sycl_json)
        d = json.loads(raw.read_text())
        out = write_summary("phase2_sycl_usm_probe", {"status": d.get("status"), "probe_raw_file": raw.name, "probe": d},
                            sources=SOURCES, tag=args.tag)
        log(f"SYCL USM probe summary -> {out}")
    if args.l0_kernel_json:
        raw = Path(args.l0_kernel_json)
        d = json.loads(raw.read_text())
        out = write_summary("phase2_l0_kernel_probe", {"status": d.get("status"), "probe_raw_file": raw.name, "probe": d},
                            sources=SOURCES, tag=args.tag)
        log(f"L0 kernel probe summary -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
