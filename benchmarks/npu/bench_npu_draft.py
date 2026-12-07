#!/usr/bin/env python3
"""SPLICE H2 — Tier-0 Intel AI Boost NPU draft-model latency & NPU+iGPU concurrency benchmark.

Measures, for a 0.5B INT4 OpenVINO IR draft model (`OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov`
by default, or `--model-dir`):
  1. Cold compile/load time and warm blob-cached load time on NPU, GPU (Arc 140T), and CPU.
  2. Solo batch-1 greedy decode over 4 fixed prompts x 256 new tokens: TTFT, per-token ITL
     (mean/p50/p95/p99/min/max via both StreamerBase timestamps and OpenVINO GenAI PerfMetrics),
     steady-state decode tok/s, and short speculative draft burst latency (K=4 and K=5).
  3. Simultaneous NPU + iGPU execution (in-process Barrier if supported by driver/plugin, plus
     synchronized dual-process execution) to quantify shared LPDDR5X bus contention.

Writes one provenance-stamped JSON summary to `results/raw/phase0_npu_draft_<utc>.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import openvino as ov
import openvino_genai as ov_genai

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "profiling"))
from splice_common import log, peak_rss_bytes, run_dir, scrub, write_summary  # noqa: E402

DEFAULT_MODEL_NAME = "OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov"
DEFAULT_MODEL_DIR = Path.home() / ".cache" / "splice_models" / DEFAULT_MODEL_NAME.replace("/", "--")

PROMPTS = [
    "Write a concise Python function that computes the nth Fibonacci number iteratively and returns it.",
    "Explain in three sentences why cache locality matters when streaming Mixture-of-Experts weights from an SSD.",
    "Solve step by step: A train travels 180 km in 2.5 hours, then 140 km in 2 hours. What is its average speed?",
    "Implement binary search over a sorted integer array in C++17 and briefly explain its time complexity.",
]


class TimingStreamer(ov_genai.StreamerBase):
    """Records perf_counter_ns for every emitted subword chunk during generation."""

    def __init__(self):
        super().__init__()
        self.t_start_ns = 0
        self.token_ns: list[int] = []

    def reset(self) -> None:
        self.t_start_ns = time.perf_counter_ns()
        self.token_ns.clear()

    def write(self, token: int) -> ov_genai.StreamingStatus:
        self.token_ns.append(time.perf_counter_ns())
        return ov_genai.StreamingStatus.RUNNING

    def end(self) -> None:
        pass


def inspect_ov_xml(model_dir: Path) -> dict:
    """Extract NNCF weight_compression metadata from openvino_model.xml if present."""
    xml_path = model_dir / "openvino_model.xml"
    if not xml_path.exists():
        return {}
    try:
        # Read rt_info block (small, located near EOF) without parsing gigabytes of nodes
        with open(xml_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            sz = fh.tell()
            fh.seek(max(0, sz - 65536))
            tail = fh.read().decode("utf-8", errors="ignore")
        idx = tail.find("<rt_info>")
        if idx < 0:
            return {}
        end = tail.find("</rt_info>", idx)
        if end < 0:
            return {}
        root = ET.fromstring(tail[idx:end + len("</rt_info>")])
        wc = root.find(".//weight_compression")
        if wc is None:
            return {}
        info = dict(wc.attrib)
        for child in wc:
            info[child.tag] = child.attrib.get("value", dict(child.attrib))
        return info
    except Exception as e:
        return {"parse_error": str(e)}


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "min": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def make_pipeline(model_dir: Path, device: str, cache_dir: Path, npu_max_prompt_len: int, npu_min_resp_len: int,
                  npu_turbo: bool = False):
    kwargs: dict = {"CACHE_DIR": str(cache_dir)}
    if device.startswith("NPU"):
        kwargs["MAX_PROMPT_LEN"] = npu_max_prompt_len
        kwargs["MIN_RESPONSE_LEN"] = npu_min_resp_len
        if npu_turbo:
            kwargs["NPU_TURBO"] = "YES"
            kwargs["PERFORMANCE_HINT"] = "LATENCY"
    t0 = time.perf_counter()
    try:
        pipe = ov_genai.LLMPipeline(str(model_dir), device, **kwargs)
        used_cfg = dict(kwargs)
    except Exception as first_err:
        if device.startswith("NPU"):
            # Fallback to default NPUW properties if driver rejects custom lengths/hints
            log(f"NPU custom config failed ({first_err}); retrying minimal properties with CACHE_DIR")
            kwargs_fb = {"CACHE_DIR": str(cache_dir), "MAX_PROMPT_LEN": npu_max_prompt_len, "MIN_RESPONSE_LEN": npu_min_resp_len}
            t0 = time.perf_counter()
            try:
                pipe = ov_genai.LLMPipeline(str(model_dir), device, **kwargs_fb)
                used_cfg = kwargs_fb
            except Exception:
                kwargs_fb2 = {"CACHE_DIR": str(cache_dir)}
                pipe = ov_genai.LLMPipeline(str(model_dir), device, **kwargs_fb2)
                used_cfg = kwargs_fb2
        else:
            raise
    load_s = time.perf_counter() - t0
    return pipe, load_s, used_cfg


def run_single_prompt(pipe: ov_genai.LLMPipeline, prompt: str, max_new_tokens: int, use_streamer: bool = True) -> dict:
    cfg = ov_genai.GenerationConfig()
    cfg.max_new_tokens = max_new_tokens
    cfg.do_sample = False
    streamer = TimingStreamer() if use_streamer else None
    t0_ns = time.perf_counter_ns()
    if streamer is not None:
        streamer.reset()
        res = pipe.generate([prompt], cfg, streamer)
    else:
        res = pipe.generate([prompt], cfg)
    t_end_ns = time.perf_counter_ns()
    ts = streamer.token_ns if streamer is not None else []
    ttft_ms = (ts[0] - streamer.t_start_ns) / 1e6 if ts else None
    itl_ms = [(ts[i] - ts[i - 1]) / 1e6 for i in range(1, len(ts))]
    total_ms = (t_end_ns - t0_ns) / 1e6
    pm = getattr(res, "perf_metrics", None)
    ov_metrics = {}
    if pm is not None:
        try:
            raw = pm.raw_metrics
            raw_tokens = list(getattr(raw, "m_new_token_times", []))
            ov_itl_ms = []
            if len(raw_tokens) >= 2:
                # m_new_token_times are steady_clock timestamps in milliseconds in OpenVINO GenAI 2026.5
                ov_itl_ms = [float(raw_tokens[i] - raw_tokens[i - 1]) for i in range(1, len(raw_tokens))]
            ov_metrics = {
                "num_input_tokens": int(pm.get_num_input_tokens()),
                "num_generated_tokens": int(pm.get_num_generated_tokens()),
                "ttft_ms": float(pm.get_ttft().mean),
                "tpot_ms": float(pm.get_tpot().mean),
                "ipot_ms": float(pm.get_ipot().mean),
                "throughput_tok_s": float(pm.get_throughput().mean),
                "generate_duration_ms": float(pm.get_generate_duration().mean),
            }
            if not itl_ms and ov_itl_ms:
                itl_ms = ov_itl_ms
            if ttft_ms is None:
                ttft_ms = ov_metrics["ttft_ms"]
            ov_metrics["raw_itl_ms"] = ov_itl_ms
        except Exception as e:
            ov_metrics = {"error": str(e)}
    decode_s = sum(itl_ms) / 1e3
    steady_tok_s = (len(itl_ms) / decode_s) if decode_s > 0 else None
    if ttft_ms is None:
        ttft_ms = total_ms
    return {
        "streamer_tokens": len(ts) if ts else ov_metrics.get("num_generated_tokens", 0),
        "ttft_ms": ttft_ms,
        "itl_ms": itl_ms,
        "total_ms": total_ms,
        "steady_decode_tok_s": steady_tok_s,
        "ov_perf_metrics": {k: v for k, v in ov_metrics.items() if k != "raw_itl_ms"},
        "text_preview": (res.texts[0][:80] if getattr(res, "texts", None) else ""),
    }


def benchmark_device(model_dir: Path, device: str, tokens: int, npu_max_prompt: int, npu_min_resp: int,
                     burst_trials: int, npu_turbo: bool = False) -> dict:
    cache_dir = run_dir("ov_cache") / f"shared_{device.lower()}"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    log(f"[{device}] cold compile/load ...")
    pipe, cold_load_s, used_cfg = make_pipeline(model_dir, device, cache_dir, npu_max_prompt, npu_min_resp, npu_turbo)

    # Warmup (excluded from measured stats)
    _ = run_single_prompt(pipe, PROMPTS[0], min(32, tokens))

    runs = []
    all_itl: list[float] = []
    ttfts: list[float] = []
    ov_tpots: list[float] = []
    ov_throughputs: list[float] = []
    steady_rates: list[float] = []
    for idx, p in enumerate(PROMPTS):
        r = run_single_prompt(pipe, p, tokens)
        all_itl.extend(r["itl_ms"])
        ttfts.append(r["ttft_ms"])
        if r["steady_decode_tok_s"] is not None:
            steady_rates.append(r["steady_decode_tok_s"])
        om = r["ov_perf_metrics"]
        if "tpot_ms" in om:
            ov_tpots.append(om["tpot_ms"])
            ov_throughputs.append(om["throughput_tok_s"])
        runs.append({
            "prompt_idx": idx,
            "streamer_tokens": r["streamer_tokens"],
            "ttft_ms": r["ttft_ms"],
            "total_ms": r["total_ms"],
            "steady_decode_tok_s": r["steady_decode_tok_s"],
            "itl_summary_ms": summarize_ms(r["itl_ms"]),
            "ov_perf_metrics": om,
            "text_preview": r["text_preview"] if idx == 0 else None,
        })

    # Short generate() calls with max_new_tokens = K. Each call starts from a fresh prompt, so its
    # total includes the whole prompt prefill; it is NOT the cost of one speculative draft step,
    # which only extends an existing KV cache by K tokens. The draft-step estimate is K x the
    # steady-state per-token ITL measured above.
    itl_p50 = summarize_ms(all_itl)["p50"]
    bursts = {}
    for K in (4, 5):
        tot_ms, dec_ms = [], []
        for t in range(burst_trials):
            r = run_single_prompt(pipe, PROMPTS[t % len(PROMPTS)], K)
            tot_ms.append(r["total_ms"])
            if r["itl_ms"]:
                dec_ms.append(sum(r["itl_ms"]))
        bursts[f"K{K}"] = {
            "trials": burst_trials,
            "draft_step_ms_est": (K * itl_p50) if itl_p50 is not None else None,
            "prefill_plus_k_tokens_ms": summarize_ms(tot_ms),
            "k_minus_1_token_intervals_ms": summarize_ms(dec_ms),
        }

    del pipe
    log(f"[{device}] warm cached-blob load ...")
    pipe2, warm_load_s, _ = make_pipeline(model_dir, device, cache_dir, npu_max_prompt, npu_min_resp, npu_turbo)
    _ = run_single_prompt(pipe2, PROMPTS[0], 8)
    del pipe2

    out = {
        "device": device,
        "pipeline_config": scrub(used_cfg),
        "cold_load_s": cold_load_s,
        "warm_load_s": warm_load_s,
        "tokens_per_prompt": tokens,
        "prompts_measured": len(PROMPTS),
        "ttft_ms": summarize_ms(ttfts),
        "itl_ms": summarize_ms(all_itl),
        "steady_decode_tok_s_mean": float(statistics.mean(steady_rates)) if steady_rates else None,
        "ov_tpot_ms_mean": float(statistics.mean(ov_tpots)) if ov_tpots else None,
        "ov_throughput_tok_s_mean": float(statistics.mean(ov_throughputs)) if ov_throughputs else None,
        "draft_bursts": bursts,
        "prompts": runs,
    }
    cold_str = f"{out['cold_load_s']:.2f}s"
    warm_str = f"{out['warm_load_s']:.2f}s"
    ttft_str = f"{out['ttft_ms']['p50']:.1f}ms" if out["ttft_ms"]["p50"] is not None else "n/a"
    p50_str = f"{out['itl_ms']['p50']:.2f}ms" if out["itl_ms"]["p50"] is not None else "n/a"
    p99_str = f"{out['itl_ms']['p99']:.2f}ms" if out["itl_ms"]["p99"] is not None else "n/a"
    rate_str = f"{out['steady_decode_tok_s_mean']:.1f} tok/s" if out["steady_decode_tok_s_mean"] is not None else "n/a"
    log(f"[{device}] cold={cold_str} warm={warm_str} TTFT_p50={ttft_str} ITL_p50={p50_str} ITL_p99={p99_str} steady={rate_str}")
    return out


def concurrent_worker_proc(args) -> int:
    model_dir = Path(args.worker_model_dir)
    dev = args.worker_device
    cache_dir = Path(args.worker_cache_dir)
    go_file = Path(args.worker_go_file)
    ready_file = Path(args.worker_ready_file)
    out_file = Path(args.worker_out_file)
    pipe, load_s, _ = make_pipeline(model_dir, dev, cache_dir, args.npu_max_prompt, args.npu_min_resp, args.npu_turbo)
    _ = run_single_prompt(pipe, PROMPTS[0], 16)
    ready_file.write_text("ready\n")
    while not go_file.exists():
        time.sleep(0.005)
    t_wall0 = time.perf_counter()
    runs = []
    all_itl: list[float] = []
    rates = []
    for rep in range(args.concurrent_reps):
        r = run_single_prompt(pipe, PROMPTS[rep % len(PROMPTS)], args.tokens)
        all_itl.extend(r["itl_ms"])
        if r["steady_decode_tok_s"] is not None:
            rates.append(r["steady_decode_tok_s"])
        runs.append({"rep": rep, "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                     "steady_decode_tok_s": r["steady_decode_tok_s"], "ov_perf_metrics": r["ov_perf_metrics"]})
    wall_s = time.perf_counter() - t_wall0
    out_file.write_text(json.dumps({
        "device": dev, "load_s": load_s, "wall_s": wall_s,
        "itl_ms": summarize_ms(all_itl),
        "steady_decode_tok_s_mean": float(statistics.mean(rates)) if rates else None,
        "runs": runs,
    }, indent=1))
    return 0


def test_inprocess_concurrency(model_dir: Path, tokens: int, reps: int, npu_max_prompt: int, npu_min_resp: int,
                               npu_turbo: bool = False) -> dict:
    log("[concurrency:in-process] loading NPU and GPU pipelines in same process ...")
    c_npu = run_dir("ov_cache") / "shared_npu"
    c_gpu = run_dir("ov_cache") / "shared_gpu"
    c_npu.mkdir(parents=True, exist_ok=True)
    c_gpu.mkdir(parents=True, exist_ok=True)
    try:
        p_npu, _, _ = make_pipeline(model_dir, "NPU", c_npu, npu_max_prompt, npu_min_resp, npu_turbo)
        p_gpu, _, _ = make_pipeline(model_dir, "GPU", c_gpu, npu_max_prompt, npu_min_resp, False)
        _ = run_single_prompt(p_npu, PROMPTS[0], 16)
        _ = run_single_prompt(p_gpu, PROMPTS[0], 16)
    except Exception as e:
        return {"supported": False, "error": str(e)}

    barrier = threading.Barrier(2)
    results: dict[str, dict] = {}

    def work(dev: str, pipe: ov_genai.LLMPipeline):
        barrier.wait(timeout=30)
        t0 = time.perf_counter()
        itls: list[float] = []
        rates: list[float] = []
        runs = []
        for rep in range(reps):
            # Same timing method as the solo runs (streamer timestamps), so retention ratios compare
            # like with like. The per-token callback holds the GIL for microseconds only.
            r = run_single_prompt(pipe, PROMPTS[rep % len(PROMPTS)], tokens)
            itls.extend(r["itl_ms"])
            if r["steady_decode_tok_s"] is not None:
                rates.append(r["steady_decode_tok_s"])
            runs.append({"rep": rep, "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                         "steady_decode_tok_s": r["steady_decode_tok_s"], "ov_perf_metrics": r["ov_perf_metrics"]})
        results[dev] = {
            "wall_s": time.perf_counter() - t0,
            "itl_ms": summarize_ms(itls),
            "steady_decode_tok_s_mean": float(statistics.mean(rates)) if rates else None,
            "runs": runs,
        }

    t1 = threading.Thread(target=work, args=("NPU", p_npu))
    t2 = threading.Thread(target=work, args=("GPU", p_gpu))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    del p_npu, p_gpu
    return {"supported": True, "reps": reps, "tokens": tokens, "results": results}


def test_multiprocess_concurrency(model_dir: Path, tokens: int, reps: int, npu_max_prompt: int, npu_min_resp: int,
                                  npu_turbo: bool = False) -> dict:
    log("[concurrency:multi-process] launching synchronized NPU and GPU worker processes ...")
    with tempfile.TemporaryDirectory(dir=str(run_dir())) as td:
        tmp = Path(td)
        go_file = tmp / "go.flag"
        procs = {}
        outs = {}
        readies = {}
        err_logs = {}
        for dev in ("NPU", "GPU"):
            cdir = run_dir("ov_cache") / f"shared_{dev.lower()}"
            cdir.mkdir(parents=True, exist_ok=True)
            rf = tmp / f"{dev}.ready"
            of = tmp / f"{dev}.json"
            ef = tmp / f"{dev}.stderr.log"
            readies[dev] = rf
            outs[dev] = of
            err_logs[dev] = ef
            cmd = [
                sys.executable, "-I", str(Path(__file__).resolve()),
                "--worker-device", dev,
                "--worker-model-dir", str(model_dir),
                "--worker-cache-dir", str(cdir),
                "--worker-ready-file", str(rf),
                "--worker-go-file", str(go_file),
                "--worker-out-file", str(of),
                "--tokens", str(tokens),
                "--concurrent-reps", str(reps),
                "--npu-max-prompt", str(npu_max_prompt),
                "--npu-min-resp", str(npu_min_resp),
            ] + (["--npu-turbo"] if npu_turbo and dev == "NPU" else [])
            with open(ef, "w") as ferr:
                procs[dev] = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=ferr, text=True)

        t_wait0 = time.perf_counter()
        while not all(r.exists() for r in readies.values()):
            if any(p.poll() is not None for p in procs.values()):
                break
            if time.perf_counter() - t_wait0 > 180:
                break
            time.sleep(0.05)

        if not all(r.exists() for r in readies.values()):
            errs = {}
            for dev, p in procs.items():
                if p.poll() is None:
                    p.kill()
                p.wait(timeout=10)
                errs[dev] = err_logs[dev].read_text()[-500:] if err_logs[dev].exists() else ""
            return {"supported": False, "error": "worker failed to become ready", "stderr": errs}

        go_file.write_text("go\n")
        res = {}
        for dev, p in procs.items():
            try:
                p.wait(timeout=420)
            except subprocess.TimeoutExpired:
                for q in procs.values():
                    if q.poll() is None:
                        q.kill()
                return {"supported": False, "error": f"{dev} worker timed out"}
            se = err_logs[dev].read_text()[-500:] if err_logs[dev].exists() else ""
            if p.returncode != 0 or not outs[dev].exists():
                return {"supported": False, "error": f"{dev} worker exited {p.returncode}: {se}"}
            res[dev] = json.loads(outs[dev].read_text())
        return {"supported": True, "reps": reps, "tokens": tokens, "results": res}


def retention_ratios(solo: dict, conc: dict) -> dict:
    out = {}
    if not conc.get("supported"):
        return out
    for dev in ("NPU", "GPU"):
        if dev not in solo or dev not in conc.get("results", {}):
            continue
        s_rate = solo[dev].get("steady_decode_tok_s_mean")
        c_rate = conc["results"][dev].get("steady_decode_tok_s_mean")
        s_p99 = solo[dev].get("itl_ms", {}).get("p99")
        c_p99 = conc["results"][dev].get("itl_ms", {}).get("p99")
        out[dev] = {
            "solo_tok_s": s_rate,
            "concurrent_tok_s": c_rate,
            "throughput_retention_ratio": (c_rate / s_rate) if (s_rate and c_rate) else None,
            "solo_p99_ms": s_p99,
            "concurrent_p99_ms": c_p99,
            "p99_inflation_ratio": (c_p99 / s_p99) if (s_p99 and c_p99) else None,
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--devices", default="NPU,GPU,CPU")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--burst-trials", type=int, default=8)
    ap.add_argument("--concurrent-reps", type=int, default=3)
    ap.add_argument("--npu-max-prompt", type=int, default=512)
    ap.add_argument("--npu-min-resp", type=int, default=256)
    ap.add_argument("--npu-turbo", action="store_true", help="enable NPU_TURBO=YES and PERFORMANCE_HINT=LATENCY on NPU")
    ap.add_argument("--tag", default=None)
    # Internal worker mode for synchronized multi-process NPU+iGPU concurrency test
    ap.add_argument("--worker-device", default=None)
    ap.add_argument("--worker-model-dir", default=None)
    ap.add_argument("--worker-cache-dir", default=None)
    ap.add_argument("--worker-ready-file", default=None)
    ap.add_argument("--worker-go-file", default=None)
    ap.add_argument("--worker-out-file", default=None)
    args = ap.parse_args(argv)

    if args.worker_device:
        return concurrent_worker_proc(args)

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"OpenVINO IR model directory not found: {model_dir}")

    core = ov.Core()
    avail = list(core.available_devices)
    dev_meta = {}
    for d in avail:
        try:
            full_name = core.get_property(d, "FULL_DEVICE_NAME")
        except Exception:
            full_name = d
        vers = {k: {"build": v.build_number, "desc": v.description} for k, v in core.get_versions(d).items()}
        dev_meta[d] = {"full_name": full_name, "versions": vers}

    fetch_info = {}
    sf = model_dir / "splice_fetch.json"
    if sf.exists():
        fetch_info = json.loads(sf.read_text())

    req_devs = [d.strip() for d in args.devices.split(",") if d.strip()]
    solo = {}
    for dev in req_devs:
        if dev not in avail:
            solo[dev] = {"skipped": f"device {dev} not in available_devices {avail}"}
            continue
        solo[dev] = benchmark_device(model_dir, dev, args.tokens, args.npu_max_prompt, args.npu_min_resp,
                                     args.burst_trials, args.npu_turbo)

    inproc = {}
    multiproc = {}
    if args.concurrent_reps > 0 and "NPU" in req_devs and "GPU" in req_devs and "NPU" in avail and "GPU" in avail:
        inproc = test_inprocess_concurrency(model_dir, args.tokens, args.concurrent_reps, args.npu_max_prompt, args.npu_min_resp, args.npu_turbo)
        inproc["retention"] = retention_ratios(solo, inproc)
        multiproc = test_multiprocess_concurrency(model_dir, args.tokens, args.concurrent_reps, args.npu_max_prompt, args.npu_min_resp, args.npu_turbo)
        multiproc["retention"] = retention_ratios(solo, multiproc)

    payload = {
        "status": "ok" if "NPU" in solo and "itl_ms" in solo["NPU"] else "partial",
        "model": {
            "repo_id": fetch_info.get("repo_id", model_dir.name),
            "revision": fetch_info.get("revision"),
            "bytes_on_disk": fetch_info.get("bytes_on_disk") or dir_bytes(model_dir),
            "weight_compression": inspect_ov_xml(model_dir),
            "local_dir": str(model_dir),
        },
        "openvino_runtime": {
            "openvino": ov.__version__,
            "openvino_genai": getattr(ov_genai, "__version__", ov.__version__),
            "available_devices": avail,
            "devices": dev_meta,
        },
        "solo": solo,
        "concurrency": {
            "in_process": inproc,
            "multi_process": multiproc,
        },
        "run": {"peak_rss_bytes": peak_rss_bytes()},
    }
    out = write_summary("phase0_npu_draft", payload, sources=[Path(__file__), ROOT / "profiling" / "splice_common.py"],
                        tag=args.tag)
    log(f"NPU draft summary -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
