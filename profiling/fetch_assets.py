#!/usr/bin/env python3
"""Fetch (or verify) the model checkpoints and evaluation corpora used by SPLICE Phase 1.

Design rules (see START_HERE.md):
  * Only safetensors weights + JSON/tokenizer files are fetched. Pickle checkpoints (*.bin, *.pt)
    and repository Python code (*.py, i.e. ``trust_remote_code``) are never downloaded.
  * Weights land in the standard Hugging Face cache (outside the repo; never committed).
  * The exact repository revision (commit SHA) of every asset is written to a compact JSON
    manifest so profiling results can be tied to immutable inputs (artifact evaluation).

Usage:
  python -I profiling/fetch_assets.py --list
  python -I profiling/fetch_assets.py --models granite-1b-a400m qwen1.5-moe-a2.7b --datasets all
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Short name -> Hugging Face repo id. NOTE: "Qwen/Qwen2.5-MoE-A2.7B" does not exist on the Hub
# (HTTP 404, checked 2026-11-27); the 2.7B-active Qwen MoE is Qwen/Qwen1.5-MoE-A2.7B.
MODELS = {
    "granite-1b-a400m": "ibm-granite/granite-3.1-1b-a400m-base",   # 1.3B total / 0.4B active, 32 experts top-8
    "olmoe-1b-7b": "allenai/OLMoE-1B-7B-0924",                       # 6.9B total / 1.3B active, 64 experts top-8
    "qwen1.5-moe-a2.7b": "Qwen/Qwen1.5-MoE-A2.7B",                   # 14.3B total / 2.7B active, 60 experts top-4 + shared
    "deepseek-v2-lite": "deepseek-ai/DeepSeek-V2-Lite",              # 15.7B total / 2.4B active, 64 experts top-6 + 2 shared
    "qwen3-30b-a3b": "Qwen/Qwen3-30B-A3B",                           # 30.5B total / 3.3B active, 128 experts top-8
    # Dense draft-model candidates (same BPE vocabulary family as Qwen1.5-MoE).
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
}

MODEL_ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "tokenizer*"]
MODEL_DENY = ["*.py", "*.bin", "*.pt", "*.pth", "*.gguf", "*.onnx", "*.msgpack", "*.h5", "original/*"]

# Short name -> (dataset repo id, file inside the repo). Small parquet files only.
DATASETS = {
    "wikitext2": ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet"),
    "wikitext2_train": ("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet"),  # calibration split
    "gsm8k": ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
}


def _scrub_home(obj):
    """results/raw is published: never record the user's home directory."""
    home = str(Path.home())
    if isinstance(obj, str):
        return obj.replace(home, "~").replace(home.replace("\\", "/"), "~")
    if isinstance(obj, dict):
        return {k: _scrub_home(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_home(v) for v in obj]
    return obj


def dataset_path(short: str) -> Path:
    """Local path of a dataset file: cached snapshot if present (no network), else download."""
    repo, fname = DATASETS[short]
    from huggingface_hub.constants import HF_HUB_CACHE
    snaps = sorted((Path(HF_HUB_CACHE) / ("datasets--" + repo.replace("/", "--")) / "snapshots").glob(f"*/{fname}"))
    if snaps:
        return snaps[-1]
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset"))


def _log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _dir_bytes(paths) -> int:
    tot = 0
    for p in paths:
        if p.exists():
            for f in p.rglob("*"):
                try:
                    if f.is_file():
                        tot += f.stat().st_size
                except OSError:
                    pass
    return tot


def _download_with_watchdog(repo_id: str, revision: str, max_workers: int, stall_timeout: float) -> bool:
    """Run snapshot_download in a child process; kill it if the cache stops growing (hung transfer)."""
    import subprocess
    from huggingface_hub.constants import HF_HUB_CACHE
    code = ("import sys; from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={repo_id!r}, revision={revision!r}, allow_patterns={MODEL_ALLOW!r}, "
            f"ignore_patterns={MODEL_DENY!r}, max_workers={max_workers})")
    watch = [Path(HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--")), Path(HF_HUB_CACHE).parent / "xet"]
    proc = subprocess.Popen([sys.executable, "-I", "-c", code])
    last, last_change = _dir_bytes(watch), time.time()
    while proc.poll() is None:
        time.sleep(15)
        cur = _dir_bytes(watch)
        if cur != last:
            last, last_change = cur, time.time()
        elif time.time() - last_change > stall_timeout:
            _log(f"no progress for {stall_timeout:.0f}s on {repo_id}; killing download (will resume)")
            proc.kill()
            proc.wait()
            return False
    return proc.returncode == 0


def _verify_sha256(api, repo_id: str, revision: str, local: Path) -> bool:
    """Compare every downloaded *.safetensors file with the LFS sha256 published on the Hub."""
    import hashlib
    info = api.model_info(repo_id, revision=revision, files_metadata=True)
    ok = True
    for s in info.siblings:
        if not s.rfilename.endswith(".safetensors") or not s.lfs:
            continue
        h = hashlib.sha256()
        with open(local / s.rfilename, "rb") as f:
            for chunk in iter(lambda: f.read(16 << 20), b""):
                h.update(chunk)
        good = h.hexdigest() == s.lfs.sha256
        ok &= good
        _log(f"sha256 {s.rfilename}: {'OK' if good else 'MISMATCH'}")
    return ok


def describe_models(api, names):
    rows = {}
    for n in names:
        repo = MODELS[n]
        info = api.model_info(repo, files_metadata=True)
        st = [s for s in info.siblings if s.rfilename.endswith(".safetensors")]
        rows[n] = {
            "repo_id": repo,
            "revision": info.sha,
            "safetensors_files": len(st),
            "safetensors_bytes": int(sum((s.size or 0) for s in st)),
            "gated": bool(info.gated) if info.gated is not None else False,
        }
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=[], help=f"subset of: {', '.join(MODELS)}")
    ap.add_argument("--datasets", nargs="*", default=[], help=f"'all' or subset of: {', '.join(DATASETS)}")
    ap.add_argument("--list", action="store_true", help="only print sizes/revisions, download nothing")
    ap.add_argument("--manifest", default=str(REPO_ROOT / "results" / "raw" / "assets_manifest.json"))
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--stall-timeout", type=float, default=240.0, help="kill+resume a download with no progress for this many seconds")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    model_names = list(MODELS) if args.list and not args.models else args.models
    for n in model_names:
        if n not in MODELS:
            _log(f"unknown model short name: {n}")
            return 2
    ds_names = list(DATASETS) if ("all" in args.datasets or (args.list and not args.datasets)) else args.datasets

    meta = describe_models(api, model_names)
    for n, m in meta.items():
        _log(f"{n:20s} {m['repo_id']:42s} rev={m['revision'][:12]} {m['safetensors_bytes']/1e9:7.2f} GB gated={m['gated']}")
    if args.list:
        return 0

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": {}, "datasets": {}}

    for n in ds_names:
        repo, fname = DATASETS[n]
        t0 = time.time()
        info = api.dataset_info(repo)
        local = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", revision=info.sha)
        manifest["datasets"][n] = {"repo_id": repo, "file": fname, "revision": info.sha,
                                   "bytes": os.path.getsize(local), "local_path": local}
        _log(f"dataset {n}: {os.path.getsize(local)/1e6:.2f} MB in {time.time()-t0:.1f}s -> {local}")

    for n in model_names:
        m = meta[n]
        t0 = time.time()
        _log(f"downloading {n} ({m['safetensors_bytes']/1e9:.2f} GB) ...")
        local = None
        for attempt in range(1, args.retries + 1):  # snapshot_download resumes partial files
            ok = _download_with_watchdog(m["repo_id"], m["revision"], args.max_workers, args.stall_timeout)
            if ok:
                local = snapshot_download(repo_id=m["repo_id"], revision=m["revision"], allow_patterns=MODEL_ALLOW,
                                          ignore_patterns=MODEL_DENY, local_files_only=True)
                break
            _log(f"attempt {attempt}/{args.retries} for {n} failed or stalled; retrying")
            time.sleep(min(120, 10 * attempt))
        if local is None:
            _log(f"GIVING UP on {n}; continuing with remaining assets")
            continue
        dt = time.time() - t0
        m["sha256_verified"] = _verify_sha256(api, m["repo_id"], m["revision"], Path(local))
        m.update({"local_path": local, "download_seconds": round(dt, 1),
                  "download_MBps": round(m["safetensors_bytes"] / 1e6 / max(dt, 1e-6), 1)})
        manifest["models"][n] = m
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(_scrub_home(manifest), indent=2), newline="\n")
        _log(f"done {n} in {dt/60:.1f} min ({m['download_MBps']} MB/s) -> {local}")

    manifest["updated"] = _dt.datetime.now().isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(_scrub_home(manifest), indent=2), newline="\n")
    _log(f"manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
