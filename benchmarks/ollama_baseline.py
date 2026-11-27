#!/usr/bin/env python3
"""Baseline: decode throughput of an MoE GGUF served by a local Ollama (ggml/llama.cpp-family engine).

Talks only to the local Ollama HTTP API (127.0.0.1:11434). Runs a few short greedy generations,
records Ollama's own timing counters (load / prompt-eval / eval), the CPU-vs-GPU placement reported
by /api/ps, and unloads the model afterwards (keep_alive=0). Bounded: N prompts x num_predict tokens.

  python -I benchmarks/ollama_baseline.py --model gemma4:26b --num-predict 128 --prompts 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "profiling"))
from splice_common import log, write_summary  # noqa: E402

API = "http://127.0.0.1:11434"
PROMPTS = [
    "Explain in plain language how a CPU cache hierarchy reduces memory latency.",
    "Write a short Python function that checks whether a string is a palindrome, then explain it.",
    "A train travels 180 km in 2.5 hours. What is its average speed? Show the steps.",
    "Summarize the main trade-offs between SSD and HDD storage for a laptop.",
]


def call(path: str, payload: dict | None = None, timeout: float = 900) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--num-predict", type=int, default=128)
    ap.add_argument("--prompts", type=int, default=3)
    args = ap.parse_args(argv)
    version = call("/api/version")["version"]
    show = call("/api/show", {"model": args.model})
    details = show.get("details", {})
    runs, placement = [], None
    t0 = time.time()
    for i, prompt in enumerate(PROMPTS[: args.prompts]):
        r = call("/api/generate", {"model": args.model, "prompt": prompt, "stream": False, "think": False,
                                   "keep_alive": "2m",
                                   "options": {"temperature": 0, "seed": 0, "num_predict": args.num_predict}})
        ns = 1e9
        row = {"prompt_idx": i, "load_s": r.get("load_duration", 0) / ns,
               "prompt_tokens": r.get("prompt_eval_count"), "prompt_eval_s": r.get("prompt_eval_duration", 0) / ns,
               "eval_tokens": r.get("eval_count"), "eval_s": r.get("eval_duration", 0) / ns,
               "total_s": r.get("total_duration", 0) / ns}
        row["decode_tok_s"] = row["eval_tokens"] / row["eval_s"] if row["eval_s"] else None
        row["prefill_tok_s"] = row["prompt_tokens"] / row["prompt_eval_s"] if row["prompt_eval_s"] else None
        runs.append(row)
        log(f"prompt {i}: load {row['load_s']:.1f}s, prefill {row['prefill_tok_s'] or 0:.1f} tok/s, "
            f"decode {row['decode_tok_s'] or 0:.2f} tok/s ({row['eval_tokens']} tokens)")
        if placement is None:
            ps = call("/api/ps").get("models", [])
            placement = [{"name": m.get("name"), "size_bytes": m.get("size"), "size_vram_bytes": m.get("size_vram"),
                          "gpu_fraction": (m.get("size_vram", 0) / m["size"]) if m.get("size") else None,
                          "context_length": m.get("context_length")} for m in ps]
    call("/api/generate", {"model": args.model, "keep_alive": 0})  # unload
    warm = [r["decode_tok_s"] for r in runs[1:] if r["decode_tok_s"]] or [r["decode_tok_s"] for r in runs if r["decode_tok_s"]]
    payload = {"status": "ok", "engine": f"ollama {version}", "model": args.model,
               "model_details": {k: details.get(k) for k in ("family", "parameter_size", "quantization_level", "format")},
               "num_predict": args.num_predict, "decoding": "greedy (temperature 0)", "runs": runs,
               "placement_after_load": placement, "decode_tok_s_warm_mean": sum(warm) / len(warm) if warm else None,
               "wall_s": time.time() - t0}
    out = write_summary("baseline_ollama", payload, sources=[Path(__file__)], tag=args.model.replace(":", "_"))
    log(f"baseline -> {out}")
    print(json.dumps({k: payload[k] for k in ("engine", "model_details", "placement_after_load", "decode_tok_s_warm_mean")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
