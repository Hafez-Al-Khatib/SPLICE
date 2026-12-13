#!/usr/bin/env python3
"""I/O-bound decode ceilings from *measured* NVMe miss-round latency (paper motivation table).

Reads the newest results/raw/phase2_nvme_usm_*.json, fits round_latency(M experts, B bytes)
= a + M*B/BW on the packed-layout miss rounds, and evaluates, per model and Tier-1 hit rate h:
  misses/layer M = (1-h) * k            (single-token decode, K = 1)
  serial  tok/s  = 1 / (L * round(M))   (each layer waits for its misses, no overlap)
  overlap tok/s  = BW / (L * M * B)     (perfect prefetch: only bandwidth matters)
Expert bytes are Tier-2 IQ2_XXS (2.0625 bpw, 4 KiB-aligned). K-token speculative batching changes M
and the rounds per token and requires the Phase-1 traces (profile_moe_locality.py -> spec_batch).

Outputs paper/tables/io_budget.md and .tex, plus results/raw/analysis_io_budget_<utc>.json.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _results import candidates, latest  # noqa: E402
sys.path.insert(0, str(ROOT / "profiling"))
from splice_common import write_summary  # noqa: E402

MODELS = {  # name: (hidden, expert_inter, k, moe_layers, experts)
    "Qwen1.5-MoE-A2.7B": (2048, 1408, 4, 24, 60),
    "DeepSeek-V2-Lite": (2048, 1408, 6, 26, 64),
    "Qwen3-30B-A3B": (2048, 768, 8, 48, 128),
    "Gemma-4-26B-A4B": (2816, 704, 8, 30, 128),
    "Granite-3.1-1B-A400M": (1024, 512, 8, 24, 32),
}
HIT = (0.0, 0.3, 0.5, 0.7, 0.9)


def iq2_bytes(h, i):
    raw = 3 * h * i * 2.0625 / 8
    return int(math.ceil(raw / 4096) * 4096)


def select_profiles(pattern):
    profiles = {}
    for _, path, profile in candidates(pattern, exclude=("dry", "rawtext")):
        if profile.get("status", "").startswith("dry") or "results" not in profile:
            continue
        results = profile["results"]
        expert_bytes = results.get("expert_bytes_4k_aligned", {}).get("int2_iq2xxs")
        if not expert_bytes:
            continue
        args = profile.get("args", {})
        smoke = (args.get("max_batches") is not None
                 or args.get("calib_tokens", 16384) < 16384
                 or args.get("eval_tokens", 8192) < 8192)
        name = profile["model"]["name"]
        if name not in profiles or smoke <= profiles[name][0]:
            profiles[name] = (smoke, path, results, expert_bytes)
    return profiles


def main() -> int:
    pick = latest(str(ROOT / "results/raw/phase2_nvme_usm_*.json"))
    if not pick:
        print("no phase2 results", file=sys.stderr)
        return 1
    files = [str(pick[0])]
    d = pick[1]
    rows = [r for r in d["bench"]["miss_rounds"] if r["layout"].startswith("packed")]
    xs = [r["M"] * r["expert_bytes"] for r in rows]
    ys = [r["round_latency_us"]["p50"] * 1e-6 for r in rows]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - slope * mx
    bw = 1 / slope
    fit = {"intercept_s": a, "effective_GBps": bw / 1e9, "source": Path(files[-1]).name, "points": n}

    def round_s(m, b):
        return 0.0 if m <= 0 else a + m * b / bw

    table = {}
    for name, (h, i, k, L, E) in MODELS.items():
        b = iq2_bytes(h, i)
        table[name] = {"expert_bytes_iq2": b, "k": k, "moe_layers": L, "experts": E, "rows": []}
        for hit in HIT:
            m = (1 - hit) * k
            serial = 1 / (L * round_s(m, b)) if m > 0 else float("inf")
            overlap = bw / (L * m * b) if m > 0 else float("inf")
            table[name]["rows"].append({"hit_rate": hit, "misses_per_layer": m,
                                        "MB_per_token": L * m * b / 1e6, "serial_tok_s": serial, "overlap_tok_s": overlap})
    md = ["| Model | IQ2 expert | Tier-1 hit rate | misses/layer | MB/token | tok/s (serial I/O) | tok/s (perfect overlap) |",
          "|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r"Model & Expert (MB) & Hit & Miss/layer & MB/token & tok/s serial & tok/s overlap \\", r"\midrule"]
    for name, t in table.items():
        for r in t["rows"]:
            if r["hit_rate"] == 0.9 and r["misses_per_layer"] == 0:
                continue
            md.append(f"| {name} | {t['expert_bytes_iq2']/1e6:.2f} MB | {r['hit_rate']:.0%} | {r['misses_per_layer']:.1f} | "
                      f"{r['MB_per_token']:.0f} | {r['serial_tok_s']:.1f} | {r['overlap_tok_s']:.1f} |")
            tex.append(f"{name} & {t['expert_bytes_iq2']/1e6:.2f} & {r['hit_rate']:.1f} & {r['misses_per_layer']:.1f} & "
                       f"{r['MB_per_token']:.0f} & {r['serial_tok_s']:.1f} & {r['overlap_tok_s']:.1f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    head = (f"Fitted from measured miss rounds ({fit['source']}): round latency = {fit['intercept_s']*1e3:.2f} ms + "
            f"M*B / {fit['effective_GBps']:.2f} GB/s. Single-token decode (K=1), Tier-2 IQ2_XXS experts, NVMe I/O only "
            f"(no compute, no Tier-0 work).\n\n")

    # Measured-trace version: Phase-1 spec_batch (rounds/token, misses/round per capacity and K) x Phase-2 fit
    traced = {}
    md2 = []
    for name, (_, f, res, b) in select_profiles(str(ROOT / "results/raw/phase1_moe_locality_*.json")).items():
        rows = []
        for key, v in sorted(res["spec_batch"].items(), key=lambda kv: (kv[1]["capacity_fraction"], kv[1]["K"])):
            m, r = v["misses_per_round"], v["io_rounds_per_token"]
            t_tok = r * round_s(m, b)
            rows.append({"capacity": v["capacity_fraction"], "K": v["K"], "fetches_per_token": v["fetches_per_token"],
                         "rounds_per_token": r, "misses_per_round": m,
                         "io_s_per_token_serial": t_tok, "serial_tok_s": (1 / t_tok) if t_tok else float("inf"),
                         "overlap_tok_s": bw / (v["fetches_per_token"] * b) if v["fetches_per_token"] else float("inf")})
        traced[name] = {"source": Path(f).name, "expert_bytes_iq2": b, "rows": rows}
        md2 += [f"\n**{name}** (trace `{Path(f).name}`; IQ2 expert {b/1e6:.2f} MB; all accepted, i.e. upper bound for K>1)\n",
                "| Tier-1 capacity | K | expert fetches/token | I/O rounds/token | misses/round | tok/s serial I/O | tok/s perfect overlap |",
                "|---|---|---|---|---|---|---|"]
        md2 += [f"| {r['capacity']:.0%} | {r['K']} | {r['fetches_per_token']:.1f} | {r['rounds_per_token']:.2f} | "
                f"{r['misses_per_round']:.2f} | {r['serial_tok_s']:.1f} | {r['overlap_tok_s']:.1f} |" for r in rows]
    out_dir = ROOT / "paper" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    body = head + "\n".join(md) + "\n"
    if md2:
        body += ("\n## From measured routing traces (Phase 1) x measured NVMe rounds (Phase 2)\n"
                 "K-token windows assume every draft token is accepted; divide by expected accepted tokens per "
                 "step for a real speculative decoder.\n" + "\n".join(md2) + "\n")
    (out_dir / "io_budget.md").write_text(body)
    (out_dir / "io_budget.tex").write_text("% generated by paper/scripts/io_budget_model.py\n" + "\n".join(tex) + "\n")
    out = write_summary("analysis_io_budget", {"status": "ok", "fit": fit, "table": table, "traced": traced},
                        sources=[Path(__file__)])
    print(body)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
