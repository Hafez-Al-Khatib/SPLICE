#!/usr/bin/env python3
"""Phase 1 figures from a results/raw/phase1_moe_locality_*.json file (newest non-dry-run by default).

  docs/figures/phase1_<tag>_caches.{png,svg}     Tier-1 hit rate vs. capacity: static (held-out) / LRU / LFU / OPT
  docs/figures/phase1_<tag>_dedup.{png,svg}      unique experts per layer vs. K: observed vs. chance baselines
  docs/figures/phase1_<tag>_lookahead.{png,svg}  recall of the experts of layer l+d predicted at layer l
  docs/figures/phase1_stage1_{lift,frontier}.{png,svg}  cross-model Stage-1 results with --stage1

Same styling rules as plot_phase2.py (validated categorical slots in fixed order, one axis per panel,
legend always present, markers as secondary encoding; numbers also in docs/EXPERIMENTS_LOG.md).
Usage: python -I paper/scripts/plot_phase1.py [path/to/phase1.json] [--tag NAME]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _results import candidates, latest  # noqa: E402
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = ["o", "s", "D", "^", "v"]


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_title(title, color=INK, fontsize=10, loc="left")


def line(ax, x, y, i, label):
    ax.plot(x, y, color=SERIES[i], linewidth=2, marker=MARKERS[i], markersize=6.5, markerfacecolor=SERIES[i],
            markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3, solid_capstyle="round")


def save(fig, name, rect=None):
    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", facecolor=SURFACE)
    plt.close(fig)


def plot_stage1() -> int:
    gate = {}
    staging = {}
    for _, _, result in candidates(str(ROOT / "results/raw/stage1_gate_*.json")):
        gate.update(result["models"])
    for _, _, result in candidates(str(ROOT / "results/raw/stage1_staging_*.json")):
        staging[result["model"]] = result["capacities"]["k3"]
    if not gate or gate.keys() != staging.keys():
        print("Stage-1 figures need matching Gate-1 and staging summaries", file=sys.stderr)
        return 1

    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    caps = [1, 2, 3, 4]
    for i, (name, data) in enumerate(sorted(gate.items())):
        rows = data["by_C_over_k"]
        lifts = [rows[f"C{c}k"].get("lru_lift_over_uniform") for c in caps]
        line(ax, caps, lifts, i, name.split("/")[-1])
    ax.set_xticks(caps)
    style(ax, "Tier-1 slots per routed expert (C/k)", "LRU lift over uniform", "Gate-1 locality across models")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save(fig, "phase1_stage1_lift")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    metrics = ("demand_misses_per_token", "fetches_per_token")
    widths = sorted({m for r in staging.values() for m in r["prefetch_widths"]})
    for i, (name, row) in enumerate(sorted(staging.items())):
        ms = row["prefetch_widths"]
        for ax, key in zip(axes, metrics):
            change = [100 * (row[f"mru_prefetch_d1_m{m}"][key] / row["lru"][key] - 1) for m in ms]
            line(ax, ms, change, i, name.split("/")[-1])
    for ax, title in zip(axes, ("Demand misses", "Total fetches")):
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(widths)
        style(ax, "Prefetch width (m)", "Change vs. LRU (%)", f"{title}: C=3k, MRU, d=1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK, loc="lower center", ncol=3)
    save(fig, "phase1_stage1_frontier", rect=(0, 0.13, 1, 1))
    print(f"Stage-1 figures for {len(gate)} models -> docs/figures/phase1_stage1_*.{{png,svg}}")
    return 0


def main(argv: list[str]) -> int:
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
    if argv == ["--stage1"]:
        return plot_stage1()
    tag = None
    if "--tag" in argv:
        i = argv.index("--tag")
        tag = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if argv:
        path = Path(argv[0])
    else:
        pick = latest(str(ROOT / "results/raw/phase1_moe_locality_*.json"), exclude=("dryrun",))
        if not pick:
            print("no non-dry-run phase1 results", file=sys.stderr)
            return 1
        path = pick[0]
    d = json.loads(path.read_text())
    res = d["results"]
    name = d["model"]["name"]
    tag = tag or name.split(":")[0].replace("/", "_")
    E = d["model"].get("shape", {}).get("num_experts") or res.get("skew", {}).get("all_eval", {}).get("per_layer", [{}])
    caps = [10, 20, 30]

    # 1) caches
    fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    c = res["caches"]["all_eval"]
    st = res["static_hotset"]["all_eval"]
    line(ax, caps, [st[f"cap{x}"]["hit_rate"] for x in caps], 0, "Static hot set (calibrated, held-out)")
    line(ax, caps, [c[f"cap{x}"]["lru"] for x in caps], 1, "LRU (online)")
    line(ax, caps, [c[f"cap{x}"]["lfu"] for x in caps], 2, "LFU (online)")
    line(ax, caps, [c[f"cap{x}"]["opt"] for x in caps], 3, "Belady OPT (upper bound)")
    ax.plot(caps, [x / 100 for x in caps], color=AXIS, linewidth=1, zorder=1)
    ax.text(30, 0.31, "uniform routing", color=MUTED, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(caps)
    ax.set_xticklabels([f"{x}%" for x in caps])
    ax.set_ylim(0, 1)
    style(ax, "Tier-1 capacity (share of routed experts per layer)", "Expert hit rate", f"{name}: Tier-1 cache hit rate")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save(fig, f"phase1_{tag}_caches")

    # 2) dedup
    fig, ax = plt.subplots(figsize=(6.6, 3.9), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    dd = res["dedup"]["all_eval"]
    Ks = sorted(int(k[1:]) for k in dd)
    k_top = dd["K1"]["unique_experts_per_layer"]
    line(ax, Ks, [K * k_top for K in Ks], 0, "No dedup (K x k reads)")
    line(ax, Ks, [dd[f"K{K}"]["baseline_uniform_unique"] for K in Ks], 1, "Uniform random routing")
    line(ax, Ks, [dd[f"K{K}"]["baseline_independent_marginal_unique"] for K in Ks], 2, "Independent tokens, real popularity")
    line(ax, Ks, [dd[f"K{K}"]["unique_experts_per_layer"] for K in Ks], 3, "Observed (consecutive tokens)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(k) for k in Ks])
    ax.set_ylim(bottom=0)
    style(ax, "Speculative window K (tokens verified together)", "Unique experts per layer per window",
          f"{name}: expert reads per K-token window")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    save(fig, f"phase1_{tag}_dedup")

    # 3) lookahead
    preds = res["markov"]["predictors"]
    m_k = min(int(k.split("_m")[1]) for k in preds)
    ds = sorted({int(k.split("_")[0][1:]) for k in preds})
    fig, ax = plt.subplots(figsize=(6.6, 3.9), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    get = lambda key, f: [preds.get(f"d{d}_m{m_k}", {}).get(key) for d in ds]  # noqa: E731
    if all(v is not None for v in get("router_recall", None)):
        line(ax, ds, get("router_recall", None), 0, "Router lookahead (model's own gate, applied early)")
    line(ax, ds, get("markov_recall", None), 1, "Markov table P(E_l+d | E_l)")
    line(ax, ds, get("freq_recall", None), 2, "Popularity prior (no context)")
    line(ax, ds, get("random_recall", None), 3, "Random")
    ax.set_xticks(ds)
    ax.set_xticklabels([f"d = {d}" for d in ds])
    ax.set_ylim(0, 1)
    style(ax, "Prediction distance (layers ahead)", f"Recall of the true top-{m_k} experts",
          f"{name}: predicting the experts {ds[0]}–{ds[-1]} layers ahead (budget = k)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    save(fig, f"phase1_{tag}_lookahead")
    print(f"figures for {name} from {path.name} -> docs/figures/phase1_{tag}_*.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
