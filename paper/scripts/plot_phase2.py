#!/usr/bin/env python3
"""Phase 2 figures from results/raw/phase2_nvme_usm_*.json (newest file).

  docs/figures/phase2_nvme_qd.{png,svg}       throughput and p50 latency vs. queue depth
  docs/figures/phase2_miss_rounds.{png,svg}   latency to fetch M experts per round: packed vs. real GGUF layout

Styling follows the project data-viz method: categorical slots in fixed order (validated with the
palette validator, light mode), 2 px lines, markers with a surface ring, hairline solid grid, one
y-axis per panel (two measures -> two panels), legend always present, distinct marker shapes as the
secondary encoding (three light slots are below 3:1 contrast), and the numbers in tables
(docs/EXPERIMENTS_LOG.md).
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
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated: adjacent CVD dE 9.1, normal 19.6
MARKERS = ["o", "s", "D", "^", "v"]


def style(ax, xlabel, ylabel):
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


def line(ax, x, y, i, label):
    ax.plot(x, y, color=SERIES[i], linewidth=2, solid_capstyle="round", solid_joinstyle="round",
            marker=MARKERS[i], markersize=6.5, markerfacecolor=SERIES[i], markeredgecolor=SURFACE,
            markeredgewidth=1.5, label=label, zorder=3)


def legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, labelcolor=INK, **kw)
    return leg


def main() -> int:
    if len(sys.argv) > 1:  # explicit file, e.g. a bare-metal Linux phase2_linux_iouring_functional_linux_native_*.json
        d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["bench"]
    else:
        pick = latest(str(ROOT / "results/raw/phase2_nvme_usm_*.json"))
        if not pick:
            print("no phase2 results", file=sys.stderr)
            return 1
        d = pick[1]["bench"]
    backends = {r.get("backend") for r in d["stream"]}
    backend = "ioring" if "ioring" in backends else "io_uring"   # Windows sweep, else Linux
    dest = "usm_shared" if any(r.get("dest") == "usm_shared" for r in d["stream"]) else "host"
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    # Figure 1: throughput and latency vs QD (ioring -> usm_shared, random 4 KiB-aligned offsets)
    blocks = [(2097152, "2 MiB"), (2232320, "2.13 MiB (IQ2 expert)"), (4194304, "4 MiB"),
              (4866048, "4.64 MiB (Q4_K expert)"), (8388608, "8 MiB")]
    rows = [r for r in d["stream"] if r.get("backend") == backend and r.get("dest") == dest and r.get("pattern") == "rand"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for i, (b, name) in enumerate(blocks):
        rr = sorted([r for r in rows if r["block_bytes"] == b], key=lambda r: r["qd"])
        line(a1, [r["qd"] for r in rr], [r["GBps"] for r in rr], i, name)
        line(a2, [r["qd"] for r in rr], [r["latency_us"]["p50"] / 1e3 for r in rr], i, name)
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    style(a1, "Queue depth (outstanding reads)", "Throughput (GB/s)")
    style(a2, "Queue depth (outstanding reads)", "p50 latency per read (ms)")
    a1.set_ylim(0, 6)
    a1.axhline(5.15, color=AXIS, linewidth=1, zorder=1)
    a1.text(32, 4.72, "SN740 2 TB rated read: 5.15 GB/s", color=MUTED, fontsize=8, ha="right")
    a2.set_yscale("log")
    a2.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    a2.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    a2.minorticks_off()
    a1.set_title("NVMe → zeMemAllocShared, random reads (Windows IoRing)", color=INK, fontsize=10, loc="left")
    a2.set_title("Latency grows linearly with queue depth beyond saturation", color=INK, fontsize=10, loc="left")
    legend(a2, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"phase2_nvme_qd.{ext}", facecolor=SURFACE)
    plt.close(fig)

    # Figure 2: miss rounds — latency to fetch M experts submitted together
    lay = [("packed_4k_aligned_2232320", "Packed blob, 2.23 MB (Qwen/DeepSeek IQ2 expert)"),
           ("packed_4k_aligned_4336640", "Packed blob, 4.34 MB (Gemma-4 expert size)"),
           ("real_checkpoint_layout", "Gemma-4 GGUF as shipped: 2 unaligned extents, 4.34 MB")]
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for i, (key, name) in enumerate(lay):
        rr = sorted([r for r in d["miss_rounds"] if r["layout"] == key], key=lambda r: r["M"])
        if rr:
            line(ax, [r["M"] for r in rr], [r["round_latency_us"]["p50"] / 1e3 for r in rr], i, name)
    style(ax, "Experts fetched together in one round (M)", "Round latency, p50 (ms)")
    ax.set_xticks([1, 2, 4, 8, 12, 16, 24, 32])
    ax.set_ylim(bottom=0)
    ax.set_title("Batched expert fetch from NVMe into USM (Windows IoRing, 150 rounds each)", color=INK, fontsize=10,
                 loc="left", pad=22)
    real = {r["M"]: r["round_latency_us"]["p50"] for r in d["miss_rounds"] if r["layout"] == "real_checkpoint_layout"}
    pk = {r["M"]: r["round_latency_us"]["p50"] for r in d["miss_rounds"] if r["layout"] == "packed_4k_aligned_4336640"}
    if real and pk:
        lo, hi = min(real), max(real)
        ax.text(0, 1.02, f"Shipped GGUF layout is {100 * (real[lo] / pk[lo] - 1):.0f}% slower than a packed blob at M={lo}, "
                         f"{100 * (real[hi] / pk[hi] - 1):.0f}% at M={hi}", transform=ax.transAxes, color=INK2, fontsize=9)
    legend(ax, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"phase2_miss_rounds.{ext}", facecolor=SURFACE)
    plt.close(fig)
    print(f"figures -> {out} (source {Path(files[-1]).name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
