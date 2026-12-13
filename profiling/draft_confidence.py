#!/usr/bin/env python3
"""Re-run the draft model over a trace's evaluation sequences and keep its per-position confidence.

The Phase-1 trace stores the target's argmax but not the input ids or the draft's predictions, so the
speculation simulator (spec_sim.py) cannot see *which* draft tokens are accepted or how confident the
draft was.  This tool rebuilds the evaluation sequences exactly as ``moe_trace.collect`` did (same
corpora, tokenizer and chunking), runs the draft, and checks that the top-1 agreement reproduces the
alpha recorded in the original summary before saving anything.

  python -I profiling/draft_confidence.py TRACE.npz --draft Qwen/Qwen2.5-0.5B [--expect-alpha 0.75408]

Output: <run_dir>/traces/<trace>_draft.npz (draft_top1, draft_p, eval_offsets, draft_model) plus a compact
``phase1_draft_confidence`` summary with the confidence-vs-acceptance calibration curve.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moe_analysis as ma  # noqa: E402
from splice_common import log, peak_rss_bytes, write_summary  # noqa: E402


def eval_positions(tr: ma.RoutingTrace) -> tuple[list[int], np.ndarray]:
    ev = [i for i, d in enumerate(tr.seq_domain) if d != "calib"]
    lens = np.array([tr.seq_offsets[i + 1] - tr.seq_offsets[i] for i in ev])
    return ev, np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)


def rebuild_eval_ids(tr: ma.RoutingTrace, tok) -> tuple[np.ndarray, np.ndarray]:
    import moe_trace
    ev, offs = eval_positions(tr)
    lens = np.diff(offs)
    if not lens.size or not (lens == lens[0]).all():
        raise ValueError("expected equal-length evaluation sequences")
    by_domain = {}
    for dom in dict.fromkeys(tr.seq_domain[i] for i in ev):
        n = sum(1 for i in ev if tr.seq_domain[i] == dom)
        seqs = moe_trace.make_sequences(tok, dom, n * int(lens[0]), int(lens[0]))
        if len(seqs) != n:
            raise ValueError(f"rebuilt {len(seqs)} sequences for {dom}, expected {n}")
        by_domain[dom] = iter(seqs)
    return np.stack([next(by_domain[tr.seq_domain[i]]) for i in ev]), offs


def calibration_curve(agree: np.ndarray, p: np.ndarray, bins=(0, .2, .4, .5, .6, .7, .8, .9, .95, 1.0001)) -> list:
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        rows.append({"p_lo": lo, "p_hi": min(hi, 1.0), "share": float(m.mean()),
                     "accept_rate": float(agree[m].mean()) if m.any() else None,
                     "mean_p": float(p[m].mean()) if m.any() else None})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--draft", required=True)
    ap.add_argument("--expect-alpha", type=float, default=None,
                    help="alpha from the original summary; abort if not reproduced to 1e-4")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)

    import moe_trace
    from transformers import AutoTokenizer
    tr = ma.RoutingTrace.load(Path(args.trace))
    if tr.target_top1 is None:
        log("ERROR: trace has no target_top1")
        return 2
    ev, _ = eval_positions(tr)
    model_dir, _ = moe_trace.resolve_model_dir(tr.model)
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids, offs = rebuild_eval_ids(tr, tok)
    d = moe_trace.draft_top1(args.draft, ids, tok, threads=args.threads)
    tgt = np.concatenate([tr.target_top1[tr.seq_offsets[i]:tr.seq_offsets[i + 1]] for i in ev])
    valid = np.ones(tgt.size, bool)
    valid[offs[1:] - 1] = False                      # last position of each sequence has no next token
    agree = (tgt == d["top1"])[valid]
    alpha = float(agree.mean())
    log(f"draft top-1 agreement alpha = {alpha:.5f} over {agree.size} positions ({d['wall_s']:.0f}s)")
    if args.expect_alpha is not None and abs(alpha - args.expect_alpha) > 1e-4:
        log(f"ERROR: alpha {alpha:.5f} does not reproduce the recorded {args.expect_alpha:.5f}; sequences differ")
        return 3
    from splice_common import run_dir
    out_npz = run_dir("traces") / (Path(args.trace).stem + "_draft.npz")
    np.savez_compressed(out_npz, draft_top1=d["top1"], draft_p=d["top1_prob"].astype(np.float16),
                        target_top1=tgt, eval_offsets=offs, draft_model=args.draft)
    log(f"draft predictions -> {out_npz}")
    p = d["top1_prob"][valid]
    write_summary("phase1_draft_confidence", {
        "status": "ok", "model": tr.model, "draft_model": args.draft, "draft_revision": d["revision"],
        "trace_file": Path(args.trace).name, "draft_file": out_npz.name, "eval_positions": int(agree.size),
        "alpha_top1_agreement": alpha, "alpha_reproduced": args.expect_alpha is not None,
        "vocab_mismatch_tokens": d["vocab_mismatch_tokens"], "draft_wall_s": d["wall_s"],
        "confidence_mean": float(p.mean()),
        "accept_rate_by_confidence": calibration_curve(agree, p),
        "memory": {"peak_rss_bytes": peak_rss_bytes()},
    }, sources=[Path(__file__), HERE / "moe_trace.py", HERE / "moe_analysis.py"],
                  tag=tr.model.replace("/", "_") + (f"_{args.tag}" if args.tag else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
