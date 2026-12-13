#!/usr/bin/env python3
"""Measure actual rejected proposals after true prefixes, using a packed causal mask."""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moe_analysis as ma  # noqa: E402
import moe_trace  # noqa: E402
from draft_confidence import rebuild_eval_ids  # noqa: E402
from splice_common import log, peak_rss_bytes, run_dir, write_summary  # noqa: E402


def routing_filename(trace: Path, draft_model: str | None) -> str:
    if draft_model is None:
        return f"{trace.stem}_rejected.npz"
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", draft_model).strip("._-")[:64] or "draft"
    digest = hashlib.sha256(draft_model.encode("utf-8")).hexdigest()[:16]
    return f"{trace.stem}_rejected_{label}_{digest}.npz"


def pack_proposals(seq, prefix_ends, proposals):
    n = len(seq)
    branches = len(prefix_ends)
    ids = torch.as_tensor(np.concatenate((seq, proposals)), dtype=torch.long)[None, :]
    ends = torch.as_tensor(prefix_ends, dtype=torch.long)
    positions = torch.cat((torch.arange(n), ends + 1))[None, :]
    allowed = torch.zeros((n + branches, n + branches), dtype=torch.bool)
    allowed[:n, :n] = torch.ones((n, n), dtype=torch.bool).tril()
    allowed[n:, :n] = torch.arange(n)[None, :] <= ends[:, None]
    allowed[n:, n:] = torch.eye(branches, dtype=torch.bool)
    mask = torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(~allowed, torch.finfo(torch.float32).min)
    return ids, mask[None, None, :, :], positions


def collect_routes(tracer, seqs, draft, target, seed=0, validation_count=64):
    mask = draft != target
    mask[:, -1] = False
    rejected = np.argwhere(mask)
    if len(rejected) < validation_count:
        raise ValueError(f"need at least {validation_count} rejected positions")
    sample = np.random.default_rng(seed).choice(len(rejected), validation_count, replace=False)
    sampled = rejected[sample]
    positions = np.ravel_multi_index((rejected[:, 0], rejected[:, 1] + 1), mask.shape)
    packed = np.empty((tracer.L, len(rejected), tracer.k), np.int16)
    brute = np.empty((tracer.L, validation_count, tracer.k), np.int16)
    offset = 0
    for i, seq in enumerate(seqs):
        ends = np.flatnonzero(mask[i])
        if ends.size:
            args = pack_proposals(seq, ends, draft[i, ends])
            packed[:, offset:offset + ends.size] = tracer.route_batch(*args)[:, 0, len(seq):]
            offset += ends.size
        for j in np.flatnonzero(sampled[:, 0] == i):
            end = int(sampled[j, 1])
            ids = np.concatenate((seq[:end + 1], [draft[i, end]]))
            brute[:, j] = tracer.route_batch(torch.as_tensor(ids, dtype=torch.long)[None, :])[:, 0, -1]
        log(f"routing sequence {i + 1}/{len(seqs)}; {offset}/{len(rejected)} rejected proposals")
    same = (np.sort(packed[:, sample], axis=-1) == np.sort(brute, axis=-1)).all(axis=-1)
    return positions, packed, same


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace")
    ap.add_argument("--draft", required=True, help="draft-confidence NPZ")
    ap.add_argument("--tag")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    trace = Path(args.trace)
    draft = Path(args.draft)
    tr = ma.RoutingTrace.load(trace)
    ev = tr.select(d for d in tr.domains() if d != "calib")
    model_dir, rev = moe_trace.resolve_model_dir(tr.model)
    if tr.meta.get("revision") != rev:
        raise SystemExit("checkpoint revision does not match the trace")
    seqs, offsets = rebuild_eval_ids(tr, AutoTokenizer.from_pretrained(model_dir))
    with np.load(draft, allow_pickle=False) as data:
        draft_model = str(data["draft_model"].item()) if "draft_model" in data else None
        if not np.array_equal(data["eval_offsets"], offsets) or not np.array_equal(data["target_top1"], ev.target_top1):
            raise SystemExit("draft predictions do not match the trace")
        tracer = moe_trace.LayerStreamingTracer(model_dir, lookahead=0, dtype=tr.meta.get("dtype", "fp32"))
        try:
            positions, packed, same = collect_routes(tracer, seqs, data["draft_top1"].reshape(seqs.shape),
                                                     ev.target_top1.reshape(seqs.shape))
        finally:
            tracer.close()
    correct = ev.topk_idx[:, positions]
    overlap = (packed[..., None] == correct[:, :, None, :]).any(axis=-1).sum(axis=-1)
    agreement = float(same.mean())
    output = run_dir("traces") / routing_filename(trace, draft_model)
    if agreement >= 0.999:
        np.savez_compressed(output, positions=positions, topk_idx=packed, eval_offsets=offsets,
                            trace_file=trace.name, draft_file=draft.name)
    p = write_summary("phase1_rejected_routing", {
        "status": "ok" if agreement >= 0.999 else "validation failed",
        "model": tr.model, "revision": rev, "trace_file": trace.name, "draft_file": draft.name,
        "routing_file": output.name if agreement >= 0.999 else None,
        "rejected_positions": int(positions.size), "top_k": tr.top_k,
        "validation": {"agreement": agreement, "positions": same.shape[1], "seed": 0,
                       "layer_token_matches": int(same.sum()), "layer_token_pairs": int(same.size)},
        "per_layer": [{"layer": li, "mean_overlap_out_of_k": float(v), "validation_agreement": float(a)}
                      for li, v, a in zip(tr.moe_layers, overlap.mean(axis=1), same.mean(axis=1))],
        "memory": {"peak_rss_bytes": peak_rss_bytes()},
    }, sources=[Path(__file__), HERE / "moe_trace.py", HERE / "draft_confidence.py"],
        tag=tr.model.replace("/", "_") + (f"_{args.tag}" if args.tag else ""))
    log(f"brute-force expert-set agreement = {agreement:.6f} over {same.shape[1]} positions; summary -> {p}")
    return 0 if agreement >= 0.999 else 3


if __name__ == "__main__":
    sys.exit(main())
