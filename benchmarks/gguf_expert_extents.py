#!/usr/bin/env python3
"""Map every routed expert of a GGUF MoE checkpoint to its byte extents (read-only header parse).

Output CSV (layer,expert,offset,length) feeds ``bench_nvme_usm --extents-csv`` so that miss rounds
replay the *real* on-disk layout of an existing checkpoint (e.g. llama.cpp/Ollama GGUF, where the
gate/up and down projections of one expert live in different tensors -> >= 2 reads per expert),
versus SPLICE's packed layout (one 4 KiB-aligned [gate|up|down] blob per expert).

Usage: python -I benchmarks/gguf_expert_extents.py MODEL.gguf OUT.csv [--summary-json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

# ggml type id -> (block elements, bytes per block)
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
        7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
        12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
        16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
        20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
        24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
        29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$")


def _rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _str(f):
    return f.read(_rd(f, "<Q")).decode("utf-8", "replace")


def _skip_or_read(f, t):
    if t in SCALAR:
        return _rd(f, SCALAR[t])
    if t == 8:
        return _str(f)
    if t == 9:
        et, n = _rd(f, "<I"), _rd(f, "<Q")
        if et in SCALAR:
            f.seek(struct.calcsize(SCALAR[et]) * n, 1)
            return None
        for _ in range(n):
            _skip_or_read(f, et)
        return None
    raise ValueError(f"unknown gguf value type {t}")


def parse(path: Path) -> dict:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, n_t, n_kv = _rd(f, "<I"), _rd(f, "<Q"), _rd(f, "<Q")
        kv = {}
        for _ in range(n_kv):
            k = _str(f)
            v = _skip_or_read(f, _rd(f, "<I"))
            if v is not None:
                kv[k] = v
        tensors = []
        for _ in range(n_t):
            name = _str(f)
            dims = [_rd(f, "<Q") for _ in range(_rd(f, "<I"))]
            gtype = _rd(f, "<I")
            off = _rd(f, "<Q")
            tensors.append((name, dims, gtype, off))
        align = int(kv.get("general.alignment", 32))
        data_start = (f.tell() + align - 1) // align * align
    return {"version": version, "kv": kv, "tensors": tensors, "data_start": data_start, "file_size": path.stat().st_size}


def nbytes(dims, gtype) -> int:
    _, blk, tsz = GGML[gtype]
    n = 1
    for d in dims:
        n *= d
    return n // blk * tsz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("out_csv")
    ap.add_argument("--summary-json", default=None)
    args = ap.parse_args(argv)
    g = parse(Path(args.gguf))
    arch = g["kv"].get("general.architecture", "?")
    n_exp = int(g["kv"].get(f"{arch}.expert_count", 0))
    if not n_exp:
        print("not an MoE GGUF (no expert_count)", file=sys.stderr)
        return 2
    rows, per_layer, types = [], {}, {}
    total_expert_bytes = 0
    for name, dims, gtype, off in g["tensors"]:
        m = EXP_RE.match(name)
        if not m:
            continue
        layer, kind = int(m.group(1)), m.group(2)
        if dims[-1] != n_exp:
            raise ValueError(f"{name}: last dim {dims[-1]} != expert_count {n_exp}")
        nb = nbytes(dims, gtype)
        slab = nb // n_exp
        total_expert_bytes += nb
        types[kind] = GGML[gtype][0]
        per_layer.setdefault(layer, []).append(kind)
        base = g["data_start"] + off
        for e in range(n_exp):
            rows.append((layer, e, base + e * slab, slab))
    rows.sort()
    with open(args.out_csv, "w") as f:
        f.write("layer,expert,offset,length\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]}\n")
    # Tier budget: bytes by tensor category (what must stay resident vs. what can be streamed)
    cats = {"embeddings": 0, "attention": 0, "dense_mlp": 0, "router": 0, "routed_experts": 0, "norms_scales": 0,
            "vision_or_other": 0}
    for name, dims, gtype, off in g["tensors"]:
        nb = nbytes(dims, gtype)
        if EXP_RE.match(name):
            cats["routed_experts"] += nb
        elif name.startswith("token_embd") or name.startswith("output.weight"):
            cats["embeddings"] += nb
        elif not name.startswith("blk."):
            cats["vision_or_other" if (name.startswith("v.") or name.startswith("mm.") or name.startswith("a.")) else "norms_scales"] += nb
        elif ".attn_" in name and "norm" not in name:
            cats["attention"] += nb
        elif re.search(r"\.ffn_(gate|up|down)\.weight$", name):
            cats["dense_mlp"] += nb
        elif "ffn_gate_inp" in name or "exps.scale" in name:
            cats["router"] += nb
        else:
            cats["norms_scales"] += nb
    first = [r for r in rows if r[0] == rows[0][0] and r[1] == 0]
    summary = {
        "gguf_architecture": arch, "gguf_version": g["version"], "file_bytes": g["file_size"],
        "parameter_count": g["kv"].get("general.parameter_count"), "file_type": g["kv"].get("general.file_type"),
        "layers_with_experts": len(per_layer), "experts_per_layer": n_exp,
        "experts_used_per_token": g["kv"].get(f"{arch}.expert_used_count"),
        "expert_tensor_kinds": sorted(types.items()), "reads_per_expert": len(first),
        "bytes_per_expert": sum(r[3] for r in first), "extent_bytes": [r[3] for r in first],
        "extents_4k_aligned": all(r[2] % 4096 == 0 for r in first),
        "routed_expert_bytes_total": total_expert_bytes,
        "routed_expert_share_of_file": total_expert_bytes / g["file_size"],
        "bytes_by_category": cats,
        "tier0_resident_bytes_text_model": cats["embeddings"] + cats["attention"] + cats["dense_mlp"] + cats["router"] + cats["norms_scales"],
        "routed_expert_bytes_per_token_as_shipped": (sum(r[3] for r in first) * int(g["kv"].get(f"{arch}.expert_used_count", 0))
                                                     * len(per_layer)),
    }
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
