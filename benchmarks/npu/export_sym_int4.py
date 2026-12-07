#!/usr/bin/env python3
"""Export a locally cached Hugging Face causal LM to symmetric-INT4 OpenVINO IR for Intel NPU (O7).

Uses `optimum-cli export openvino` with `--weight-format int4 --sym` (which also exports
`openvino_tokenizer.xml/.bin` and `openvino_detokenizer.xml/.bin` required by OpenVINO GenAI
`LLMPipeline`), then verifies `openvino_model.xml` `<rt_info>` confirms symmetric INT4 and
writes provenance metadata to `splice_fetch.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_xml_weight_compression(xml_path: Path) -> dict:
    with open(xml_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        sz = fh.tell()
        fh.seek(max(0, sz - 65536))
        tail = fh.read().decode("utf-8", errors="ignore")
    idx = tail.find("<rt_info>")
    end = tail.find("</rt_info>", idx) if idx >= 0 else -1
    if idx < 0 or end < 0:
        return {}
    root = ET.fromstring(tail[idx:end + len("</rt_info>")])
    wc = root.find(".//weight_compression")
    if wc is None:
        return {}
    info = dict(wc.attrib)
    for child in wc:
        info[child.tag] = child.attrib.get("value", dict(child.attrib))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=str(Path.home() / ".cache" / "splice_models" / "Qwen--Qwen2.5-0.5B"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--group-size", type=int, default=128, help="128 (group-wise) or -1 (channel-wise)")
    ap.add_argument("--ratio", type=float, default=1.0)
    ap.add_argument("--task", default="text-generation-with-past")
    args = ap.parse_args(argv)

    src = Path(args.model_dir)
    out = Path(args.out_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source model directory not found: {src}")
    out.mkdir(parents=True, exist_ok=True)

    src_meta = {}
    if (src / "splice_fetch.json").exists():
        src_meta = json.loads((src / "splice_fetch.json").read_text(encoding="utf-8"))

    cli = Path(sys.executable).parent / ("optimum-cli.exe" if os.name == "nt" else "optimum-cli")
    cmd = [
        str(cli) if cli.exists() else "optimum-cli", "export", "openvino",
        "--model", str(src),
        "--task", args.task,
        "--weight-format", "int4",
        "--sym",
        "--group-size", str(args.group_size),
        "--ratio", str(args.ratio),
        str(out),
    ]
    print("Running:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["USE_TF"] = "0"
    env["USE_TORCH"] = "1"
    rc = subprocess.run(cmd, env=env).returncode
    wall_s = time.perf_counter() - t0
    if rc != 0:
        return rc

    xml_path = out / "openvino_model.xml"
    if not xml_path.exists():
        print(f"ERROR: missing {xml_path}", file=sys.stderr)
        return 2
    wc = parse_xml_weight_compression(xml_path)
    print("Verified XML weight_compression:", json.dumps(wc), flush=True)
    mode = str(wc.get("mode", "")).lower()
    if "asym" in mode:
        print(f"ERROR: expected symmetric INT4, got mode={mode!r}", file=sys.stderr)
        return 3

    # Verify OpenVINO tokenizer/detokenizer exist for openvino_genai.LLMPipeline
    missing_tok = [f for f in ("openvino_tokenizer.xml", "openvino_detokenizer.xml") if not (out / f).exists()]
    if missing_tok:
        print(f"Generating missing OpenVINO tokenizer IRs: {missing_tok}", flush=True)
        import openvino as ov
        import openvino_tokenizers
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
        ov_tok, ov_detok = openvino_tokenizers.convert_tokenizer(hf_tok, with_detokenizer=True)
        ov.save_model(ov_tok, str(out / "openvino_tokenizer.xml"))
        ov.save_model(ov_detok, str(out / "openvino_detokenizer.xml"))

    total_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    meta = {
        "repo_id": src_meta.get("repo_id", src.name),
        "revision": src_meta.get("revision"),
        "exported_format": f"int4_sym_g{args.group_size}_r{args.ratio:g}",
        "group_size": args.group_size,
        "ratio": args.ratio,
        "export_wall_s": round(wall_s, 2),
        "weight_compression": wc,
        "bytes_on_disk": total_bytes,
    }
    (out / "splice_fetch.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Export complete in {wall_s:.1f}s ({total_bytes / 1e6:.1f} MB) -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
