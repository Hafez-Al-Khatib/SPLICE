#!/usr/bin/env python3
"""Greedy GSM8K/HumanEval accuracy for Qwen1.5-MoE with fixed expert precision.

Use a calibration routing trace from profile_moe_locality.py and a Docker daemon
with the pinned IMAGE pulled locally. Run the pilot before the full evaluation;
over-budget runs publish pilot timings and proposed subset sizes, not benchmark
scores.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import subprocess
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_assets import dataset_path  # noqa: E402
from gguf_moe import fake_quant_lastdim  # noqa: E402
from moe_analysis import RoutingTrace, capacity_from_fraction, expert_counts, static_hot_sets  # noqa: E402
from moe_trace import resolve_model_dir  # noqa: E402
from splice_common import git_info, log, write_summary  # noqa: E402

MODEL = "Qwen/Qwen1.5-MoE-A2.7B"
IMAGE = "python@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7"
SETUPS = (("bf16", None, None), *((f"int4_hot{p}_int{b}_cold", p, b)
                                  for p in (20, 30) for b in (3, 2)))
TASK_COLUMNS = {"gsm8k": ("question", "answer"), "humaneval": ("prompt", "test", "entry_point")}
TOKEN_LIMIT = 256
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
GSM_ANSWER = re.compile(rf"(?m)^\s*####\s*({NUMBER})[ \t]*\.?[ \t]*$")
CODE_STOP = re.compile(r"\n(?=def |class |if __name__|#|print\()")
SANDBOX_RUNNER = """
import json
import signal
import sys
signal.alarm(5)
try:
    code, tests, name = json.load(sys.stdin)
    solution, checks = {}, {}
    exec(compile(code, "<solution>", "exec"), solution)
    exec(compile(tests, "<tests>", "exec"), checks)
    checks["check"](solution[name])
except BaseException:
    sys.exit(1)
sys.exit(42)
"""


def sha256(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def hot_sets(trace, revision):
    if trace.model != MODEL or trace.meta.get("revision") != revision or not revision:
        raise ValueError("calibration trace and target checkpoint must have the same pinned revision")
    calib = trace.select(["calib"])
    if np.any(calib.topk_idx < 0) or np.any(calib.topk_idx >= calib.num_experts):
        raise ValueError("invalid expert ids in calibration trace")
    counts = expert_counts(calib.topk_idx, calib.num_experts)
    return calib.N, {p: static_hot_sets(counts, capacity_from_fraction(p / 100, calib.num_experts))
                     for p in (20, 30)}


@torch.no_grad()
def quantize_experts(model, layers, mask, cold_bits):
    for layer, row in zip(layers, mask, strict=True):
        experts = model.model.layers[layer].mlp.experts
        if len(experts) != len(row):
            raise ValueError("calibration expert count differs from checkpoint")
        for expert, hot in zip(experts, row, strict=True):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                weight = getattr(expert, proj).weight
                quant = fake_quant_lastdim(weight.float().numpy(), 4 if hot else cold_bits)
                weight.copy_(torch.from_numpy(quant))


def exact_match(output, reference):
    got = GSM_ANSWER.findall(output)
    want = GSM_ANSWER.findall(reference)
    if len(want) != 1:
        raise ValueError("GSM8K reference lacks a single numeric answer")
    return bool(got) and Decimal(got[-1].replace(",", "")) == Decimal(want[0].replace(",", ""))


def humaneval_pass(prompt, completion, tests, entry, timeout=30):
    name = "splice-humaneval-" + uuid.uuid4().hex
    cmd = ["docker", "run", "--rm", "--name", name, "-i", "--pull", "never",
           "--network", "none", "--read-only", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges=true", "--ipc", "none",
           "--pids-limit", "32", "--memory", "128m", "--memory-swap", "128m",
           "--cpus", "1", "--user", "65534:65534", "--log-driver", "none",
           IMAGE, "python", "-I", "-B", "-c", SANDBOX_RUNNER]
    try:
        result = subprocess.run(cmd, input=json.dumps([prompt + CODE_STOP.split(completion, 1)[0], tests, entry]),
                                text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "--force", name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=timeout, check=True)
        return False
    if result.returncode in (125, 126, 127) or result.returncode < 0:
        raise RuntimeError(f"HumanEval sandbox failed (docker exit {result.returncode})")
    return result.returncode == 42


def load_tasks():
    import pyarrow.parquet as pq

    tasks, sources = {}, {}
    for task, columns in TASK_COLUMNS.items():
        path = dataset_path(task)
        tasks[task] = pq.read_table(path, columns=list(columns)).to_pylist()
        sources[task] = {"revision": path.parent.parent.name, "sha256": sha256(path),
                         "problems": len(tasks[task])}
    return tasks, sources


def prompt_for(task, record):
    if task == "gsm8k":
        return ("Solve this math problem. Reason step by step, then put the final numeric answer "
                "on its own line as #### <answer>.\n\nQuestion: " + record["question"] + "\nAnswer:")
    return record["prompt"]


@torch.inference_mode()
def evaluate(model, tokenizer, tasks):
    rows = {}
    for task, records in tasks.items():
        correct = tokens = 0
        start = time.perf_counter()
        for i, record in enumerate(records, 1):
            prompt = prompt_for(task, record)
            inputs = tokenizer(prompt, return_tensors="pt")
            output = model.generate(**inputs, do_sample=False, max_new_tokens=TOKEN_LIMIT,
                                    use_cache=True, pad_token_id=tokenizer.eos_token_id)
            generated = output[0, inputs.input_ids.shape[-1]:]
            completion = tokenizer.decode(generated, skip_special_tokens=True)
            tokens += generated.numel()
            if task == "gsm8k":
                correct += exact_match(completion, record["answer"])
            else:
                correct += humaneval_pass(prompt, completion, record["test"], record["entry_point"])
            log(f"{task} {i}/{len(records)}: {generated.numel()} new tokens")
        rows[task] = {"correct": correct, "problems": len(records), "score": correct / len(records),
                      "generated_tokens": tokens, "wall_s": time.perf_counter() - start}
    return rows


def run_setup(model_dir, tokenizer, setup, layers, masks, tasks):
    from transformers import AutoModelForCausalLM

    name, hot, cold_bits = setup
    log(f"loading {name}")
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                attn_implementation="sdpa", local_files_only=True)
    model.eval()
    try:
        if hot is not None:
            quantize_experts(model, layers, masks[hot], cold_bits)
        setup_s = time.perf_counter() - start
        log(f"{name} ready in {setup_s:.1f}s")
        return {"setup_s": setup_s, "tasks": evaluate(model, tokenizer, tasks)}
    finally:
        del model
        gc.collect()


def estimate(pilot, sizes, repeats=1):
    setup = sum(row["setup_s"] for row in pilot.values()) * repeats
    eval_s = repeats * sum(row["tasks"][k]["wall_s"] / row["tasks"][k]["problems"] * n
                           for row in pilot.values() for k, n in sizes.items())
    return setup, eval_s


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-trace", required=True, type=Path)
    parser.add_argument("--pilot-problems", type=int, default=2, help="deterministic pilot problems per benchmark")
    parser.add_argument("--max-hours", type=float, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tag")
    args = parser.parse_args(argv)
    if min(args.pilot_problems, args.threads, args.max_hours) <= 0:
        parser.error("pilot-problems, threads and max-hours must be positive")
    if git_info()["dirty"] is not False:
        raise SystemExit("evaluation requires a clean Git tree")
    if not humaneval_pass("def probe():\n", "    return 7\n",
                          "def check(candidate):\n    assert candidate() == 7\n", "probe"):
        raise SystemExit("HumanEval sandbox probe failed")

    from transformers import AutoTokenizer

    torch.set_num_threads(args.threads)
    model_dir, revision = resolve_model_dir(MODEL)
    trace = RoutingTrace.load(args.calibration_trace)
    calib_tokens, masks = hot_sets(trace, revision)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tasks, sources = load_tasks()
    sizes = {task: len(records) for task, records in tasks.items()}
    indices = {task: np.linspace(0, n - 1, min(args.pilot_problems, n), dtype=int).tolist()
               for task, n in sizes.items()}
    samples = {task: [tasks[task][i] for i in indices[task]] for task in tasks}
    pilot = {}
    budget_s = args.max_hours * 3600
    for setup in SETUPS:
        pilot[setup[0]] = run_setup(model_dir, tokenizer, setup, trace.moe_layers, masks, samples)
        if sum(estimate(pilot, sizes)) > budget_s:
            break
    complete_pilot = len(pilot) == len(SETUPS)
    setup_s, eval_s = estimate(pilot, sizes, repeats=len(SETUPS) / len(pilot))
    total = setup_s + eval_s
    full = complete_pilot and total <= budget_s
    fraction = min(1, max(0, (budget_s - setup_s) / eval_s))
    log(f"full evaluation projection: {total / 3600:.2f} h ({len(pilot)}/{len(SETUPS)} setups timed)")
    payload = {
        "status": "ok" if full else "projected_over_budget",
        "model": MODEL, "revision": revision, "dataset_sources": sources,
        "metric": {"gsm8k": "numeric exact match on final #### answer", "humaneval": "sandboxed greedy pass@1"},
        "generation": {"max_new_tokens": TOKEN_LIMIT, "greedy": True, "gsm8k_shots": 0, "dtype": "bf16"},
        "sandbox_image": IMAGE,
        "calibration": {"trace_sha256": sha256(args.calibration_trace), "tokens": calib_tokens,
                        "domain": "calib", "layers": trace.moe_layers,
                        "hot_experts_by_layer": {str(p): [np.flatnonzero(row).tolist() for row in mask]
                                                 for p, mask in masks.items()}},
        "quantization": {"method": "groupwise asymmetric uniform min-max fake quantization",
                         "group_size": 64, "hot_bits": 4, "cold_bits": [2, 3], "routed_experts_only": True},
        "pilot": {"indices": indices, "setups": pilot},
        "projection": {"full_eval_hours": total / 3600, "budget_hours": args.max_hours,
                       "all_setups_timed": complete_pilot, "setup_s": setup_s, "scoring_s": eval_s,
                       "proposed_problems_per_setup": None if full else {k: int(v * fraction) for k, v in sizes.items()}},
        "accuracy": {setup[0]: run_setup(model_dir, tokenizer, setup, trace.moe_layers, masks, tasks)
                     for setup in SETUPS} if full else None,
    }
    summary = write_summary("phase1_cold_quant_accuracy", payload,
                            sources=[Path(__file__), HERE / "moe_analysis.py", HERE / "gguf_moe.py",
                                     HERE / "moe_trace.py", HERE / "fetch_assets.py"], tag=args.tag)
    log(f"summary -> {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
