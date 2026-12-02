# Devin Engineering Log

## 2026-12-02 — Step 0 cloud baseline

- Approved baseline: `main` at `c743ec5230fe9dab08c962a9af275130e65571fc`. The 26 discovered tests passed (the brief expected 39), and the tagged synthetic dry run succeeded. The requested Stage-1 update and notebook overview are absent on this baseline.
- VM: Intel Xeon Processor, 8 cores / 8 logical CPUs; 31.34 GiB RAM; 109.80 GiB free scratch disk at Step 0; Ubuntu 22.04.5 LTS. CPython 3.13.18, PyTorch 2.8.0+cpu and transformers 4.56.2. Neither timing nor memory figures from this cloud VM are SPLICE hardware-testbed results.
- Baseline checks: `python -I -m unittest discover -s profiling/tests` and `python -I profiling/profile_moe_locality.py --dry-run --tag cloud`, with `SPLICE_RUN_DIR=/tmp/splice_runs`.

## 2026-12-02 — T2: Qwen3-30B-A3B with temporary VM swap

Use the BF16 base checkpoint and the existing raw-text evaluation cache. Preserve profiler defaults for the full run. The approved baseline does not contain `profiling/stage1_analysis.py`; skip its `gate`, `staging`, and `spec` commands and use the original Gate 1 verdict from the profile summary.
