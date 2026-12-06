# Devin Engineering Log

## 2026-12-02 — Step 0 cloud baseline

- Approved baseline: `main` at `c743ec5230fe9dab08c962a9af275130e65571fc`. The 26 discovered tests passed (the brief expected 39), and the tagged synthetic dry run succeeded. The requested Stage-1 update and notebook overview are absent on this baseline.
- VM: Intel Xeon Processor, 8 cores / 8 logical CPUs; 31.34 GiB RAM; 109.80 GiB free scratch disk at Step 0; Ubuntu 22.04.5 LTS. CPython 3.13.18, PyTorch 2.8.0+cpu and transformers 4.56.2. Neither timing nor memory figures from this cloud VM are SPLICE hardware-testbed results.
- Baseline checks: `python -I -m unittest discover -s profiling/tests` and `python -I profiling/profile_moe_locality.py --dry-run --tag cloud`, with `SPLICE_RUN_DIR=/tmp/splice_runs`.

## 2026-12-02 — T2: Qwen3-30B-A3B with temporary VM swap

Use the BF16 base checkpoint and the existing raw-text evaluation cache. Preserve profiler defaults for the full run. The approved baseline does not contain `profiling/stage1_analysis.py`; skip its `gate`, `staging`, and `spec` commands and use the original Gate 1 verdict from the profile summary.

- **Provenance:** Both runs used clean commit `2d1096e2f5bb2c965b5244faecf781100d596335` and model revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. The download and 40 GiB swapfile left 11.78 GiB of scratch disk free. No profiling code or defaults changed.
- **Smoke passed:** 5,120 traced tokens and router reconstruction agreement 1.0000. Peak RSS was 30.39 GiB; sampled peak swap use was 3.36 GiB for the profiler and 4.23 GiB system-wide. The original Gate 1 passed on the smoke trace only (dynamic locality and deduplication passed; static skew did not).
- **Default full run stopped:** Linux reported a global OOM kill before the first batch completed; the command exited 137 and wrote no full trace. Peak RSS was 30.38 GiB, sampled profiler swap reached 39.23 GiB, and system swap reached the full 40.00 GiB. The last live sample was dominated by anonymous RSS and process swap, not file-backed RSS. There were no completed full-run batches to compare for between-batch growth; this does not establish a leak. Peak RSS is from GNU `time -v`; swap figures are sampled from `/proc`. Memory and timing results are machine-dependent, not testbed measurements.
- **Cleanup and scope:** All model weight shards were deleted. The temporary swapfile was disabled and removed. The smoke trace and datasets remain outside the repository. Stage-1 runs, full-trace conclusions, the C/k LRU lift and the prefetch-width frontier are unavailable.

| Smoke evaluation cache budget | Static (held out) | LRU | LFU | OPT |
|---|---:|---:|---:|---:|
| 10% | 0.193 | 0.546 | 0.314 | 0.714 |
| 20% | 0.305 | 0.726 | 0.494 | 0.852 |
| 30% | 0.407 | 0.820 | 0.622 | 0.912 |

Smoke-trace Zipf s was 1.046, normalized entropy was 0.918, and next-layer recall at the top-k budget was 0.862 for the router versus 0.303 for Markov. K = 4 had a unique/requested ratio of 0.605, saving 39.5% of independent requests. The stop record includes the corresponding reference metrics from the full traces of Gemma, Granite, Qwen1.5-MoE and DeepSeek. They are context, not a full-run comparison.

Commands from the repo root, with the CPU-only virtual environment active and `SCRATCH` set to task scratch. The Hugging Face cache reused the existing corpora; implicit tokens were disabled. A monitor sampled swap alongside each GNU `time -v` invocation.

```bash
sudo -n install -m 0600 /dev/null /var/lib/splice-swapfile
sudo -n fallocate -l 40G /var/lib/splice-swapfile
sudo -n mkswap /var/lib/splice-swapfile
sudo -n swapon /var/lib/splice-swapfile
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -I profiling/robust_fetch.py Qwen/Qwen3-30B-A3B --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
export SPLICE_RUN_DIR="$SCRATCH/run" HF_HUB_OFFLINE=1
/usr/bin/time -v -o "$SCRATCH/smoke/swap-full.time" python -I profiling/profile_moe_locality.py --model Qwen/Qwen3-30B-A3B --max-batches 1 --calib-tokens 2048 --eval-tokens 1024 --tag cloud
/usr/bin/time -v -o "$SCRATCH/full/swap-full.time" python -I profiling/profile_moe_locality.py --model Qwen/Qwen3-30B-A3B --tag cloud
sudo -n swapoff /var/lib/splice-swapfile
sudo -n rm -- /var/lib/splice-swapfile
```

The smoke JSON was removed from `results/raw/` so `io_budget_model.py` sees only the full run for Qwen3-30B-A3B. The smoke metrics are recorded above; the default-run stop, memory measurements, and reference metrics remain at `results/raw/phase1_qwen3_30b_full_oom_cloud.json`.

## 2026-12-04 — T2: Qwen3-30B-A3B default profile on a RunPod CPU pod

- **Provenance:** Run from clean commit `2394f5420b83614f5561e570c34cebfef5cd6292` on `devin/qwen3-30b` (baseline `main` at `c743ec5230fe9dab08c962a9af275130e65571fc`); BF16 checkpoint revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. The profiler code and defaults were unchanged. The Phase 1 summary is tagged `cloud` and results are committed separately.
- **Environment:** RunPod CPU pod, AMD EPYC 9655P with 32 logical CPUs available, 128,000,000,000-byte cgroup RAM limit (119.2 GiB), no swap, and 300 GiB free scratch disk before setup (242 GiB after downloads). Ubuntu 20.04.6 LTS, CPython 3.13.5, PyTorch 2.8.0+cpu, transformers 4.56.2. All 26 baseline tests and the synthetic dry run passed.
- **Outcome:** The default profile completed all five batches (40,960 traced tokens, router reconstruction agreement 1.0000) and exited 0 without a cgroup OOM kill. GNU `time -v` measured a wall time of 1:45:43 and a peak RSS of 124,465,304 KiB (118.70 GiB). This is process peak RSS; the profiler's `memory.peak_rss_bytes` field is an end-of-run current-RSS reading when psutil is present.
- **Memory and I/O:** Live RSS stayed near 118.6 GiB against the 119.2 GiB cgroup limit. An in-run `/proc/<pid>/smaps` observation showed roughly 106 GB resident in the anonymous heap and 14 GB in file-backed safetensors pages; file-backed residency varied over the run. Weight loading rose from 204 s for batch 1 to about 1,260 s for batch 2 alone (1,464 s cumulative), consistent with eviction and re-reading of mapped weight pages under memory pressure.
- **Machine-dependent fields:** Wall and collection times, Python control-plane timing (µs), RSS, page residency and I/O measurements describe this cloud pod, not the SPLICE hardware testbed.
- **Scope:** `profiling/stage1_analysis.py` is absent on this baseline; its gate, staging and speculation analyses were skipped. The original Gate 1 passed: dynamic locality and deduplication passed, but static skew did not.

| Evaluation cache budget | Static (held out) | LRU | LFU | OPT |
|---|---:|---:|---:|---:|
| 10% | 0.192 | 0.541 | 0.284 | 0.713 |
| 20% | 0.318 | 0.725 | 0.458 | 0.853 |
| 30% | 0.424 | 0.824 | 0.585 | 0.916 |

| Metric | Value |
|---|---:|
| Zipf s | 0.969 |
| Normalized entropy | 0.934 |
| Router next-layer recall (top-8) | 0.861 |
| Markov next-layer recall (top-8) | 0.319 |
| K=4 deduplication (unique/requested) | 0.608 |
| K=4 savings vs. independent reads | 39.2% |
| Original Gate 1 | PASS |

Batch progress (cumulative seconds since collection started; machine-dependent):

| Batch | Elapsed (s) | Weight load (s) | Layer compute (s) |
|---|---:|---:|---:|
| 1/5 | 372 | 204 | 163 |
| 2/5 | 2,084 | 1,464 | 611 |
| 3/5 | 3,708 | 2,894 | 802 |
| 4/5 | 4,833 | 3,961 | 857 |
| 5/5 | 6,177 | 5,151 | 1,008 |

Commands from the repository root. `WORK` is the pod scratch root, `REPO` is the repository directory, and `UV` is the installed uv executable. The detached profile launcher exported the same environment and sampled the profiler's `VmRSS` and `VmHWM` every 30 seconds. The model and dataset fetches also ran in detached tmux sessions.

```bash
git checkout devin/qwen3-30b
git log --oneline -3
mkdir -p "$WORK/splice_runs" "$WORK/hf" "$WORK/splice_models"
ln -s "$WORK/splice_models" "$HOME/.cache/splice_models"
export UV_PYTHON_INSTALL_DIR="$WORK/uv-python" UV_CACHE_DIR="$WORK/uv-cache" PIP_CACHE_DIR="$WORK/pip-cache"
"$UV" python install 3.13
"$UV" venv --python 3.13 --seed "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r profiling/requirements.txt
"$PY" -m pip check
export SPLICE_RUN_DIR="$WORK/splice_runs" HF_HOME="$WORK/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
"$PY" -I -m unittest discover -s profiling/tests
"$PY" -I profiling/profile_moe_locality.py --dry-run --tag cloud
"$PY" -I profiling/robust_fetch.py Qwen/Qwen3-30B-A3B
"$PY" -I profiling/fetch_assets.py --datasets all --manifest "$SPLICE_RUN_DIR/t2-assets-manifest.json"
apt-get -o Acquire::Retries=0 -o Acquire::http::Timeout=15 install -y time
test -z "$(git status --porcelain=v1)"
test "$(git rev-parse --short HEAD)" = 2394f54
tmux new-session -d -s splice-t2-full -c "$REPO" "bash '$SPLICE_RUN_DIR/launch-t2-full.sh'"
```

Timed command inside the launcher:

```bash
/usr/bin/time -v -o "$SPLICE_RUN_DIR/t2_peak.log" \
  bash -c 'printf "%s\n" "$$" > "$SPLICE_RUN_DIR/t2_full.pid"; exec "$@"' bash \
  "$PY" -I profiling/profile_moe_locality.py --model Qwen/Qwen3-30B-A3B --tag cloud \
  2>&1 | tee "$SPLICE_RUN_DIR/t2_full.log"
```

Artifact: `results/raw/phase1_moe_locality_Qwen_Qwen3-30B-A3B_cloud_20261204T033746Z.json`. The trace `Qwen_Qwen3-30B-A3B_20261204T033508Z.npz`, datasets and weights are not committed.
