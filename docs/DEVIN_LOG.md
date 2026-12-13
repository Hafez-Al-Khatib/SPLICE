# Devin Engineering Log

## 2026-12-02 — Step 0: cloud environment and baseline

- **Baseline:** `main` at `c743ec5230fe9dab08c962a9af275130e65571fc`; clean during the checks.
- **VM:** Intel Xeon Processor, 8 cores / 8 logical CPUs; 31.34 GiB RAM (33.66 GB); 109.80 GiB free scratch disk (117.90 GB); Ubuntu 22.04.5 LTS. Python 3.13.18, PyTorch 2.8.0+cpu, transformers 4.56.2.
- **Checks:** All 26 discovered tests passed, but this checkout does not meet the brief’s expected count of 39. The tagged synthetic dry run exited successfully and wrote `results/raw/phase1_moe_locality_dryrun_cloud_20261202T012104Z.json` with `git.dirty: false`. Test and dry-run wall times, Python control-plane timings in microseconds, and process memory are machine-dependent. This VM is not the SPLICE hardware testbed.
- **Capacity and baseline deviations:** Scratch disk is below the requested 150 GB; RAM is also below 32 GiB if the RAM threshold is binary. No model weights or datasets were downloaded during Step 0. The tracer documentation describes one resident decoder layer plus embeddings and activations, not a model-specific peak RSS guarantee. The requested design “Stage-1 update (2026-12-01)” and `docs/notebooklm/01_PROJECT_OVERVIEW.md` were not in this checkout. The maintainer approved proceeding from this commit with the 26-test baseline, running models sequentially and deleting weights after each task.

Commands from the repo root, with the uv-created CPython 3.13 virtual environment activated:

```bash
python -m pip install -r profiling/requirements.txt 'torch @ https://download.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl'
export SPLICE_RUN_DIR=/tmp/splice_runs
python -I -m unittest discover -s profiling/tests
python -I profiling/profile_moe_locality.py --dry-run --tag cloud
```

## 2026-12-02 — T4: GitHub Actions build and test workflow

The Linux job installs the pinned Python requirements with the CPU-only torch wheel, caches pip downloads, runs the profiling tests and synthetic smoke check, and builds the C++ benchmarks with GCC and liburing. The Windows job builds the benchmarks with MSVC, without a Level Zero SDK. Neither job runs a hardware benchmark. The workflow records the exact commands and runs on pull requests and pushes to `main` or `devin/**`.

Verification on the workflow commit is recorded in `results/raw/ci_verification_cloud.json`. All declared Linux benchmark targets built in an Ubuntu 24.04 container. The older Ubuntu 22.04 VM package lacks the `io_uring_sqe_set_data64` and `io_uring_cqe_get_data64` helpers in the unchanged runtime header. GitHub showed no Actions run for the workflow-only push, and dispatch could not find the workflow on the default branch; the hosted Linux and MSVC jobs were not verified.

## 2026-12-02 — T1: DeepSeek-V2-Lite locality

The run uses the public BF16 base checkpoint and raw-text corpora. The requested `profiling/stage1_analysis.py` is not present on the approved baseline; the original Gate 1 assessment is built into `profiling/profile_moe_locality.py`.

- **Code commit:** `7e455dc1110782cf9675108229221f6ad55b33ec`, clean for both commands. Model revision: `604d5664dddd88a0433dbae533b7fe9472482de0`.
- **Smoke check passed:** 5,120 tokens; router reconstruction agreement 1.0000. On this smoke trace, Zipf s was 0.487 and normalized entropy was 0.973. At the 20% cache budget, held-out static/LRU hit rates were 0.233/0.455. Next-layer recall was 0.826 for the router versus 0.386 for Markov, at the top-k budget. K = 4 coalescing saved 29.2% of independent expert requests. The original Gate 1 check passed **on the smoke trace only**: dynamic locality and deduplication passed; static skew did not.
- **Default full run stopped:** the Linux kernel killed the profiler for global out-of-memory after the first of five batches, before any full trace was written. GNU `time -v` recorded 29.80 GiB peak RSS versus 29.15 GiB for the smoke check. RSS, wall times and Python control-plane timings are specific to this VM, not the SPLICE hardware testbed.
- **Skipped:** full-trace conclusions, `stage1_analysis.py gate/staging/spec`, and the optional OLMoE run. All DeepSeek weight shards were deleted. The smoke trace and datasets remain outside the repository.

Downloads used a scratch cache with no Hugging Face token. Commands from the repo root, with `SCRATCH` set to the external task scratch directory and the robust fetcher's cache linked to `$SCRATCH/models`:

```bash
export HF_HOME="$SCRATCH/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -I profiling/robust_fetch.py deepseek-ai/DeepSeek-V2-Lite
python -I profiling/fetch_assets.py --datasets all --manifest "$SCRATCH/datasets.json"
export SPLICE_RUN_DIR="$SCRATCH/run" HF_HUB_OFFLINE=1
/usr/bin/time -v -o "$SCRATCH/smoke.time" python -I profiling/profile_moe_locality.py --model deepseek-ai/DeepSeek-V2-Lite --max-batches 1 --calib-tokens 2048 --eval-tokens 1024 --tag cloud
/usr/bin/time -v -o "$SCRATCH/full.time" python -I profiling/profile_moe_locality.py --model deepseek-ai/DeepSeek-V2-Lite --tag cloud
```

The smoke JSON was removed from `results/raw/` so `io_budget_model.py` sees only the full run for DeepSeek-V2-Lite. The smoke metrics are recorded above; the default-run stop record remains at `results/raw/phase1_deepseek_v2_lite_full_oom_cloud.json`.

### Follow-up: default full run with temporary VM swap

- **Provenance:** Clean commit `4c4808a9d9d9305a8dedc3ac6107e420d2fec9cb`; the same model revision was re-fetched and verified. No profiling defaults or code changed.
- **Full run passed:** All five batches completed, tracing 40,960 tokens with router reconstruction agreement 1.0000. The original Gate 1 passed: dynamic locality and K = 4 deduplication passed, although static skew did not. Zipf s was 0.450 and normalized entropy was 0.976. Next-layer recall at the top-k budget was 0.827 for router lookahead and 0.433 for Markov. At K = 4, the unique/requested ratio was 0.706, saving 29.4% of independent expert requests.
- **Cloud memory, not testbed telemetry:** A temporary 40 GiB swapfile let the default run complete. Peak RSS was 30.45 GiB (`time -v`); sampled peak swap use was 10.97 GiB for the profiler (`VmSwap`) and 12.24 GiB for the VM (`/proc/meminfo`). These memory figures, wall times and Python control-plane timings are machine-dependent. The swapfile was disabled and removed after the run, and the model weight shards were deleted again. The trace and datasets remain outside the repository.
- **Deferred:** `stage1_analysis.py` is absent on the approved baseline, so `gate`, `staging`, and `spec` were not run. The full summary does not include the exact C/k LRU lift sweep or prefetch-width frontier.

| Full evaluation cache budget | Static (held out) | LRU | LFU | OPT |
|---|---:|---:|---:|---:|
| 10% | 0.135 | 0.296 | 0.198 | 0.484 |
| 20% | 0.271 | 0.461 | 0.357 | 0.672 |
| 30% | 0.380 | 0.569 | 0.469 | 0.765 |

At the 20% budget, DeepSeek’s LRU hit rate was below Gemma’s and above Granite’s and Qwen’s. Its K = 4 request savings exceeded Qwen’s but not Gemma’s or Granite’s. The comparison JSON retains the exact reference files, including Gemma’s distinct chat calibration.

Commands from the repo root, using the same scratch cache and offline profiling environment as above:

```bash
sudo -n install -m 0600 /dev/null /var/lib/splice-swapfile
sudo -n fallocate -l 40G /var/lib/splice-swapfile
sudo -n mkswap /var/lib/splice-swapfile
sudo -n swapon /var/lib/splice-swapfile
HF_HUB_OFFLINE=0 python -I profiling/robust_fetch.py deepseek-ai/DeepSeek-V2-Lite --revision 604d5664dddd88a0433dbae533b7fe9472482de0
/usr/bin/time -v -o "$SCRATCH/swap-full.time" python -I profiling/profile_moe_locality.py --model deepseek-ai/DeepSeek-V2-Lite --tag cloud
sudo -n swapoff /var/lib/splice-swapfile
sudo -n rm -- /var/lib/splice-swapfile
```

Artifacts: `results/raw/phase1_moe_locality_deepseek-ai_DeepSeek-V2-Lite_cloud_20261202T180820Z.json` (full profile) and `results/raw/phase1_deepseek_v2_lite_swap_cloud.json` (memory measurements, pinned inputs, and model comparisons).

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

## 2026-12-13 — Priority 4: cold-quant accuracy pilot stopped at time gate

- **Source:** `devin/cold-quant-accuracy` off `origin/main` at `3da9ef9`; pilot ran from clean `af1631b`. Qwen/Qwen1.5-MoE-A2.7B revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`; DeepSeek skipped.
- **Method:** Native BF16 checkpoint baseline versus static INT4-hot and INT3- or INT2-cold, with 12 or 18 hot experts out of 60 per MoE layer. Rank by routing count in the 16,384-token WikiText-2 training calibration segment of the existing FP32 trace, breaking ties by expert ID. Neither test split contributes to the masks. Fake-quantize only routed expert linear weights, with the A5 preview's asymmetric uniform min-max groups of 64, and store the dequantized weights in BF16. This is a quality experiment, not a packed IQ2/IQ3 kernel or speed test.
- **Scoring:** Zero-shot GSM8K numeric exact match on the final marked answer; HumanEval pass@1 from a single greedy continuation, tested in a pinned Python Docker image without network or mounts, with a non-root user, read-only root filesystem and resource/time limits. Both use up to 256 generated tokens. All 1,319 GSM8K references parsed; the sandbox accepted a passing function and rejected failing and nonterminating functions.
- **Time gate:** The BF16 pilot scored the first and last item in each test split. GSM8K: 409 generated tokens in 102.1 s (4.01 tok/s), 0/2 exact matches. HumanEval: 431 generated tokens in 80.7 s including sandbox execution (5.34 tok/s effective), 0/2 passing. The pilot took 3m09s overall and peaked at 27,979,800 KiB RSS (26.68 GiB), no swap. These four scores are pilot diagnostics, not benchmark estimates. All timings and memory figures are cloud-VM measurements.
- **Decision:** The baseline alone extrapolates to 20.55 h; applying its measured per-benchmark time to all five setups projects 102.73 h for all 1,319 GSM8K and 164 HumanEval problems per setup. Quantized configurations were not timed. The proportional estimate at 6 h is 77 GSM8K and 9 HumanEval problems per setup; recommend **65 GSM8K and 8 HumanEval** (about 5.06 h at the baseline rate) to leave headroom for quantization setup and decode-length variance, only with approval. No subset or full accuracy run was started; the INT3 vs INT2 accuracy decision remains open.
- **Checks and cleanup:** Unit suite: 45 tests, `OK`. All eight checkpoint shards removed, with 107 GiB free afterward. Summary: `results/raw/phase1_cold_quant_accuracy_cloud_20261213T171108Z.json` (`status: projected_over_budget`, `accuracy: null`, `git.dirty: false`; recorded source hashes verified).

```bash
python -I profiling/eval_cold_quant.py --calibration-trace "$CALIBRATION_TRACE" \
  --threads 8 --pilot-problems 2 --max-hours 6 --tag cloud
```
