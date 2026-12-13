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

## 2026-12-07 — Baseline and Qwen3-30B-A3B tracer RSS fix

- **Baseline:** `4322024`, Python 3.13.18, CPU PyTorch 2.8.0+cpu and transformers 4.56.2. All 39 tests and the clean synthetic dry run passed. [Actions run 47727773861](https://github.com/Hafez-Al-Khatib/SPLICE/actions/runs/47727773861) passed Linux (Python and GCC) and Windows (MSVC).
- **Smoke setup:** Same 8-CPU cloud VM, checkpoint `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, cached corpora, and 5,120 tokens in each run. The baseline used clean commit `4322024` and 24 GiB of temporary swap; both fixed runs used clean commit `afd1339` and no swap. All three exited 0 and reported router reconstruction agreement 1.0000. These RSS and timing measurements describe the cloud VM, not the SPLICE laptop.

| Smoke run | GNU time peak RSS (KiB) | Summary `memory.peak_rss_bytes` (B) | Collection (s) |
|---|---:|---:|---:|
| Baseline FP32 | 31,803,860 | 4,208,324,608 (current RSS; old bug) | 146 |
| Fixed FP32 (default) | 14,458,912 | 14,805,925,888 | 155 |
| Fixed BF16 with glibc threshold | 4,208,820 | 4,309,831,680 | 859 |

The like-for-like FP32 process high-water mark fell from 30.33 to 13.79 GiB (55% lower). The BF16 run reached 4.01 GiB but was slower on this VM; it also used the glibc threshold, so the further reduction is not an isolated dtype measurement. Agreement checks the reconstructed router against the forward route at the selected precision; it does not assert FP32/BF16 prediction parity. Peak RSS in the smoke is not a guarantee for the full batch configuration.

```bash
/usr/bin/time -v python -I profiling/profile_moe_locality.py --model Qwen/Qwen3-30B-A3B --max-batches 1 --calib-tokens 2048 --eval-tokens 1024 --tag cloud
MALLOC_MMAP_THRESHOLD_=131072 /usr/bin/time -v python -I profiling/profile_moe_locality.py --model Qwen/Qwen3-30B-A3B --max-batches 1 --calib-tokens 2048 --eval-tokens 1024 --tag cloud --dtype bf16
MALLOC_MMAP_THRESHOLD_=131072 python -I -m unittest discover -s profiling/tests -v
```

The fixed suite passed 41 tests. Smoke JSONs and traces are scratch-only. The temporary swapfile was disabled and removed before the fixed runs.

## 2026-12-07 — T3 Experiment A: rejected-token routing for Qwen1.5-MoE

This replaces the earlier branch-only prerequisite stop. The FP32 target profile at clean commit `afd1339` collected 40,960 tokens with router reconstruction agreement 1.0000. Qwen1.5-MoE-A2.7B revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9` and Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987` reproduced **α = 0.75407697** in both the profile and the independent draft-confidence pass (24,528 evaluation positions, excluding sequence ends).

At clean commit `da48cf0`, the packed causal-mask run routed all **6,032** rejected draft tokens after their true prefixes. Brute force agreed on **1,536/1,536 layer-token expert sets** over 64 randomly selected rejections (1.000000; threshold 0.999). Mean overlap with the recorded true next token was **1.746 of 4** experts across the 24 layers, ranging from **1.558** at layer 3 to **2.626** at layer 0 (zero-based). The per-layer means and validation results are in `results/raw/phase1_rejected_routing_Qwen_Qwen1.5-MoE-A2.7B_cloud_20261207T131757Z.json`.

The Stage-1 simulation at the same clean commit uses measured routing only for the first rejected proposal in each window; positions after it retain the pessimistic same-domain substitute. The table shows **modeled SSD bytes per accepted token, relative to K=1**, at 12 cache slots per layer (both 20% and 3k). The bounds are routing scenarios, not statistical intervals. α-EMA overhead is the model input used by the controller, not measured hardware latency.

| Policy | Optimistic | Pessimistic | Measured first rejection |
|---|---:|---:|---:|
| Fixed K=1 | 0.0% | 0.0% | 0.0% |
| Fixed K=2 | −3.2% | +15.1% | +4.8% |
| Fixed K=3 | −6.0% | +24.8% | +17.8% |
| Fixed K=4 | −2.5% | +35.8% | +31.4% |
| Fixed K=5 | +7.4% | +47.8% | +45.3% |
| Confidence stop θ=0.2 | −5.3% | +15.5% | +9.4% |
| Confidence stop θ=0.4 | −6.3% | +4.8% | +1.0% |
| Confidence stop θ=0.6 | −6.2% | −1.0% | −3.0% |
| Confidence stop θ=0.8 | −5.4% | −3.5% | −4.3% |
| α-EMA, 0 ms | −2.6% | +4.5% | +1.7% |
| α-EMA, 5 ms | −3.7% | +8.2% | +3.8% |
| α-EMA, 10 ms | −4.1% | +11.6% | +6.0% |
| α-EMA, 20 ms | −4.9% | +18.6% | +11.2% |

Fixed K=4 measured routing was near the pessimistic byte-cost scenario; it reduced modeled I/O rounds by 60.9% but increased modeled I/O time by 7.6%. At θ=0.6 the corresponding changes were −45.7% rounds and −13.9% modeled I/O time. The full table, including rounds and time, is in `results/raw/stage1_rejected_routing_Qwen1.5-MoE_cloud_20261207T132306Z.json`.

Reproduction commands (from the repository root; `TRACE`, `DRAFT`, `REJECTED` and `SHAPE_SUMMARY` are the generated scratch files):

```bash
python -I profiling/profile_moe_locality.py --model Qwen/Qwen1.5-MoE-A2.7B --draft-model Qwen/Qwen2.5-0.5B --tag cloud
python -I profiling/draft_confidence.py "$TRACE" --draft Qwen/Qwen2.5-0.5B --expect-alpha 0.75408 --tag cloud
python -I profiling/rejected_routing.py "$TRACE" --draft "$DRAFT" --tag cloud
python -I profiling/stage1_analysis.py spec "$TRACE" --draft "$DRAFT" --rejected-routing "$REJECTED" --shape-summary "$SHAPE_SUMMARY" --thetas 0.2 0.4 0.6 0.8 --tag cloud
```

The new profile and draft-confidence JSONs, NPZs and corpora remain scratch-only. No existing results were changed. The FP32 profile peaked at 8,977,428 KiB and rejected routing at 12,648,340 KiB (GNU `time -v`, cloud VM telemetry, no swap). Downloaded Qwen weights were removed after Experiment A. Experiment B and Priority 3 were not started.

## Experiment B — Qwen3-30B-A3B with Qwen3-0.6B

The unchanged FP32 profile completed all five batches: 40,960 tokens, router reconstruction agreement 1.0000, and original Gate 1 passed (dynamic locality and deduplication passed; static skew did not). Target revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`; draft revision `c1899de289a04d12100db370d81485cdf75e47ca`. The profile and independent draft-confidence pass matched at alpha **0.7029517286** across 24,528 valid next-token positions, with 7,286 disagreements and no mismatches in the checked vocabulary.

The full profile peaked at 8,134,536 KiB RSS (7.76 GiB); draft confidence peaked at 8,117,708 KiB (7.74 GiB). Target collection took 1,433 s, excluding a session suspension during subsequent analysis. These are cloud VM measurements, not SPLICE laptop measurements. No swap was used.

Stage-1 Gate-1 LRU hit rates at C/k = 1, 2, 3, 4 were 43.2%, 59.5%, 70.4%, 77.9%; the corresponding lifts over uniform were 39.4%, 53.7%, 63.6%, 70.5%. At C=3k, one-layer MRU prefetch at m=1, 2, 4, 8 produced 104.9/114.6, 95.0/115.6, 73.0/118.2, 28.8/138.4 demand misses/total fetches per token, versus 113.6/113.6 for plain LRU. The Stage-1 spec summary reports both routing scenarios; at C=3k, fixed K=4 changed modeled bytes per accepted token by -7.4% optimistic or +69.0% pessimistic versus K=1. Confidence stop at theta=0.8 changed them by -5.8% or -0.6%, respectively.

**Measured rejected routing stopped on time, not memory.** After 13m 47s, the process had read 115.2 GB from storage (Linux process I/O accounting), was near the end of its second checkpoint sweep, and had not completed the first sequence and its validation prefixes. Peak RSS at termination was 7,145,264 KiB (6.81 GiB); no swap was used. The stock path reloads weights for up to 48 packed sequence forwards plus 64 independent validation forwards. Even the faster second sweep was taking several minutes, projecting roughly 8–10 hours at that pace rather than the original smoke-based estimate. No validated rejected-routing NPZ, agreement, layer overlap, or measured speculation row was produced. No batching or algorithm changes were made.

The profile and draft-confidence summaries record clean commit `7cc5c76`, Gate-1 and staging record `b86b1bf`, and bounds-only speculation records `4eba01b`. All new summaries are under `results/raw/`; both the full target trace (`Qwen_Qwen3-30B-A3B_20261207T231322Z.npz`) and draft NPZ remain in scratch. All 16 target shards and the single draft shard were removed after the runs.

## Priority 3 — Stage-1 parity across five models

Used the new Qwen3 full-trace Gate-1 and staging summaries from Experiment B and the preserved full DeepSeek-V2-Lite trace (`deepseek-ai_DeepSeek-V2-Lite_20261202T180620Z.npz`). DeepSeek Gate-1 and staging ran offline from clean commit `7cc5c76` with `--tag DeepSeek-V2-Lite_cloud`; no model weights were needed. Retained the existing Gemma-4 chat-calibrated, Granite and Qwen1.5 Stage-1 summaries.

**Gate-1 LRU lift over uniform:** fraction of the misses under uniform routing that LRU avoids at the same capacity. At Granite C=4k the layer fits, so uniform misses are zero and lift is undefined.

| Model | C=1k | C=2k | C=3k | C=4k |
|---|---:|---:|---:|---:|
| DeepSeek-V2-Lite | 22.3% | 31.1% | 37.8% | 42.3% |
| Gemma-4-26B-A4B | 37.6% | 57.7% | 69.8% | 77.0% |
| Granite-3.1-1B-A400M | 29.6% | 51.1% | 69.2% | Fits |
| Qwen1.5-MoE-A2.7B | 11.7% | 14.5% | 18.6% | 21.4% |
| Qwen3-30B-A3B | 39.4% | 53.7% | 63.6% | 70.5% |

**One-layer MRU prefetch-width frontier at C=3k:** demand misses / total fetches per token, summed across MoE layers. Qwen1.5 has k=4, so m=2 and m=k/2 are the same configuration. The staging summaries also retain the 20% capacity, two-layer lookahead, low-priority insertion, and staging-ring comparisons.

| Model | LRU | m=1 | m=2 | m=k/2 | m=k |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V2-Lite | 69.8/69.8 | 62.0/70.6 | 53.3/71.5 | 43.9/72.8 | 19.3/85.4 |
| Gemma-4-26B-A4B | 58.9/58.9 | 54.9/61.4 | 51.5/64.6 | 45.5/73.2 | 36.5/100.7 |
| Granite-3.1-1B-A400M | 14.8/14.8 | 14.0/15.1 | 13.1/15.3 | 10.7/15.9 | 4.5/19.7 |
| Qwen1.5-MoE-A2.7B | 62.5/62.5 | 50.3/64.0 | 38.3/66.4 | 38.3/66.4 | 19.7/78.1 |
| Qwen3-30B-A3B | 113.6/113.6 | 104.9/114.6 | 95.0/115.6 | 73.0/118.2 | 28.8/138.4 |

`python -I paper/scripts/plot_phase1.py --stage1` generates `docs/figures/phase1_stage1_lift.{png,svg}` and `docs/figures/phase1_stage1_frontier.{png,svg}`. The offline check verified five labels in each Stage-1 SVG and regenerated the six existing Gemma-4 plot outputs in scratch. The I/O model generated five distinct model sections in Markdown and JSON, using the latest eligible Qwen3 profile once. Both traces remain in scratch; no model weights or NPZs were committed.
