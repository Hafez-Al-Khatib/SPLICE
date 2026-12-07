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
