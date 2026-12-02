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

Artifacts: `results/raw/phase1_moe_locality_Qwen_Qwen3-30B-A3B_cloud_20261202T182530Z.json` (smoke) and `results/raw/phase1_qwen3_30b_full_oom_cloud.json` (default-run stop, memory measurements, and reference metrics).
