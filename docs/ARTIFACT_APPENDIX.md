# Artifact Appendix (reproducibility checklist)

Machine-readable source of truth: `results/raw/env_inventory_*.json` (regenerate with
`python -I profiling/env_inventory.py`). Every result JSON also embeds the `hardware` and `software`
blocks plus git status and per-file sha256 of the code that produced it (`schema: splice-telemetry/1`).

## A. Testbed (recorded 2026-11-27)

| Component | Value |
|---|---|
| System | ASUS Zenbook Duo **UX8406CA** (BIOS UX8406CA.313, 2026-02-02) |
| CPU | Intel Core Ultra 9 **285H** (Arrow Lake-H): 16 cores / 16 threads (6 P + 8 E + 2 LP-E), no SMT |
| Memory | 32 GB LPDDR5X (Micron MT62F2G32D4DS-023), rated 8533 MT/s, **configured 7467 MT/s**; OS-visible 31.37 GiB |
| iGPU | Intel **Arc 140T**, driver **32.0.101.8132** (2025-09-19); Level Zero UMD `ze_intel_gpu64.dll` 23.20.101.8132, **L0 API 1.6** |
| iGPU memory (L0) | device-visible **16.37 GiB** (≈ 52% of RAM: the Windows default budget); **`maxMemAllocSize` = 4 GiB − 8 KiB**; largest single `zeMemAllocShared` that succeeded: 3 GiB (4 GiB → `0x78000009 UNSUPPORTED_SIZE`) |
| NPU | Intel **AI Boost** (PCI 8086:7D1D), driver **32.0.100.4023** (2025-04-23); `npu_level_zero_umd.dll` 32.0.100.4023, **L0 API 1.12**, maxAlloc 16 GiB; `npu_driver_compiler.dll` 31.0.0422.152819; bundled OpenVINO NPU plugin 2024.4.0.16579 (driver store, not a dev install) |
| NVMe | **WD PC SN740 SDDPNQE-2T00-1202** (2 TB, PCIe 4.0 x4, DRAM-less/HMB), firmware 73117000; 512 B logical/physical sectors; adapter MaximumTransferLength **2 MiB** |
| OS | Windows 11 Home, **build 26300** (64-bit) |
| Power | AC power, "Balanced" scheme (no changes made) |
| Network (for downloads only) | Wi-Fi 2.4 GHz 802.11n, 35–40% signal, 6–13 Mbps link rate. Effective HF downloads were 0.01–0.25 MB/s, which blocked the 29–31 GB checkpoints on 2026-11-27. |

## B. Software, drivers, toolchains: installed vs. missing

| Item | Status | Version / note |
|---|---|---|
| Level Zero loader (`System32\ze_loader.dll`) | ✅ installed | 1.24.1 (NPU driver also ships a private loader 1.21.9) |
| Level Zero **headers** / oneAPI Base Toolkit | ❌ missing (native fallback PASS) | `bench_nvme_usm` and `l0_usm_kernel_probe` use the runtime-loaded ABI subset in `runtime/include/splice/level_zero_dyn.hpp`; `l0_usm_kernel_probe` compiles kernels via `OpenCL.dll` → native Zebin ELF → `zeModuleCreate`. Offline installer (`2026.0.0.193`) cached awaiting UAC elevation |
| SYCL compiler (`icpx`/`icx`, DPC++) | ❌ missing (pending UAC) | `benchmarks/sycl_usm_probe.cpp` upgraded for Level Zero GPU selector + cold/warm compute verify; `icpx` awaiting UAC elevation of cached oneAPI installer. Gate-2 compute-kernel zero-copy closed natively by `l0_usm_kernel_probe` |
| OpenCL ICD loader | ✅ | 3.0.6.0 (used by `l0_usm_kernel_probe` `clBuildProgram` → native Zebin binary) |
| Vulkan loader | ✅ | 1.4.313.0 |
| OpenVINO (Python dev `.venv/`) | ✅ (installed 2026-11-30) | `.venv/` on Python 3.11.6: `openvino 2026.5.0`, `openvino-genai 2026.5.0.0`, `openvino-tokenizers 2026.5.0.0`, `huggingface-hub 2.5.0`, `numpy 2.4.6`; exposes `['CPU', 'GPU', 'NPU']` |
| DirectStorage runtime (`dstorage.dll`) | ❌ missing | NuGet SDK not installed; Windows **IoRing** used instead |
| Windows IoRing | ✅ | `QueryIoRingCapabilities`: MaxVersion **IORING_VERSION_4 (400)**, SQ ≤ 65536, CQ ≤ 131072; header `ioringapi.h` in SDK 10.0.26100.0 |
| Linux io_uring | ⚠️ WSL2 functional PASS | Host is Windows; WSL2 `Ubuntu-24.04` (kernel `6.6.87.2-microsoft-standard-WSL2`) has `g++ 13.3.0`, `cmake 3.28.3`, `pkg-config 1.8.1`, `liburing-dev 2.5-1build1`. All 48+4 functional configs passed (0 errors; `virtualized_io: true`, `paper_timing_eligible: false`; bare-metal Ubuntu pending) |
| MSVC | ✅ | VS Build Tools 2022, toolset 14.44.35207 |
| CMake / Ninja | ✅ (VS-bundled, not on PATH) | CMake 3.31.6-msvc6 |
| Windows SDK | ✅ | 10.0.26100.0 |
| GCC / Clang / NVCC | ❌ | not on PATH |
| Git | ✅ | 2.51.0.windows.2 |
| uv | ✅ | 0.11.23 |
| Ollama | ✅ | 0.40.16 (models: `gemma4:26b` Q4_K_M 18.0 GB, `qwen3-vl:8b`) |
| Python 3.13 (used for SPLICE) | ✅ | 3.13.7: torch **2.8.0+cpu**, transformers **4.56.2**, safetensors 0.6.2, huggingface_hub 0.35.3, numpy 2.2.6, pyarrow 21.0.0, threadpoolctl 3.6.0 (no accelerate/datasets/openvino) |
| Python 3.11 (not used) | ✅ | 3.11.6: torch 2.12.0+cpu, transformers 5.0.0. ⚠️ transformers 5.x fuses MoE expert weights, and the layer-streaming tracer targets the 4.5x per-expert layout |
| PyTorch XPU (Arc iGPU) | ⚠️ not in the system Pythons | both system torch builds are CPU-only. A separate local environment with torch 2.8.0+xpu (§D.1) ran the Gemma-4 XPU cross-check and the A5 preview |

## C. Models and datasets (pinned revisions)

`profiling/fetch_assets.py` / `profiling/robust_fetch.py` fetch only safetensors, JSON and tokenizer
files (never `*.py` remote code or pickle `*.bin`). Revisions are pinned in
`results/raw/assets_manifest.json` once a download completes.

| Asset | HF repo @ revision | Size | Status 2026-11-27 |
|---|---|---|---|
| Qwen1.5-MoE-A2.7B (spec typo: "Qwen2.5-MoE" → 404) | `Qwen/Qwen1.5-MoE-A2.7B` @ `1a758c50ecb6` | 28.64 GB | ✅ complete 2026-11-30 (cached in `~/.cache/splice_models/`) |
| DeepSeek-V2-Lite | `deepseek-ai/DeepSeek-V2-Lite` @ `604d5664dddd` | 31.41 GB | ❌ not downloaded yet |
| Granite-3.1-1B-A400M (fallback) | `ibm-granite/granite-3.1-1b-a400m-base` @ `408b6e90baab` | 2.67 GB | ✅ complete 2026-11-30 (both shards sha256-verified; 1.99 GB fetched 27 Nov, the last 0.52 GB on 30 Nov) |
| Qwen2.5-0.5B (draft) | `Qwen/Qwen2.5-0.5B` @ `060db6499f32` | 1.00 GB | ✅ complete 2026-11-30 (cached in `~/.cache/splice_models/`) |
| Qwen2.5-Coder-0.5B-Instruct INT4 (OpenVINO NPU/iGPU/CPU draft; `Qwen2.5-0.5B-Instruct-int4-ov` → 404) | `OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov` @ `339876973306` | 348.8 MB | ✅ complete 2026-11-30 (16 files, `openvino_model.bin` sha256-verified) |
| Gemma-4-26B-A4B (GGUF, Ollama) | local Ollama blob `sha256-7121486771cb…` | 17.99 GB | ✅ local (used read-only for layout and I/O tests and for the Ollama baseline) |
| WikiText-2 raw (test, train) | `Salesforce/wikitext` @ `b08601e04326` | 0.7 / 6.4 MB | ✅ |
| GSM8K (test) | `openai/gsm8k` @ `740312add88f` | 0.4 MB | ✅ |
| HumanEval | `openai/openai_humaneval` @ `7dce6050a7d6` | 0.08 MB | ✅ |

## D. How to reproduce each result

All commands run from the repo root. Large and raw outputs go to the *run dir*
(`%TEMP%\splice_runs` on Windows, `/tmp/splice_runs` on Linux; override with `SPLICE_RUN_DIR`).
Compact summaries go to `results/raw/`.

```bash
# Phase 1 — tests + synthetic dry run (seconds)
python -I -m unittest discover -s profiling/tests -v
python -I profiling/profile_moe_locality.py --dry-run

# Phase 1 — real checkpoint (after download); bounded smoke test first
python -I profiling/robust_fetch.py ibm-granite/granite-3.1-1b-a400m-base
python -I profiling/profile_moe_locality.py --model ~/.cache/splice_models/ibm-granite--granite-3.1-1b-a400m-base --max-batches 2 --calib-tokens 4096 --eval-tokens 2048
python -I profiling/profile_moe_locality.py --model qwen1.5-moe-a2.7b --draft-model qwen2.5-0.5b

# Phase 2 — build (Windows: Visual Studio generator; Linux: cmake + liburing-dev)
cmake -S benchmarks -B build/bench -G "Visual Studio 17 2022" -A x64
cmake --build build/bench --config Release

# Phase 2 — runs (bounded; ~2 min sweep, creates and deletes a 4 GiB temp file)
python -I benchmarks/gguf_expert_extents.py <model.gguf> <run_dir>/extents.csv --summary-json <run_dir>/layout.json
build/bench/Release/bench_nvme_usm.exe --file-gib 4 --bytes-per-cfg-gib 0.5 --max-secs 2 --extents-csv <run_dir>/extents.csv --extents-file <model.gguf> --json <run_dir>/bench.json
python -I benchmarks/run_benchmarks.py --nvme-json <run_dir>/bench.json --layout-json <run_dir>/layout.json
python -I benchmarks/run_benchmarks.py --control-plane --l0-probes
python -I benchmarks/ollama_baseline.py --model gemma4:26b
python -I paper/scripts/io_budget_model.py
python -I profiling/env_inventory.py
```

Expected wall times on the testbed: unit tests ≈ 15 s; dry run ≈ 40 s; NVMe sweep ≈ 2 min (+ thermal
pauses); control plane ≈ 30 s; Ollama baseline ≈ 1 min (first load ≈ 35 s).

### D.1 Phase 1 on a local GGUF MoE (Gemma-4-26B-A4B via Ollama), as run on 2026-11-27

`profiling/gguf_moe.py` needs a Python with **transformers ≥ 5.9** (ships `models/gemma4`) and torch.
On the testbed this was a separate local environment: Python 3.11.6, torch 2.8.0+xpu, transformers 5.9.0,
numpy 2.4.6, pyarrow 24.0.0. It was run read-only (`python -B -I`), and the trace records these versions in
`meta.trace_env`. The analysis step runs in the main Python 3.13 environment.

```bash
GG=~/.ollama/models/blobs/sha256-7121486771cbfe218851513210c40b35dbdee93ab1ef43fe36283c883980f0df
python -B -I profiling/gguf_moe.py selftest  --gguf $GG                  # dequantizer + tokenizer sanity
python    -I profiling/gguf_moe.py reference --gguf $GG --out ref.json   # Ollama greedy + logprobs (local API)
python -B -I profiling/gguf_moe.py validate  --gguf $GG --reference ref.json --out val.json   # ~5 min
python    -I profiling/gguf_moe.py tokens    --gguf $GG --out tokens.npz                      # 40,960 tokens
python -B -I profiling/gguf_moe.py trace     --gguf $GG --tokens tokens.npz --out gemma4_trace.npz   # ~35 min CPU
# instruction-tuned model: calibrate on chat-format QA (local SciQ/TruthfulQA/PubMedQA), then merge
python    -I profiling/gguf_moe.py tokens    --gguf $GG --only-calib --calib-source chat --out calib_tokens.npz
python -B -I profiling/gguf_moe.py trace     --gguf $GG --tokens calib_tokens.npz --out calib_trace.npz           # ~18 min
python    -I profiling/merge_traces.py --out main.npz --model gemma4-26b-a4b-q4km --take calib=calib_trace.npz --take gsm8k,humaneval=gemma4_trace.npz
python    -I profiling/profile_moe_locality.py --trace-in main.npz --expert-shape 2816,704 --tag chatcalib
# optional iGPU cross-check (PyTorch XPU): same layers, 8 sequences
python -B -I profiling/gguf_moe.py trace     --gguf $GG --tokens calib_tokens.npz --out xpu8.npz --device xpu --max-seqs 8 --lookahead 1
# A5 preview: cold 80% experts fake-quantized (hot 20% from calibration kept as shipped); ~8-12 min each on XPU
for b in 0 2 3; do python -B -I profiling/gguf_moe.py trace --gguf $GG --tokens tokens.npz --domains gsm8k,humaneval --device xpu \
    --lookahead 1 --expert-bits $b --hot-trace calib_trace.npz --hot-frac 0.2 --out a5_$b.npz; done
python    -I profiling/a5_preview_report.py --base a5_0.npz --variant cold_int2=a5_2.npz --variant cold_int3=a5_3.npz
python    -I profiling/bootstrap_ci.py main.npz && python -I profiling/extra_cache_analysis.py main.npz
python    -I paper/scripts/plot_phase1.py --tag gemma4_26b && python -I paper/scripts/io_budget_model.py
```

Validation result: `results/raw/phase1_gguf_validation_gemma4_26b_*.json`. On 77 generated tokens over 4
prompts, argmax agreement with Ollama is 98.96% and the mean log-prob error is 0.0106 nats.

### D.2 Handoff H1–H3 runs (2026-11-30)

```bash
# H1 — Native Level Zero compute-kernel zero-copy probe (32 MiB IoRing DMA -> zeMemAllocShared -> Arc 140T kernel)
# Arguments: <pattern file> [--json PATH] [--trials N] (16 x 2 MiB blocks and 10 warm passes are fixed;
# --trials N adds N fresh-buffer vs reused-buffer cold/warm trials, as in the 2026-12-01 n = 30 run).
# 1) write a pattern file and keep it (bounded sweep; 1 GiB is enough)
build/bench/Release/bench_nvme_usm.exe --file <run_dir>/splice_pattern_1g.bin --file-gib 1 --keep-file --quick --no-l0
# 2) probe (set ZE_ENABLE_VALIDATION_LAYER=1 ZE_ENABLE_PARAMETER_VALIDATION=1 to check the L0 ABI subset)
build/bench/Release/l0_usm_kernel_probe.exe <run_dir>/splice_pattern_1g.bin --json <run_dir>/l0_kernel.json
python -I benchmarks/run_benchmarks.py --l0-kernel-json <run_dir>/l0_kernel.json
# 3) delete <run_dir>/splice_pattern_1g.bin afterwards

# H1 (optional once icpx is installed via UAC-elevated oneAPI installer)
icpx -fsycl -O2 benchmarks/sycl_usm_probe.cpp -Iruntime/include -o <run_dir>/sycl_usm_probe.exe
<run_dir>/sycl_usm_probe.exe <run_dir>/splice_pattern_1g.bin --json <run_dir>/sycl_probe.json
python -I benchmarks/run_benchmarks.py --sycl-json <run_dir>/sycl_probe.json

# H2 — OpenVINO NPU / iGPU / CPU draft latency & NPU+GPU concurrency (.venv on Python 3.11.6)
.venv/Scripts/python.exe -I benchmarks/npu/bench_npu_draft.py
.venv/Scripts/python.exe -I benchmarks/npu/bench_npu_draft.py --devices NPU --tokens 64 --burst-trials 4 --npu-max-prompt 128 --npu-min-resp 64 --npu-turbo --tag npu_shortctx_turbo

# O7 (2026-12-07) — Symmetric-INT4 export of cached Qwen/Qwen2.5-0.5B + NPU/iGPU/CPU & concurrency re-run
python benchmarks/npu/export_sym_int4.py --group-size 128 --out-dir <run_dir>/ov_models/qwen2.5-0.5b-int4-sym-g128
python benchmarks/npu/export_sym_int4.py --group-size -1  --out-dir <run_dir>/ov_models/qwen2.5-0.5b-int4-sym-cw
.venv/Scripts/python.exe -I benchmarks/npu/bench_npu_draft.py --model-dir <run_dir>/ov_models/qwen2.5-0.5b-int4-sym-g128 --tag qwen25_05b_int4_sym_g128
.venv/Scripts/python.exe -I benchmarks/npu/bench_npu_draft.py --model-dir <run_dir>/ov_models/qwen2.5-0.5b-int4-sym-g128 --devices NPU --npu-turbo --tag qwen25_05b_int4_sym_g128_turbo
.venv/Scripts/python.exe -I benchmarks/npu/bench_npu_draft.py --model-dir <run_dir>/ov_models/qwen2.5-0.5b-int4-sym-cw --tag qwen25_05b_int4_sym_cw
.venv/Scripts/python.exe -I benchmarks/npu/bench_npu_draft.py --model-dir <run_dir>/ov_models/qwen2.5-0.5b-int4-sym-cw --devices NPU --npu-turbo --tag qwen25_05b_int4_sym_cw_turbo

# H3 — Linux io_uring verification; the script takes no arguments and detects WSL2 vs bare metal itself.
# Output: phase2_linux_iouring_functional_{wsl2,linux_native}_*.json. WSL2 files are functional only and are skipped by
# the paper scripts; plot a bare-metal file with: python -I paper/scripts/plot_phase2.py <linux_native json>.
bash benchmarks/linux/run_linux_iouring.sh
```

### D.3 Stage-1 simulations (2026-12-01; traces from D.1 and the Phase-1 runs, no new hardware)

```bash
# 1) per-position draft confidence for Qwen1.5-MoE (rebuilds the evaluation sequences; aborts unless alpha reproduces)
python -I profiling/draft_confidence.py <run_dir>/traces/Qwen_Qwen1.5-MoE-A2.7B_<utc>.npz --draft Qwen/Qwen2.5-0.5B --expect-alpha 0.75408
# 2) Gate 1 with capacity in units of k (all three models)
python -I profiling/stage1_analysis.py gate <gemma trace> <granite trace> <qwen trace>
# 3) prefetch staging ring vs LRU vs naive prefetch (one model per call)
python -I profiling/stage1_analysis.py staging <trace>
# 4) acceptance-aware speculation, adaptive K and causal truncation (real drafts for Qwen; iid alphas otherwise)
python -I profiling/stage1_analysis.py spec <qwen trace> --draft <run_dir>/traces/Qwen_Qwen1.5-MoE-A2.7B_<utc>_draft.npz
python -I profiling/stage1_analysis.py spec <gemma or granite trace>
```

Outputs: `phase1_draft_confidence_*`, `stage1_gate_all_*`, `stage1_staging_*`, `stage1_spec_*` in `results/raw/`.
I/O times in the spec and staging summaries are a *model* (Phase-2 fit, IQ2_XXS-sized experts).

## E. Known deviations from the charter
1. **Windows-first + WSL2 functional `io_uring`.** All paper-eligible Phase 2 I/O numbers remain Windows (`IoRing`/`IOCP`) until a bare-metal Ubuntu 24.04 boot runs `benchmarks/linux/run_linux_iouring.sh` (it detects bare metal itself) (`plot_phase2.py` accepts that file as an argument since 2026-12-01). WSL2 `Ubuntu-24.04` functionally verifies the `liburing` build, `io_uring` async SQ/CQ path, and data-integrity checks (`virtualized_io: true`, `paper_timing_eligible: false`).
2. **Gate-2 compute zero-copy closed natively; `icpx` & OpenVINO RemoteTensor pending.** Gate-2 GPU compute-kernel zero-copy verification is closed on Windows by `l0_usm_kernel_probe.exe` (Arc 140T native Zebin via `OpenCL.dll` + `zeModuleCreate` reading `IoRing`-DMA-written `zeMemAllocShared` pages, with 1-bit corruption self-test); `sycl_usm_probe.cpp` is ready for `icpx` once UAC completes. OpenVINO NPU draft latency and NPU+iGPU concurrency are verified via `.venv/`; explicit NPU `RemoteTensor` zero-copy remains future work.
3. **Commit provenance.** Pre-commit Phase 1/2 runs from 2026-11-27 carry `git.commit = null`; all new 2026-11-30 runs (`phase2_l0_kernel_probe_*`, `phase0_npu_draft_*`, `phase2_linux_iouring_functional_*`) carry exact non-null `git.commit`, `branch`, `dirty: false`, and per-file `sha256`.
