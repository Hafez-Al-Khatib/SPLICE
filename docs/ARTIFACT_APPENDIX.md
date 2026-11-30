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
| Level Zero **headers** / oneAPI Base Toolkit | ❌ missing | `bench_nvme_usm` uses a run-time-loaded ABI subset instead (`runtime/include/splice/level_zero_dyn.hpp`) |
| SYCL compiler (`icpx`/`icx`, DPC++) | ❌ missing | no `sycl::malloc_shared` or SYCL-kernel tests possible yet |
| OpenCL ICD loader | ✅ | 3.0.6.0 |
| Vulkan loader | ✅ | 1.4.313.0 |
| OpenVINO (Python/C++ dev) | ❌ missing | only the driver-store NPU plugin 2024.4 exists |
| DirectStorage runtime (`dstorage.dll`) | ❌ missing | NuGet SDK not installed; Windows **IoRing** used instead |
| Windows IoRing | ✅ | `QueryIoRingCapabilities`: MaxVersion **IORING_VERSION_4 (400)**, SQ ≤ 65536, CQ ≤ 131072; header `ioringapi.h` in SDK 10.0.26100.0 |
| Linux io_uring | ⚠️ not testable | host is Windows. WSL2 Ubuntu-24.04 kernel 6.6.87.2 supports io_uring, but the distro has no g++/cmake/liburing headers (not installed; needs sudo) and WSL I/O is virtualised, so it is unsuitable for numbers |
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
| Qwen1.5-MoE-A2.7B (spec typo: "Qwen2.5-MoE" → 404) | `Qwen/Qwen1.5-MoE-A2.7B` @ `1a758c50ecb6` | 28.63 GB | ⏳ downloading since 2026-11-30 (`robust_fetch.py`, ~0.6–1.4 MB/s) |
| DeepSeek-V2-Lite | `deepseek-ai/DeepSeek-V2-Lite` @ `604d5664dddd` | 31.41 GB | ❌ not downloaded (bandwidth) |
| Granite-3.1-1B-A400M (fallback) | `ibm-granite/granite-3.1-1b-a400m-base` @ `408b6e90baab` | 2.67 GB | ✅ complete 2026-11-30 (both shards sha256-verified; 1.99 GB fetched 27 Nov, the last 0.52 GB on 30 Nov) |
| Qwen2.5-0.5B (draft) | `Qwen/Qwen2.5-0.5B` @ `060db6499f32` | 0.99 GB | ❌ not downloaded |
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

## E. Known deviations from the charter
1. **Windows-first measurements.** The charter asks for Ubuntu 24.04 first. No native Linux install
   exists on the testbed, so all Phase 2 numbers are Windows (IoRing/IOCP). The io_uring backend is
   implemented but untested.
2. **No SYCL / OpenVINO dev stack.** Zero-copy is validated with the Level Zero copy engine reading
   DMA-written `zeMemAllocShared` pages, not with a SYCL compute kernel or an OpenVINO NPU remote
   tensor.
3. **No initial git commit yet.** Result JSONs carry `git.commit = null` plus per-file sha256. Make
   the first commit and re-run so results carry a commit hash.
