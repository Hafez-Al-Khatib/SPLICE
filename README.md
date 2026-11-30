# SPLICE

**Speculative Prefetching & Lock-free Interconnect for Coalesced Experts**: a storage-offloaded,
unified-memory Mixture-of-Experts (MoE) inference runtime for AI PCs (Intel Core Ultra NPU + Arc iGPU
+ host CPU + PCIe 4.0 NVMe, all sharing LPDDR5X).

![SPLICE architecture](docs/figures/splice_system_diagram.webp)

- **Tier 0 (NPU + CPU):** pinned draft model, dense attention, shared experts, routers, Markov tables.
- **Tier 1 (iGPU, USM):** calibrated hot experts (INT4), executed zero-copy.
- **Tier 2 (NVMe):** cold experts (INT2) as 4 KiB-aligned blobs, DMA'd straight into iGPU-visible
  USM ring buffers. Expert reads are de-duplicated across K speculative tokens and prefetched by
  cross-layer lookahead.

Read [`START_HERE.md`](START_HERE.md) first (charter + invariants), then
[`docs/ARCHITECTURE_HANDOFF.md`](docs/ARCHITECTURE_HANDOFF.md) (spec + errata),
[`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md) (measured results) and
[`docs/PAPER_OUTLINE.md`](docs/PAPER_OUTLINE.md) (claims ↔ metrics). Open tasks that need system
installs or another OS are in [`docs/HANDOFF_ANTIGRAVITY.md`](docs/HANDOFF_ANTIGRAVITY.md).
The design revised after Gate 1 and the Antigravity review is [`docs/DESIGN_V2.md`](docs/DESIGN_V2.md).

## Status

| Phase | Gate | State |
|---|---|---|
| 1. MoE locality profiling | power-law skew + measurable K-token dedup on Qwen1.5-MoE / DeepSeek-V2-Lite | **run on Gemma-4-26B-A4B** (local GGUF; validated vs. Ollama to 0.011 nats). Gate-1 criteria pass on this substitute. **Granite-3.1-1B-A400M** and **Qwen1.5-MoE-A2.7B** (HF safetensors): coalescing passes, caching fails (near-uniform routing), so **Gate 1 fails on the named model**. Draft acceptance α = 0.754 (Qwen2.5-0.5B). Revised plan: [`docs/DESIGN_V2.md`](docs/DESIGN_V2.md). 26 tests |
| 2. NVMe + USM micro-benchmarks | zero-copy DMA→USM visibility + GB/s at 2–8 MB reads | **measured on the testbed (Windows)**: ~5.2 GB/s, zero-copy PASS |
| 3. Runtime prototype | ablations vs. baselines | not started (gated on 1 + 2) |

## Repository layout

```text
START_HERE.md            agent charter and invariants
docs/                    handoff spec (+ source PDF), artifact appendix, experiments log, paper outline, figures
profiling/               Phase 1: profile_moe_locality.py (+ moe_trace.py tracer, moe_analysis.py metrics), fetch tools, tests
benchmarks/              Phase 2: bench_nvme_usm.cpp, bench_control_plane.cpp, CMakeLists.txt, runners
runtime/include/splice/  platform-isolated interfaces: async_io.hpp (IoRing/IOCP/io_uring), level_zero_dyn.hpp, platform.hpp
packer/                  Phase 3 (gated): expert blob packer
paper/                   scripts/ (read results/raw only) and tables/
results/raw/             provenance-stamped JSON summaries (git-tracked)
```

## Quick start

**Python (Phase 1).** Tested with Python 3.13 + `profiling/requirements.txt` (transformers 4.5x; the
tracer expects per-expert module layout).

```bash
python -I -m unittest discover -s profiling/tests -v          # 26 tests (analysis, tracer vs. transformers on 6 MoE archs, GGUF dequant)
python -I profiling/profile_moe_locality.py --dry-run          # synthetic trace, full pipeline in ~40 s
python -I profiling/robust_fetch.py Qwen/Qwen1.5-MoE-A2.7B     # resumable download (safetensors only, sha256-verified)
python -I profiling/profile_moe_locality.py --model ~/.cache/splice_models/Qwen--Qwen1.5-MoE-A2.7B --max-batches 2   # smoke test
```

**C++ (Phase 2).** No oneAPI needed: Level Zero is resolved at run time from the GPU driver's loader.

```bash
cmake -S benchmarks -B build/bench -G "Visual Studio 17 2022" -A x64     # Linux: cmake -S benchmarks -B build/bench
cmake --build build/bench --config Release
build/bench/Release/bench_nvme_usm.exe --quick                            # bounded; temp file is deleted afterwards
build/bench/Release/bench_nvme_usm.exe --npu-probe --init-drivers         # enumerate iGPU + NPU via Level Zero
build/bench/Release/bench_control_plane.exe
python -I benchmarks/run_benchmarks.py --all                              # writes provenance-stamped JSON to results/raw/
```

All benchmarks are bounded (bytes and seconds per configuration), log NVMe temperature, and pause when
the drive is hotter than 70 °C. Large outputs go to `%TEMP%\splice_runs` (`/tmp/splice_runs` on Linux).

## Headline measurements (testbed: Core Ultra 9 285H, Arc 140T, 32 GB LPDDR5X, WD SN740 2 TB, Windows 11)

| Metric | Value | Source |
|---|---|---|
| NVMe random-read throughput, 2–8 MiB blocks, QD ≥ 4 | **~5.2 GB/s** (QD1 2 MiB: 2.4–2.8 GB/s, ~0.75 ms) | `results/raw/phase2_nvme_usm_full_*.json` |
| DMA into `zeMemAllocShared` vs. pageable memory | same throughput (4.96 vs 4.92 GB/s mean) | same |
| Zero-copy validation (CPU + GPU copy engine read DMA'd USM pages) | **PASS** (0 bad words) | same |
| Fetch M packed 2.2 MB experts in one round | M=1: 0.76 ms · M=8: 3.8 ms · M=32: 14.1 ms | same |
| Real GGUF layout (2 unaligned extents per expert) vs packed blob | 4–15% slower round latency | same |
| Level Zero iGPU budget / max single allocation | 16.4 GiB (52% of RAM) / **4 GiB** | `phase2_level_zero_probe_*.json` |
| Control-plane lookup (top-k + dedup + Markov + cache) per layer | ≤ 25 µs p99 (budget 200 µs) | `phase2_control_plane_cpp_*.json` |
| Ollama `gemma4:26b` Q4_K_M decode (uncapped RAM) | ~14 tok/s, 100% CPU, 0 B on iGPU | `baseline_ollama_*.json` |
| Gemma-4-26B Tier-1 hit rate at 20% capacity | static calibrated 31% · **LRU 78%** · Belady 88% | `phase1_moe_locality_gemma4-26b-a4b-q4km_chatcalib_*.json` |
| Next-layer expert prediction (recall at budget k) | **router lookahead 0.64** · Markov table 0.30 · popularity 0.13 | same |
| K=4 coalescing on top of a 20% LRU | −11% expert bytes, **−67% synchronous I/O rounds** | same |
| Same Gemma-4 layers on the Arc iGPU (PyTorch XPU) vs CPU | **6.5× faster**, 99.93% identical routing | `phase1_xpu_crosscheck_*.json` |
| Cold 80% of experts at naive INT2 / INT3 (A5 preview) | PPL +9% / +2% (GSM8K), **+32% / +6%** (HumanEval) | `phase1_a5_preview_*.json` |

## License
To be decided before the repository is made public.
