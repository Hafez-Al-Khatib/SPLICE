# START HERE: Agent Onboarding & Project Charter

Welcome to the Heterogeneous NPU-iGPU-NVMe MoE Inference Runtime project. If you are an AI coding agent (Claude Code, Antigravity, or similar) or a contributor starting a session, read this document completely before writing code, refactoring files, or designing experiments.

## 1. Mandatory Reading Order
1. `START_HERE.md` (this file): Operating rules, architectural invariants, and dual-track standards.
2. `docs/ARCHITECTURE_HANDOFF.md`: Full technical specification, target ASUS Zenbook Duo hardware profile, 3-tier memory mapping, and phased roadmap.
3. `docs/EXPERIMENTS_LOG.md`: Ground-truth telemetry from prior runs (do not assume theoretical speedups; rely on measured numbers).

## 2. Project Mission & Non-Negotiable Invariants
This project builds a storage-offloaded, unified-memory Mixture-of-Experts (MoE) inference runtime tailored for AI PCs (Intel Core Ultra NPU + Arc iGPU + Host CPU + PCIe 4.0 NVMe).

Every design decision and pull request must obey these five invariants:
1. **Zero-Copy Memory Semantics:** Never duplicate expert weights across CPU, NPU, and iGPU memory pools. Dynamic expert buffers must use unified shared memory primitives (Intel Level Zero USM via `dma-buf` on Linux or NT handles on Windows).
2. **Native MoE Sparsity Only:** Target natively sparse open-weight MoE checkpoints (e.g., Qwen2.5-MoE, DeepSeek-V2-Lite). Do not introduce ReLU fine-tuning or per-layer neural predictor training into the core pipeline.
3. **Speculative Multi-Token Coalescing with Adaptive K:** A draft model proposes K ∈ {1, …, 5} tokens per step so the CPU control plane can deduplicate expert IDs across candidate tokens before issuing batched NVMe reads. K is chosen each step from a running estimate of draft acceptance α and the predicted miss count, falling to K = 1 below the break-even α. The drafter runs on the NPU when measurements show it keeps up ((K−1) × per-token draft time fits inside a window's verify-plus-I/O time); otherwise it runs on the CPU or iGPU and its DRAM contention is recorded. *(Adopted 2026-11-30, replacing "NPU, K = 4 to 5": at the measured α = 0.754 a fixed K = 4 reads 26–31% more SSD bytes per accepted token. See `docs/DESIGN_V2.md` §4 C4–C5 and §5.3.)*
4. **Control-Plane Latency Budget:** Host CPU routing, Markov table lookups, and cache management must execute in under 0.2 ms per layer.
5. **Deterministic Quality First:** Do not implement congestion-based Top-K expert dropping or semantic neighbor substitution until deterministic baselines are benchmarked and verified.

## 3. Dual-Track Execution Model
All work in this repository serves two tightly coupled tracks. Never let code diverge from paper claims.

### Track A: Open-Source GitHub Engineering
Maintain a clean, modular repository layout:

```text
repo-root/
├── START_HERE.md                # Agent charter and rules
├── README.md                    # Public overview, build guide, quickstart
├── docs/
│   ├── ARCHITECTURE_HANDOFF.md  # Core system spec and hardware notes
│   ├── ARTIFACT_APPENDIX.md     # Reproducibility checklist for paper AE
│   └── figures/                 # System diagrams and generated plots
├── profiling/
│   └── profile_moe_locality.py  # Phase 1: Power-law skew, Markov, dedup ratio
├── benchmarks/
│   ├── bench_nvme_usm.cpp       # Phase 2: io_uring + Level Zero USM latency
│   └── run_baselines.sh         # Reproducible baseline harness (llama.cpp, etc.)
├── packer/
│   └── pack_moe_blobs.py        # Phase 3: Tier 1 (INT4) + Tier 2 (INT2 4KB-aligned)
├── runtime/
│   ├── include/                 # Platform-abstracted storage & USM interfaces
│   ├── src/                     # Lock-free ring buffer, LRU+Markov cache, kernels
│   └── CMakeLists.txt
├── paper/
│   ├── scripts/                 # Plot generators reading directly from results/
│   └── tables/                  # Auto-generated LaTeX tables
└── results/
    └── raw/                     # Timestamped JSON telemetry (git-tracked summaries only)
```

**Repository Hygiene Rules:**
- Keep `.gitignore` strict: never commit model weights, `.gguf` files, packed `.bin` blobs, build artifacts, raw trace dumps, or local agent config directories (such as `.claude/`).
- Isolate OS-specific APIs (`io_uring` / `dma-buf` on Linux vs. DirectStorage / NT handles on Windows) behind clean C++ interfaces in `runtime/include/`.
- Develop and benchmark on Linux (Ubuntu 24.04+) first to avoid Windows default ~50% shared memory driver caps, while keeping Windows portability intact.

### Track B: Research Paper & Artifact Evaluation (MLSys / ASPLOS / EuroSys)
Structure every experiment so it directly produces publishable figures and satisfies ACM Artifact Evaluation (Available, Functional, Reusable) criteria:
- **Single Source of Truth:** Every benchmark must emit a structured JSON telemetry file recording: git commit hash, CPU/iGPU/NPU model, OS kernel version, OpenVINO/Level Zero driver versions, NVMe model, queue depth, cache size, tokens/sec, TTFT, p50/p95/p99 inter-token latency, peak RSS/USM RAM, and bytes read from SSD.
- **Required Baselines:** Compare against standard `llama.cpp` mmap offloading and single-device OpenVINO/SYCL execution under identical RAM caps.
- **Required Ablations:**
  1. Naive NVMe streaming vs. Tier 1 hot-expert LRU cache.
  2. LRU cache vs. LRU + empirical Markov cross-layer lookahead.
  3. Single-token routing vs. NPU speculative K-token expert deduplication.
  4. Uniform INT4 storage vs. Tiered precision (Tier 1 INT4 + Tier 2 4KB-aligned INT2).
  5. Perplexity / task accuracy verification (WikiText-2, GSM8K, HumanEval) to prove zero quality regression from tiered precision.

## 4. Hardware Safety & Prototyping Guardrails
- **Protect SSD Endurance:** Reads do not degrade NAND flash, but heavy write loops do. Stream debug logs to RAM (`/tmp` or in-memory ring buffers) during benchmark sweeps and avoid repeatedly rewriting multi-gigabyte packed blobs.
- **Thermal Discipline:** Log package and NVMe temperatures during sustained runs to detect thermal throttling before trusting throughput numbers.
- **Pin Driver Versions:** Record exact Intel NPU driver, Level Zero, and OpenVINO versions in `docs/ARTIFACT_APPENDIX.md` once a stable baseline is achieved.

## 5. Phased Execution Gates (Stop-and-Verify)
Do not jump ahead to Phase 3 until Phases 1 and 2 pass their validation gates:
- **Gate 1 (Profiling):** `profile_moe_locality.py` must confirm strong power-law skew and measurable multi-token deduplication savings on `Qwen2.5-MoE-A2.7B` or `DeepSeek-V2-Lite`.
- **Gate 2 (Micro-Benchmark):** `bench_nvme_usm.cpp` must prove zero-copy visibility between async NVMe DMA (`io_uring`) and Level Zero USM (`zeMemAllocShared`) with acceptable GB/s throughput at 2 MB to 8 MB aligned reads.
- **Gate 3 (Prototype & Paper Runs):** Build `pack_moe_blobs.py`, the lock-free ring-buffer runtime, and run the full ablation matrix against baselines.