# Heterogeneous NPU-iGPU-NVMe MoE Inference Runtime — Architectural Analysis & Engineering Handoff

> Source: `docs/ARCHITECTURE_HANDOFF_source.pdf` (project specification, transcribed verbatim in
> sections 1–6). Section 7 is an errata list added on 2026-11-27 from measurements and checks made
> on the testbed. Where the two disagree, section 7 wins and links to the evidence. System diagram:
> `docs/figures/splice_system_diagram.webp`.

## 1. Executive Context & Target Hardware

### Purpose
This engineering handoff document synthesizes architectural designs and system-level trade-offs for
running large-scale Mixture-of-Experts (MoE) LLM inference on modern AI PC hardware. It addresses
memory-constrained environments by offloading model parameters to solid-state storage, using
heterogeneous hardware acceleration across NPU, iGPU, CPU, and NVMe subsystems.

### Target Testbed: ASUS Zenbook Duo Architecture
- **System On Chip:** Intel Core Ultra architecture featuring a unified LPDDR5X memory bus shared
  dynamically across all compute blocks.
- **Neural Processing Unit:** Intel AI Boost NPU.
  - *Series 1/2 (11–13 TOPS):* low-power co-processor pinned for draft-model execution, attention
    computation, and static layers.
  - *Series 3 (50+ TOPS):* capable of driving dense prefill passes and dedicated dynamic transformer
    blocks alongside the draft pipeline.
- **Graphics Processor:** Intel Arc integrated GPU (iGPU) driving high-throughput vector and GEMV
  operations via SYCL/Vulkan.
- **Host Processing:** multi-core Intel P/E host CPU executing the async control plane, router logic,
  and I/O scheduling.
- **Storage Interconnect:** PCIe 4.0 NVMe SSD capable of direct memory access via system RAM.

### Core Problem
Naive disk-streaming runtimes load all parameters sequentially from storage for every generated
token. On a standard PCIe 4.0 NVMe drive yielding 6 to 14 GB/s of actual throughput *(see errata
E3)*, streaming a 30B+ parameter dense model demands tens of gigabytes per token, capping performance
below 1 token per second. This bottleneck is exacerbated by bus contention over shared system LPDDR5X
RAM when CPU, iGPU, and storage DMA controllers compete for memory bandwidth.

## 2. Critical Assessment: Strengths vs. Weaknesses of the Brainstormed Ideas

### High-Value Strengths (Core Pillars to Build)

**Native Mixture-of-Experts (MoE) Sparsity Over Dense Relufication.** Dense activation-sparsity
runtimes require fine-tuning models with custom ReLU activations and deploying per-layer neural
predictor networks. Native MoE architectures (such as Qwen2.5-MoE *(see errata E1)*,
DeepSeek-V2-Lite, and Mixtral) activate only a fraction of their total parameters per token by
design. Native routing reduces parameter read requirements by 80% to 90% per token without model
retraining or architectural modifications.

**NPU-Pinned Draft Model with Multi-Token Expert Deduplication.** Pinning a quantized 0.5B to 1.5B
parameter draft model within the NPU's static RAM footprint *(see errata E5)* enables speculative
generation of K=4 to 5 draft tokens per step. The CPU control plane evaluates router scores for all
draft tokens simultaneously across upcoming layers *(see errata E6)*. Overlapping expert activations
across these candidate tokens are deduplicated, converting scattered random I/O operations into
unified, batched sequential reads from NVMe storage.

**Zero-Copy Tri-Processor Shared Memory.** Unified memory SoCs can suffer from redundant allocations
if NPU, iGPU, and CPU drivers create independent copies of weight buffers. By utilizing Intel Level
Zero Unified Shared Memory (USM) on Windows (via NT handles) or Linux `dma-buf` primitives, physical
LPDDR5X memory pages are shared zero-copy across NVMe storage DMA, NPU compute engines, and Arc iGPU
execution contexts.

**Tiered Precision & Contiguous Blob Alignment.** Dividing parameter storage into hot RAM-cached
experts (INT4 / Q4_K) and cold NVMe-resident experts (INT2 / IQ2_XXS) optimizes bandwidth. Cold
experts are structured on disk as contiguous 4KB-aligned binary blobs containing concatenated Gate,
Up, and Down projection matrices. Alignment to 4KB sector boundaries maximizes NVMe controller
command queue depth and bypasses host buffer translation costs.

### Fragile / Lower-Priority Ideas (De-prioritize or Defer)

**Dynamic Top-K Pruning & Semantic Neighbor Substitution.** Dropping active experts based on
momentary disk latency, or substituting missing experts with semantically adjacent cached experts,
introduces non-deterministic perplexity degradation and corrupts long-context coherence. This
mechanism must be excluded from the core runtime pipeline and restricted to an optional fallback mode
under severe read-stall conditions.

**Complex Cross-Layer Neural Lookahead Predictors.** Training and running per-layer neural probes to
predict upcoming expert routing adds compute overhead and creates brittle dependencies on specific
model checkpoints. Initial implementations must use zero-cost empirical Markov transition tables
(co-activation frequency matrices) coupled with NPU draft routing lookahead before introducing
learned predictors.

**Windows Driver Memory Allocation Constraints.** Windows 11 enforces default driver caps on
NPU/iGPU shared memory allocations at approximately 50% of total physical system RAM. Bypassing this
restriction requires driver configuration overrides or Linux environments. Prototyping and
performance validation should target Linux (Ubuntu 24.04+ with `dma-buf` support) to eliminate host
OS allocation caps.

## 3. Research Landscape vs. Genuine Novelty

### Existing Work & Limitations
- **Hybe (ISCA '25) & llm-d:** architected for server environments with disaggregated GPUs and
  discrete NPUs interconnected over network fabrics; not tailored for unified-memory consumer SoCs.
- **Agent.xpu & llm.npu (ASPLOS '25):** focus on on-device NPU/iGPU co-scheduling for dense models
  contained fully within physical system RAM. They do not address NVMe-offloaded storage pipelines.
- **PowerInfer-2 (2024):** optimized for smartphone storage engines (UFS flash) using neuron-level
  activation sparsity, but requires intrusive ReLU model fine-tuning and predictive sidecar models.
- **Pre-gated MoE & MoE-Infinity:** designed for server-class discrete GPUs over high-bandwidth PCIe
  buses, missing optimizations for shared LPDDR5X buses and NPU speculative deduplication.
- **OpenVINO / ONNX Runtime / llama.cpp:** general-purpose inference runtimes focused on static
  execution graphs or file-level GGUF mmap offloading. They lack storage-queue-aware MoE routing and
  speculative expert deduplication engines.

*(Related work is incomplete; see errata E9 and `docs/PAPER_OUTLINE.md` §2.)*

### Novel Contributions of This Architecture
1. **Heterogeneous Quad-Subsystem Scheduling:** a runtime integrating NPU, iGPU, host CPU, and NVMe
   DMA into a single pipelined execution context built specifically for AI PCs.
2. **NPU-Driven Speculative Multi-Token Coalescing:** using NPU draft evaluation to inspect future
   layer routes, deduplicating expert requirements across multiple candidate tokens to restructure
   random storage reads into high-throughput NVMe sequential DMA batches.
3. **Zero-Copy Ring-Buffer Interconnect:** an asynchronous synchronization model bridging storage
   submission rings (`io_uring` / DirectStorage) with Level Zero and SYCL unified memory queues
   without intermediate CPU buffer allocations.

## 4. Proposed 3-Tier System Architecture

### Tier Mapping Matrix

| Tier | Residency | Target Hardware Engine | Parameter Precision | Data Formats & Contents | Execution Role |
|---|---|---|---|---|---|
| Tier 0 | Always-hot (pinned RAM) | Intel AI Boost NPU + CPU host | INT4 / INT8 | Draft model (0.5B–1.5B), dense attention, MoE routers, shared experts, transition tables | Runs draft speculation, dense layers, static shared experts, and routing logic. |
| Tier 1 | Warm cache (LPDDR5X USM) | Intel Arc iGPU | INT4 (Q4_K) | Top 20–30% dynamic power-law hot experts, prefetched lookahead buffers | Executes high-frequency expert GEMV passes directly in zero-copy shared memory. |
| Tier 2 | Cold storage (PCIe 4.0 NVMe) | NVMe DMA → USM ring buffer | INT2 (IQ2_XXS) | Remaining 70–80% long-tail experts, structured as contiguous 4KB-aligned blobs | Streamed asynchronously via storage DMA directly into iGPU-accessible USM pages. |

### Single-Step Speculative Execution Pipeline

```text
+-------------------------------------------------------------------------------+
| 1. SPECULATE (NPU)                                                            |
|    Runs pinned draft model to produce K=4 to 5 candidate draft tokens         |
+-------------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 2. ROUTE & DEDUPLICATE (Host CPU)                                             |
|    Evaluates router weights for all K tokens across layers;                   |
|    Consults Markov table; Deduplicates requested expert IDs                   |
+-------------------------------------------------------------------------------+
                                        |
                        +---------------+---------------+
                        |                               |
                        v                               v
+-----------------------------------------------+ +-----------------------------+
| 3a. TIER 1 CACHE HIT                          | | 3b. TIER 2 CACHE MISS       |
|     Pins target expert buffers in USM RAM     | |     Issues async NVMe I/O   |
|     for immediate iGPU execution              | |     via io_uring into USM   |
+-----------------------------------------------+ +-----------------------------+
                        |                               |
                        +---------------+---------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 4. COMPUTE & VERIFY (NPU + iGPU)                                              |
|    NPU computes dense attention & shared experts; iGPU processes Tier 1       |
|    experts, then consumes streaming Tier 2 experts to verify draft tokens     |
+-------------------------------------------------------------------------------+
```

1. **Speculate (NPU):** the Intel AI Boost NPU executes the pinned low-footprint draft model to
   predict a block of candidate draft tokens (K=4 to 5).
2. **Route & Deduplicate (Host CPU):** the CPU control plane evaluates MoE gate parameters for all K
   tokens across target layers. Router outputs are merged with empirical Markov transition
   predictions. Overlapping expert access patterns across candidate tokens are deduplicated into a
   unique operational set.
3. **Prefetch & Stream (CPU → NVMe DMA):**
   - Hits in the Tier 1 LPDDR5X cache lock their corresponding USM memory handles.
   - Misses trigger asynchronous non-blocking read commands via `io_uring` (Linux) or DirectStorage
     (Windows), streaming contiguous 4KB-aligned INT2 expert blocks straight into ring-buffer pages
     allocated via `zeMemAllocShared`.
4. **Compute & Verify (NPU + Arc iGPU):**
   - The NPU processes dense self-attention tensors and shared static experts.
   - The Arc iGPU executes matrix multiplication kernels on Tier 1 warm experts.
   - As Tier 2 expert streams complete DMA transfers into shared memory buffers, the iGPU consumes
     them to validate and finalize draft tokens in a single batched verification pass.

## 5. Actionable Handoff Roadmap for Coding Agents

```text
PHASE 1: EMPIRICAL PROFILING
  Write HF profiling script -> Analyze power-law skew & deduplication ratio
  Deliverable: profile_moe_locality.py & JSON telemetry
        |
        v
PHASE 2: HARDWARE BUS & NVME MICRO-BENCHMARKING
  Build async NVMe benchmark -> Measure io_uring + zeMemAllocShared zero-copy latency
  Deliverable: bench_nvme_usm.cpp
        |
        v
PHASE 3: MINIMAL VIABLE RUNTIME PROTOTYPE
  Construct storage packer -> Implement lock-free cache manager -> Integrate pipeline
  Deliverable: pack_moe_blobs.py & C++ native engine executable
```

### Phase 1: Empirical Profiling & Feasibility Validation (Python / PyTorch)
**Task 1.1 — Tracing script development.** Develop an instrumentation script using Hugging Face
`transformers` targeting `Qwen/Qwen2.5-MoE-A2.7B` *(errata E1)* or `deepseek-ai/DeepSeek-V2-Lite`,
evaluated across WikiText-2, HumanEval, and GSM8K.

**Task 1.2 — Metrics collection & analysis.** Log and evaluate:
- the empirical power-law distribution of expert activations (cache hit rates under 10%, 20%, and
  30% dynamic RAM allocation limits);
- the transition probability matrix $P(E_{l+1} \mid E_l)$ tracking cross-layer expert co-activation;
- the deduplication reduction ratio
  $R_{dedup} = \frac{\text{Unique Experts Requested}}{\text{Total Experts Requested Across } K \text{ Tokens}}$
  for speculative batch sizes $K \in \{2, 4, 8, 16\}$.

**Deliverable:** `profile_moe_locality.py` producing a structured JSON telemetry report confirming I/O
savings from multi-token deduplication.

### Phase 2: Hardware Bus & NVMe Micro-Benchmarking (C++ / Python)
**Task 2.1 — Async storage subsystem benchmarking.** Build an asynchronous I/O test utility using Linux
`io_uring` (or Windows overlapped DirectStorage I/O). Measure sequential vs. scattered read throughput
(GB/s) and latency distributions for 4KB-aligned block sizes ranging from 2 MB to 8 MB across queue
depths $QD \in \{1, 2, 4, 8, 16, 32\}$.

**Task 2.2 — Zero-copy USM validation.** Validate zero-copy memory access patterns between NVMe host
allocations and Intel Level Zero / SYCL primitives (`zeMemAllocShared`, `sycl::malloc_shared`).
Confirm that memory written via storage DMA is accessible by Arc iGPU SYCL kernels and OpenVINO NPU
remote tensors without host memory copy passes (`memcpy`).

**Deliverable:** `bench_nvme_usm.cpp` quantifying real-world I/O read speeds and end-to-end
DMA-to-iGPU accessibility latency on the target hardware.

### Phase 3: Minimal Viable Runtime Prototype
**Task 3.1 — Expert storage packing engine.** Write a binary packing utility (`pack_moe_blobs.py`) that
ingests open-weight MoE checkpoints and outputs:
- **Tier 1 file:** INT4 (Q4_K) serialized hot-expert weights.
- **Tier 2 file:** INT2 (IQ2_XXS) cold-expert weights, packed into contiguous 4KB sector-aligned
  blocks where `[Gate_Weights || Up_Weights || Down_Weights]` are stored as single contiguous memory
  regions.
- **Index header:** a lightweight offset table mapping `(Layer_ID, Expert_ID) -> (File_Offset, Byte_Length)`.

**Task 3.2 — Native cache manager & ring-buffer implementation.** Implement a C++ lock-free cache
manager employing an LRU eviction policy augmented by Markov transition lookahead. Integrate this
manager into an execution pipeline (extending `llama.cpp` `ggml-sycl` backends or an OpenVINO GenAI
C++ pipeline).

**Task 3.3 — Integrated pipeline benchmark.** Integrate NPU speculative draft generation with the
asynchronous iGPU execution context. Benchmark end-to-end generation speed (tokens per second), peak
system RAM usage, and PCIe/NVMe bus utilization against standard `llama.cpp` mmap offloading
implementations.

## 6. Key Constraints & Guardrails for the Implementing Agent

**Memory semantics.** Zero-copy memory allocations are strictly required. Architectures that mirror
weight buffers across discrete NPU, CPU, and iGPU memory pools violate the core memory optimization
goals of this runtime. All runtime allocations for dynamic experts must use unified memory
abstractions (`zeMemAllocShared` or `dma-buf`).

**Control-plane overhead bounds.** Routing evaluation, Markov lookahead checks, and cache lookup
routines executed on the host CPU must execute in less than 0.2 milliseconds per layer. CPU-side
dynamic scheduling overhead must not introduce latency stalls into the hardware pipeline.

**Target environment & portability guidelines.** Initialize all early-stage systems development and
performance validation on Linux (Ubuntu 24.04+ with kernel-level `dma-buf` and `io_uring` support) to
avoid default operating system memory caps. Platform-dependent APIs (such as storage submission rings
and driver memory bindings) must remain isolated behind abstracted interfaces to facilitate later
ports to Windows Level Zero and DirectStorage frameworks.

---

## 7. Errata and verified facts (added 2026-11-27)

Evidence lives in `docs/EXPERIMENTS_LOG.md` and the JSON files in `results/raw/`.

| # | Spec statement | Finding | Evidence |
|---|---|---|---|
| E1 | Target `Qwen/Qwen2.5-MoE-A2.7B` | **No such Hugging Face repository (HTTP 404).** The 2.7B-active Qwen MoE is `Qwen/Qwen1.5-MoE-A2.7B` (14.3B total, 60 routed experts top-4 + shared expert, 28.6 GB BF16). | HF API query, `profiling/fetch_assets.py` |
| E2 | Testbed = generic Zenbook Duo | Actual testbed: **Zenbook Duo UX8406CA, Core Ultra 9 285H (Arrow Lake-H), Arc 140T iGPU, AI Boost NPU (PCI 7D1D, ~13 TOPS class), 32 GB LPDDR5X-7467, WD PC SN740 2 TB (PCIe 4.0 x4, DRAM-less/HMB)**, Windows 11 Home build 26300. | `docs/ARTIFACT_APPENDIX.md` |
| E3 | "PCIe 4.0 NVMe … 6 to 14 GB/s" | PCIe 4.0 x4 is capped at ~7.9 GB/s by the link; 14 GB/s is PCIe 5.0 territory. **Measured on the testbed: ~5.2 GB/s** (matches the SN740's 5.15 GB/s rating). | `results/raw/phase2_nvme_usm_*.json` |
| E4 | Windows ~50% shared-memory cap | **Confirmed:** Level Zero reports 16.4 GiB device-visible memory on a 31.4 GiB machine (52%). **New:** one Level Zero allocation is capped at 4 GiB (`maxMemAllocSize` = 4 GiB − 8 KiB; a 4 GiB `zeMemAllocShared` fails with `ZE_RESULT_ERROR_UNSUPPORTED_SIZE`), so Tier 1 must be sharded into ≤ 4 GiB pools or use the relaxed-allocation-limits extension. | same |
| E5 | Draft model "within the NPU's static RAM footprint" | The NPU has only on-chip scratch SRAM; a 0.5–1.5B draft model (≈0.3–1 GB at INT4) lives in LPDDR5X and its weight traffic shares the same memory bus as the iGPU and NVMe DMA. "Pinned" can only mean resident or locked in DRAM. | architecture reasoning; to be measured in Phase 3 |
| E6 | CPU "evaluates router scores for all draft tokens … across upcoming layers" | Router inputs at layer *l* depend on the target model's hidden state at *l*, which exists only once the verify pass reaches *l*. Deduplication across the K tokens is therefore **exact at each layer but has zero prefetch lead time**. Lead time requires a *prediction* (Markov table, or the model's own router applied ahead of time), and mispredictions cost extra reads. Phase 1 quantifies both. | `profiling/profile_moe_locality.py` (lookahead section) |
| E7 | Tiered precision Tier 1 INT4 / Tier 2 INT2 | If an expert's precision depends on dynamic cache state, outputs depend on cache timing, which breaks invariant 5 (deterministic quality). Precision must be a **static per-expert assignment** (from calibration), independent of residency. Phase 1 reports the resulting "INT2 exposure" (share of routed work served at INT2). | `results/raw/phase1_*.json` → `static_hotset` |
| E8 | Zero-copy NPU↔iGPU via Level Zero | The NPU *is* reachable through Level Zero (`npu_level_zero_umd.dll`, L0 API 1.12), but **plain `zeInit(0)` silently drops it** (its driver returns `ERROR_UNINITIALIZED`); `zeInit(VPU_ONLY)` hides the GPU. **`zeInitDrivers(GPU\|NPU)` enumerates both in one process.** Cross-driver sharing (export/import of NT handles) is still unverified. | `bench_nvme_usm --npu-probe [--init-drivers]` |
| E9 | Related work list | Missing several directly comparable systems: storage/CPU-offloaded MoE inference (e.g. MoE-Lightning, Fiddler, HOBBIT, AdapMoE, ProMoE, MoE-Gen, kTransformers), flash-offloaded LLMs (LLM in a Flash), and speculative decoding *for* MoE (which raises per-step expert counts). Must be positioned before claiming novelty. | `docs/PAPER_OUTLINE.md` |
| E10 | "Qwen1.5-MoE / DeepSeek-V2-Lite need NVMe offload" | At INT4 both checkpoints are ~8–9 GB and **fit entirely in 32 GB of RAM (and under the 16 GB iGPU budget)**. SPLICE's regime is models whose quantized footprint exceeds the memory budget, e.g. **Gemma-4-26B-A4B (18.0 GB Q4_K_M, present locally via Ollama)**, Qwen3-30B-A3B, gpt-oss-120b, GLM-4.5-Air. Small models remain useful under an *emulated* Tier-1 budget (10–30% capacity). | `benchmarks/gguf_expert_extents.py` |
| E11 | Experts stored as contiguous `[gate‖up‖down]` blobs | Existing GGUF layouts store each expert as **≥ 2 non-4K-aligned extents** (Gemma-4: `gate_up` Q4_K 2.23 MB + `down` Q8_0 2.11 MB = 4.34 MB per expert, 2 reads). This motivates the packer and is benchmarked as "real layout vs packed" miss rounds. | `results/raw/phase2_nvme_usm_*.json` → `miss_rounds` |
| E12 | Series naming | "Core Ultra Series 2" includes Lunar Lake (NPU 4, ~48 TOPS) as well as Arrow Lake (~13 TOPS). The 11–13 TOPS figure applies to Meteor Lake and Arrow Lake only. | product documentation |
| E13 | Tier mapping assumes "dense attention + shared experts" in Tier 0 | For the flagship candidate **Gemma-4-26B-A4B**, every layer runs a *dense MLP in parallel with* a 128-expert top-8 MoE. The router reads the post-attention residual through its own weightless RMSNorm and scale vector, and applies a per-expert output scale. Attention is 5:1 sliding (head dim 256) to global (head dim 512, K reused as V, 25% partial RoPE). **Tier 0 (embeddings + attention + dense MLP + routers) = 1.65 GB**, routed experts = 15.13 GB (84% of the file), vision tower 1.19 GB (not needed for text); **routed expert bytes per token as shipped = 1.04 GB**. | `benchmarks/gguf_expert_extents.py` → `bytes_by_category` |
| E15 | "Initial implementations must use zero-cost empirical Markov transition tables" for lookahead | On Gemma-4-26B, Markov tables predict only **30%** of next-layer experts at budget k, and Markov-driven prefetch **increases** demand misses (53.7 → 61.4/token at 20% Tier-1, from cache pollution). **Router lookahead** (apply layer l+d's own gate to layer l's residual) is equally training-free and invariant-compliant but predicts **64% / 53% / 45%** at d = 1/2/3, cutting demand misses by 38%. Recommend router lookahead as the default predictor and Markov only as a fallback. | `results/raw/phase1_moe_locality_gemma4-26b-a4b-q4km_chatcalib_*.json` |
| E16 | Tier 1 = "top 20–30% dynamic power-law hot experts" (INT4) + Tier 2 INT2 | Skew is strong within a domain (Zipf 1.7–1.9), but a statically calibrated hot set transfers poorly across domains (**31%** hit at 20% vs **LRU 78%**). Tier 1 must be an online cache. Static per-expert precision (E7) then leaves **~69% of routed work at INT2**. A quality preview with naive fake-quant of the cold 80% gives **INT2 +9% / +32% PPL** (GSM8K / HumanEval) and **INT3 +2% / +6%**, so prefer a ~3-bit Tier 2 or importance-weighted 2-bit formats validated on task accuracy. | same; `phase1_a5_preview_gemma4_26b_*.json` |
| E14 | iGPU execution via SYCL/Vulkan (future) | A **PyTorch XPU build (torch 2.8.0+xpu) already runs on this Arc 140T** (`torch.xpu.is_available() == True`) in a separate local Python environment, so iGPU kernels for Phase 3 can be prototyped in PyTorch before hand-written SYCL. | local check, 2026-11-27 |
| E17 | NPU draft model proposes "K=4 to 5 draft tokens per step" (§2, §4, §5) | **Replaced by adaptive K ∈ {1, …, 5} (owner decision, 2026-11-30).** Measured top-1 draft acceptance is **α = 0.754** (Qwen2.5-0.5B → Qwen1.5-MoE). At that α a fixed K = 4 window reads **+26 to +31% SSD bytes per accepted token** while cutting synchronous I/O rounds by 62%; bytes break even only near α ≈ 0.93. K is now chosen per step from running α and predicted misses, and the drafter's processor (NPU, CPU or iGPU) is chosen by measured draft time. `START_HERE.md` invariant 3 is updated to match. | `results/raw/phase1_moe_locality_Qwen_Qwen1.5-MoE-A2.7B_*.json` → `acceptance`; `docs/DESIGN_V2.md` §5.3 |
