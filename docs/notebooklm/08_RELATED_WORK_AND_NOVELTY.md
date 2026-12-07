# SPLICE Related Work and Honest Novelty Assessment

*Source pack for NotebookLM, file 8 of 10. This document places SPLICE among existing systems and says plainly which of its ideas are new, which are not, and how strong the evidence is for each.*

**Note on citations:** the arXiv identifiers below come from the project's literature checks of 27 and 30 November 2026. Venue names come from an AI agent's web check and should be spot-checked before citing.

## 1. The short version

The general idea, "use speculative decoding to learn future experts early, then prefetch or batch them", **is no longer new**. Several 2025–2026 papers do versions of it. Learned cache policies for SSD-backed MoE on edge devices also exist.

What SPLICE can still claim:
- the **unified-memory, zero-copy** angle on an Intel AI PC;
- an **acceptance-aware** analysis of when coalescing actually saves I/O;
- an **exact causal truncation** mechanism, if it works;
- a **quantified prefetch-pollution problem with a fix**;
- a careful **cross-model locality study** in units of k;
- a set of measured AI-PC findings, including negative ones.

## 2. Prior work by theme

### Predictive expert prefetching and caching for offloaded MoE
- **MoE-Infinity, ProMoE (arXiv 2410.22134), AdapMoE, ExpertFlow (arXiv 2410.17954), Pre-gated MoE.** They predict which experts will be needed, using gate lookahead or activation tracing, and fetch them early.
- **How SPLICE differs:**
  - They target discrete GPUs with PCIe host-to-device copies.
  - Several train predictors, which SPLICE's invariant 2 forbids.
  - None quantifies prefetch *pollution* under a byte-bound SSD.

### Speculative decoding combined with expert offloading
- **MoE-SpeQ, also called Specter (arXiv 2511.14102):** a small on-device draft predicts future experts for proactive prefetch.
- **SP-MoE (arXiv 2510.10302):** speculative-decoding-aware expert offloading with pipelining. It warns that prefetching for all layers during drafting can thrash the cache.
- **SpecMoEOff (arXiv 2508.21706):** uses speculative decoding to raise per-expert work and hide offload latency on consumer GPUs.
- **MoE-SpAc (arXiv 2603.09983):** edge MoE with prefetch during drafting and utility-based scheduling.
- **How SPLICE differs:**
  - These mostly assume high acceptance or GPU-resident drafts.
  - None reports an acceptance-aware break-even for bytes, rounds and time.
  - None truncates windows causally to avoid I/O for drafts that will be rejected.

### SSD-backed MoE on edge devices
- **FlashMoE (arXiv 2601.17063):** SSD-backed edge MoE with a learned recency-and-frequency cache policy, reported as +51% hit rate over LRU and LFU.
  - Do not confuse it with the unrelated distributed GPU kernel framework of the same name (arXiv 2506.04667).
- **How SPLICE differs:** FlashMoE uses a learned policy, has no speculation and no unified-memory zero-copy path. It is a natural baseline.

### Mixed precision for offloaded experts
- **HOBBIT (arXiv 2411.01433):** mixed-precision expert offloading built on llama.cpp.
- **How SPLICE differs:** HOBBIT chooses precision dynamically by cache state, so outputs depend on cache history. SPLICE requires fixed per-expert precision for deterministic quality.

### CPU/GPU hybrid MoE execution
- **Fiddler (ICLR 2025), KTransformers (SOSP 2025), MoE-Lightning (arXiv 2411.11217):** split MoE work between the CPU and GPU, with pipelining.
- **How SPLICE differs:** these assume the model fits in host RAM and use a discrete GPU. They are the baselines SPLICE must beat in the larger-than-memory regime.

### NPU and heterogeneous on-device LLM inference
- **llm.npu (ASPLOS 2025)** and **HeteroLLM (arXiv 2501.14794):** NPU and GPU-NPU inference on mobile chips.
- **Mirror Speculative Decoding (arXiv 2510.13161)** and **Dovetail (arXiv 2412.18934):** drafting on the NPU (or CPU and GPU) for heterogeneous speculative decoding.
- **Hybe** (GPU-NPU hybrid inference, server-class) and **Agent.xpu** (arXiv 2506.24045; on-device NPU/iGPU co-scheduling).
- **How SPLICE differs:** none combines NPU drafting with SSD expert streaming. Most target phones or servers, not x86 AI laptops.

### Flash-resident weights for dense models
- **LLM in a Flash** and **PowerInfer-2:** stream weights from flash on client devices.
- **How SPLICE differs:** they rely on ReLU-induced activation sparsity in dense models, which needs fine-tuning and predictor networks.

### An important critique
- **"SSD offloading … considered harmful in energy efficiency" (arXiv 2508.06978):** SSD expert offloading can cost more energy per token. On a laptop this is a real threat, so SPLICE must measure joules per token.

### General runtimes
- **llama.cpp, Ollama, OpenVINO, ONNX Runtime:** general-purpose engines with memory-mapped model files or static graphs.
  - None has storage-queue-aware MoE routing or speculative expert deduplication.
  - On this laptop, Ollama runs Gemma-4-26B entirely on the CPU, without using the iGPU.

## 3. SPLICE's contributions, honestly rated

| # | Contribution | Novelty | Evidence today |
|---|---|---|---|
| 1 | **Unified-memory expert streaming:** SSD DMA directly into iGPU-visible shared memory, consumed by a compute kernel with no copy, at the same speed as into ordinary memory | medium: the first on an Intel AI PC that the project knows of, but the idea is natural | **strong** (Phase 2 + H1) |
| 2 | **Acceptance-aware analysis of speculative expert coalescing:** closed-form break-even for bytes, rounds and time, measured per model | medium to high: prior speculation-plus-offload papers do not report it | trace-level; one measured α so far |
| 3 | ~~Causal window truncation~~ | **withdrawn**: in simulation it equals draft-confidence stopping (dynamic draft length, which is prior art) | simulated, negative |
| 4 | **Prefetch pollution, measured as a stalls-vs-traffic trade-off over prefetch width**; the staging-ring fix failed | low to medium | simulated on 3 models |
| 5 | **Cross-architecture locality study normalized by k** (Gemma, Granite, Qwen; DeepSeek pending) | medium: the methodology is useful and the k-unit framing is new | 3 models |
| 6 | **AI-PC characterization:** NPU/iGPU concurrency, NPU draft cost, Level Zero quirks, DRAM-less SSD tails, thermals | low to medium: workshop-grade on its own | strong |
| 7 | **A control plane under 25 µs per layer** | low: an enabling result | strong |

## 4. How the claims changed over time

- **Original specification (v1)** claimed three novelties:
  - "heterogeneous quad-subsystem scheduling";
  - "NPU-driven speculative multi-token coalescing";
  - "zero-copy ring-buffer interconnect".
- **After the 27 November literature check:** draft-driven expert prefetch was already published (MoE-SpeQ, SP-MoE, SpecMoEOff, MoE-SpAc), and so was SSD-backed edge MoE (FlashMoE). Contribution 2 of v1 is no longer novel on its own.
- **After the 30 November measurements:** caching was demoted because routing is flat on two of three models. Coalescing was reframed as round reduction because bytes grow at realistic acceptance. The NPU became "unresolved".
- **The surviving story:** zero-copy streaming plus router lookahead as the core, and an α-aware view of speculation with explicit bounds.
- **After Stage 1 (1 Dec 2026):** the two proposed mechanisms (staging ring and causal truncation) did not survive simulation. The practical answers, narrow prefetch and draft-confidence stopping, are engineering choices rather than new mechanisms. A full systems paper would now rest on the end-to-end runtime result.

## 5. Candidate titles

- "SPLICE: Zero-Copy Expert Streaming for Mixture-of-Experts Inference on AI PCs"
- "Coalesce, Don't Copy: Speculative Expert Streaming on Unified-Memory Laptops"
- For a measurement paper: "What Works for MoE Expert Streaming on AI PCs, and What Doesn't"
