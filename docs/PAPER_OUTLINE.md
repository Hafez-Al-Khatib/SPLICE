# SPLICE — Paper Outline & Ablation Plan

*Speculative Prefetching & Lock-free Interconnect for Coalesced Experts*
Target venues: MLSys / EuroSys / ASPLOS (full paper), or an experience/characterization paper
(e.g. ATC, IISWC) if the end-to-end prototype is not ready.
Status 2026-11-27: Phase 2 (storage/USM) measured on the testbed. Phase 1 measured on **Gemma-4-26B-A4B**
(validated GGUF reconstruction). Results reframe the contribution: dynamic Tier 1 + router-lookahead prefetch +
K-token coalescing as *I/O-round amortisation* (see `docs/EXPERIMENTS_LOG.md` §3.3, §6). Qwen1.5-MoE and
DeepSeek-V2-Lite are pending download. Phase 3 not started (gated).

Every claim below names the **exact metric and the script/JSON field that produces it**. Nothing may
enter the paper without a JSON in `results/raw/` behind it (START_HERE.md, Track B).

---

## 0. Positioning after the 2026-11-27 literature check (read first)

The idea "use speculative decoding to know future experts and prefetch / batch them" is **no longer
novel by itself**. Close prior work, all 2025–2026 preprints unless noted:

| Work | What it does | Overlap with SPLICE |
|---|---|---|
| MoE-SpeQ (arXiv 2511.14102) | small on-device draft predicts future experts; proactive prefetch + offload | NPU-draft expert prediction (pillar 2) |
| SP-MoE (arXiv 2510.10302) | SD-aware expert offloading + compute/communication pipelining; warns prefetching for all layers during drafting can thrash the cache | pillars 2–3 |
| SpecMoEOff (arXiv 2508.21706) | SD to raise per-expert work and hide offload latency on consumer GPUs (roofline-guided) | K-token amortisation |
| MoE-SpAc (arXiv 2603.09983) | edge MoE; prefetch during drafting + utility-based scheduling | pillar 2 on edge |
| FlashMoE (arXiv 2601.17063) | SSD-backed edge MoE, learned recency/frequency cache (+51% hit rate vs LRU/LFU) | Tier 2 + cache policy |
| HOBBIT (arXiv 2411.01433) | mixed-precision expert offloading on llama.cpp | tiered precision (pillar 4) |
| ProMoE (arXiv 2410.22134), ExpertFlow (arXiv 2410.17954), Pre-gated MoE, MoE-Infinity, AdapMoE | proactive / predictive expert caching | Markov lookahead |
| Fiddler (ICLR'25), KTransformers (SOSP'25), MoE-Lightning (arXiv 2411.11217) | CPU/GPU hybrid MoE execution and pipelining | baselines |
| Mirror Speculative Decoding (arXiv 2510.13161), Dovetail (arXiv 2412.18934) | draft on NPU (or CPU/GPU) for heterogeneous SD | NPU draft |
| llm.npu (ASPLOS'25), HeteroLLM (arXiv 2501.14794) | NPU / GPU-NPU LLM inference on mobile SoCs | NPU scheduling |
| "SSD offloading … considered harmful in energy efficiency" (arXiv 2508.06978) | SSD expert offload costs more energy per token | **energy threat** on a laptop |

*Not verifiable on 2026-11-27: "Hybe (ISCA '25)" and "Agent.xpu" from the original handoff. Check the
exact titles before citing them.*

**Defensible contributions (proposed):**
1. **Unified-memory cost model.** On an AI PC, NVMe DMA lands directly in iGPU-visible USM: no PCIe
   host→device copy, which dominates the discrete-GPU offloading literature above. Show which
   bottlenecks remain (NVMe tail latency, LPDDR5X contention, launch overheads, 4 GiB allocation
   cap) and which disappear. Evidence: Phase 2 zero-copy validation, same-speed DMA into USM.
2. **Exact vs. predicted coalescing.** Expert dedup across the K verify tokens is exact per layer
   but has zero lead time (handoff errata E6). Lead time needs prediction (Markov table, router
   lookahead). Quantify the trade-off precisely with deterministic (no-skip) semantics.
3. **Deterministic tiered precision.** Static per-expert precision (calibrated hot set INT4, rest
   INT2), independent of cache state, so outputs are reproducible. Report INT2 exposure and its
   quality cost.
4. **AI-PC systems characterization (Windows + Linux).** IoRing ≈ IOCP ≈ io_uring-class
   throughput, Level Zero quirks (NPU needs `zeInitDrivers`/`VPU_ONLY`, 4 GiB `maxMemAllocSize`),
   the 50% iGPU budget and its override, DRAM-less SSD tail latency, and thermals.
5. **Memory-budgeted evaluation methodology.** On this testbed an 18 GB MoE already fits in RAM and
   runs at about 14 tok/s on the CPU (Ollama). SPLICE only matters under explicit memory budgets or
   for models larger than RAM, so every end-to-end result is reported as tokens/s vs. RAM budget.

## 1. Working title & abstract skeleton
**Title candidates:** "SPLICE: Zero-Copy Expert Streaming for Mixture-of-Experts Inference on AI PCs";
"Coalesce, Don't Copy: Speculative Expert Streaming on Unified-Memory Laptops".

Abstract (to fill with numbers):
- Problem: MoE models larger than an AI PC's memory budget; existing runtimes either thrash mmap or
  assume discrete GPUs.
- Insight: unified memory and NVMe DMA into USM remove the copy; the problem becomes scheduling expert
  reads (count, coalescing, lead time) under tail latency.
- System: 3 tiers (NPU / iGPU / NVMe), K-token coalescing, Markov or router lookahead, deterministic
  tiered precision.
- Results: X tok/s at Y GB budget vs. llama.cpp mmap Z tok/s; ablations; zero quality regression
  vs. the static-precision reference.

## 2. Paper structure

| § | Section | Content | Evidence (script → JSON field) |
|---|---|---|---|
| 1 | Introduction | motivation, contributions (§0) | — |
| 2 | Background | MoE routing (top-k, shared experts), speculative decoding, AI-PC SoC (NPU, Arc iGPU, LPDDR5X, NVMe) | `env_inventory` → `inventory.hardware` |
| 3 | Motivation & characterization | (a) MoE locality: skew, temporal locality, cross-layer predictability, K-dedup; (b) storage: QD/latency curves, tail spikes, thermals; (c) memory: 50% budget, 4 GiB alloc cap; (d) I/O ceilings | Phase 1: `phase1_moe_locality_*` → `results.skew`, `static_hotset`, `caches`, `window_locality`, `markov`, `dedup`; Phase 2: `phase2_nvme_usm_*` → `derived.*`, `bench.stream[]`, `bench.miss_rounds[]`; `analysis_io_budget_*` → `table` |
| 4 | Design | tiers; control plane (route → dedup → lookahead → cache → I/O round); ring buffer; precision assignment; failure handling for read stalls (deterministic wait) | `phase2_control_plane_cpp_*` (feasibility) |
| 5 | Implementation | packer (4 KiB-aligned `[gate‖up‖down]` blobs + index), async I/O backends (IoRing/io_uring), L0 USM pools ≤ 4 GiB, iGPU kernels (SYCL/L0), NPU draft (OpenVINO) | code |
| 6 | Evaluation | setup; baselines; end-to-end tokens/s vs. memory budget; ablations A1–A5; sensitivity; overheads; energy | §3 below |
| 7 | Related work | table in §0 | — |
| 8 | Discussion & limitations | Windows vs Linux, NPU draft latency, energy, small vs large models | — |

## 3. Evaluation plan

### 3.1 Testbed and baselines
- Testbed: ASUS Zenbook Duo UX8406CA (Core Ultra 9 285H, Arc 140T, AI Boost NPU, 32 GB LPDDR5X-7467,
  WD SN740 2 TB). Full inventory in `docs/ARTIFACT_APPENDIX.md`.
- **Memory budgets:** 4, 8, 12, 16 GB (process-level cap: Job Object on Windows, cgroup v2 on Linux).
- Baselines:
  1. llama.cpp mmap (CPU; plus SYCL/Vulkan iGPU builds), same GGUF, same budget.
  2. Ollama (engine version pinned). **Measured: gemma4:26b Q4_K_M, about 14.0 tok/s warm decode,
     100% CPU, 0 bytes on the iGPU, uncapped memory** (`baseline_ollama_*` →
     `decode_tok_s_warm_mean`, `placement_after_load`).
  3. Single-device OpenVINO GenAI (iGPU-only; NPU-only where the model fits).
  4. Closest research system with code (ProMoE / HOBBIT, or KTransformers' CPU path) where portable.
- Models: **Gemma-4-26B-A4B as the flagship.** It is 18 GB Q4_K_M, above the 16 GB iGPU budget, with
  Tier 0 = 1.65 GB and routed experts = 15.1 GB. Its Phase-1 routing traces exist (validated GGUF
  reconstruction, 0.011-nat log-prob error vs. Ollama). Also Qwen1.5-MoE-A2.7B and DeepSeek-V2-Lite
  (methodology; they fit in RAM at INT4, so budgets are emulated), and at least one model larger than
  RAM (Qwen3-235B-A22B, gpt-oss-120b or GLM-4.5-Air class).
- Workloads: WikiText-2 (perplexity), GSM8K, HumanEval (accuracy); decode-heavy chat traces.

### 3.2 Primary metrics (all emitted as JSON)
tokens/s (decode, prefill), TTFT, p50/p95/p99 inter-token latency, peak RSS and USM bytes,
SSD bytes read per token, I/O rounds per token, NVMe queue depth achieved, CPU control-plane µs/layer,
NVMe/CPU temperature, energy per token (Windows E3 / RAPL where available).

### 3.3 Ablation matrix

| # | Ablation (independent variable) | Hold fixed | Metrics | Phase-1 / Phase-2 predictor already available | Status |
|---|---|---|---|---|---|
| A1 | Naive NVMe streaming vs. Tier-1 hot-expert cache (static calibrated hot set, LRU, LFU; OPT bound) at 10/20/30% capacity | model, budget, K=1 | hit rate, SSD bytes/token, tok/s | `phase1` → `results.static_hotset.*.capN.hit_rate`, `results.caches.*.capN.{lru,lfu,opt}`; `analysis_io_budget` → tok/s ceilings | **trace-level result (Gemma-4):** static 31% vs LRU 78% vs OPT 88% at 20% |
| A2 | LRU vs. LRU + empirical Markov lookahead (d = 1) vs. LRU + router lookahead | capacity | demand misses/token (stalls), total fetches/token (traffic), prefetch precision | `phase1` → `results.prefetch_sim.capN.{lru, lru+markov_d1, lru+router_d1}`; `results.markov.predictors.dD_mM` | **trace-level result:** Markov +14% misses; router −38% misses at +71% traffic |
| A3 | Single-token routing vs. K-token speculative coalescing (K = 1, 2, 4, 8), with acceptance α | capacity | unique experts per layer per window, R_dedup, I/O rounds/token, misses/round (achievable QD), bytes per *accepted* token | `phase1` → `results.dedup.*.K*`, `results.spec_batch.capN_KK`, `acceptance` (draft agreement); `phase2` → `bench.miss_rounds[M]` latency | **trace-level result:** K=4 at 20% gives −11% bytes, −67% rounds at α = 1 (Gemma-4); measured α = 0.754 (Qwen1.5-MoE) gives +26–31% bytes per accepted token, −62% rounds. Adaptive K adopted (invariant 3, 2026-11-30); the ablation adds an adaptive-K row |
| A4 | Uniform INT4 vs. tiered INT4 (hot) + INT2 (cold), static assignment | capacity | SSD bytes/token, tok/s, INT2 exposure | `phase1` → `results.static_hotset.*.capN.int2_exposure_by_{count,weight}`; `expert_bytes_4k_aligned` | **trace-level result:** INT2 exposure 69% at 20% static; quality unmeasured (A5) |
| A5 | Quality: reference vs. tiered precision (no skipping) | — | WikiText-2 PPL, GSM8K and HumanEval accuracy | `phase1_a5_preview` → `variants.*.{perplexity, argmax_agreement_vs_base, routing_*}`; real-format runner TBD | **preview (Gemma-4, naive fake-quant of the cold 80%):** INT2 +9% / +32% PPL (GSM8K / HumanEval), INT3 +2% / +6%; cache locality unchanged |
| A6 *(new)* | Expert blob layout: llama.cpp GGUF (≥ 2 unaligned extents) vs. packed 4 KiB-aligned blob | M experts/round | round latency p50/p99, GB/s | `phase2` → `bench.miss_rounds[layout]`, `derived.packed_vs_real_layout_p50_speedup` | **measured** |
| A7 *(new)* | Async backend & destination: IoRing vs. IOCP (vs. io_uring on Linux); pageable vs. USM host vs. USM shared | block, QD | GB/s, latency, CPU cores | `phase2` → `derived.mean_GBps_qd_ge_4_by_{backend,dest}` | **measured (Windows)** |
| A8 *(new)* | Control-plane placement: CPU router GEMV vs. accelerator-side logits | model E, K | µs/layer p50/p99 vs. 200 µs | `phase2_control_plane_cpp` → `bench.results[].{full_step,lookup_only}_us_per_layer` | **measured** |

### 3.4 Figures (each generated by a script in `paper/scripts/` reading `results/raw/`)
1. System diagram (`docs/figures/splice_system_diagram.webp`, to be redrawn as vector).
2. NVMe throughput vs. QD for 2 / 2.2 / 4 / 4.9 / 8 MiB (random), per destination: `phase2 bench.stream`.
3. Miss-round latency vs. M for packed vs. real GGUF layout: `phase2 bench.miss_rounds`.
4. Expert popularity CDF per layer (static skew) and windowed coverage (temporal locality): `phase1 results.skew`, `window_locality`.
5. Hit rate vs. capacity for static / LRU / LFU / OPT: `phase1 results.caches`, `static_hotset`.
6. Lookahead recall vs. distance d for Markov, router-lookahead, popularity prior, random: `phase1 results.markov.predictors`.
7. R_dedup vs. K against uniform and independent-marginal baselines: `phase1 results.dedup`.
8. Fetches/token and I/O rounds/token vs. K × capacity: `phase1 results.spec_batch`.
9. I/O ceiling table: `paper/scripts/io_budget_model.py` → `paper/tables/io_budget.{md,tex}`.
10. End-to-end tokens/s vs. memory budget (Phase 3).

## 4. Key risks and threats to validity (track explicitly)
1. **Zero-lead-time dedup (E6).** Exact coalescing happens only when the verify pass reaches the layer.
   Without prediction, each layer stalls for a miss round (measured ≈ 0.41 ms + M·B / 5.2 GB/s).
   Mitigation: Markov or router lookahead d = 1–3. Their recall is measured by Phase 1.
2. **Speculation can increase I/O.** K verify tokens touch more unique experts than one token. If
   acceptance α is low, bytes per *accepted* token can exceed plain decoding (also noted by SP-MoE).
   Track `results.spec_batch` together with `acceptance`.
3. **INT2 quality.** 70–80% of experts at 2 bits may cost noticeable PPL/accuracy (A5). Fall back to
   3–4 bit Tier 2 if it does.
4. **Baseline fits in RAM.** Without a memory budget, CPU-only llama.cpp/Ollama is a strong baseline
   (14 tok/s on Gemma-4-26B). Always report budgets.
5. **NPU draft latency.** Small-model decode on an 11–13 TOPS NPU may be slower than the verify
   step. Measure draft ms/token with OpenVINO GenAI before committing to pillar 2.
   **Drafter coupling:** Gemma-4's official "assistant" drafter (transformers `gemma4_assistant`) is
   EAGLE/MTP-style. It attends to the *target's* shared KV states and uses a clustered-vocabulary head
   (2048 centroids, top-32 active). On an AI PC that drafter would run on the NPU while reading the
   iGPU-resident KV cache, which is an argument *for* the zero-copy NPU↔iGPU pillar and also a hard
   dependency on it. An independent small draft model is simpler but usually accepts fewer tokens.
6. **Platform.** All measurements so far are on Windows 11 (the charter prefers Ubuntu 24.04).
   io_uring and dma-buf numbers must be re-measured on Linux. The WSL2 Ubuntu here lacks a toolchain
   and is virtualised I/O, so it is unsuitable.
7. **Storage tail latency.** 20 of 360 configurations showed p99 > 10× p50 (max 148 ms) on a DRAM-less
   SSD that reached 70–77 °C. Report p99 and temperature with every throughput number.
8. **Energy.** SSD offload may raise J/token (arXiv 2508.06978). Measure on battery as well.
9. **Model coverage.** Routing locality may differ by model family and domain (calibrate on WikiText
   and evaluate on code/math: Phase 1 splits).

## 5. Artifact-evaluation mapping
- *Available:* public repo + pinned model revisions (`results/raw/assets_manifest.json`) + this outline.
- *Functional:* `python -I profiling/profile_moe_locality.py --dry-run`, unit tests
  (`python -I -m unittest discover -s profiling/tests`), `bench_nvme_usm --quick`.
- *Reusable:* JSON schema `splice-telemetry/1` (git + hardware + software + metrics), paper scripts read
  only `results/raw/`.
