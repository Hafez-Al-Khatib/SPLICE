# SPLICE Architecture and Design Decisions

*Source pack for NotebookLM, file 3 of 10. This document explains how the system is built, how each part works, and why each major choice was made. Evidence labels: MEASURED, MODEL, ESTIMATE, PROPOSED, NOT DONE.*

## 1. The memory tiers

SPLICE places model data in three tiers according to how often it is needed.

| Tier | Where it lives | What it holds | Who uses it |
|---|---|---|---|
| **Tier 0** (always resident) | shared LPDDR5X RAM | embeddings, attention, dense MLPs, routers, shared experts, output head, the draft model | iGPU (and the NPU or CPU for drafting) |
| **Tier 1** (warm cache) | shared RAM, as Level Zero USM buffers the iGPU can read directly | the experts most likely to be needed soon: a dynamic cache plus a prefetch staging ring | iGPU |
| **Tier 2** (cold store) | NVMe SSD | every routed expert, packed as 4 KiB-aligned blobs | read by DMA straight into Tier 1 buffers |

For Gemma-4-26B, Tier 0 is 1.65 GB and the routed experts are 15.13 GB, which is 84% of the model file (MEASURED from the model file's layout). Each token touches 30 layers × 8 experts = 240 expert slots, which is **1.04 GB of expert weights per token** in the shipped 4-bit format.

## 2. The hardware roles in design v2

```
                 ┌──────────────── LPDDR5X, shared, about 81–85 GB/s ────────────────┐
 NPU ────────────┤ drafter (only if the symmetric-INT4 re-run shows it is fast enough) │
 CPU ────────────┤ speculation controller · residency manager · I/O submission       │
 iGPU ───────────┤ verify: attention, dense layers, router, expert FFNs, all on USM  │
                 │  Tier 1 = demand cache (dynamic)  +  prefetch staging ring (FIFO)  │
                 └────────────────────────────▲──────────────────────────────────────┘
                                              │  DMA via IoRing (Windows) or io_uring (Linux)
 NVMe SSD (Tier 2) ───────────────────────────┘  4 KiB-aligned packed expert blobs
```

Design v2 has seven components, labeled C1 to C7:

- **C1, expert store (Tier 2):** packed blobs on the SSD, with static per-expert precision.
- **C2, residency manager (Tier 1):** the demand cache, the prefetch staging ring and the admission threshold.
- **C3, predictor:** router lookahead.
- **C4, speculation controller:** adaptive K and causal window truncation.
- **C5, drafter placement:** NPU, CPU or iGPU, chosen by measurement.
- **C6, I/O engine:** asynchronous reads with queue depth set from the miss count.
- **C7, verify and compute:** the iGPU runs everything on shared memory.

## 3. One decode step, step by step (design v2, simplest form with K = 1)

For each layer l of the model:

1. **The iGPU computes attention and the dense parts of layer l.** These weights are in Tier 0, always resident.
2. **The iGPU computes the router scores for layer l.** It also applies layer l+1's router to the same hidden state, which is the lookahead prediction. The CPU receives only the chosen expert IDs.
3. **The CPU checks residency** for layer l's k experts:
   - A hit in the demand cache means the expert is ready.
   - A hit in the staging ring promotes the expert into the demand cache with a metadata move, not a copy.
   - A miss means the CPU issues one batched round of SSD reads for all missing experts and waits for them. This is the stall SPLICE tries to minimize.
4. **The CPU issues prefetches for layer l+1.** These are the lookahead experts whose router probability is above a threshold τ, sent to the staging ring.
5. **The iGPU runs layer l's expert FFNs** directly on the USM buffers.

**With speculation (K > 1)**, steps 2–5 handle K token positions at once:

- The CPU takes the **union** of the experts all K positions need at that layer and fetches each missing expert once.
- The **adaptive controller** chooses K from the running acceptance rate.
- **Causal truncation** (PROPOSED) may drop trailing positions whose experts are missing and whose draft confidence is low, before their reads are issued.

## 4. The five invariants (project rules) and their current status

| # | Invariant | Status in v2 |
|---|---|---|
| 1 | **Zero-copy memory:** never hold two copies of expert weights across CPU, NPU and iGPU | kept. The cache and the staging ring are both USM arenas; promotion is a metadata move. |
| 2 | **Native MoE sparsity only:** no ReLU fine-tuning and no trained predictor networks | kept. Router lookahead and Markov tables need no training. |
| 3 | **Speculative coalescing** | **changed on 2026-11-30**: from "NPU, K = 4–5" to "adaptive K from 1 to 5, drafter placed by measurement" |
| 4 | **Control plane under 0.2 ms per layer** | kept. Lookups measured at ≤ 25 µs p99. |
| 5 | **Deterministic quality first:** no expert dropping and no substitution of a nearby expert | kept. Causal truncation and static precision are both exact. |

## 5. Decision records

Each record gives the decision, the reasoning, the rejected alternatives and the evidence.

### D1. Target "larger than the memory budget", not "larger than the GPU"
- **Decision:** evaluate SPLICE only where the model's quantized size exceeds the memory given to it, and report every result as tokens per second against a RAM budget (4, 8, 12, 16 GB).
- **Why:**
  - At 4-bit, Qwen1.5-MoE and DeepSeek-V2-Lite are about 8–9 GB and fit entirely in 32 GB of RAM.
  - Gemma-4-26B (18 GB) also fits, and Ollama already runs it at 14 tok/s on the CPU (MEASURED).
  - Without a memory cap, an in-RAM baseline wins by default.
- **Consequence:** the full paper needs a model genuinely larger than RAM (for example a 60–120 GB MoE), or tight caps on Gemma-4.

### D2. Use the model's native MoE sparsity, with no retraining
- **Decision:** read only the experts the router picks; never fine-tune the model to make it sparser (unlike PowerInfer-2 or LLM-in-a-Flash, which rely on ReLU-induced sparsity in dense models).
- **Why:** an MoE is sparse by design. Retraining changes the model, costs GPU time, and makes the results checkpoint-specific.

### D3. Zero-copy streaming: SSD DMA straight into iGPU-visible shared memory
- **Decision:** expert reads land directly in Level Zero USM buffers (`zeMemAllocShared`) that the iGPU reads in place.
- **Why:**
  - Staging through ordinary memory reaches only 15.4 GB/s into the iGPU and doubles RAM traffic (MEASURED).
  - DMA into USM runs at the same speed as DMA into ordinary memory: 4.96 vs 4.92 GB/s mean at QD ≥ 4 (MEASURED).
  - A GPU compute kernel reads the DMA'd bytes correctly: 0 bad words, and a deliberate one-bit corruption is caught (MEASURED, H1).
- **Rejected:** copying through host buffers, as discrete-GPU offloading systems must.
- **Constraint discovered:** a single GPU allocation is capped at 4 GiB, so Tier 1 must be several USM arenas.

### D4. The iGPU does the heavy compute
- **Decision:** attention, dense layers, routers and expert FFNs run on the Arc iGPU.
- **Why:**
  - The same Gemma-4 layers run 6.5× faster on the iGPU than on 16 CPU threads, with 99.93% identical routing (MEASURED; prefill-style batching, not single-token decode).
  - Ollama does not use the iGPU at all on this machine (MEASURED: 0 bytes on the GPU).
  - The iGPU reads the shared RAM at about 85 GB/s (MEASURED).

### D5. Pack each expert as one 4 KiB-aligned blob
- **Decision:** a packer tool rewrites each expert's weight matrices (gate, up, down) as one contiguous, sector-aligned block, with an index from (layer, expert) to (offset, length).
- **Why:**
  - The shipped GGUF file stores each Gemma-4 expert as two unaligned pieces (2.23 MB and 2.11 MB), which means two reads.
  - Packed blobs are 4–8% faster for batches of 2 or more experts, and 3–15% faster for a single expert (MEASURED).
  - Direct I/O needs aligned offsets anyway.
- **Honest note:** the gain is modest. The packer is worth having, but it is not a headline result.

### D6. A dynamic cache, not a static hot set
- **Decision:** Tier 1 is an online cache (LRU-like), with one partition per layer. Its capacity is budgeted globally in units of k, and no layer gets fewer than 2k slots.
- **Why:**
  - A hot set calibrated on general Q&A and tested on maths and code hits only 31% at 20% capacity, while LRU hits 78% (Gemma-4, MEASURED; bootstrap confidence intervals do not overlap).
  - The hot experts differ by topic. Within one topic, skew is strong (Zipf 1.7–1.9).
  - Per-layer caches perform as well as one global cache, or better when capacity is tight (0.559 vs 0.497 at 10%), which allows simple lock-free per-layer structures.
- **Why units of k:** a cache "20% of E" means very different things across models:
  - Granite's 20% is 6 experts, fewer than the 8 one token needs (C/k = 0.75), so LRU breaks down.
  - Gemma's 20% is 26 experts (C/k = 3.25).

### D7. Router lookahead as the predictor, not Markov tables
- **Decision:** predict layer l+1's experts by applying layer l+1's own router to layer l's hidden state, one or two layers ahead. Markov tables become a fallback only.
- **Why (all MEASURED):**
  - Next-layer recall at a budget of k guesses is 0.64 (Gemma), 0.89 (Granite) and 0.76 (Qwen) for router lookahead, against 0.30, 0.62 and 0.40 for Markov.
  - Markov-driven prefetch into LRU made Gemma *worse*: demand misses rose from 53.7 to 61.4 per token.
  - Router lookahead cut demand misses by 38% (Gemma), 46% (Granite) and 68% (Qwen).
  - Its value fades with distance: d = 1 gives −38%, d = 2 gives −19%, d = 3 gives −3% (Gemma).
- **Placement:** compute the lookahead on the iGPU, where the hidden state already is. On one CPU core, a full fp32 router for a 128-expert model exceeds the budget at K ≥ 4 (229 µs p99 at K = 4, 435 µs at K = 8). An int8 router fits but changes the top-8 set for about 7% of tokens, which conflicts with deterministic routing.

### D8. A separate prefetch staging ring with an admission threshold (PROPOSED, then REJECTED by simulation on 1 Dec 2026)
- **Decision:**
  - Prefetched experts go into a small fixed-size FIFO ring and enter the main cache only when first used.
  - Only predictions with router probability above τ are prefetched.
  - τ is tuned so the expected saved stall time exceeds the cost of wasted bytes.
- **Why:**
  - Naive prefetch into the LRU list raised Gemma's total SSD traffic from 53.7 to 91.8 fetches per token (+71%), although demand misses fell 38% (MEASURED in simulation).
  - Of 956,747 prefetches, 384,042 were wasted (precision 0.60). Each wasted prefetch caused about 0.62 extra evictions of useful experts.
- **Status:** simulated on 1 Dec 2026, and it **failed** (MODEL, real traces):
  - at the same total capacity, the ring is beaten by ordinary insertion into the LRU;
  - inserting prefetches at the cold end of the LRU is no better;
  - no variant keeps traffic at or below plain LRU.
- **What works instead:** prefetch only the top m router-lookahead guesses.
  - Qwen: m = 2 cuts demand stalls 39% for +6% traffic; m = 4 gives −68% for +25%.
  - Gemma: m = 2 gives −13% for +10%; m = 8 gives −38% for +71%.
- **Lesson:** the cost comes from the unreliable lower-ranked guesses, not from where guesses are stored.

### D9. Fixed precision per expert, and 3-bit rather than 2-bit for cold experts
- **Decision:** each expert's precision is assigned once, from calibration, and never changes with cache state. The cold default moves from INT2 to INT3.
- **Why fixed:** if precision depended on whether an expert happened to be cached, the same prompt could give different answers depending on timing. That breaks invariant 5.
- **Why INT3** (Gemma-4, naive quantization of the cold 80% of experts, MEASURED preview):

  | Cold precision | Perplexity change, GSM8K | Perplexity change, HumanEval |
  |---|---|---|
  | INT2 | +9% | +32% |
  | INT3 | +2% | +6% |

  INT3 costs about 50% more cold bytes than INT2.
- **Caveat:** this used naive uniform quantization and perplexity only. Real IQ2/IQ3 formats with importance weighting, plus task accuracy, are NOT DONE.

### D10. Adaptive speculation window K from 1 to 5 (owner decision, 2026-11-30; controller chosen by simulation 2026-12-01)
- **Decision:** choose K each step from a running estimate of acceptance α and the predicted number of misses. Fall back to K = 1 when α is below the break-even point.
- **Why:**
  - With α = 1, K = 4 cuts Gemma's bytes by 11% and its I/O rounds by 67%.
  - But the measured α is 0.754 (Qwen2.5-0.5B drafting for Qwen1.5-MoE). At that α, K = 4 reads **26–31% more bytes per accepted token** while cutting synchronous rounds by **62%**.
  - Bytes break even only near α ≈ 0.93. Round counts break even from α ≈ 0.23 upward.
  - A fixed K = 4 is wrong whenever acceptance is low; an adaptive K captures the gain when it exists.
- **Controller (Stage 1):** the best rule is for the drafter to stop proposing when the product of its own token probabilities falls below a threshold θ.
  - On Qwen with real drafts, θ = 0.6 is byte-neutral at worst.
  - It cuts synchronous rounds by about 45% and modelled time per token by about 20%, assuming 10 ms of verify cost per window.
  - A controller driven by a running acceptance estimate did worse.
- See file 04 for the mathematics.

### D11. Causal window truncation (PROPOSED, then found to add nothing in simulation on 1 Dec 2026)
- **Idea:** during the layer-by-layer verify pass, suppose the last draft positions in the window need experts that are not resident at layer l, and the draft model was unsure about them. Drop those positions from the window *before issuing their SSD reads*.
- **Why it is exact:** attention is causal, so a position never affects earlier positions. Removing the tail changes nothing about the kept prefix. Verification of the kept tokens is identical and the output stays bit-exact.
- **Cost:** the compute already spent on the dropped positions in layers before l.
- **What it attacks:** the main weakness of speculative coalescing, which is paying SSD bytes for drafts that would be rejected anyway.
- **Status:** simulated on Qwen with real draft confidence (1 Dec 2026). The result is **identical to letting the drafter stop when its combined confidence falls below a threshold**.
- **Why:** a low-confidence tail almost always adds at least one SSD miss at the very first layer, so truncation fires immediately. That is the same as drafting fewer tokens. Requiring 2–5 extra misses changed nothing measurable.
- **Consequence:** dynamic draft length is prior art, so this is no longer claimed as a contribution. The exactness argument (causal attention) remains correct.

### D12. Place the drafter by measurement
- **Decision:** the drafter runs on the NPU if (K − 1) × (time per draft token) fits inside one window's verify-plus-I/O time. Otherwise it runs on the CPU or iGPU, and the extra RAM traffic is recorded.
- **Why:**

  | Drafter | Time per draft token | RAM traffic | Note |
  |---|---|---|---|
  | NPU | 397 ms (as exported) | about 0.9 GB/s (about 1% of RAM bandwidth) | runs alongside the iGPU with no interference |
  | CPU | 9.6 ms | about 35 GB/s (about 42%) | fastest |
  | iGPU | 12.1 ms | — | competes with verify on the same engine |

  (All MEASURED with a 0.5B INT4 model.)
- **The NPU result is not final:** the model was exported as asymmetric INT4, which the OpenVINO NPU path does not support well. A symmetric INT4 re-run is NOT DONE.
- **Rule of thumb (MODEL):** at Gemma with a 20% cache, a K = 4 window has about 92 ms of I/O. The NPU would qualify at about 30 ms per draft token or faster.

### D13. The CPU does lookups and I/O; heavy maths goes elsewhere
- **Decision:** the CPU control plane does top-k selection, deduplication, cache lookups and I/O submission in C++. It takes router logits from the iGPU rather than computing them.
- **Why:** lookups are tiny (≤ 25 µs p99 per layer, MEASURED), but the 128-expert router multiplication is memory-bound and too slow on one core at larger K. The Python control-plane prototype was too slow (301 µs p99 at K = 8 on Granite), so the runtime must be C++.

### D14. The I/O engine
- **Decision:**
  - Use IoRing on Windows and io_uring on Linux, behind one C++ interface.
  - Set queue depth from the number of misses.
  - Use direct I/O with 4 KiB alignment.
  - A thermal guard pauses reads when the SSD reaches 70 °C.
- **Why:**
  - IoRing ≈ IOCP on Windows (4.94 vs 4.93 GB/s).
  - io_uring used 0.08–0.22 CPU cores against 0.16–1.68 for a thread pool (WSL2, functional only).
  - The SSD heated from 54 to 77 °C in about two minutes of sustained reads.

### D15. Never drop experts to hide a slow read
- **Decision:** if a read stalls, the runtime waits. It never skips the expert or swaps in a "similar" cached expert.
- **Why:** dropping or substituting experts changes the output unpredictably and harms long-context coherence. Quality must be identical to the reference model, so speed results are clean comparisons.

### D16. Calibrate in the deployment format
- **Decision:** profile and calibrate instruction-tuned models in their chat format.
- **Why:**
  - Gemma-4 collapses on raw text without chat markers (WikiText-2 perplexity about 69,000).
  - A hot set calibrated on raw WikiText hits 65% on WikiText but 23–35% on chat-format maths and code.

### D17. Level Zero initialization and platform details
- **Findings that shaped the code:**
  - Plain `zeInit(0)` silently hides the NPU, and the initialization flags are sticky per process. `zeInitDrivers(GPU|NPU)` exposes both engines in one process.
  - Windows gives the iGPU only about 52% of RAM (16.37 of 31.37 GiB). Intel's "Shared GPU Memory Override" could raise it, but it is a driver setting and was not touched.
  - All platform-specific code (IoRing vs io_uring, NT handles vs dma-buf) sits behind interfaces in `runtime/include/splice/`.

## 6. How v1 and v2 differ

| Area | Version 1 (original spec) | Version 2 (after measurement) | Driving evidence |
|---|---|---|---|
| Tier 1 policy | static calibrated "hot 20–30%" | dynamic per-layer cache sized in units of k | static 31% vs LRU 78% |
| Prefetch | Markov tables | router lookahead on the iGPU, top 1–2 guesses only (the staging ring was rejected) | Markov adds misses; router top-2: −39% stalls for +6% traffic (Qwen) |
| Speculation | NPU draft, fixed K = 4–5 | adaptive K from 1 to 5 by draft-confidence stopping (truncation added nothing) | fixed K = 4 at α = 0.754: −3% to +36% bytes depending on how rejected drafts route; confidence stopping −1% to −6% |
| Drafter | NPU always | whichever engine measurements favor | NPU as exported is 40× slower |
| Cold precision | INT2 | INT3 by default | INT2 +32% PPL on code |
| Headline claim | caching of power-law hot experts | zero-copy streaming plus lookahead; caching as support | two of three models route nearly uniformly |
| NPU role | draft, attention, shared experts | draft only, and only if fast enough | measured NPU decode speed |

## 7. What is built today and what is not

- **Built and measured:**
  - profiling tools: tracers for Hugging Face and GGUF models, and the analysis library, with 26 unit tests;
  - the SSD and USM benchmark;
  - the GPU compute-kernel zero-copy probe;
  - the C++ control-plane benchmark;
  - the NPU draft benchmark;
  - the memory-bandwidth benchmark;
  - the Ollama baseline;
  - platform interfaces for Windows and Linux I/O.
- **Not built:** the packer (Phase 3), the runtime itself (cache manager, staging ring, I/O pipeline, iGPU expert kernels), the speculation controller and the truncation logic.
