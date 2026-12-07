# SPLICE Negative Results, Limitations and Corrections

*Source pack for NotebookLM, file 6 of 10. This document collects what did not work, what remains uncertain, and what the project got wrong and later corrected. Negative results are a strength of this project: each one is measured and explained, and several are publishable findings in their own right.*

## 1. Negative findings (measured)

### N1. A static "hot expert" set does not survive a change of topic
- **Expected:** a calibrated top-20% expert set would serve most requests (the original Tier-1 design).
- **Measured (Gemma-4):** 0.31 hit rate on held-out maths and code, against LRU's 0.78. Granite: 0.33. Qwen1.5-MoE: 0.22.
- **Why:** skew is real within one topic, but different topics use different experts.
- **Consequence:** Tier 1 must be a dynamic cache.

### N2. The "few hot experts" assumption holds on only one of three models
- **Expected:** power-law routing skew, as the original design assumed.
- **Measured:**

  | Model | Zipf s | Normalized entropy | LRU at 20% |
  |---|---|---|---|
  | Gemma-4 | 1.62 | — | 0.78 |
  | Granite | 0.71 | 0.945 | 0.36 |
  | Qwen1.5-MoE | **0.22** | **0.994** | **0.35** |

- **Why:** many MoE models are trained with load-balancing losses that push routing toward uniform.
- **Consequence:** **Gate 1 fails on the model the specification names.** Caching becomes a supporting tier, not the headline. The paper should lead with streaming plus lookahead.

### N3. Naive prefetching makes SSD traffic worse
- **Measured:** router-lookahead prefetch into the LRU list raises total fetches by 71% (Gemma), 50% (Granite) and 25% (Qwen), even though demand stalls fall 38%, 46% and 68%.
- **Why:** 40% of Gemma's prefetches are wrong, and each wrong one evicts a useful expert 0.62 times on average.
- **Proposed fix:** a separate staging ring (not yet simulated).

### N4. Markov tables are worse than no prediction
- **Measured (Gemma):** Markov prefetch raised demand misses from 53.7 to 61.4 per token and traffic by 81%.
- **Why:** Markov recall is only 0.30. Cross-layer mutual information explains only 10.4% of the next layer's routing.
- **Consequence:** the original specification's "zero-cost Markov tables" are demoted to a fallback.

### N5. Speculative coalescing does not save bytes at realistic acceptance
- **Expected:** fetching the union of experts for K draft tokens saves SSD reads.
- **Measured:**
  - With every draft accepted, K = 4 saves 11% of bytes at 20% cache (Gemma).
  - At the measured α = 0.754, it costs **26–31% more** bytes per accepted token.
  - Byte break-even needs α ≈ 0.93 (Gemma, Qwen) or 0.69 (Granite).
- **What survives:** rounds fall 62% at α = 0.754. Coalescing is a latency tool, not a bandwidth tool.
- **Consequence:** invariant 3 changed to an adaptive K.

### N6. The NPU as exported is far too slow to draft
- **Measured:** 397 ms per token for a 0.5B model, against 9.6 ms on the CPU and 12.1 ms on the iGPU (about 40× slower than the CPU).
- **Status:** **unresolved, not falsified.** The export used asymmetric INT4, which the OpenVINO NPU path does not support well. A symmetric INT4 re-run is pending.
- **What still holds:** the NPU runs alongside the iGPU with no slowdown to either, and uses about 1% of RAM bandwidth.

### N7. 2-bit cold experts damage quality
- **Measured (naive preview, Gemma-4):** INT2 cold experts cost +9% perplexity on GSM8K and +32% on HumanEval. INT3 costs +2% / +6%.
- **Consequence:** the cold default moves to INT3, about 50% more cold bytes.
- **Caveat:** these are upper bounds on the damage. Proper IQ2/IQ3 formats and task accuracy have not been measured.

### N8. The SSD has long stalls and heats quickly
- **Measured:**
  - Single reads stall for 33–148 ms (one spike of 740 ms) in 20 of 360 configurations.
  - The SSD heats by 20+ °C in about two minutes (to 77 °C).
- **Consequence:** tail latency, not mean bandwidth, bounds the p99 token time. Every throughput number must be reported with p99 and temperature.

### N9. The packed layout gain is modest
- **Measured:** 4–8% faster than the shipped two-piece GGUF layout for batches of 2 or more.
- **Consequence:** worth doing, but not a contribution to headline.

### N10. A single CPU core cannot run large routers inside the budget at K > 1
- **Measured:** Gemma's fp32 router takes 229 µs p99 at K = 4 and 435 µs at K = 8, over the 200 µs budget. An int8 router fits, but changes about 7% of top-8 sets.
- **Consequence:** router logits must come from the iGPU.

### N11. The prefetch staging ring does not work (Stage 1, MODEL)
- **Expected:** isolating prefetches in a separate ring would keep the stall reduction without the extra traffic.
- **Simulated:**
  - At the same total capacity, the ring is worse than ordinary insertion on all three models.
  - Cold-end insertion is no better.
  - No variant keeps traffic at or below plain LRU.
- **Why:** the waste comes from the less reliable lower-ranked guesses. Taking slots from the demand cache costs more than the pollution it prevents.
- **What works instead:** prefetch only the top 1–2 guesses.

### N12. Causal window truncation adds nothing over confidence-based draft stopping (Stage 1, MODEL)
- **Expected:** a new, exact way to avoid paying I/O for drafts that will be rejected.
- **Simulated (Qwen, real draft confidence):** identical to stopping the draft when its confidence drops.
- **Why:** a low-confidence tail almost always adds a miss at the first layer, so truncation fires immediately.
- **Consequence:** this design-v2 "high novelty" contribution is withdrawn.

### N13. A running-acceptance K controller is worse than confidence stopping (Stage 1, MODEL)
- It gives −2% to −14% modelled I/O time, against −12% to −17% for confidence stopping at θ = 0.6.

## 2. Limitations of the evidence so far

| Limitation | Why it matters | What would fix it |
|---|---|---|
| **No end-to-end runtime** | every tokens-per-second figure for SPLICE is a model | build the Phase-3 minimal runtime |
| **One laptop** | results may not generalize to other SSDs, Lunar Lake NPUs or AMD chips | a second testbed, or at least a different SSD |
| **Windows only for timings** | the charter prefers Linux; WSL2 numbers are virtualized | a bare-metal Ubuntu 24.04 run |
| **Three models, one with good locality** | locality is model-dependent | DeepSeek-V2-Lite and a model larger than RAM |
| **Gemma-4 fits in RAM** | the main test model does not need SSD offload without an artificial cap | report against memory budgets; add a 60–120 GB model |
| **Acceptance is a teacher-forced proxy, on one model pair** | real speculative acceptance can differ | measure acceptance in a real draft-and-verify loop; add a Gemma-4 drafter |
| **Quality checked by perplexity with naive quantization** | perplexity is not task accuracy, and naive quantization overstates the damage | GSM8K exact match and HumanEval pass@1 with real IQ2/IQ3 formats |
| **Simulations assume α = 1** for the K > 1 rows in the Phase-1 summaries | those rows are upper bounds | an acceptance-aware simulator (planned) |
| **No energy measurements** | SSD offloading may cost more energy per token (a published critique exists) | measure watts and joules per token, including on battery |
| ~~The first-touch penalty rests on single runs~~ | resolved 1 Dec 2026: n = 30 gives fresh 1,046 µs, reused 670 µs, warm 582 µs (p50) | — |
| **How rejected draft tokens route is unknown** | speculation byte results span −3% to +36% between the two bounds | a target pass over the draft tokens (one extra decode step per position) |
| **The Python control-plane prototype is slow** | its p99 exceeds the budget | the C++ path is already measured; the runtime must use it |
| **Projections were sometimes stated too confidently** | for example "13–31 tok/s" envelopes and the "K = 1 baseline 30.3 tok/s" | label as models; never put them in a results section |

## 3. Design tensions that are not fully resolved

1. **Fixed precision vs a dynamic cache.** Determinism needs each expert's precision fixed in advance. But the experts that are hot change with the topic, so a fixed INT4 set would leave about 69% of routed work at lower precision. The current answer is a better cold format (INT3) rather than precision tied to the cache.
2. **Prefetch helps stalls but hurts traffic.** Stage 1 shows this is a trade-off curve, not a bug. The staging ring failed; the prefetch width m picks a point on the curve.
3. **Speculation helps rounds but can hurt bytes.** Stage 1: draft-confidence stopping keeps bytes flat; causal truncation adds nothing.
4. **The CPU is the fastest drafter but steals RAM bandwidth.** The NPU is the bandwidth-friendly drafter, but it is slow as exported.

## 4. What the project got wrong and corrected

Recording corrections is part of the method: every one is written up in the experiments log or the errata table.

| # | Original statement or result | Correction | Found by |
|---|---|---|---|
| 1 | Target model "Qwen2.5-MoE-A2.7B" | does not exist; the correct model is Qwen1.5-MoE-A2.7B | Claude Code, from the Hugging Face API |
| 2 | "PCIe 4.0 NVMe gives 6–14 GB/s" | the PCIe 4.0 x4 link caps at about 7.9 GB/s; this SSD measures 5.2 GB/s | measurement |
| 3 | "The draft model lives in NPU memory" | the NPU has only scratch SRAM; the draft model sits in shared RAM and uses its bandwidth | reasoning |
| 4 | "The CPU evaluates router scores for all draft tokens across upcoming layers" | each layer's routing needs that layer's hidden state, so exact deduplication has zero lead time; prefetch needs prediction | reasoning |
| 5 | Tier-1 INT4 / Tier-2 INT2 with a dynamic hot set | precision must be fixed per expert, or outputs depend on timing | reasoning (errata E7) |
| 6 | Qwen1.5-MoE and DeepSeek-V2-Lite "need SSD offload" | at 4-bit both fit in 32 GB of RAM | measurement (errata E10) |
| 7 | Markov tables as the default predictor | router lookahead is 2× better; Markov prefetch hurts | measurement (errata E15) |
| 8 | Speculation simulator results | assumed α = 1; real-α break-even computed | Antigravity review |
| 9 | "NPU drafting is empirically falsified" | overclaimed; the export format was invalid for the NPU | Claude Code review |
| 10 | NPU "K = 4 burst = 1.8 s" | included prompt prefill; the true draft step is about 1.6 s | Claude Code review |
| 11 | "84.66 GB/s STREAM triad" | 84.66 is the iGPU read rate; triad is 85.0 (iGPU) and 81.1 (CPU) | Claude Code review |
| 12 | Level Zero structure IDs in the compute-kernel probe | wrong values (0x19 and 0x1b instead of 0x1b and 0x1d); fixed and re-run | Claude Code review, confirmed by the validation layer |
| 13 | NPU/iGPU in-process concurrency ratios | mixed two timing methods; the script now uses one | Claude Code review |
| 14 | Linux storage telemetry | always read the first NVMe device, not the disk holding the test file; fixed | Claude Code review |
| 15 | `bench_control_plane` limits | silently assumes ≤ 128 experts and k ≤ 32; harmless so far, but would overflow on 256-expert models; not yet fixed | Antigravity review |
| 16 | A model name containing `:` | became a hidden NTFS alternate data stream when used as a file name; file names are now sanitized | Claude Code |
| 17 | Memory-bandwidth table in the experiments log (iGPU read 82.9, pageable → iGPU 15.6 GB/s) | the committed result file is a later re-run: iGPU read 84.7, triad 85.0, CPU triad 81.1, pageable 15.4 GB/s; this pack uses the file | Claude Code, while writing this pack |

## 5. What a skeptical reviewer will ask, and the honest answers

- **"Why not just use more RAM or a smaller quantization?"** That is fair for models that fit. SPLICE's case rests on models larger than RAM, or tight memory budgets. The larger-than-RAM result is NOT DONE.
- **"The gains depend on the model."** True. Two of three models route nearly uniformly. The paper presents this as a finding and leads with the parts that work on all models (zero-copy streaming, router lookahead).
- **"One testbed."** True today.
- **"The NPU story depends on an export format."** True until the symmetric INT4 re-run.
- **"Where is the speedup?"** There is none yet. The deciding experiment is the minimal runtime against llama.cpp at the same memory cap.
