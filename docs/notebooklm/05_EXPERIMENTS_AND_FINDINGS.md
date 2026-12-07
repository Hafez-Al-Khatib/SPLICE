# SPLICE Experiments and Findings: Everything Run So Far

*Source pack for NotebookLM, file 5 of 10. Every number here is MEASURED unless it is labeled MODEL. Each experiment names its result file in the repository's `results/raw/` folder.*

## Gate status at a glance

The project charter defines three "gates" that must pass before moving on.

| Gate | Criterion | Status |
|---|---|---|
| **Gate 1, profiling** | strong power-law routing skew and measurable multi-token deduplication on the named models (Qwen1.5-MoE or DeepSeek-V2-Lite) | **Fails on Qwen1.5-MoE**: deduplication passes, caching fails. Passes on the substitute Gemma-4. Fails on Granite. DeepSeek-V2-Lite not run. |
| **Gate 2, micro-benchmarks** | zero-copy SSD DMA into Level Zero shared memory, visible to the GPU, at good GB/s for 2–8 MB reads | **Passes on Windows**, with both the copy engine and a real compute kernel. Linux io_uring is functional only, inside WSL2. Bare-metal Linux and NPU-side access are not tested. |
| **Gate 3, prototype** | runtime plus ablations against baselines | **Not started** |

The Gate 1 thresholds, from the profiling script:
- dynamic cache hit rate at 20% capacity ≥ 0.40;
- K = 4 deduplication savings ≥ 0.10, with at least 0.05 beyond chance.

---

## Part A. Phase 1: how MoE models route tokens

### A1. Rebuilding Gemma-4-26B and checking it is faithful
- **Question:** can the project trace a model it can only read as a GGUF file (Ollama's `gemma4:26b`, 4-bit Q4_K_M)?
- **Setup:** a custom GGUF reader and dequantizer rebuilds the model with the reference Gemma-4 layer code. Four chat prompts are compared against Ollama's own greedy output and log-probabilities.
- **Result:** identical prompt token counts. **98.96% next-token agreement** (76 of 77; the one miss is a near-tie). **Mean log-probability error 0.0106 nats.** Router self-check 1.000.
- **Meaning:** the traces describe the real model, not an approximation of it.
- **File:** `phase1_gguf_validation_gemma4_26b_*.json`

### A2. Gemma-4 routing skew and cache policies
- **Setup:**
  - Calibration: 16,384 tokens of general Q&A (SciQ, TruthfulQA, PubMedQA).
  - Evaluation: 8,192 tokens of GSM8K maths and 8,192 of HumanEval code.
  - All in chat format, in 512-token windows.
  - Evaluation perplexity: GSM8K 20.5, HumanEval 7.6.
- **Result:**

  | Hit rate at capacity | 10% (13 experts) | 20% (26) | 30% (38) |
  |---|---|---|---|
  | Uniform routing (chance) | 0.100 | 0.200 | 0.300 |
  | Static hot set, calibrated on Q&A, tested on held-out data | 0.194 | 0.314 | 0.406 |
  | LRU (online) | 0.559 | **0.776** | 0.867 |
  | LFU (online) | 0.443 | 0.664 | 0.788 |
  | Belady optimum (upper bound) | 0.738 | 0.882 | 0.936 |

- **Skew:** Zipf exponent 1.62 on the evaluation mix and 1.74 / 1.90 within GSM8K / HumanEval; Gini 0.64. Skew is strong *within* a topic, but the hot experts change with the topic.
- **Working sets:** 49.8 distinct experts per layer in 32 tokens, 75.0 in 128 and 96.7 in 512.
- **Precision exposure:** with a static 4-bit hot set at 20%, 68.6% of routed expert executions would run at 2-bit.
- **File:** `phase1_moe_locality_gemma4-26b-a4b-q4km_chatcalib_*.json`

### A3. Predicting the next layer's experts (Gemma-4)

Recall of layer l+d's true top-8 when guessing 8 experts at layer l:

| Predictor | d = 1 | d = 2 | d = 3 | d = 1 with 16 guesses |
|---|---|---|---|---|
| Router lookahead (training-free) | **0.639** | 0.533 | 0.448 | 0.827 |
| Markov table | 0.300 | 0.287 | 0.280 | 0.455 |
| Popularity prior | 0.126 | 0.126 | 0.128 | 0.221 |
| Random | 0.0625 | 0.0625 | 0.0625 | 0.125 |

Cross-layer mutual information explains only 10.4% of the next layer's routing entropy, which is why Markov tables predict poorly.

### A4. Prefetch simulation (Gemma-4, 20% cache, per token)

| Policy | Demand misses | Total fetches |
|---|---|---|
| LRU alone | 53.7 | 53.7 |
| LRU + Markov prefetch | 61.4 (worse) | 97.1 |
| LRU + router lookahead, d = 1 | 33.4 (−38%) | 91.8 (+71%) |
| … d = 2 | 43.6 (−19%) | 105 |
| … d = 3 | 52.0 (−3%) | 114 |

- **Meaning:** router lookahead cuts stalls but adds traffic, because wrong guesses evict useful experts (precision 0.60).
- **File:** `phase1_extra_cache_gemma4_26b_*.json`

### A5. Deduplication and speculative windows (Gemma-4)

| K | Unique experts per layer per window | Independent-token expectation | Uniform expectation | R_dedup | Beyond chance |
|---|---|---|---|---|---|
| 2 | 12.7 | 14.5 | 15.5 | 0.792 | 12.4% |
| 4 | 19.1 | 24.5 | 29.1 | 0.597 | 22.2% |
| 8 | 27.4 | 38.2 | 51.6 | 0.428 | 28.2% |
| 16 | 37.9 | 54.1 | 82.4 | 0.296 | 30.0% |

K-token verification combined with an LRU cache, assuming every draft is accepted (an upper bound):

| Cache | K | Fetches per token | Rounds per token | Misses per round |
|---|---|---|---|---|
| 0% | 1 → 4 | 240.0 → 143.2 (−40%) | 30.0 → 7.5 | 8.0 → 19.1 |
| 20% | 1 → 4 | 53.7 → 48.1 (−11%) | 22.5 → 7.3 (−67%) | 2.4 → 6.6 |
| 30% | 1 → 4 | 32.0 → 29.5 (−8%) | 16.5 → 6.7 (−60%) | 1.9 → 4.4 |

**Meaning:** once a cache exists, coalescing mainly saves *rounds*, not bytes.

### A6. Calibration format matters
- **Setup:** the hot set is calibrated on raw WikiText instead of chat-format text.
- **Result:** Gemma-4 (instruction-tuned) collapses on raw text, with perplexity about 69,000. The raw-text hot set hits 65% on WikiText but only 35% / 23% on chat-format maths / code.
- **Meaning:** calibrate on data in the deployment format.
- **File:** `phase1_moe_locality_gemma4-26b-a4b-gguf_*_rawtextcalib_*.json`

### A7. Statistical confidence (Gemma-4)

Bootstrap over 32 sequences with 2,000 resamples: LRU 0.776 [0.769, 0.783], static 0.314 [0.292, 0.335], router recall 0.639 [0.634, 0.643], Markov 0.300 [0.278, 0.323]. No overlaps.
- **File:** `phase1_bootstrap_ci_gemma4_26b_*.json`

### A8. One cache per layer vs one shared cache (Gemma-4, same total budget)

Per-layer LRU scores 0.559 / 0.776 / 0.867 at 10 / 20 / 30%, against a global LRU's 0.497 / 0.770 / 0.868. Per-layer is as good or better, which permits simple per-layer data structures.

### A9. Quality cost of low-precision cold experts (preview)
- **Setup:**
  - The top 20% of experts per layer stay at shipped precision; the other 80% are fake-quantized (naive uniform, groups of 64).
  - 16,384 tokens of GSM8K + HumanEval, run on the iGPU.
- **Result:**

  | Cold 80% | GSM8K PPL | HumanEval PPL | Greedy agreement | Same expert set | LRU 20% hit |
  |---|---|---|---|---|---|
  | as shipped | 20.45 | 7.64 | 1.000 | 1.000 | 0.776 |
  | naive INT2 | 22.28 (+9%) | 10.07 (+32%) | 0.812 | 0.299 | 0.776 |
  | naive INT3 | 20.93 (+2%) | 8.06 (+6%) | 0.893 | 0.535 | 0.776 |

- **Meaning:**
  - 2-bit hurts, especially on code.
  - Quantizing experts changes later routing: by the last layer only about 6.2 of 8 experts match.
  - Cache locality is unchanged, so caching conclusions survive a precision change.
  - These are upper bounds on the damage; real IQ2/IQ3 formats should do better.
- **File:** `phase1_a5_preview_gemma4_26b_*.json`

### A10. iGPU vs CPU on the same layers
- **Setup:** 8 chat sequences (4,096 tokens) run through all 30 Gemma-4 layers with PyTorch on the Arc iGPU, compared with the CPU trace.
- **Result:**
  - Identical expert sets for 99.93% of (layer, token) pairs.
  - Argmax agreement 100%; identical mean loss.
  - **iGPU 28.1 s vs CPU about 184 s: 6.5× faster** (prefill-style batches, naive code).
- **File:** `phase1_xpu_crosscheck_gemma4_26b_*.json`

### A11. Granite-3.1-1B-A400M (24 layers, 32 experts, top-8)
- **Setup:** base model with raw-text corpora: 16,384 calibration tokens and 8,192 per evaluation domain. Perplexity 3.33 / 2.94 / 11.05 (GSM8K / HumanEval / WikiText-2). The run took 317 s with peak memory 7.41 GB.
- **Result:**

  | Metric | Value |
  |---|---|
  | Zipf s / normalized entropy | 0.71 / 0.945 (near uniform) |
  | Static hot set at 10 / 20 / 30% | 0.196 / 0.326 / 0.480 |
  | LRU / LFU / optimum at 20% | 0.355 / 0.371 / 0.552 |
  | R_dedup K = 2 / 4 / 8 (uniform) | 0.763 (0.875) / 0.540 (0.684) / 0.346 (0.450) |
  | Next-layer recall, router / Markov / popularity / random | 0.888 / 0.619 / 0.409 / 0.250 |
  | Fetches per token at 20%, K = 1 → 4 | 123.8 → 77.3 (−38%); rounds 24 → 6 |
  | Router prefetch into LRU | demand misses −46%; total traffic 123.8 → 186.0 (+50%) |

- **Meaning:** caching fails because routing is near-uniform and a 20% cache (6 experts) holds fewer than one token's 8. Deduplication and router lookahead still work well.
- **File:** `phase1_moe_locality_ibm-granite_granite-3.1-1b-a400m-base_granite_*.json`

### A12. Qwen1.5-MoE-A2.7B, the model the specification names (24 layers, 60 experts, top-4 + shared expert)
- **Setup:** 40,960 traced tokens in 1,053 s; peak memory 21.3 GB. Router reconstruction agreement 1.0000. Perplexity 3.50 / 2.13 / 10.75.
- **Result:**

  | Metric | Value |
  |---|---|
  | Zipf s / normalized entropy | **0.22 / 0.994** (the flattest model) |
  | Static hot set at 10 / 20 / 30% | 0.117 / 0.221 / 0.328 |
  | LRU / LFU / optimum at 20% | **0.349** / 0.265 / 0.602 (threshold 0.40: fails) |
  | R_dedup K = 2 / 4 / 8 (uniform) | 0.911 (0.967) / 0.816 (0.904) / 0.691 (0.795) |
  | K = 4 read savings | 18.4%, 9.3 points beyond chance (passes) |
  | Next-layer recall at m = k = 4: router / Markov / popularity / random | **0.763** / 0.400 / 0.080 / 0.067 |
  | Same at m = 2k | 0.906 / 0.570 |
  | Same at d = 3 | 0.647 / 0.380 |
  | Router prefetch into LRU at 20% | demand misses 62.5 → 19.7 (−68%); total 62.5 → 78.1 (+25%) |
  | Fetches per token at 20%, K = 1 → 4 (α = 1) | 62.5 → 56.2; rounds 23.0 → 6.0 |
  | Python control plane p99 per layer, K = 1 / 4 / 8 | 37 / 165 / 247 µs |

- **Meaning:** here C = 12 = 3k, so the cache is not too small. The failure is genuinely flat routing.
- **File:** `phase1_moe_locality_Qwen_Qwen1.5-MoE-A2.7B_*.json`

### A13. First measured draft acceptance
- **Setup:** Qwen2.5-0.5B drafting for Qwen1.5-MoE (same vocabulary). Teacher-forced top-1 agreement.
- **Result:**
  - **α = 0.754.**
  - Tokens per step: 2.35 with 2 drafts and 3.24 with 4 drafts (the iid model predicts 2.32 and 3.07), so acceptances cluster slightly.
  - For a 4-position window (3 drafts): 2.75 tokens by the iid model, about 2.85 allowing for the measured clustering (an estimate; 3 drafts were not measured directly).
  - Bytes per accepted token **+26 to +31%** and synchronous rounds **−62%**, compared with K = 1.
- **Caveat:** teacher-forced agreement is a proxy for real speculative acceptance.
- **File:** same as A12, field `acceptance`.

---

## Part B. Phase 2: the hardware

### B1. SSD into shared memory (Windows)
- **Setup:**
  - Backends: IoRing and IOCP.
  - Destinations: ordinary memory, Level Zero host USM and shared USM.
  - Block sizes: 2, 2.13, 4, 4.64 and 8 MiB; queue depth 1–32; sequential and random offsets.
  - Direct I/O with 4 KiB alignment; a 4 GiB temporary file, deleted afterwards.
  - **360 configurations in 124 s, 0 errors.**
- **Result (IoRing into shared USM, random offsets):** 2 MiB reaches 2.60 GB/s at QD 1 (0.78 ms) and about 5.0–5.2 GB/s from QD 2. **Peak 5.235 GB/s**, above the SSD's 5.15 GB/s rating. Mean at QD ≥ 4, by destination and backend:

  | | GB/s |
  |---|---|
  | ordinary memory | 4.92 |
  | host USM | 4.92 |
  | shared USM | 4.96 |
  | IoRing | 4.94 |
  | IOCP | 4.93 |

  CPU use ≤ 0.9 cores.
- **Meaning:** reading straight into GPU-visible memory costs nothing.
- **File:** `phase2_nvme_usm_full_*.json`

### B2. Batched miss rounds, packed vs shipped layout

| Experts per round (M) | Packed 2.23 MB | Packed 4.34 MB | GGUF as shipped, 4.34 MB in 2 pieces | Shipped ÷ packed |
|---|---|---|---|---|
| 1 | 0.76 ms | 1.28 ms | 1.48 ms | 1.15× |
| 4 | 2.05 | 3.83 | 4.07 | 1.06× |
| 8 | 3.79 | 7.20 | 7.66 | 1.07× |
| 16 | 7.23 | 13.97 | 14.69 | 1.05× |
| 32 | 14.14 | 27.45 | 28.56 | 1.04× |

Fit: round ≈ 0.41 ms + M × B ÷ 5.17 GB/s. The packed layout is 4–8% faster for M ≥ 2.

### B3. Reproducibility
- **Setup:** the full sweep was repeated with the final binary.
- **Result:**
  - Peak 5.235 → 5.233 GB/s; means within ±2.5%; queue-depth-1 latency within 2–5%; miss-round median difference 0.5%.
  - A separate reproducibility pass over all Phase 1 analyses reproduced every metric exactly, about 4,300 values.
- **File:** `phase2_nvme_usm_run2_*.json`

### B4. Tail latency and heat
- 20 of 360 configurations had p99 above 10× p50. Single reads stalled for 33–67 ms; the worst queued completion took 148 ms, and one real-layout spike reached 740 ms.
- The stalls were not linked to temperature.
- The SSD heated from 54 to 77 °C (run 1) and from 48 to 75 °C (run 2).

### B5. Zero-copy check with the GPU copy engine
- 16 × 2 MiB DMA'd into shared USM.
- The CPU checks in place: 0 bad words. The iGPU copy engine copies to device memory and back: 0 bad words.
- Consuming a fresh 2 MiB block takes 354 µs p50; bulk shared → device runs at 19.6–25.3 GB/s.

### B6. Level Zero facts
- iGPU: 16.37 of 31.37 GiB visible (52%). Largest single allocation 4 GiB − 8 KiB: a 3 GiB allocation succeeds and 4 GiB fails.
- NPU: Level Zero 1.12, 16 GiB max allocation.
- `zeInit(0)` shows only the GPU; `zeInitDrivers(GPU|NPU)` shows both.
- **File:** `phase2_level_zero_probe_*.json`

### B7. The control plane in C++
- **Setup:** one thread pinned to a performance core.
- **Result (per layer, µs, p50 / p99):**

  | Model shape | K = 1 | K = 4 | K = 8 | Lookup only, K = 8, p99 |
  |---|---|---|---|---|
  | Qwen1.5-MoE (E 60) | 11.5 / 23.1 | 26.7 / 65.5 | 59.2 / 155.9 | 7.3 |
  | DeepSeek-V2-Lite (E 64) | 13.4 / 27.6 | 40.3 / 77.9 | 70.2 / 148.4 | 6.7 |
  | Qwen3-30B-A3B (E 128) | 49.7 / 92.4 | 84.9 / 170.0 | 156.5 / 320.8 | 16.6 |
  | Gemma-4-26B (E 128) | 66.8 / 113.3 | 126.7 / 228.9 | 219.5 / 435.3 | 16.0 |

- **Router formats on Gemma-4:** int8 router weights bring the GEMV to ≤ 193 µs p99, but change the top-8 set for about 7% of tokens (bf16: about 1%).
- **Meaning:** lookups are tiny (≤ 25 µs p99 everywhere). The router multiplication should run on the iGPU.
- **Re-run from a committed tree (30 Nov):** lookups still ≤ 20.9 µs p99; full-step tails were about 25% higher, attributed to background load.
- **File:** `phase2_control_plane_cpp_*.json`

### B8. RAM bandwidth

| Path | GB/s |
|---|---|
| iGPU copy / read / triad | 86.7 / 84.7 / 85.0 (about 71% of the 119.5 theoretical) |
| CPU, 16 threads, copy / read / triad | 58.8 / 79.2 / 81.1 |
| pinned host → iGPU / iGPU → pinned host | 41.1 / 31.1 |
| ordinary pageable memory → iGPU | 15.4 |

- **File:** `phase2_mem_bandwidth_xpu_*.json`

### B9. Baseline: Ollama with Gemma-4-26B
- Uncapped memory, three greedy 128-token runs.
- Cold load 34 s. **Decode 12.9 / 13.6 / 14.5 tok/s, warm mean 14.0.**
- 100% on the CPU; 0 bytes on the iGPU.
- **File:** `baseline_ollama_gemma4_26b_*.json`

### B10. The I/O ceiling model (MODEL)

From measured traces and measured rounds, assuming IQ2 experts, SSD I/O only and every draft accepted for K > 1:

| Gemma-4, cache | K = 1 serial / overlapped | K = 4 | K = 8 |
|---|---|---|---|
| 0% | 12.0 / 14.0 tok/s | 22.0 / 23.5 | 31.2 / 32.8 |
| 20% | 39.9 / 62.7 | 58.0 / 70.1 | 69.1 / 77.1 |
| 30% | 61.8 / 105.2 | 87.2 / 114.1 | 105.0 / 124.2 |

The K > 1 columns are now known to be optimistic, because they assume α = 1.
- **Files:** `analysis_io_budget_*.json`, `paper/tables/io_budget.md`

---

## Part C. The Antigravity handoff (H1–H3, 30 Nov) and the review fixes (1 Dec)

### H1. GPU compute kernel reads SSD-written shared memory (closes Gate 2 on Windows)
- **Setup:**
  - A small OpenCL kernel is compiled by the system driver into native GPU code and loaded through Level Zero.
  - IoRing DMA reads 16 × 2 MiB from random offsets into shared USM.
  - The kernel verifies every word.
  - A mandatory self-test flips one bit and checks that the kernel reports exactly one bad word.
- **First run:** PASS; 0 bad words (GPU, warm GPU, CPU). DMA 4.85 GB/s. Cold kernel pass 1,052 µs; warm p50 459 µs.
- **Bug found in review:** two Level Zero structure-type IDs were wrong (0x19 and 0x1b instead of 0x1b and 0x1d).
  - Intel's driver ignores the field, so the result stood.
  - But with Level Zero's validation layer switched on, the old program failed and the fixed one passed.
- **Re-run after the fix (clean tree):** PASS; 0 bad words; DMA 3.81 GB/s; cold 1,381 µs; warm p50 687 µs (49.6 GB/s).
- **Meaning:** the cold/warm timings vary a lot between single runs. The claimed "first-touch penalty" (2.29×) is still a hypothesis that needs at least 30 repeated trials.
- **Files:** `phase2_l0_kernel_probe_20261130T125334Z.json`, `phase2_l0_kernel_probe_20261130T224440Z.json`

### H2. NPU draft speed and NPU/iGPU concurrency
- **Setup:** OpenVINO 2026.5 GenAI; `Qwen2.5-Coder-0.5B-Instruct` exported as asymmetric INT4 (349 MB).
- **Result:**

  | Engine | Cold load | Time to first token | Per-token latency p50 | tok/s |
  |---|---|---|---|---|
  | NPU | 8.55 s | 594 ms | 396.8 ms | 2.48 |
  | NPU, turbo, short context | 37.3 s | 436 ms | 391.2 ms | 2.56 |
  | iGPU | 4.92 s | 70 ms | 12.1 ms | 81.7 |
  | CPU | 2.74 s | 52 ms | 9.6 ms | 101.6 |

- **Concurrency:** NPU and iGPU running together keep 100–106% of their solo speed, in one process or two.
- **Review correction:** the logged "K = 4 burst" (1,784 ms on the NPU) included the prompt prefill. A real draft step is K × per-token latency: NPU ≈ 1.6 s, iGPU ≈ 49 ms, CPU ≈ 39 ms at K = 4. The script is fixed for the re-run.
- **Why the NPU result is not final:**
  - OpenVINO's NPU path requires symmetric INT4.
  - 349 MB per token at 397 ms is only 0.88 GB/s, about 100× below RAM speed.
  - Turbo mode and shorter context barely change the per-token time.
  - Together these point to a fixed per-token overhead from the wrong format, not a hardware limit.
- **Files:** `phase0_npu_draft_*.json`

### H3. Linux io_uring (inside WSL2)
- **Setup:** 48 sweep configurations plus 4 miss-round configurations.
- **Result:**
  - 0 errors; peak 5.24 GB/s.
  - io_uring averaged 4.96 GB/s using 0.08–0.22 CPU cores; a thread pool averaged 5.12 GB/s using 0.16–1.68 cores.
  - The run also fixed a real Linux build bug: glibc's `splice()` function collided with the project's C++ `splice` namespace.
- **Caveat:** WSL2 storage is virtualized, so this is a functional test only and is marked "not eligible for paper timing".
- **Review fix:** Linux telemetry now reports the disk that actually holds the test file.
- **File:** `phase2_linux_iouring_functional_wsl2_*.json`

### The 1 December review (morning)
- 10 findings on the Antigravity branch; 9 fixed. The tenth (the paper's plotting scripts do not yet read Linux results) is documented, not fixed.
- Unit tests: 26 pass.
- The branch was merged into main and pushed.

---

## Part D. Stage 1 simulations (1 December 2026, afternoon)

All of these replay the measured Phase-1 routing traces. I/O times are a MODEL: the Phase-2 round fit with IQ2-sized experts. The code is in `profiling/spec_sim.py` and `profiling/stage1_analysis.py`, with 13 new unit tests (39 in total pass).

### D1. Gate 1 with cache size in units of k
- **Question:** is locality really absent on Granite and Qwen, or did "20% of E" hide it?
- **Metric:** lift over uniform = 1 − miss rate ÷ (1 − C/E): the share of misses avoided beyond what cache size alone gives.
- **Result at C = 2k:**

  | Model | LRU hit rate | LRU lift | Static hot-set lift |
  |---|---|---|---|
  | Gemma-4 | 0.63 | 0.58 | 0.12 |
  | Granite | 0.76 | 0.51 | 0.35 |
  | Qwen1.5-MoE | 0.26 | 0.15 | 0.02 |

- **Meaning:** Granite's Gate 1 failure was mostly the "cache smaller than one token" artifact. Qwen's routing is genuinely flat.
- **Proposed restated gate (owner to decide):** LRU lift at C = 2k ≥ 0.40.
- **File:** `stage1_gate_all_*.json`

### D2. Draft confidence on Qwen (MEASURED)
- **Setup:** the Qwen2.5-0.5B draft was re-run to record its confidence (top-1 probability) at every position. It reproduced α = 0.75408 exactly, which confirms the sequences match the trace.
- **Result:** the draft is under-confident. Real acceptance is 0.31 when its confidence is below 0.2, 0.86 at 0.7–0.8, and 0.99 above 0.95 (31% of positions).
- **File:** `phase1_draft_confidence_*.json`

### D3. Speculation with real acceptance (Qwen) and iid acceptance (Gemma, Granite)
- See file 04, section 6b, for the table and the two routing bounds.
- **Headline:** stopping the draft on its own confidence is byte-neutral at worst and cuts modelled time per token by 20–29%. Fixed K = 4 costs up to +36% bytes.
- **Gemma, iid α = 0.754, K = 4:** bytes −8% to +60%, rounds −52% to −56%. With 10 ms per window: 22.3–33.5 ms per token, against 35.1 for K = 1.
- **Files:** `stage1_spec_*.json`

### D4. Causal window truncation
- **Result:** identical to draft-confidence stopping at every threshold tried. Unchanged when 2–5 extra misses are required before truncating.
- **Meaning:** the proposed novel mechanism adds nothing measurable on this trace.

### D5. Prefetch policies at equal capacity
- **Result:**
  - A separate staging ring is beaten by ordinary insertion.
  - Inserting at the cold end of the LRU is within 1% at m = 1 and worse at larger m.
  - No policy keeps traffic at or below plain LRU.
  - Prefetch width m is the knob that matters:

  | Model, 20% cache | m = 1 | m = 2 | m = k |
  |---|---|---|---|
  | Qwen: stalls / traffic | −20% / +2% | −39% / +6% | −68% / +25% |
  | Gemma | −7% / +4% | −13% / +10% | −38% / +71% |

- **File:** `stage1_staging_*.json`

### D6. GPU first-touch, 30 repeated trials (MEASURED)
- **Setup:** each trial:
  1. DMAs 32 MiB into a freshly allocated shared buffer and reads it on the GPU;
  2. DMAs new data into the same buffer and reads it again;
  3. does warm re-reads.
- **Result (p50, all PASS, 0 bad words):** fresh buffer 1,046 µs; reused buffer 670 µs; warm 582 µs.
- **Meaning:** the first-touch penalty (about 1.8×) belongs to new allocations. The runtime must allocate its buffers once and recycle them.
- **File:** `phase2_l0_kernel_probe_trials30_*.json`

