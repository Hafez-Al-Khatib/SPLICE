# SPLICE Glossary and Key-Number Sheet

*Source pack for NotebookLM, file 9 of 10. Quick definitions, plus the numbers that matter most, each with its evidence label.*

## Part 1. Glossary

| Term | Meaning in this project |
|---|---|
| **α (alpha), acceptance rate** | probability that a draft token matches what the target model would produce; measured 0.754 (teacher-forced, Qwen2.5-0.5B → Qwen1.5-MoE) |
| **Adaptive K** | choosing the speculation window size from 1 to 5 each step, from measured acceptance and predicted misses; adopted 2026-11-30 |
| **AI PC** | a laptop chip with CPU, integrated GPU and NPU sharing one pool of RAM |
| **Antigravity** | a second AI coding agent that ran the H1–H3 hardware tasks and an adversarial review |
| **Belady OPT** | the ideal cache policy that evicts the item needed furthest in the future; an upper bound only |
| **C/k** | cache slots per layer divided by experts per token; the fair way to compare cache sizes across models |
| **Causal window truncation** | proposed mechanism: drop low-confidence trailing draft positions before paying for their SSD reads; exact, because attention is causal |
| **Coalescing / deduplication** | reading an expert once when several tokens in the window need it |
| **Control plane** | the CPU bookkeeping per layer: top-k, dedup, cache lookup, I/O submission; budget 0.2 ms per layer |
| **DMA** | direct memory access: the SSD writes into RAM without the CPU copying |
| **Direct I/O** | reads that bypass the OS file cache; need 4 KiB alignment |
| **DRAM-less SSD** | an SSD without its own RAM cache; cheaper and more prone to stalls (the SN740 is one) |
| **Drafter / draft model** | the small model that guesses tokens for speculative decoding |
| **E** | number of experts per MoE layer |
| **Expert** | one of the small feed-forward networks inside an MoE layer |
| **Gate 1 / 2 / 3** | the project's stop-and-verify checkpoints: profiling, micro-benchmarks, prototype |
| **GGUF** | the model file format used by llama.cpp and Ollama |
| **H1, H2, H3** | the handoff tasks: GPU compute-kernel zero-copy, NPU draft speed, Linux io_uring |
| **Hit rate** | share of expert requests served from the RAM cache |
| **iGPU** | integrated GPU; here the Intel Arc 140T |
| **Invariants** | the five project rules: zero-copy, native sparsity, adaptive speculative coalescing, control-plane budget, deterministic quality |
| **IoRing / io_uring / IOCP** | asynchronous I/O interfaces: Windows (new), Linux, and Windows (older) |
| **IQ2_XXS, IQ3, Q4_K, Q8_0** | llama.cpp quantization formats of about 2, 3, 4.5 and 8.5 bits per weight |
| **k** | number of experts chosen per token per layer |
| **K** | number of token positions verified per speculation window (current token plus K − 1 drafts) |
| **Level Zero** | Intel's low-level GPU and NPU programming interface |
| **LRU / LFU** | least-recently-used and least-frequently-used cache eviction |
| **Markov table** | calibrated statistics of which expert at layer l+1 follows which at layer l |
| **MoE** | Mixture-of-Experts model |
| **N(α, K)** | expected tokens gained per window = (1 − α^K) ÷ (1 − α) |
| **NPU** | neural processing unit; here Intel AI Boost, about 13 TOPS |
| **Prefetch pollution** | wrong prefetches evicting useful cached experts |
| **Queue depth (QD)** | number of SSD requests in flight at once |
| **R_dedup** | unique experts ÷ total expert requests across a window; lower means more sharing |
| **Round** | one batched SSD read for all missing experts of a layer; the compute waits for it |
| **Router / gate** | the small layer that scores experts and picks the top-k |
| **Router lookahead** | applying layer l+1's router to layer l's hidden state to predict layer l+1's experts; needs no training |
| **Staging ring** | a proposed fixed-size FIFO buffer for prefetched experts; rejected after simulation (1 Dec 2026) |
| **Prefetch width m** | how many of the ranked router-lookahead guesses are fetched; the knob that trades stalls for traffic |
| **Draft-confidence stopping** | the drafter stops proposing when the product of its token probabilities falls below θ; the adaptive-K rule chosen in Stage 1 |
| **Teacher-forced agreement** | comparing draft and target predictions along the target's own text; a proxy for real acceptance |
| **Tier 0 / 1 / 2** | always-resident weights / RAM cache of experts / SSD store of all experts |
| **τ (tau)** | proposed admission threshold on router probability for prefetching |
| **USM** | Unified Shared Memory: memory the CPU and GPU can both address |
| **Zero-copy** | the GPU reads the exact buffer the SSD wrote, with no intermediate copy |
| **Zipf exponent s** | steepness of expert popularity; above 1 means a few experts dominate, near 0 means uniform |

## Part 2. Key numbers

### Hardware (MEASURED)

| Quantity | Value |
|---|---|
| SSD peak read | 5.235 GB/s (rated 5.15) |
| SSD at queue depth 1, 2 MiB | 2.60 GB/s, 0.78 ms |
| SSD read-round cost | 0.41 ms + M × B ÷ 5.17 GB/s (global fit); 0.33 ms + 0.43 ms per 2.23 MB expert (packed fit) |
| SSD tail stalls | 33–148 ms; one 740 ms spike |
| SSD temperature under load | 54 → 77 °C |
| RAM bandwidth, iGPU read / iGPU triad / CPU triad | 84.7 / 85.0 / 81.1 GB/s (theoretical 119.5) |
| Pageable memory → iGPU | 15.4 GB/s |
| iGPU memory budget on Windows | 16.37 of 31.37 GiB (52%) |
| Largest single GPU allocation | 4 GiB − 8 KiB |
| iGPU vs CPU on Gemma-4 layers | 6.5× faster; 99.93% identical routing |
| Control-plane lookup p99 | ≤ 25 µs per layer (budget 200) |
| Ollama Gemma-4-26B decode | 14.0 tok/s, all on the CPU |

### Gemma-4-26B-A4B (MEASURED)

| Quantity | Value |
|---|---|
| Shape | 30 layers, 128 experts, top-8 |
| Tier 0 / routed experts | 1.65 GB / 15.13 GB |
| Expert bytes per token, as shipped | 1.04 GB |
| Expert size as shipped / IQ2 | 4.34 MB / 1.54 MB |
| Reconstruction vs Ollama | 98.96% agreement, 0.0106 nats |
| Static hot set / LRU / LFU / optimum at 20% | 0.314 / 0.776 / 0.664 / 0.882 |
| Zipf s (mix / within GSM8K / within HumanEval) | 1.62 / 1.74 / 1.90 |
| Router lookahead recall d = 1, 2, 3 | 0.639, 0.533, 0.448 |
| Markov recall d = 1 | 0.300 |
| Demand misses per token at 20%: LRU / + Markov / + router | 53.7 / 61.4 / 33.4 |
| Total fetches per token with router prefetch | 91.8 (+71%) |
| R_dedup at K = 4 | 0.597 (22% beyond chance) |
| K = 4 at 20% cache, α = 1: bytes / rounds | −11% / −67% |
| INT2 / INT3 cold-expert perplexity change (GSM8K, HumanEval) | +9%, +32% / +2%, +6% |

### Other models (MEASURED)

| Quantity | Granite-3.1-1B | Qwen1.5-MoE |
|---|---|---|
| Shape | 24 × 32, top-8 | 24 × 60, top-4 + shared |
| Zipf s / normalized entropy | 0.71 / 0.945 | 0.22 / 0.994 |
| LRU at 20% | 0.355 | 0.349 |
| C/k at 20% | 0.75 | 3.0 |
| Router / Markov recall | 0.888 / 0.619 | 0.763 / 0.400 |
| R_dedup at K = 4 (uniform) | 0.540 (0.684) | 0.816 (0.904) |
| Router prefetch: demand misses / total traffic | −46% / +50% | −68% / +25% |
| Gate 1 | fails (caching) | fails (caching) |

### Speculation (MEASURED α; break-evens are MODEL)

| Quantity | Value |
|---|---|
| α (Qwen2.5-0.5B → Qwen1.5-MoE) | 0.754 |
| Tokens per 4-position window (3 drafts) | 2.75 (iid model) to about 2.85 (estimate allowing for measured clustering) |
| Bytes per accepted token at α = 0.754, K = 4 | +26 to +31% |
| Rounds per accepted token at α = 0.754, K = 4 | −62% |
| Byte break-even α (Gemma, Qwen / Granite) | 0.93 / 0.69 |
| I/O-time break-even α (Gemma) | ≈ 0.82 |
| Round break-even α | ≈ 0.23 |

### Stage 1 (1 Dec 2026; MODEL unless noted)

| Quantity | Value |
|---|---|
| LRU lift over uniform at C = 2k (Gemma / Granite / Qwen) | 0.58 / 0.51 / 0.15 |
| Qwen fixed K = 4, bytes per accepted token (optimistic / pessimistic routing) | −3% / +36% |
| Qwen draft-confidence stopping θ = 0.6: bytes, rounds, I/O time | −1% to −6%, −45%, −12% to −17% |
| Qwen modelled time per token with 10 ms per window: K = 1 vs confidence stopping | 46.3 vs 33.1–37.2 ms |
| Causal truncation vs confidence stopping | identical |
| Qwen prefetch top-2: stalls / traffic | −39% / +6% |
| Gemma prefetch top-2 / top-8: stalls, traffic | −13%, +10% / −38%, +71% |
| GPU first read: fresh / reused / warm buffer, p50, n = 30 (MEASURED) | 1,046 / 670 / 582 µs |
| Draft acceptance when its confidence is below 0.2 / above 0.95 (MEASURED) | 0.31 / 0.99 |

### Drafters, 0.5B INT4 (MEASURED)

| Engine | ms per token | tok/s |
|---|---|---|
| NPU (asymmetric INT4, not final) | 396.8 | 2.48 |
| iGPU | 12.1 | 81.7 |
| CPU | 9.6 | 101.6 |
| NPU + iGPU together | each keeps 100–106% of its solo speed | |

### Models and projections (not measurements)

| Quantity | Value |
|---|---|
| Gemma-4 RAM roofline | about 31 tok/s (as shipped) to 42 tok/s (IQ2 experts) |
| Gemma-4 SSD ceiling, 20% cache, K = 1, IQ2 | 39.9 tok/s serial, 62.7 overlapped |
| Combined SSD + RAM envelope, IQ2, 20% cache (derived in file 04) | about 20–40 tok/s, before compute inefficiency |
| Drafter must be faster than | about 30 ms per token to hide inside a Gemma K = 4 window |
| Stopping rule for the systems paper | at least about 1.5× faster than llama.cpp at the same memory cap |
