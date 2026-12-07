# SPLICE Background Primer: The Concepts You Need

*Source pack for NotebookLM, file 2 of 10. This document explains the ideas the rest of the pack assumes. It contains no new results.*

## 1. How a language model generates text

A large language model (LLM) produces text one token at a time. A token is a word piece, about three quarters of an English word on average.

- **Prefill** reads the whole prompt at once. It is compute-heavy and fast per token.
- **Decode** produces each new token, one after another. Every decode step must read most of the model's weights from memory. On a laptop, decode speed is therefore usually limited by **memory bandwidth**, not by arithmetic.

**A rule of thumb:** decode tokens per second ≈ memory bandwidth ÷ bytes of weights read per token.

## 2. Mixture-of-Experts (MoE) models

A transformer layer has two main parts: attention, and a feed-forward network (FFN). An MoE layer replaces the single FFN with many smaller FFNs called **experts**, plus a small **router** (also called a gate).

- For each token, the router scores every expert and picks the **top-k**.
- Only those k experts run for that token. Their outputs are combined using the router's scores as weights.
- Some MoE models also have a **shared expert** that every token uses, or a dense FFN that runs alongside the experts.

The three main models profiled in SPLICE:

| Model | Layers | Experts per layer (E) | Experts per token (k) | k/E | Notes |
|---|---|---|---|---|---|
| Gemma-4-26B-A4B | 30 | 128 | 8 | 6.25% | instruction-tuned; dense MLP runs in parallel with the MoE; 18 GB at 4-bit (Q4_K_M) |
| Qwen1.5-MoE-A2.7B | 24 | 60 | 4 | 6.7% | plus one shared expert; 14.3B total parameters, 2.7B active; 28.6 GB in BF16 |
| Granite-3.1-1B-A400M | 24 | 32 | 8 | 25% | small base model; used as a contrast case |

**Why MoE suits SSD streaming:** a token needs only k of E experts per layer, so most expert weights are idle for any given token. Those idle experts can wait on the SSD. A dense model has no such idle weights; every token reads every weight.

**Routing locality** is the property SPLICE's cache depends on. If some experts are chosen far more often than others, keeping those in RAM avoids most SSD reads. Locality is measured with:

- **Zipf exponent s:** expert popularity follows popularity ∝ rank^(−s). Large s (above 1) means a few experts dominate. Small s (near 0) means nearly uniform use.
- **Normalized entropy:** 1.0 means perfectly uniform use; lower values mean more concentrated use.
- **Cache hit rate:** the share of expert requests served from RAM under a given cache policy and size.

## 3. Speculative decoding

Speculative decoding speeds up decode without changing the output.

1. A small, fast **draft model** guesses the next few tokens (call the window size K).
2. The large **target model** checks all K positions in one batched pass, which costs about the same memory traffic as one normal step.
3. The target keeps the longest correct prefix of the guesses, plus one token of its own.

The **acceptance rate α** is the probability that a draft token matches what the target would have produced. With greedy (deterministic) verification, the output is bit-identical to running the target alone. Speculation changes only the speed.

**Why it matters for SPLICE:** during the verify pass, the runtime knows all K tokens' expert choices for a layer at once. If several tokens need the same expert, it is fetched once (**deduplication** or **coalescing**). All misses for the layer can then go to the SSD in one batch instead of K separate waits.

## 4. The AI-PC system-on-chip

An "AI PC" chip puts several engines on one die:

- **CPU cores**: general-purpose. Good for control logic and for small, latency-critical work.
- **Integrated GPU (iGPU)**: many parallel lanes, good for the matrix-vector products in decode.
- **NPU (neural processing unit)**: a low-power accelerator for neural networks. It works best on fixed-shape, compiled graphs and is weak at token-by-token generation with changing shapes.
- **Unified memory**: all three engines read and write the same LPDDR5X RAM. Total bandwidth is shared, so if the CPU uses 35 GB/s for drafting, that bandwidth is not available to the GPU.

On Windows, the GPU driver lets the iGPU use only about half of system RAM (16.4 GiB of 31.4 GiB here). A single GPU allocation is capped at 4 GiB.

## 5. Storage concepts

- **NVMe SSD**: flash storage on the PCIe bus. Speed depends on block size and on how many requests are outstanding at once.
- **Queue depth (QD)**: the number of read requests in flight at the same time. One request at a time (QD 1) leaves the SSD idle between requests. At QD 2–4 and above, this SSD saturates at about 5.2 GB/s.
- **Direct I/O**: reads that bypass the operating system's file cache and go straight into the program's buffer. They require 4 KiB-aligned offsets, sizes and buffers.
- **DMA (direct memory access)**: the SSD controller writes data into RAM itself, with no CPU copy.
- **Asynchronous I/O interfaces**: these let a program submit many reads at once and collect completions later. Linux has **io_uring**. Windows has **IoRing** (a close analogue) and the older **IOCP** (I/O completion ports).
- **Tail latency**: occasional slow requests. The p99 latency is the time below which 99% of requests finish. On this DRAM-less SSD, single reads sometimes stall for 33–148 ms.
- **DRAM-less SSD**: the SSD has no RAM cache of its own and borrows a little host memory (HMB). It is cheaper, and more prone to stalls.

## 6. Memory sharing between engines

- **Level Zero** is Intel's low-level GPU and NPU programming interface.
- **USM (Unified Shared Memory)** is a Level Zero allocation the CPU and GPU can both address. `zeMemAllocShared` creates one.
- **Zero-copy** means the SSD's DMA writes into a USM buffer and the GPU reads that same buffer. There is no `memcpy` and no second copy of the weights.
- The alternative, staging through ordinary "pageable" memory, measured only 15.4 GB/s into the iGPU and doubles RAM traffic.

## 7. Quantization (number precision)

Model weights can be stored with fewer bits per number:

- **BF16**: 16 bits; full quality.
- **INT4 / Q4_K**: about 4–4.5 bits per weight; small quality loss. This is the common laptop format.
- **INT3 / IQ3**: about 3–3.5 bits.
- **INT2 / IQ2_XXS**: about 2–2.5 bits; noticeably lossy unless done very carefully.
- **Symmetric vs asymmetric INT4**: asymmetric adds a per-group offset (a "zero point"). The OpenVINO NPU path requires symmetric INT4, which matters for the NPU result in this project.

Fewer bits mean fewer bytes to read from the SSD, but lower quality. SPLICE's rule is that each expert's precision must be **fixed in advance**, not change with cache state, so outputs stay reproducible.

## 8. Cache policies

- **Static hot set**: pick the most popular experts from a calibration run and keep them in RAM permanently.
- **LRU (least recently used)**: when space is needed, evict the expert unused for the longest time. It adapts online.
- **LFU (least frequently used)**: evict the expert used least often.
- **Belady OPT**: the theoretical best policy, which evicts the expert needed furthest in the future. It needs knowledge of the future, so it serves only as an upper bound.
- **Prefetch**: fetch an expert *before* it is requested, based on a prediction.
  - **Precision** is the share of prefetched experts that are actually used.
  - **Recall** is the share of needed experts that were predicted.

## 9. Predicting the next layer's experts

The router at layer l+1 needs the hidden state produced by layer l, so exact routing is known only when the computation reaches that layer. Prefetching needs a *prediction* made earlier:

- **Markov table**: from calibration data, record how often expert j at layer l+1 follows expert i at layer l.
- **Router lookahead**: apply layer l+1's own router weights to layer l's hidden state. The residual stream changes slowly between layers, so this is a good guess. It needs no training, because it reuses the model's own weights.
- **Popularity prior**: always guess the globally most popular experts.

## 10. The control plane

The **control plane** is the CPU-side bookkeeping for each layer. It finds the top-k experts per token, deduplicates them across tokens, checks the cache, and issues SSD reads for misses. SPLICE's budget for this is **0.2 ms per layer**. With 30 layers that is 6 ms per token, a meaningful share of a 30–70 ms token.

## 11. Measuring quality

- **Perplexity (PPL)**: how surprised the model is by real text; lower is better. A change in perplexity shows quality loss but does not directly measure task success.
- **GSM8K exact match**: grade-school maths word problems, scored correct or incorrect.
- **HumanEval pass@1**: Python coding problems; the generated code must pass unit tests.
- **WikiText-2**: Wikipedia text used for perplexity.
- **Greedy agreement**: the share of positions where two model variants pick the same next token.
