# SPLICE Project Overview: The Whole Story in One Document

*Source pack for NotebookLM, file 1 of 10. Status as of 1 December 2026, updated after that afternoon's Stage 1 simulations.*

## How to read the evidence labels

Every claim in this pack carries one of five labels. Keep them apart when you explain the project.

- **MEASURED**: a number from a real run on the test laptop, stored as a JSON file in the repository's `results/raw/` folder.
- **MODEL**: a number calculated from measured inputs with a stated formula. It is a projection, not a measurement.
- **ESTIMATE**: a rough figure from reasoning, with weaker grounding than a model.
- **PROPOSED**: a design idea that has not been built or tested yet.
- **NOT DONE**: an experiment that is planned but has not been run.

## 1. What SPLICE is

SPLICE stands for **Speculative Prefetching and Lock-free Interconnect for Coalesced Experts**. It is a research project to build an inference runtime that runs large **Mixture-of-Experts (MoE)** language models on an ordinary AI laptop, even when the model is too large for the laptop's memory.

The idea in one sentence: keep the small, always-used parts of the model in RAM, keep most of the "expert" weights on the SSD, and stream each expert from the SSD straight into memory the integrated GPU can read, at the moment it is needed, without copying it.

The project has two tracks that must stay consistent:

- **Track A, engineering**: an open-source code repository with benchmarks, profiling tools and, later, the runtime itself.
- **Track B, research paper**: every claim in the paper must come from a JSON result file in the repository.

## 2. The hardware

All measurements come from one laptop, an ASUS Zenbook Duo UX8406CA:

- **CPU**: Intel Core Ultra 9 285H (Arrow Lake-H), 16 cores (6 performance, 8 efficiency, 2 low-power efficiency).
- **iGPU**: Intel Arc 140T integrated graphics.
- **NPU**: Intel AI Boost neural processing unit, about 13 TOPS class.
- **RAM**: 32 GB LPDDR5X-7467, *shared* by the CPU, iGPU and NPU. Theoretical bandwidth is 119.5 GB/s; measured is about 81–87 GB/s.
- **SSD**: WD PC SN740 2 TB, PCIe 4.0 x4, DRAM-less (it borrows host memory for its mapping tables). Measured peak read speed is 5.2 GB/s.
- **OS**: Windows 11 Home (build 26300). Linux was tested only inside WSL2, a virtual machine.

The key property of this machine class, often called an "AI PC", is **unified memory**. The CPU, GPU and NPU all read the same physical RAM. A discrete-GPU desktop has to copy data over PCIe from system RAM to video RAM. On this laptop, data the SSD writes into RAM can be read by the GPU in place.

## 3. The problem SPLICE attacks

MoE models are large in total but cheap per token. Gemma-4-26B-A4B, the main test model, stores about 26 billion parameters, but each token uses only about 4 billion of them. Each layer has 128 "experts" (small feed-forward networks), and a learned router picks 8 of them for each token.

If the whole model fits in RAM, existing tools such as Ollama and llama.cpp already work well. Ollama runs Gemma-4-26B at about **14 tokens per second** on this laptop's CPU (MEASURED). SPLICE only matters in two situations:

1. The model does not fit in RAM at all (for example 60–120 GB MoE models on a 32 GB laptop).
2. The user wants to give the model only part of the RAM (for example 4–8 GB) and keep the rest for other work.

In both cases most experts live on the SSD, so the speed limit becomes **how many expert bytes must be read from the SSD per token, and how many separate waits the reads cause**.

## 4. The original design (version 1)

The original specification (`docs/ARCHITECTURE_HANDOFF.md`) proposed four pillars.

1. **Native MoE sparsity.** Use the model's own routing; do not retrain it.
2. **NPU-drafted multi-token coalescing.** A small draft model on the NPU guesses the next 4–5 tokens. The runtime then works out which experts all of those tokens need, removes duplicates, and fetches them in one batched read.
3. **Zero-copy shared memory.** The SSD writes experts directly into Intel Level Zero "Unified Shared Memory" (USM), which the iGPU reads without a copy.
4. **Tiered precision with 4 KiB-aligned blobs.** Hot experts in RAM at 4-bit (INT4), cold experts on the SSD at 2-bit (INT2), each stored as one contiguous, sector-aligned block.

It also set five rules ("invariants"): no weight copies, no retraining, NPU speculation with K = 4–5, a CPU control plane under 0.2 ms per layer, and no quality-reducing shortcuts such as dropping experts.

## 5. What happened, in order

| Date | Event |
|---|---|
| 26–27 Nov 2026 | Overnight session. Repository created. Gemma-4-26B profiled (the named Qwen model could not be downloaded over slow Wi-Fi). SSD, zero-copy and control-plane benchmarks run on Windows. Zero-copy passes. |
| 30 Nov 2026 | Granite-3.1-1B profiled. Repository pushed to GitHub. A second AI agent (Antigravity) ran the GPU compute-kernel test (H1), the NPU draft-speed test (H2) and Linux io_uring in WSL2 (H3), plus an adversarial review. |
| 30 Nov 2026, evening | Qwen1.5-MoE, the model the specification names, profiled. Draft acceptance measured for the first time (α = 0.754). Design version 2 written. The owner changed invariant 3 to adaptive K. |
| 1 Dec 2026 | Antigravity's branch reviewed (10 findings), fixed, merged and pushed. |
| 1 Dec 2026, afternoon | Stage 1 simulations: speculation with real draft acceptance, prefetch policies, Gate 1 in units of k, and 30 repeated GPU first-touch trials. Two proposed mechanisms (the staging ring and causal truncation) did not help; letting the draft stop on its own confidence and prefetching only the top 1–2 guesses did. |

## 6. What the measurements say, in short

**What passes (all MEASURED):**
- The SSD reads at 5.2 GB/s into iGPU-visible shared memory, the same speed as into ordinary memory, so zero-copy costs nothing.
- An iGPU compute kernel reads the SSD-written data correctly with no copy (0 corrupted words), and a deliberate one-bit corruption is caught.
- The CPU bookkeeping per layer (top-k selection, deduplication, cache lookup) takes at most 25 µs at the 99th percentile, against a 200 µs budget.
- The iGPU runs Gemma-4's layers 6.5× faster than the 16-thread CPU, with 99.93% identical routing decisions.
- "Router lookahead", which applies the next layer's own router early, predicts 64–89% of the next layer's experts on every model, with no training.
- On Gemma-4, an online LRU cache holding 20% of experts serves 78% of requests.

**What fails or disappoints:**
- The assumption that "a few experts are hot" holds on only one of three models. Granite and Qwen1.5-MoE route almost uniformly, so caching helps them little. Gate 1 fails on the model the specification names.
- A fixed "hot set" chosen in advance fails when the topic changes: 31% hit rate against LRU's 78%.
- Naively prefetching predicted experts into the cache raises SSD traffic by 71% because wrong guesses push out useful experts.
- Speculative coalescing at the measured acceptance rate (α = 0.754) reads 26–31% *more* bytes per accepted token. It does cut the number of separate SSD waits by 62%.
- The NPU drafter, as exported, is about 40× slower than the CPU (397 ms per token). The export format was wrong for the NPU, so this is unresolved rather than final.
- 2-bit cold experts damage quality: +32% perplexity on code (naive quantization preview). 3-bit costs +6%.
- No end-to-end runtime exists yet, so there is no measured tokens-per-second result for SPLICE itself.
- Two mechanisms proposed in design v2 failed in simulation (Stage 1):
  - the prefetch staging ring did not reduce traffic;
  - causal window truncation gave nothing beyond letting the draft stop on its own confidence.

**What Stage 1 found that works (MODEL, simulated on real traces):**
- Letting the drafter stop when its confidence drops makes speculation byte-neutral at worst. It cuts modelled time per token by 20–29% on Qwen with real drafts.
- Prefetching only the top 1–2 router-lookahead guesses gives most of the stall reduction for little extra traffic (Qwen: −39% stalls for +6% traffic).

## 7. The revised design (version 2)

Design v2 keeps the zero-copy streaming core and changes the policies:

- Replace the static hot set with a **dynamic cache** sized in units of k (experts per token).
- ~~Add a separate prefetch staging ring~~. It was dropped after Stage 1; prefetch only the top 1–2 guesses instead.
- Use **router lookahead** as the predictor, running on the iGPU.
- Make the speculation window **adaptive (K from 1 to 5)**. Stage 1 showed that the best controller is simply the drafter stopping when its confidence drops. **Causal window truncation** was simulated and gave no further gain.
- **Place the drafter by measurement** on the NPU, CPU or iGPU.
- Use **3-bit instead of 2-bit** for cold experts.

## 8. Where the project stands

- **Hardware foundation**: proven.
- **Original policy bets**: partly falsified, and the falsifications are themselves publishable.
- **Revised design**: consistent with the data, but not built or tested end to end.
- **Publication**: a workshop or measurement paper is close. A full systems paper needs the runtime, a baseline comparison under the same memory limit, a model larger than RAM, task accuracy and energy numbers.

**The deciding experiment** (NOT DONE): build a minimal runtime (SSD streaming, LRU cache and router lookahead, one token at a time). Then compare it with llama.cpp on Gemma-4 with expert memory capped at 20–30%.

The stopping rule: if SPLICE is not at least about 1.5× faster at the same memory cap, write the measurement paper and stop.

## 9. Map of this source pack

| File | Contents |
|---|---|
| 01 Project overview | this document |
| 02 Background primer | MoE, speculative decoding, AI-PC hardware, storage and memory concepts |
| 03 Architecture and design decisions | every component and every major choice, with the reason and the evidence |
| 04 Efficiency mathematics | the formulas behind every speed and byte argument, with worked examples |
| 05 Experiments and findings | every experiment run so far: setup, numbers, interpretation |
| 06 Negative results and limitations | what failed, what is uncertain, what was corrected |
| 07 Open experiments and roadmap | what is not done yet, with hypotheses, success and stop criteria |
| 08 Related work and novelty | prior systems and what is genuinely new here |
| 09 Glossary and number sheet | terms and the key numbers in one place |
| 00 Read me first | how to use this pack in NotebookLM |
