# SPLICE Open Experiments and Roadmap

*Source pack for NotebookLM, file 7 of 10. Everything here is NOT DONE. Each experiment states the question, the method, what result would count as success, what a failure would change, and who can run it.*

**"Who"** is one of:
- **Claude alone**: an AI coding agent on the laptop, with no new system installs.
- **Owner**: needs the project owner to act, for example to approve an install, reboot into Linux or make a decision.
- **Download**: needs a large model download over the slow Wi-Fi link, measured at 0.01–1.4 MB/s.

## 1. The strategy in one paragraph

The hardware foundation works. The original policy ideas partly failed, and the revised design has not been tested end to end. The plan has three stages:

1. **Firm up the measurement story with cheap simulations.** This makes a workshop paper possible.
2. **Settle the NPU question.**
3. **Build the smallest runtime that can answer the only question that matters for a systems paper:** is SPLICE faster than llama.cpp at the same memory budget?

**Stopping rule:** if the minimal runtime is not at least about 1.5× faster than llama.cpp at the same memory cap and quality, publish the measurement paper and stop.

## 2. Stage 1: cheap, high-value simulations (Claude alone, Python, no new hardware)

### O1. An acceptance-aware speculation simulator: DONE 1 Dec 2026 (fixed K up to +36% bytes; confidence stopping byte-neutral, −20 to −29% time)
- **Question:** what do bytes, rounds and I/O time per *accepted* token look like when draft acceptance is real rather than perfect?
- **Method:** feed the measured per-window acceptance runs (already computed on Qwen) into the K × cache simulator, and report per-accepted-token metrics for K from 1 to 5.
- **Success:** the simulator reproduces the hand calculations (+26–31% bytes and −62% rounds at α = 0.754) and gives the inputs the adaptive-K controller needs.
- **Effect on the design:** it supplies the numbers for adaptive K and replaces every α = 1 row in the Phase-1 summaries.

### O2. Prefetch staging ring with an admission threshold: DONE 1 Dec 2026, FAILED; prefetch width is the knob instead
- **Question:** can router-lookahead prefetch keep its stall reduction without the extra traffic?
- **Method:** add a fixed-size FIFO staging ring and a probability threshold τ to the cache simulator, then sweep the ring size and τ on Gemma, Granite and Qwen.
- **Success:** demand misses fall by at least 30% (Gemma; the naive version gives −38%) while total SSD traffic stays at or below plain LRU's.
- **If it fails:** prefetch stays out of the default runtime, and lookahead is used only to order reads within a round.

### O3. Causal window truncation: DONE 1 Dec 2026, no gain over draft-confidence stopping
- **Question:** can dropping low-confidence trailing draft positions before their reads are issued recover the byte losses of speculation, while keeping output exact?
- **Method:**
  - Re-run the Qwen draft pass to record each position's draft confidence. This runs on the CPU and takes about 20 minutes.
  - In simulation, drop trailing positions at the first layer where they would need non-resident experts and their confidence is below a threshold.
  - Count the bytes saved against the tokens lost.
- **Success:** byte break-even α falls well below 0.93, for example under 0.8, with rounds still reduced.
- **Why it matters:** this is the most novel mechanism in the design. A positive result would be a headline contribution.

### O4. Restate Gate 1 in units of k: DONE 1 Dec 2026 (lift at 2k: Gemma 0.58, Granite 0.51, Qwen 0.15); owner picks the threshold
- **Method:** re-score all models with cache capacity measured in multiples of k (C/k = 1, 2, 3, 4), alongside the original "% of E" criterion. Nothing is reported selectively.
- **Why:** "20% of E" compares a too-small cache on Granite (0.75k) with a roomy one on Gemma (3.25k).

### O5. Fix the latent bugs: DONE 1 Dec 2026 (the Belady sequence-boundary item needed no change)
- `bench_control_plane` assumes at most 128 experts and k ≤ 32. Size its arrays from E and k, and handle hidden sizes that are not a multiple of the vector width.
- The Belady simulation should respect sequence boundaries.
- The plotting scripts should select result files by timestamp, not by file-name order, and should read Linux results.

### O6. Repeat the cold vs warm GPU-read measurement: DONE 1 Dec 2026 (fresh 1,046 / reused 670 / warm 582 µs)
- **Method:** at least 30 trials, each with a fresh buffer for the cold case.
- **Why:** single runs gave 1,052 and 1,381 µs. The "first-touch penalty" cannot be quoted until it is measured properly.

### O6b. NEW: how rejected draft tokens route (Claude alone, CPU, about 20–30 minutes for Qwen)
- **Why:** speculation's byte cost lies somewhere between −3% and +36%, depending on this one unknown.
- **Method:** for each position where the draft is wrong, run one target decode step on the draft token with the true prefix, and record its experts.

## 3. Stage 2: settle the drafter question

### O7. NPU re-run with symmetric INT4 (Claude alone, if the existing OpenVINO environment can export or download a symmetric model; otherwise an owner-approved package install)
- **Question:** is the NPU's 397 ms per token a hardware limit or a wrong export format?
- **Method:**
  - Export the 0.5B draft with symmetric INT4 (`--weight-format int4 --sym`).
  - Re-measure per-token latency on the NPU, CPU and iGPU with the corrected script, including concurrency with the iGPU.
- **Success:** the NPU reaches about 30 ms per token or faster. It would then qualify as a drafter at Gemma-like I/O times without stealing RAM bandwidth.
- **If it fails:** the NPU is dropped from the critical path and the paper reports the measurement as an AI-PC finding. The drafter goes to the CPU, and its RAM bandwidth cost is recorded.

### O8. Real acceptance in a draft-and-verify loop
- **Question:** does teacher-forced agreement (α = 0.754) match acceptance in a real speculative loop? Is there a better drafter for Gemma-4?
- **Method:** run actual speculative decoding with greedy verification. Also try Gemma-4's official "assistant" drafter, which reads the target's KV cache.
- **Who:** Claude alone (CPU or iGPU).

## 4. Stage 3: the minimal runtime and the deciding experiment

### O9. Phase 3 minimal runtime at K = 1 (Claude alone; large)
- **Components, in order** (each one is an ablation row):
  1. **Packer:** writes 4 KiB-aligned expert blobs and an index (for Gemma-4 from the local GGUF file).
  2. **I/O engine:** IoRing, with queue depth set from the miss count.
  3. **Tier-1 cache:** per-layer LRU over several USM arenas of at most 4 GiB each.
  4. **iGPU kernels:** expert FFN and attention. The most likely route is OpenCL C compiled by the driver and loaded through Level Zero, which already works (H1). SYCL would need the oneAPI install, which requires owner approval.
  5. **Router lookahead:** on the iGPU, with the staging ring if O2 succeeds.
- **Measures:** tokens per second, p50/p95/p99 token latency, peak memory, SSD bytes per token, rounds per token, temperature.

### O10. The deciding experiment: SPLICE vs llama.cpp at the same memory cap
- **Setup:** Gemma-4-26B with expert memory capped at 20–30%, through a Windows Job Object memory limit. Same model file and same quality.
- **Baselines:** llama.cpp with memory-mapped offload (CPU, plus SYCL or Vulkan builds where they run), and llama.cpp's CPU-MoE offload option. This needs a llama.cpp download, which needs owner approval.
- **Success:** at least about 1.5× faster than the best baseline at equal memory and equal output.
- **If it fails:** stop systems work and publish the measurement paper.

### O11. Add adaptive K, then causal truncation, then the drafter placement (only if O10 succeeds)
- Each is one more ablation row.

## 5. Stage 4: what a full systems paper additionally needs

| Item | Who | Notes |
|---|---|---|
| A model larger than RAM (for example a 60–120 GB MoE) | Download (very slow link); possibly owner | the strongest answer to "why not just use RAM" |
| DeepSeek-V2-Lite profiling (fourth model) | Download (about 31 GB, about 5.5 hours at recent speeds), then Claude alone | widens the locality study |
| Task accuracy with real IQ2 and IQ3 formats (GSM8K exact match, HumanEval pass@1) | Claude alone for GSM8K; HumanEval runs generated code, so it needs a sandbox | replaces the perplexity-only preview |
| Energy: watts and joules per token, including on battery | Claude alone if Windows power counters suffice | answers the published "SSD offloading is energy-inefficient" critique |
| Bare-metal Linux numbers (io_uring, dma-buf) | Owner (boot into Ubuntu 24.04) | the charter's preferred platform |
| Baselines: KTransformers, HOBBIT and FlashMoE where portable | Claude alone, plus downloads | reviewers will expect them |
| Second testbed or second SSD | Owner | generality |

## 6. Decisions waiting for the owner

1. **License.** Apache-2.0 has been proposed on a separate branch. The repository is public and currently has no license.
2. **Cold-expert precision default.** INT3 (better quality, +50% cold bytes) or INT2.
3. **Approve downloads and installs:** llama.cpp binaries, the oneAPI compiler (needs administrator approval), and any OpenVINO export tool.
4. **Whether to enable Intel's "Shared GPU Memory Override".** It raises the iGPU's 50% memory budget, but it is a driver setting.

## 7. Recommended order of work (AI-agent only, before committing to a full systems paper)

1. ~~O1, O4, O5, O6~~: done 1 Dec 2026. Next: O6b (how rejected drafts route).
2. ~~O2 and O3~~: done. Both mechanisms failed; narrow prefetch and draft-confidence stopping replace them.
3. O7: the NPU re-run, which settles invariant 3.
4. Write the workshop paper from the measured findings and the O1–O3 results.
5. O9 → O10: the minimal runtime and the deciding experiment.
6. In the background whenever the network allows: the DeepSeek-V2-Lite download.

## 8. Publication plan

| Venue tier | Ready when | Story |
|---|---|---|
| **Workshop** (EuroMLSys, MLSys or ASPLOS workshops, HotStorage-style) | after O1–O3 and O7 | "What actually works for MoE expert streaming on unified-memory AI PCs, and what doesn't": zero-copy streaming, router lookahead, the α-aware analysis of speculative coalescing, prefetch pollution and its fix, and the measured negatives |
| **Full systems paper** (MLSys, ATC, EuroSys, ASPLOS) | after O9–O11 plus Stage 4 | an end-to-end runtime at least 1.5× faster than the best baseline at equal memory and quality, on a model larger than RAM, with accuracy and energy |
| **Characterization paper** (IISWC-style), fallback | if O10 fails | a careful AI-PC measurement study with the negative results |
