# SPLICE Experiments Log

Ground truth for measured numbers (START_HERE.md: "rely on measured numbers"). Every number below
comes from a JSON file in `results/raw/` unless it is explicitly marked *model* or *estimate*.

---

## 2026-12-01 (afternoon) — Stage 1: simulations of the design-v2 mechanisms (Claude Code)

All from existing traces (no new model runs except one draft pass), I/O times are a **model** (Phase-2 fit
0.406 ms + M·B / 5.17 GB/s, IQ2_XXS-sized experts). Code: `profiling/spec_sim.py`, `profiling/stage1_analysis.py`,
`profiling/draft_confidence.py` (13 new tests; 39 in total pass). Commands: `docs/ARTIFACT_APPENDIX.md` §D.3.
Run from an uncommitted tree on top of `c743ec5`; every summary carries per-file sha256.

### TL;DR
1. **Gate 1 in units of k** (`stage1_gate_all_*`): normalised by capacity, Granite's locality is real and Qwen's is not.
   LRU "lift over uniform" (1 − miss / (1 − C/E)) at C = 2k: **Gemma 0.58, Granite 0.51, Qwen 0.15**; static
   held-out hot sets 0.12 / 0.35 / 0.02. Granite's 30 Nov failure was mostly the "20% of E < k" artifact; Qwen's is
   genuinely flat routing. *Proposed* restated criterion (owner to decide): LRU lift at C = 2k ≥ 0.40 → Gemma and
   Granite pass, Qwen fails. The original %E verdicts stay in the log unchanged.
2. **Speculation with real acceptance** (Qwen, Qwen2.5-0.5B draft; per-position confidence re-run reproduces
   α = 0.75408 exactly; `phase1_draft_confidence_*`, `stage1_spec_Qwen_*`). The routing of a *rejected* draft is not
   in the trace, so every result has two bounds: rejected positions route like the correct token (optimistic) or
   like a random token of another same-domain sequence (pessimistic). 20% cache (C = 12 = 3k):

   | Policy | bytes / accepted token | sync rounds | I/O time | ms/token incl. 10 ms per window |
   |---|---|---|---|---|
   | K = 1 | 62.5 fetches | 23.0 | 36.3 ms | 46.3 |
   | fixed K = 4 (pess. / opt.) | +36% / −3% | −61% | +11% / −18% | 44.0 / 33.7 |
   | **draft-confidence stop, θ = 0.6** (pess. / opt.) | **−1% / −6%** | −45% / −47% | **−12% / −17%** | **37.2 / 35.7** |
   | draft-confidence stop, θ = 0.2 (pess. / opt.) | +16% / −5% | −59% / −61% | −4% / −20% | 39.0 / 33.1 |
   | α-EMA controller with a per-K cost table (10 ms) | +12% / −4% | −41% / −43% | −2% / −14% | 41.4 / 36.9 |
   | causal truncation, θ = 0.2–0.8, min extra misses 1–5 | identical to draft-confidence stop (±1%) | | | |

   The hand calculation (+26–31% bytes at K = 4) sits inside the bounds. **Letting the drafter stop on its own
   confidence makes speculation byte-neutral at worst and cuts modelled time per token 20–29%**, mostly by
   amortising rounds and per-window cost. The draft is under-confident (accept rate 0.31 at p < 0.2, 0.86 at
   p 0.7–0.8, 0.99 at p > 0.95), which is why low θ work.
3. **Causal window truncation adds nothing over confidence-based draft stopping** (negative result for design-v2
   contribution 3). Once a low-confidence tail exists, it adds at least one miss at the first layer almost always, so
   truncation fires at layer 0 and is equivalent to drafting fewer tokens; requiring 2–5 extra misses changes
   nothing measurable. Dynamic draft length is prior art, so this mechanism should not be claimed as novel.
4. **Same picture on Gemma and Granite with iid acceptance** (`stage1_spec_gemma4_*`, `…granite…`): Gemma at
   α = 0.754, K = 4: bytes −8% (opt.) to +60% (pess.), rounds −52 to −56%; at 10 ms per window K = 4 gives 22.3–33.5
   vs 35.1 ms/token for K = 1. At α = 0.9 the pessimistic bound is +17% bytes and −12% I/O time.
5. **Prefetch "pollution fixes" do not help** (`stage1_staging_*`). At the same total capacity every separate-FIFO-staging-ring
   configuration (78 of 78 across models and capacities) is dominated by ordinary (MRU) insertion at some width, and inserting prefetches at the cold end of the LRU is within 1%
   of MRU at m = 1 and worse at larger m. No variant keeps traffic at or below plain LRU. **The useful knob is prefetch width m** (top-m router-lookahead
   predictions, d = 1), at 20% capacity:

   | Model | m = 1 | m = 2 | m = k/2 | m = k |
   |---|---|---|---|---|
   | Qwen (k = 4) demand / traffic | −20% / +2% | **−39% / +6%** | (= m 2) | −68% / +25% |
   | Gemma (k = 8) | −7% / +4% | −13% / +10% | −23% / +24% | −38% / +71% |
   | Granite C = 3k (k = 8) | −6% / +2% | −12% / +4% | −28% / +8% | −69% / +33% |

   The 30 Nov "pollution" diagnosis was right about the mechanism but wrong about the fix: the cost is the
   low-precision tail of the predictions, not where they are inserted. Design rule: prefetch the top 1–2 (Qwen) or
   choose m per model from this frontier.
6. **Cold vs warm GPU read, n = 30** (`phase2_l0_kernel_probe_trials30_*`, `--trials 30`, PASS, 0 bad words):
   fresh USM buffer, first GPU read p50 **1,046 µs** (p95 1,598); same buffer after a new DMA p50 **670 µs**;
   warm re-read p50 **582 µs** (all per 32 MiB). The first-touch penalty is real (~+460 µs, ~1.8×) and belongs to
   *newly allocated* pages; re-using DMA buffers costs ~+15%. Design rule: allocate the Tier-1 and ring arenas once
   and recycle them. (The run's single-shot DMA was slow, 0.74 GB/s, right after writing the pattern file; it is not
   part of the trial statistics.)
7. **Latent bugs fixed:** `bench_control_plane` bitmasks now sized from E (any E, was ≤ 128), k bounded by a
   checked `kMaxK`, AVX2 router GEMV has a scalar tail for any H, plus a self-test for E = 256 / H = 1000;
   paper scripts pick inputs by `created_utc` (not file-name order), skip FAILED and functional-only (WSL2)
   files, and `plot_phase2.py` plots a bare-metal Linux file given as an argument. Not changed:
   `next_use_times` across sequence boundaries (the cache persists across sequences, so Belady over the whole
   stream is the right bound).

### What this changes in design v2
- C2: drop the staging ring; keep one LRU per layer with MRU insertion; prefetch **top-m** router-lookahead
  predictions with m chosen per model (1–2 for flat routers).
- C4: adaptive K = **draft-confidence stopping** (θ tuned per drafter), not an α-EMA controller; causal truncation
  is dropped as a contribution (kept only as an exactness argument).
- Contributions 3 (truncation) and 4 (pollution fix) are not supported. Contribution 2 (α-aware analysis) is
  strengthened, now with real acceptance and explicit bounds for rejected-draft routing.
- Open measurement: the routing of rejected draft tokens decides where between the bounds reality sits; it needs a
  target pass over draft tokens (one extra decode step per position).

## 2026-12-01 — Antigravity H1–H3 branch reviewed, fixed and merged (Claude Code)

- **Merged** `antigravity/handoff-h1-h3` into main after a code review (10 findings) and fixes in `5194694`.
- **Level Zero ABI bug, confirmed and fixed:** the branch used `MODULE_DESC = 0x19` and `KERNEL_DESC = 0x1b`; the spec
  values are `0x1b` and `0x1d`. Intel's GPU driver ignores the field, so the original PASS stands, but with
  `ZE_ENABLE_VALIDATION_LAYER=1 ZE_ENABLE_PARAMETER_VALIDATION=1` the old binary fails `zeModuleCreate`
  (`0x78000004`, invalid argument) and the fixed one passes.
- **H1 re-run** from commit `5194694`, clean tree (`phase2_l0_kernel_probe_20261130T224440Z.json`): **PASS**, 0 bad
  words on GPU and CPU, corruption self-test PASS. Cold kernel 1,381 µs, warm p50 687 µs (49.6 GB/s); the earlier
  run had 1,052 / 459 µs. Single runs vary this much, so the "first-touch penalty" is still a hypothesis.
- **NPU draft numbers need care.** The committed `phase0_npu_draft_*` files report K-token "bursts" that include the
  whole prompt prefill (NPU K = 4: 1,784 ms ≈ 594 ms prefill + 3 × 397 ms). A real draft step is K × ITL
  (NPU ≈ 1.6 s, iGPU ≈ 49 ms, CPU ≈ 39 ms at K = 4, as exported). Their in-process concurrency ratios also mixed two
  timing methods. Both are fixed in the script (`draft_step_ms_est`; streamer timing everywhere) for the
  symmetric-INT4 re-run.
- **Linux:** storage telemetry now resolves the block device that holds the test file (checked in WSL2: virtual
  disk, 512/4096 B sectors) instead of always reading `nvme0`. WSL2 build is warning-free with `-Wall -Wextra`.

## 2026-11-30 (evening) — Qwen1.5-MoE Gate 1 and review of the Antigravity work (Claude Code)

### TL;DR
1. **Gate 1 fails on the spec's own model, Qwen1.5-MoE-A2.7B** (commit `8e07a33`, clean tree, 40,960 traced
   tokens, 1,053 s, peak RSS 21.3 GB including memory-mapped shards; router reconstruction agreement 1.0000).
   - **Routing is the flattest of the three models:** Zipf s 0.22, normalized entropy 0.994. Static held-out
     @20% is 0.221 and LRU@20% is 0.349 (threshold 0.40). C = 12 experts = 3k at 20%, so this is genuinely flat
     routing, not the C < k artifact seen on Granite.
   - **Coalescing passes:** K=4 saves 18.4% of reads, 9.3 points beyond chance; rounds/token 23.0 → 6.0 @20%.
   - **Router lookahead stays strong:** next-layer recall 0.763 at m = k = 4 and 0.906 at m = 2k (Markov 0.400 / 0.570).
   - **Router prefetch into LRU** @20%: demand misses 62.5 → 19.7 per token (−68%), total fetches 62.5 → 78.1 (+25%).
2. **First measured draft acceptance:** Qwen2.5-0.5B vs Qwen1.5-MoE, teacher-forced top-1 agreement
   **α = 0.754** (no vocabulary mismatch). Tokens per step: 2.35 at K=2 and 3.24 at K=4 (iid model 2.32 / 3.07),
   so acceptances cluster slightly.
3. **Coalescing at the measured α** (K=4 window = 3 drafts, 2.75–2.85 tokens per window): SSD bytes per
   accepted token **+26 to +31%** vs K=1 (224.8 fetches per window vs 62.5 per token), synchronous rounds
   **−62%**. Byte break-even needs α ≈ 0.93. `spec_batch_cache_sim` assumes α = 1 (found by Antigravity), so the
   `spec_batch` rows in every phase-1 summary are upper bounds.
4. **Antigravity's H1–H3 work reviewed** (branch `antigravity/handoff-h1-h3`, not merged). Confirmed: Level Zero
   compute-kernel zero-copy (Gate-2 PASS), NPU/iGPU concurrency without interference, io_uring functional on
   WSL2, the α = 1 simulator assumption, prefetch pollution, Granite's C < k degeneracy, two latent
   `bench_control_plane` limits (E ≤ 128, k ≤ 32). **Not supported:** "NPU drafting is falsified". The draft model
   was an `int4_asym` group-128 export, while OpenVINO's NPU path requires symmetric INT4. 349 MB at 397 ms/token
   is 0.88 GB/s, about 100× below DRAM. Re-run with a symmetric export before deciding.
   Also unsourced: the "K=1 baseline 30.3 tok/s" and the 13–31 tok/s envelopes (projections).
5. **Design v2** (`docs/DESIGN_V2.md`): dynamic cache budgeted in units of k, separate prefetch staging ring,
   router lookahead on the iGPU, adaptive K with causal window truncation, drafter placement by measurement,
   INT3 instead of INT2 for cold experts. **Invariant 3 changed (owner decision, 2026-11-30):** fixed
   "NPU, K = 4 to 5" becomes adaptive K ∈ {1, …, 5} with the drafter placed by measurement
   (`START_HERE.md`, errata E17).

| Qwen1.5-MoE-A2.7B (all_eval; 24 layers × 60 experts, top-4 + shared expert) | Value |
|---|---|
| Perplexity GSM8K / HumanEval / WikiText-2 | 3.50 / 2.13 / 10.75 |
| Hit rate @10 / 20 / 30%, static held-out | 0.117 / 0.221 / 0.328 |
| … LRU / LFU / Belady OPT @20% | 0.349 / 0.265 / 0.602 |
| Unique/requested, K = 2 / 4 / 8 (uniform baseline) | 0.911 (0.967) / 0.816 (0.904) / 0.691 (0.795) |
| Next-layer recall d=1, m=4: router / Markov / popularity / random | 0.763 / 0.400 / 0.080 / 0.067 |
| Same at d=3 | 0.647 / 0.380 / 0.080 / 0.067 |
| Fetches/token @20%, K=1 → K=4 (α = 1) | 62.5 → 56.2; rounds 23.0 → 6.0 |
| Python control plane p99 per layer, K = 1 / 4 / 8 | 37 / 165 / 247 µs |

A smoke run (1 batch) was set aside in `superseded_results\`; its numbers agree within 0.01–0.04.

---

## 2026-11-30 — follow-up session (Claude Code)

### TL;DR
1. **Granite-3.1-1B-A400M profiled: Gate 1 fails on it (mixed result).** It is the first HF-safetensors MoE
   through the full pipeline (commit `09dc487`, clean tree, 317 s, peak RSS 7.41 GB).
   - **Coalescing passes:** K=4 saves 46% of expert reads, 11.6 points beyond chance, and cuts synchronous
     rounds from 24 to 6 per token.
   - **Both caching criteria fail:** routing is near-uniform (Zipf s 0.71, normalized entropy 0.945), and with
     k/E = 25% a 20% cache holds fewer experts than one token uses. LRU@20% is 0.355 (threshold 0.40; uniform 0.20).
   - **Router lookahead is the strongest predictor yet:** 0.89 recall one layer ahead (Markov 0.62, popularity 0.41).
   Granite is a contrast case, not a Gate-1 model: SPLICE's caching tier helps little on load-balanced,
   high-k/E MoEs, while coalescing and router lookahead carry over.
2. **The Gate-1 checkpoint is downloading:** `Qwen/Qwen1.5-MoE-A2.7B` (28.6 GB), then the draft
   `Qwen/Qwen2.5-0.5B`, in the background with `robust_fetch.py`. The link gives 0.6–1.4 MB/s today (vs
   0.01–0.3 on 27 Nov). Granite's remaining 523 MB finished in 6 min (sha256 OK).
3. **Peak memory is now recorded without `psutil`** (Windows `GetProcessMemoryInfo` fallback in
   `splice_common.peak_rss_bytes()`; `bench_control_plane` also records it: 99 MB).
4. **The control plane and Level Zero probes were re-run from a committed tree** (`git.commit` set,
   `dirty: false`). Routing lookups stay within budget (max p99 20.9 µs vs 200 µs), but full-step p99 tails are
   ~25% higher than on 27 Nov (537 vs 435 µs, Gemma-4 K=8). The router code is unchanged, so this is daytime
   background load. A run that overlapped the Granite download was ~2× noisier and is in `superseded_results\`.
5. **Repository:** pushed to GitHub. The repo is **public** and has no license yet. `.gitattributes` keeps LF line
   endings, and summaries are now written with LF, so the recorded sha256 hashes hold on Windows clones.
6. **Handoff:** `docs/HANDOFF_ANTIGRAVITY.md` lists the work that needs installs, Linux or an owner decision:
   SYCL kernel check (oneAPI), NPU draft latency (OpenVINO), io_uring (Linux), and the license.

### Granite-3.1-1B-A400M details (`results/raw/phase1_moe_locality_ibm-granite_granite-3.1-1b-a400m-base_granite_*.json`)
Shape: 24 MoE layers × 32 experts, top-8, hidden 1024, expert intermediate 512. Base model, raw-text corpora:
16,384 calibration tokens and 8,192 per evaluation domain (GSM8K, HumanEval, WikiText-2). Perplexity
3.33 / 2.94 / 11.05.

| Metric (all_eval) | Value |
|---|---|
| Hit rate @10 / 20 / 30% capacity, static held-out | 0.196 / 0.326 / 0.480 |
| … LRU / LFU / Belady OPT @20% | 0.355 / 0.371 / 0.552 |
| Unique/requested experts, K = 2 / 4 / 8 (uniform-random baseline) | 0.763 (0.875) / 0.540 (0.684) / 0.346 (0.450) |
| Next-layer recall at budget k=8, d=1: router / Markov / popularity / random | 0.888 / 0.619 / 0.409 / 0.250 |
| Same at d=3 | 0.819 / 0.590 / 0.387 / 0.250 |
| Fetches per token @20% capacity, K=1 → K=4 | 123.8 → 77.3 (−38%); rounds/token 24 → 6 |
| Python control plane per layer, median / p99 (K=1, 4, 8) | 10 / 64, 23 / 154, 58 / 301 µs |

Compared with Gemma-4-26B-A4B (k/E = 6%), Granite's experts are used far more evenly, so no hot set (static
or LRU) reaches the 0.40 bar. The parts of SPLICE that do not depend on skew (K-token coalescing,
router-lookahead prefetch) hold up on both models. The Python control-plane p99 at K=8 (301 µs) is above
the 0.2 ms budget; the C++ path measures ≤ 21 µs for lookups.

---

## 2026-11-27 — overnight session (Claude Code, unattended)

### TL;DR (read this first)

1. **Phase 1 ran on a real natively sparse MoE, but not the one the spec names.** The Wi-Fi link
   (2.4 GHz, 35–40% signal) delivered 0.01–0.3 MB/s, so Qwen1.5-MoE (28.6 GB) and DeepSeek-V2-Lite
   (31.4 GB) were impossible overnight. Instead I profiled **Gemma-4-26B-A4B**, your local Ollama model
   (`gemma4:26b`, GGUF Q4_K_M; 30 layers × 128 experts, top-8). I reconstructed it from the GGUF with
   transformers' own Gemma-4 modules and **validated it against Ollama: 98.96% greedy agreement and
   0.011 nats mean log-prob error.** Traces cover 32,768 chat-format tokens (calibration: general QA;
   evaluation: GSM8K + HumanEval).
2. **Key Phase-1 findings (Gemma-4):**
   - Per-domain skew is strong (Zipf s 1.7–1.9).
   - A **statically calibrated hot set does not transfer across domains**: it hits 31% at 20% capacity,
     about 1.6× uniform.
   - **Online LRU hits 78%** at 20% capacity (Belady bound 88%).
   - **Router lookahead** (the model's own next-layer gate applied early) predicts 64% of next-layer experts
     at budget k; **Markov tables only 30%**, and Markov prefetching *increases* stalls.
   - **K=4 coalescing removes 40% of expert reads without a cache (22% beyond chance)**, but on top of a 20%
     LRU it saves only 11% of bytes. Its real win is **3.1× fewer synchronous I/O rounds** and 2.8× larger
     I/O batches.
   - With static INT4/INT2 tiering, **69% of routed work would run at INT2**. A quality preview (naive uniform
     quantization of the cold 80% of experts) gives **+9% PPL on GSM8K and +32% on HumanEval for INT2, but only
     +2% / +6% for INT3**. Cache locality is unchanged under either.
   - The same layers run **6.5× faster on the Arc iGPU (PyTorch XPU) than on the CPU**, with 99.93% identical
     routing.
3. **Phase 2 ran end-to-end on the testbed (Windows 11).** NVMe saturates at **~5.2 GB/s** for 2–8 MiB random
   reads from QD ≥ 2–4. **DMA straight into `zeMemAllocShared` costs nothing**, and the **zero-copy validation
   PASSES** (the CPU and the iGPU copy engine read the DMA'd USM bytes; no host memcpy). IoRing ≈ IOCP.
   360 configurations, 0 errors. Tail stalls of 33–148 ms exist. The NVMe heats from 54 to 77 °C.
4. **The trace-driven I/O ceiling for Gemma-4 is encouraging** (*model* from measured traces and rounds;
   IQ2 experts; NVMe only): about **40 tok/s at K=1 and 58 tok/s at K=4 with a 20% Tier-1**, against Ollama's
   **14 tok/s on CPU with the whole model in RAM**. Measured LPDDR5X bandwidth (iGPU ~83 GB/s) puts the
   memory roofline at **~31–42 tok/s**, so NVMe and DRAM are balanced at ~20% Tier-1. The open risks are compute
   efficiency, tail latency and INT2 quality.
5. **Spec errors and hardware facts:**
   - `Qwen/Qwen2.5-MoE-A2.7B` does not exist (use `Qwen/Qwen1.5-MoE-A2.7B`).
   - iGPU L0 budget is 16.4 GiB (52% of RAM), and a **single allocation is capped at 4 GiB**.
   - **The NPU is invisible to `zeInit(0)`**; `zeInitDrivers(GPU|NPU)` exposes both.
   - **PyTorch XPU (2.8.0+xpu) already runs on the Arc 140T** in a separate local environment.
6. **Novelty needs repositioning:** draft-driven expert prefetching for offloaded MoE was published in
   2025–26 (MoE-SpeQ, SP-MoE, SpecMoEOff, MoE-SpAc), as were SSD-backed edge MoE (FlashMoE) and NPU-draft
   speculative decoding. See `docs/PAPER_OUTLINE.md` §0.
7. **Reproducibility check (04:15–04:30).** With the final code I re-ran the Phase 1 analyses, the I/O-budget
   model, the Level Zero probe and the Ollama validation. **Every metric reproduced exactly**, including 98.96% /
   0.0106 nats. Of ~4,300 compared values, only timestamps, file names and the NVMe start temperature changed.
   13 of 16 summaries now match the code by sha256.
   **Nothing is committed yet** (§1 and §8 item 2).

### Gate status

| Gate | Criterion (START_HERE.md §5) | Status |
|---|---|---|
| **Gate 1** | power-law skew + measurable multi-token dedup on Qwen1.5-MoE-A2.7B / DeepSeek-V2-Lite | ⛔ **not evaluated on the named models** (download-blocked). ✅ **PASS on substitute Gemma-4-26B-A4B** under the explicit criteria in `profile_moe_locality.py` (dynamic locality LRU@20% = 0.78 ≥ 0.40; K=4 savings 0.40 ≥ 0.10 with beyond-chance gain 0.22 > 0.05). ⚠️ The *static* hot-set criterion **fails** (0.31 < 0.40). **30 Nov:** ❌ fails on Granite-3.1-1B-A400M (dedup passes; static 0.33 and LRU 0.36 < 0.40, near-uniform routing, k/E = 25%). **30 Nov evening:** ❌ **fails on Qwen1.5-MoE-A2.7B**, the named model (dedup passes 0.18/0.09; static 0.22 and LRU 0.35 < 0.40; Zipf 0.22). DeepSeek-V2-Lite not yet run. |
| **Gate 2** | zero-copy async NVMe DMA ↔ L0 USM visibility + acceptable GB/s at 2–8 MB | 🟡 **PASS on Windows** (IoRing/IOCP → `zeMemAllocShared`, verified by CPU and GPU copy engine, ~5.2 GB/s). Open: Linux io_uring + dma-buf, a SYCL *compute-kernel* read (`benchmarks/sycl_usm_probe.cpp` ready; needs icpx), NPU-side access. **30 Nov (Antigravity, branch not merged):** Level Zero compute-kernel read of DMA'd USM PASS (0 bad words, corruption self-test); io_uring functional on WSL2 only |
| Gate 3 | prototype + ablations | not started (correctly gated) |

---

### 1. Repository bootstrap (done)

- Created `.gitignore` (weights, `*.gguf`, `*.safetensors`, `*.bin`, `*.npz`, build dirs, `.claude/`, raw traces,
  logs), `README.md`, `docs/ARCHITECTURE_HANDOFF.md` (the PDF transcribed, plus **errata E1–E16**),
  `docs/ARTIFACT_APPENDIX.md`, `docs/PAPER_OUTLINE.md`, this log, `profiling/`, `benchmarks/`,
  `runtime/include/splice/`, `packer/` (README only; Phase 3 is gated), `paper/scripts|tables/`, `results/raw/`.
- **Renamed** `START HERE.md` → `START_HERE.md`. **Moved** the PDF to `docs/ARCHITECTURE_HANDOFF_source.pdf`.
  **Copied** your diagram to `docs/figures/splice_system_diagram.webp`.
- `git init -b main` only. **No commit made** (commits wait for your OK). Every result JSON therefore has
  `git.commit = null` plus a sha256 for every source file that produced it.
- **Provenance audit (04:15).** All 16 summaries carry `schema: splice-telemetry/1`, the git block, hardware,
  software and a UTC timestamp. Nine had source hashes from before later code edits. I re-ran six with the
  final code (dry run, both Gemma-4 locality analyses, extra-cache, Level Zero probe, Ollama validation), plus
  the I/O-budget table, which cites the main summary. Only timestamps, file references, the noisy Python
  control-plane timings and the NVMe start temperature changed. The superseded files are in
  `%TEMP%\splice_runs\superseded_results\`. Three summaries still carry older hashes:
  - `phase1_xpu_crosscheck` used an earlier `gguf_moe.py`. The final CPU path is re-validated; the XPU path is not.
  - Both `phase2_nvme_usm` runs differ only in `bench_control_plane.cpp`/`CMakeLists.txt`, which they bundle but
    do not use; `bench_nvme_usm.cpp` and the headers match. I did not repeat these sweeps, to avoid needless SSD
    writes and heat.
- **One later code edit (08:15).** `profiling/robust_fetch.py` now reports its download totals correctly (§3.5).
  No summary hashes it, so the audit above still holds.
- **Memory-metric gap.** `splice_common.peak_rss_bytes()` returns `null` here: `psutil` is listed in
  `profiling/requirements.txt` but is not installed in this machine's Python 3.13 (I made no installs), and Windows
  has no `resource` module. So **no Python summary records process memory**. Only the C++ NVMe benchmark
  does: peak RSS 3.29 GB, plus Level Zero budgets and I/O statistics. I did not patch this overnight, so the
  recorded hashes still match the code. The fix is §8 item 2.
- Large/raw artifacts went to `%TEMP%\splice_runs` (= `/tmp/splice_runs` in Git Bash). Only compact JSON
  summaries are in `results/raw/`. No user name or home path appears in them (checked).

### 2. Environment inventory (full table: `docs/ARTIFACT_APPENDIX.md`)

- **Hardware:** Zenbook Duo UX8406CA · Core Ultra 9 285H (6P+8E+2LPE) · Arc 140T (driver 32.0.101.8132, L0 API 1.6)
  · AI Boost NPU (driver 32.0.100.4023, L0 API 1.12) · 32 GB LPDDR5X-7467 · WD PC SN740 2 TB (DRAM-less, 512 B
  sectors, 2 MiB max transfer) · Windows 11 Home build 26300.
- **Installed:** Level Zero loader 1.24.1 (+ GPU/NPU UMDs), OpenCL/Vulkan loaders, Windows IoRing (v4), MSVC
  14.44 + CMake 3.31 (VS-bundled) + SDK 10.0.26100, Python 3.13 (torch 2.8.0+cpu, transformers 4.56.2), Python
  3.11 (torch 2.12.0+cpu, transformers 5.0.0), uv, git, Ollama 0.40.16 (`gemma4:26b`, `qwen3-vl:8b`). A separate
  local environment has torch 2.8.0+**xpu** and transformers 5.9.0 (Gemma-4 support); it was used read-only.
- **Missing:** oneAPI / SYCL compiler / L0 headers, OpenVINO dev packages, DirectStorage, a Linux host (WSL2
  Ubuntu has an io_uring kernel but no compiler or liburing). Nothing was installed system-wide.

### 3. Phase 1 — MoE locality

#### 3.1 Tooling (done, validated)
- `profiling/profile_moe_locality.py` (CLI + analysis) → `moe_analysis.py` (metrics, pure numpy) and two
  trace collectors:
  - `moe_trace.py`: **safetensors, layer-streamed** HF tracer (meta-device skeleton; one decoder layer
    materialised at a time, so 30 GB BF16 checkpoints fit in 32 GB RAM with no offload writes). Validated
    **exactly** against stock transformers on 6 architectures (qwen2_moe, deepseek_v2, olmoe, granitemoe,
    mixtral, qwen3_moe).
  - `gguf_moe.py`: **GGUF** reader, Q4_K/Q5_0/Q6_K/Q8_0 dequantizers (known-answer tested), BPE tokenizer
    (token counts match Ollama on every prompt), and a layer-major tracer built on the reference
    `Gemma4TextDecoderLayer`. Validated against Ollama (below).
- Tests: `python -I -m unittest discover -s profiling/tests` → **26 tests OK** (15 analysis + 6 tracer-vs-HF +
  5 dequantizer).
- Metrics emitted (JSON `results.*`): skew; static hot set + INT2 exposure; LRU/LFU/OPT; window locality and
  working sets; Markov tables + lookahead recall (Markov, router lookahead, popularity, random); prefetch
  simulation; dedup with chance baselines; K × capacity co-simulation (fetches/token, rounds/token,
  misses/round); I/O roofline; perplexity; CPU control-plane cost; Gate-1 verdict.

#### 3.2 Gemma-4-26B-A4B: validation of the reconstruction
`results/raw/phase1_gguf_validation_gemma4_26b_*.json`. Four chat prompts, Ollama 0.40.16 greedy decoding
with per-token log-probs vs. our CPU fp32 reconstruction, teacher-forced:
- Prompt token counts identical (21/17/21/19).
- **Argmax agreement 98.96%** (76/77; the single miss is a near-tie, "are:" vs "are **").
- **Mean |Δ log-prob| = 0.0106 nats.**
- Router reconstruction self-check = **1.000**.
- Ollama hides the control tokens `<|channel>`/`<channel|>` (Gemma-4 opens an empty thinking channel); they
  are re-inserted before comparison.

#### 3.3 Gemma-4-26B-A4B: results (`results/raw/phase1_moe_locality_gemma4-26b-a4b-q4km_chatcalib_*.json`)
Setup: 512-token windows, all in Gemma-4 chat format. Calibration = 16,384 tokens of SciQ / TruthfulQA /
PubMedQA (general QA). Evaluation = 8,192 tokens GSM8K + 8,192 tokens HumanEval. Perplexity: GSM8K 20.5,
HumanEval 7.6 (sane). Trace cost: CPU fp32, ~15–19 tok/s, 16.8 GB of GGUF read per pass.
Figures: `docs/figures/phase1_gemma4_26b_{caches,dedup,lookahead}.png`.

**Skew and caching** (hit rate of routed-expert accesses; capacity = share of the 128 experts per layer):

| | 10% (13 experts) | 20% (26) | 30% (38) |
|---|---|---|---|
| Uniform routing | 0.100 | 0.200 | 0.300 |
| In-sample oracle coverage (same data) | 0.444 | 0.664 | 0.789 |
| **Static hot set, calibrated on QA, held-out** | **0.194** | **0.314** | **0.406** |
| ↳ GSM8K / HumanEval | 0.234 / 0.153 | 0.375 / 0.253 | 0.484 / 0.329 |
| **LRU (online)** | **0.559** | **0.776** | **0.867** |
| LFU (online) | 0.443 | 0.664 | 0.788 |
| Belady OPT (upper bound) | 0.738 | 0.882 | 0.936 |

- Zipf s (mean over layers) **1.62** on the evaluation mix and **1.74 / 1.90** within GSM8K / HumanEval; Gini 0.64.
  Skew is strong *within* a domain, but **the hot experts differ by domain**, so a static calibrated hot set
  barely beats uniform on code.
- **Working sets are short-range:** distinct experts touched per layer = 49.8 per 32 tokens (39% of E), 75.0 per
  128 and 96.7 per 512. Within 32 tokens the top-20% experts cover 85.5% of activations (66% globally).
- **INT2 exposure** of a static INT4 hot set at 20% capacity: **68.6% of routed expert executions (68.9% by routing
  weight) would run at INT2** (GSM8K 62.5%, HumanEval 74.7%).

**Cross-layer prediction** (recall of layer l+d's true top-8 when predicting 8 experts at layer l):

| Predictor | d=1 | d=2 | d=3 | d=1 with 16 predictions |
|---|---|---|---|---|
| **Router lookahead** (gate_{l+d} on layer-l residual; training-free) | **0.639** | **0.533** | **0.448** | 0.827 |
| Markov table P(E_{l+d} \| E_l) (calibrated) | 0.300 | 0.287 | 0.280 | 0.455 |
| Popularity prior | 0.126 | 0.126 | 0.128 | 0.221 |
| Random | 0.0625 | 0.0625 | 0.0625 | 0.125 |

- Markov tables: 29 × 128 × 128 (0.95 MB fp16). Cross-layer mutual information explains only **10.4%** of the
  next layer's routing entropy.
- Prefetch co-simulation at 20% capacity (per token): LRU = 53.7 demand misses. **LRU + Markov = 61.4 demand
  misses** (*worse*: cache pollution) and 97.1 total fetches. **LRU + router lookahead = 33.4 demand misses
  (−38%)** and 91.8 total fetches (+71% traffic, 60% prefetch precision).

**Multi-token (speculative window) de-duplication** (unique experts per layer per window of K consecutive tokens):

| K | observed | independent tokens (real popularity) | uniform random | R_dedup | beyond-chance gain |
|---|---|---|---|---|---|
| 2 | 12.7 | 14.5 | 15.5 | 0.792 | 12.4% |
| 4 | 19.1 | 24.5 | 29.1 | **0.597** | **22.2%** |
| 8 | 27.4 | 38.2 | 51.6 | 0.428 | 28.2% |
| 16 | 37.9 | 54.1 | 82.4 | 0.296 | 30.0% |

**K-token verification × Tier-1 LRU** (co-simulation; all draft tokens accepted, i.e. an upper bound for K > 1):

| Tier-1 | K | expert fetches/token | synchronous I/O rounds/token | misses per round |
|---|---|---|---|---|
| 0% | 1 → 4 | 240.0 → 143.2 (−40%) | 30.0 → 7.5 | 8.0 → 19.1 |
| 20% | 1 → 4 | 53.7 → 48.1 (**−11%**) | 22.5 → 7.3 (**−67%**) | 2.4 → 6.6 |
| 30% | 1 → 4 | 32.0 → 29.5 (−8%) | 16.5 → 6.7 (−60%) | 1.9 → 4.4 |

**Interpretation:** once an LRU Tier 1 exists it already captures most short-range reuse, so coalescing barely
cuts bytes. What it buys is **fewer, larger I/O rounds** (latency amortisation and NVMe queue depth). That
matters because one round costs ≈ 0.41 ms + M·B / 5.17 GB/s (Phase 2).

**I/O-bound decode ceilings** (*model*: measured traces × measured rounds; IQ2_XXS experts of 1.54 MB; NVMe
only, no compute; `paper/tables/io_budget.md`, fit from the run-2 sweep): 20% Tier-1 → **K=1: 39.9 tok/s serial /
62.7 with perfect overlap; K=4: 58.0 / 70.1; K=8: 69.1 / 77.1**. No cache → 12.0 / 14.0.

**Calibration sensitivity** (`…_rawtextcalib_*.json`): this instruction-tuned model collapses on raw text
without chat markers (WikiText-2 perplexity ≈ 69,000; Ollama's raw mode also produces gibberish). A hot set
calibrated on raw WikiText gives 35% (GSM8K) / 23% (HumanEval) at 20% capacity, but 65% on WikiText itself.
**Calibration data must match the deployment format.**

**Statistical confidence** (`results/raw/phase1_bootstrap_ci_gemma4_26b_*.json`; bootstrap over the 32 evaluation
sequences, 2,000 resamples): LRU@20% **0.776 [0.769, 0.783]** · static@20% **0.314 [0.292, 0.335]** · K=4 R_dedup
**0.597 [0.593, 0.600]** · router recall d=1 **0.639 [0.634, 0.643]** · Markov recall d=1 **0.300 [0.278, 0.323]**.
The intervals do not overlap, so the static-vs-LRU and router-vs-Markov conclusions are robust for this model and data.

#### 3.3a Runtime-design follow-ups (`results/raw/phase1_extra_cache_gemma4_26b_*.json`)
- **Partitioned vs. shared Tier-1** (same total budget): per-layer LRU 0.559 / 0.776 / 0.867 vs. one global LRU over
  (layer, expert) 0.497 / 0.770 / 0.868 at 10 / 20 / 30%. **Per-layer caches are as good or better** (better when
  tight). This allows simple per-layer, lock-free cache structures.
- **Router-lookahead prefetch vs. distance** (demand misses per token at 20% Tier-1; LRU alone = 53.7):
  d=1 → 33.4 (−38%), d=2 → 43.6 (−19%), d=3 → 52.0 (−3%); traffic 92 / 105 / 114 fetches per token.
  *Model:* one per-layer miss round ≈ 0.41 ms + 2.4 × 1.54 MB / 5.16 GB/s ≈ 1.1 ms, which is about one layer of
  iGPU decode at the memory roofline (≈ 1.1 ms/layer at 31 tok/s). **Prefetch should run 1–2 layers ahead**;
  beyond that, router lookahead loses its value.

#### 3.3c A5 preview: quality cost of tiered precision (`results/raw/phase1_a5_preview_gemma4_26b_*.json`)
Setup: the static hot set (top 20% experts per layer, calibrated on the chat-QA split) is kept **as shipped** (Q4_K/Q8_0).
The other 80% of routed experts are **fake-quantized** with naive asymmetric uniform min-max in groups of 64,
re-quantized from the already-quantized GGUF weights. Evaluation: the GSM8K + HumanEval chat windows
(16,384 tokens), all runs on the iGPU (PyTorch XPU). The baseline reproduces the CPU trace (PPL 12.498 vs 12.50).

| Cold 80% experts | GSM8K PPL | HumanEval PPL | greedy agreement vs. baseline | identical expert sets | mean overlap of 8 | LRU@20% hit (own routing) |
|---|---|---|---|---|---|---|
| as shipped (baseline) | 20.45 | 7.64 | 1.000 | 1.000 | 8.00 | 0.776 |
| **naive INT2** (~2.5 bpw) | 22.28 (**+9%**) | 10.07 (**+32%**) | 0.812 | 0.299 | 6.82 | 0.776 |
| **naive INT3** (~3.5 bpw) | 20.93 (+2%) | 8.06 (+6%) | 0.893 | 0.535 | 7.38 | 0.776 |

- **Naive 2-bit cold experts hurt**, especially on code, which is the domain with the highest INT2 exposure (75%). 3-bit is
  much safer. Real IQ2_XXS / IQ3 with importance matrices will do better than naive uniform quantization, so these
  are *upper bounds on the damage*; the final A5 must use the real formats and task accuracy (GSM8K exact match,
  HumanEval pass@1).
- **Quantizing experts perturbs downstream routing.** Layer 0 is unchanged, but by the last layer only ~6.2 of 8
  experts match (INT2). Yet **the locality structure is unchanged** (LRU@20% stays at 0.776). Cache and prefetch
  conclusions survive the precision mix, while exact routing does not.

#### 3.3b iGPU cross-check: same Gemma-4 layers on the Arc 140T (`results/raw/phase1_xpu_crosscheck_gemma4_26b_*.json`)
The same 8 chat sequences (4,096 tokens) were run through all 30 reference layers with PyTorch XPU (torch 2.8.0+xpu)
on the iGPU, against the CPU trace:
- Routing is **numerically stable across devices**: identical expert sets for **99.93%** of (layer, token)
  pairs (worst layer 99.76%), mean overlap 7.9993 of 8, argmax agreement 100%, mean NLL identical (4.4843).
- **iGPU compute is 6.5× faster than the 16-thread CPU**: 28.1 s vs ~184 s for 30 layers × 4,096 tokens, fp32 weights,
  naive eager expert loop, per-layer weight upload and first-layer JIT included. This is prefill-style batching,
  not batch-1 decode.
- The tool's bottleneck is now CPU numpy dequantisation (255 s per pass). A GPU dequant kernel or a pre-packed
  blob store (Phase 3 packer) removes it.

#### 3.4 Qwen1.5-MoE / DeepSeek-V2-Lite: blocked; Granite-3.1-1B-A400M: see 3.5
Not downloaded (> 30 h each at the measured bandwidth). Granite (2.67 GB) was fetched with
`profiling/robust_fetch.py` (resumable, sha256-verified) until the fetcher's 08:06 deadline; §3.5 has the final state.

#### 3.5 Granite-3.1-1B-A400M (HF safetensors path): not completed, 74% on disk
The fetcher ran from 01:06 until its **08:06 deadline**, then exited and kept the partial file in
`~/.cache/splice_models/ibm-granite--granite-3.1-1b-a400m-base/`. **1.99 of 2.67 GB are on disk.**
- Shard 2 (675.8 MB) finished at 02:09 and was **sha256-verified** against the Hub's `X-Linked-ETag`.
- Shard 1 stopped at **1,307.6 / 1,993.5 MB**, so 686 MB remain.
- Data arrived in bursts of 0.12–0.27 MB/s while a connection held: shard 2 in 62 min, 877 MB of shard 1 in
  one 54-min stream, and 276 MB in 40 min after 04:08. From **04:48 to 08:06 only 13.7 MB arrived** (about
  1.2 KB/s). Shard 1 alone hit more than 100 connection errors. The run averaged 0.08 MB/s.
- **Fetcher fix (08:15).** Its final line printed "2.67 GB in 420.1 min (0.11 MB/s avg)", counting the whole repo
  as fetched. It now reports bytes on disk and bytes fetched in the run. In `splice_fetch.json`, `bytes` becomes
  `bytes_total`, alongside new `bytes_on_disk` and `bytes_this_run` fields (the tracer reads only `complete` and
  `revision`). It also logs progress during long healthy streams; the 54-min stream above
  printed nothing. Checked offline against a fake Hub (drop, resume, stall to the deadline, resume to completion);
  not yet run on the real link.

Resume on a better connection with the same command. It continues from the 1.31 GB `.part` file; at this night's
best rate the rest would take ~40 min.
`python -I profiling/robust_fetch.py ibm-granite/granite-3.1-1b-a400m-base`, then
`python -I profiling/profile_moe_locality.py --model ibm-granite/granite-3.1-1b-a400m-base --tag granite`
(Granite is a base model, so raw-text corpora are fine; k/E = 25%, so 10% capacity < k is flagged as degenerate).

### 4. Phase 2 — storage, USM and control-plane micro-benchmarks (real, measured)

Build: `cmake -S benchmarks -B build/bench -G "Visual Studio 17 2022" -A x64 && cmake --build build/bench --config Release`
→ **0 errors, 0 warnings at /W4**. Level Zero is loaded at run time (no headers needed). `sycl_usm_probe.cpp` is
written but skipped by CMake (no SYCL compiler). io_uring and thread-pool backends are written but untested
(no Linux toolchain).

#### 4.1 NVMe → USM streaming (`results/raw/phase2_nvme_usm_full_*.json`; figure `docs/figures/phase2_nvme_qd.png`)
Sweep: {IoRing, IOCP} × {pageable, L0 host USM, L0 shared USM} × {2 MiB, 2.13 MiB (IQ2 expert), 4 MiB,
4.64 MiB (Q4_K expert), 8 MiB} × QD {1..32} × {seq, rand}; direct I/O, 4 KiB-aligned; ≤ 0.5 GiB or 2 s per
configuration; 4 GiB temporary pattern file written once at 2.36 GB/s and **deleted afterwards**. **360
configurations in 124 s, 0 I/O errors, 0 verification failures.**

IoRing → `zeMemAllocShared`, random offsets:

| Block | QD1 GB/s (p50 latency) | QD2 | QD4 | QD8 | QD16 | QD32 (p50 latency) |
|---|---|---|---|---|---|---|
| 2 MiB | 2.60 (0.78 ms) | 5.01 | 4.84 | 5.16 | 5.18 | 5.21 (12.8 ms) |
| 2.13 MiB (IQ2 expert) | 2.26 (0.78 ms) | 5.12 | 5.19 | 5.21 | 5.15 | 5.20 (13.6 ms) |
| 4 MiB | 3.38 (1.22 ms) | 4.75 | 5.22 | 5.16 | 5.19 | 5.22 (25.5 ms) |
| 4.64 MiB (Q4_K expert) | 3.29 (1.45 ms) | 5.15 | 4.02* | 5.16 | 5.20 | 5.20 (29.7 ms) |
| 8 MiB | 3.40 (2.32 ms) | 5.12 | 5.09 | 5.16 | 5.10 | 5.16 (47.3 ms) |

\* run hit a ~34 ms single-read stall.
- **Peak 5.235 GB/s** (SN740 rated 5.15 GB/s; the PCIe 4.0 x4 link is not the limit).
- Mean GB/s at QD ≥ 4: **host 4.92 · USM host 4.92 · USM shared 4.96**; **IoRing 4.94 · IOCP 4.93**; ≤ 0.9 CPU cores.

#### 4.2 Miss rounds: M experts fetched together (`miss_rounds`; figure `docs/figures/phase2_miss_rounds.png`)

| M | packed 2.23 MB | packed 4.34 MB | Gemma-4 GGUF as shipped (2 unaligned extents, 4.34 MB) | shipped/packed |
|---|---|---|---|---|
| 1 | 0.76 ms | 1.28 ms | 1.48 ms | 1.15× |
| 4 | 2.05 ms | 3.83 ms | 4.07 ms | 1.06× |
| 8 | 3.79 ms | 7.20 ms | 7.66 ms | 1.07× |
| 16 | 7.23 ms | 13.97 ms | 14.69 ms | 1.05× |
| 32 | 14.14 ms | 27.45 ms | 28.56 ms | 1.04× |

Fit: **round ≈ 0.41 ms + M·B / 5.16–5.17 GB/s** (runs 1 and 2). The packed 4 KiB-aligned single-blob layout beats the shipped GGUF
layout by **4–8% for M ≥ 2 in both runs**, and by 3–15% at M=1 (noisy). That supports the packer, but the gain is modest.

#### 4.2b Reproducibility (`phase2_nvme_usm_run2_*.json`: full sweep repeated at 03:14 with the final binary)
Peak 5.235 → 5.233 GB/s. Mean GB/s at QD ≥ 4 per destination and backend within ±2.5%. QD1 latency within 2–5%.
Miss-round p50 median difference 0.5% (max 6.5%). Tail-spike configurations 20 → 15 (worst read 148 → 142 ms).
Zero-copy PASS in both. 0 errors in both. Run 2 peaked at 66 °C.

#### 4.3 Tail latency and thermals
20 of 360 configurations had p99 > 10× p50: single reads stalled for 33–67 ms (worst queued completion 148 ms).
The stalls were not temperature-correlated (seen at 56–70 °C). NVMe temperature went 54 → 70 °C during the
stream sweep and 77 °C by the end. The built-in guard (`--max-temp-c 70`) did not need to pause.

#### 4.4 Zero-copy validation: **PASS**
Unbuffered async reads land in `zeMemAllocShared` pages (type `shared`). The CPU verifies 16 × 2 MiB in place
(0 bad words). The **iGPU copy engine** reads the same pages to device memory and back (0 bad words). GPU
consumption of a fresh 2 MiB block via a synchronous immediate list: p50 354 µs (submission-dominated); bulk
shared→device 19.6–25.3 GB/s.

#### 4.5 Level Zero facts (`results/raw/phase2_level_zero_probe_*.json`)
- GPU (Arc 140T, L0 1.6): **16.37 GiB visible of 31.37 GiB (52%)**, which confirms the Windows ~50% budget.
  **`maxMemAllocSize` = 4 GiB − 8 KiB**: 3 GiB `zeMemAllocShared` OK, 4 GiB → `0x78000009`.
- NPU (AI Boost, L0 1.12, maxAlloc 16 GiB).
- **`zeInit(0)` → GPU only** (the NPU UMD's zeInit returns `ERROR_UNINITIALIZED`); `zeInit(VPU_ONLY)` → NPU only
  (sticky per process); **`zeInitDrivers(GPU|NPU)` → both**.
- Intel's "Shared GPU Memory Override" (Core Ultra Series 2+) can lift the 50% budget. It is a driver setting,
  so I did **not** touch it.

#### 4.6 Control plane in C++ (`results/raw/phase2_control_plane_cpp_*.json`; one thread pinned to P-cores)

| Model shape | K=1 p50/p99 | K=4 p50/p99 | K=8 p50/p99 | Lookup only, K=8 p99 |
|---|---|---|---|---|
| Qwen1.5-MoE (E60, H2048) | 11.5 / 23.1 µs | 26.7 / 65.5 | 59.2 / 155.9 | 7.3 |
| DeepSeek-V2-Lite (E64) | 13.4 / 27.6 | 40.3 / 77.9 | 70.2 / 148.4 | 6.7 |
| Qwen3-30B-A3B (E128) | 49.7 / 92.4 | 84.9 / 170.0 | 156.5 / **320.8** | 16.6 |
| Gemma-4-26B (E128, H2816) | 66.8 / 113.3 | 126.7 / **228.9** | 219.5 / **435.3** | 16.0 |

(Auto-vectorised fp32 router GEMV + lookup; all L layers' router weights streamed from DRAM each step.)

**Router-weight formats** (explicit AVX2 kernels, compile-time K, per-layer µs p50/p99; top-k agreement with
fp32 on random data, a pessimistic proxy):

| Router | K | fp32 | bf16 | int8 (per-row scale) | top-k agreement bf16 / int8 |
|---|---|---|---|---|---|
| Gemma-4 (E128, H2816) | 1 | 84 / 122 | 65 / 103 | **31 / 68** | 0.990 / 0.927 |
| Gemma-4 | 4 | 181 / 288 | 120 / 209 | **93 / 193** | 0.988 / 0.925 |
| Gemma-4 | 8 | 150 / 274 | 128 / 210 | **89 / 175** | 0.985 / 0.935 |
| Qwen3-30B (E128, H2048) | 4 | 123 / 210 | 88 / 161 | 75 / 154 | 0.978 / 0.912 |
| DeepSeek-V2-Lite (E64) | 4 | 60 / 98 | 29 / 75 | 28 / 63 | 0.998 / 0.958 |

**Invariant 4 (< 0.2 ms/layer):** the lookup path (top-k + dedup + Markov + cache) is ≤ 25 µs p99 everywhere.
For 128-expert routers the GEMV is memory-bound (1.44 MB of fp32 per Gemma-4 layer). Compact weights bring it
inside budget on one P-core (int8 ≤ 193 µs p99), **but int8 changes the top-8 set for ~7% of tokens** (random-data
proxy), which conflicts with deterministic routing. **Recommendation:** take the router logits from the iGPU
layer kernel (the hidden state is already there), or use bf16 router weights split over 2 P-cores. Keep the CPU
for lookup and I/O scheduling.

#### 4.6b LPDDR5X bandwidth and the memory roofline (`results/raw/phase2_mem_bandwidth_xpu_*.json`)
1 GiB buffers, best of 8, torch 2.8.0+xpu:

| Path | Bandwidth |
|---|---|
| iGPU (XPU) copy / read / triad | 86.8 / 82.9 / 84.4 GB/s (~70% of the 119.5 GB/s theoretical) |
| CPU (16 threads) copy / read / triad | 59.3 / 77.2 / 82.1 GB/s |
| host-pinned → iGPU / iGPU → host-pinned | 41.4 / 31.1 GB/s |
| **pageable → iGPU (a non-zero-copy staging path)** | **15.6 GB/s** |

*Model:* Gemma-4 decode must stream ≈ 1.6 GB/token of Tier-0 weights (attention + dense MLPs + the tied 262k-vocab
LM head, Q4_K/Q6_K) plus routed experts: 1.04 GB as shipped, 0.37 GB at IQ2. The iGPU memory roofline is therefore
**≈ 31 tok/s (as shipped) to ≈ 42 tok/s (IQ2 experts)** when everything is resident. The NVMe I/O ceiling with a 20%
Tier-1 (§3.3: 40–58 tok/s serial, K=1–4) is of the same order, so **I/O and DRAM are balanced at ~20% Tier-1
capacity**. Below ~10%, NVMe binds (12–34 tok/s). Staging through pageable memory would cost 2× DRAM traffic
at 15.6 GB/s, which quantifies invariant 1 (zero-copy).

#### 4.7 Baseline: Ollama 0.40.16, `gemma4:26b` (`results/raw/baseline_ollama_gemma4_26b_*.json`)
Uncapped memory, three greedy 128-token generations: load 34 s cold; **decode 12.9 / 13.6 / 14.5 tok/s (warm
mean 14.0)**; `/api/ps` reports **0 bytes on the iGPU (100% CPU)**.

### 5. Unexpected hardware / driver / OS / model behaviour
1. NPU hidden from `zeInit(0)`; Level Zero init flags are sticky per process.
2. 4 GiB single-allocation cap on the iGPU, on top of the 16.4 GiB budget.
3. NVMe max transfer 2 MiB; 33–148 ms read stalls on the DRAM-less SSD; +23 °C in ~2 min of sustained reads.
4. Ollama runs Gemma-4-26B 100% on the CPU (no Intel iGPU offload in this build/config).
5. **Gemma-4 (instruction-tuned) collapses on raw text** (perplexity ~10⁵) and needs its chat format.
   Ollama's raw mode hides control tokens from `response` and `logprobs`.
6. Hugging Face Xet transfers stall on this link (sparse 1 GiB preallocation, then silence after DNS failures);
   `huggingface_hub` gives up on mid-file drops. Hence `robust_fetch.py`.
7. transformers 5.x fuses MoE experts. The safetensors tracer targets the 4.5x layout; the GGUF tracer uses 5.9's
   Gemma-4 modules.
8. A model name containing `:` became an **NTFS alternate data stream** when used in a file name (caught,
   recovered; `write_summary` now sanitises names).

### 6. Research findings that change the plan
- **Tier 1 must be dynamic.** Within-domain skew is strong, but calibrated static hot sets fail under
  domain shift (31% vs. LRU 78% at 20%). Use an online (LRU/OPT-approximating) cache. Static calibration only
  helps when calibration data matches deployment.
- **Static precision vs. dynamic hot set is a design tension.** Deterministic quality (invariant 5) needs
  precision to be static per expert (errata E7), yet a static INT4 set would leave ~69% of routed work at INT2.
  The A5 preview shows naive INT2 costs +9–32% PPL while INT3 costs +2–6%. **Lean toward a ~3-bit Tier 2**
  (≈ +45% bytes vs. 2-bit, still ≈ 4× smaller than BF16), or importance-weighted 2-bit formats validated on
  task accuracy.
- **Prefetch with router lookahead, not Markov tables.** It is training-free (uses the model's own gate) and
  cuts demand misses by 38%. Markov prefetching added misses.
- **K-token coalescing's value is in rounds, not bytes** (3× fewer synchronous rounds at 20% Tier 1). Bytes per
  *accepted* token rise if acceptance is low. The paper should present SPLICE as **latency-round amortisation
  + queue-depth shaping**.
- **Exact vs. predicted coalescing (E6):** per-layer dedup across K verify tokens has zero lead time;
  router lookahead is the practical way to add lead time.
- **Flagship model:** Gemma-4-26B-A4B (local, 18 GB > 16 GB iGPU budget). Tier 0 = 1.65 GB; routed experts
  15.1 GB; 1.04 GB of expert weights per token as shipped. Its official "assistant" drafter reads the target's
  KV cache, so an NPU draft needs zero-copy access to iGPU memory (pillar 3).
- **Related work** (verified): MoE-SpeQ, SP-MoE, SpecMoEOff, MoE-SpAc, FlashMoE, HOBBIT, ProMoE, Fiddler
  (ICLR'25), KTransformers (SOSP'25), Mirror-SD, llm.npu (ASPLOS'25), HeteroLLM, and an SSD-offload energy
  critique. "Hybe (ISCA'25)" and "Agent.xpu" could not be verified.

### 7. Skipped / blocked (and why)
| Item | Reason |
|---|---|
| Phase 1 on Qwen1.5-MoE / DeepSeek-V2-Lite | network 0.01–0.3 MB/s; > 30 h per checkpoint (substitute: Gemma-4, validated) |
| Draft-acceptance measurement | needs Qwen1.5-MoE + Qwen2.5-0.5B (or a Gemma-4 drafter) |
| Linux io_uring / dma-buf | no Linux host; WSL Ubuntu lacks compiler and liburing (needs sudo) |
| SYCL kernel zero-copy test | no oneAPI/icpx (no system installs made); probe source ready |
| OpenVINO NPU remote tensors / NPU draft latency | OpenVINO dev packages absent |
| DirectStorage | SDK absent; IoRing used as the Windows io_uring analogue |
| Packer / runtime (Phase 3) | gated by START_HERE.md §5 |
| git commit; Intel memory override; BIOS/driver/kernel settings | not requested / forbidden by the overnight rules |

### 8. Recommendations — what to run or verify first
1. **Review §3.3 and decide the Tier-1 policy** (dynamic per-layer LRU + router-lookahead prefetch 1–2 layers
   ahead) and the **Tier-2 precision** (§3.3c: naive INT2 +9–32% PPL vs INT3 +2–6%). Next: repeat A5 with
   real llama.cpp IQ2_XXS / IQ3_XXS cold experts and task accuracy.
2. **Make the first commit.** All summaries except the three named in §1 match the committed code by sha256.
   Then re-run `python -I benchmarks/run_benchmarks.py --control-plane --l0-probes` so results carry a commit
   hash. Before the next measurement round, install `psutil` (from `profiling/requirements.txt`) or give
   `splice_common.peak_rss_bytes()` a ctypes `GetProcessMemoryInfo` fallback, and record peak RSS in
   `bench_control_plane`.
3. **Gate-1 models on a fast connection** (resumable, sha256-verified):
   `python -I profiling/robust_fetch.py Qwen/Qwen1.5-MoE-A2.7B` · `… deepseek-ai/DeepSeek-V2-Lite` · `… Qwen/Qwen2.5-0.5B`.
   Then smoke-test and run:
   `python -I profiling/profile_moe_locality.py --model Qwen/Qwen1.5-MoE-A2.7B --max-batches 1 --calib-tokens 2048 --eval-tokens 1024`,
   followed by the defaults with `--draft-model Qwen/Qwen2.5-0.5B` (CPU ≈ 15–25 min). Note: Qwen1.5-MoE and
   DeepSeek-V2-Lite are base models, so raw-text corpora are fine for them, unlike Gemma-4-IT.
4. **Install oneAPI** (DPC++ + L0 headers) to run `sycl_usm_probe` (Gate 2 compute-kernel read). **Set up native
   Ubuntu 24.04** for io_uring/dma-buf (charter requirement).
5. **Measure NPU draft latency** (OpenVINO GenAI, small INT4 draft on the NPU) and explore the Gemma-4 assistant
   drafter.
6. Decide whether to enable Intel's Shared GPU Memory Override for experiments (your call; it is a driver
   setting).

### 9. File index (this session)
- Code: `profiling/{profile_moe_locality,moe_trace,moe_analysis,gguf_moe,merge_traces,extra_cache_analysis,bootstrap_ci,a5_preview_report,splice_common,fetch_assets,robust_fetch,env_inventory}.py`,
  `benchmarks/mem_bandwidth.py`,
  `profiling/tests/*` (26 tests), `benchmarks/{bench_nvme_usm,bench_control_plane,sycl_usm_probe}.cpp`,
  `benchmarks/{CMakeLists.txt,run_benchmarks.py,gguf_expert_extents.py,ollama_baseline.py}`,
  `runtime/include/splice/{platform,async_io,level_zero_dyn}.hpp`, `paper/scripts/{io_budget_model,plot_phase1,plot_phase2}.py`.
- Results (`results/raw/`): `env_inventory`, `phase1_gguf_validation_gemma4_26b`, `phase1_moe_locality_gemma4-26b-a4b-q4km_chatcalib`
  (main), `phase1_moe_locality_…_rawtextcalib` (sensitivity), `phase1_bootstrap_ci_gemma4_26b`, `phase1_extra_cache_gemma4_26b`,
  `phase1_a5_preview_gemma4_26b`, `phase1_xpu_crosscheck_gemma4_26b`,
  `phase1_moe_locality_dryrun` (synthetic),
  `phase2_nvme_usm_full` + `phase2_nvme_usm_run2` (repeat), `phase2_control_plane_cpp`, `phase2_level_zero_probe`,
  `phase2_mem_bandwidth_xpu`, `baseline_ollama_gemma4_26b`,
  `analysis_io_budget`.
- Figures and tables: `docs/figures/phase1_gemma4_26b_{caches,dedup,lookahead}.{png,svg}`,
  `docs/figures/phase2_{nvme_qd,miss_rounds}.{png,svg}`, `paper/tables/io_budget.{md,tex}`.
- Raw/ephemeral (not in git): `%TEMP%\splice_runs\` (traces ~100 MB each, raw sweep JSON, logs, token files;
  superseded summaries in `superseded_results\`).
