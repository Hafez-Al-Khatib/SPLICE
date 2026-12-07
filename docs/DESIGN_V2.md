# SPLICE design v2: strategy after the Antigravity review (2026-11-30)

This revises the SPLICE design using everything measured up to 30 Nov 2026: the Phase-1 traces (Gemma-4-26B, Granite-3.1-1B), the Phase-2 benchmarks, and Antigravity's H1–H3 runs and review (branch `antigravity/handoff-h1-h3`). Every number below comes from a file in `results/raw/` or is labeled as a model or estimate.

## 0. Bottom line

1. **Keep the core:** zero-copy NVMe → USM → iGPU streaming. It is now validated end to end with a real GPU compute kernel (H1), not only the copy engine.
2. **Drop static hot sets as the Tier-1 policy.** Held-out static@20% is 0.31 (Gemma) and 0.33 (Granite). A dynamic, capacity-aware cache plus router lookahead is the policy that works.
3. **Speculative coalescing is not a free win.** It always cuts synchronous I/O rounds, but cuts bytes only at high acceptance. On Gemma the I/O time per accepted token breaks even at α ≈ 0.82. v2 makes K adaptive and adds **causal window truncation**, a new and exactness-preserving way to stop paying for drafts that will be rejected.
4. **NPU drafting is unresolved, not falsified.** Antigravity measured 2.5 tok/s, but with an asymmetric-INT4 export that the OpenVINO NPU path does not support. Re-measure with a symmetric INT4 export before deciding. The NPU's real argument is that it uses about 1% of DRAM bandwidth while the CPU drafter uses about 42%.
5. **Gate 1 fails on the spec's own model, Qwen1.5-MoE** (flat routing; coalescing passes; measured draft α = 0.754). Caching is a supporting tier, not the headline.
6. **The paper can now be framed:** "what actually works for MoE expert streaming on unified-memory AI PCs, and what doesn't." It has several solid negative findings and one new mechanism. It is workshop-ready after Qwen Gate 1 and the NPU re-run. A top-tier paper still needs the Phase-3 runtime with real baselines.

### Stage-1 update (2026-12-01, simulations; `docs/EXPERIMENTS_LOG.md` top entry)
- **C2 staging ring: dropped.** It is dominated by ordinary insertion at equal capacity. The knob that works is the
  prefetch *width*: top-2 router-lookahead predictions cut Qwen's demand misses 39% for +6% traffic.
- **C4 causal truncation: no gain** over letting the drafter stop on its own confidence (identical results).
  **Adaptive K = draft-confidence stopping**: byte-neutral at worst and −20 to −29% modelled time per token on Qwen
  with real drafts (bounds for rejected-draft routing).
- **Gate 1 in units of k:** LRU lift at C = 2k is 0.58 (Gemma), 0.51 (Granite), 0.15 (Qwen).
- **First-touch:** a fresh USM buffer costs ~1.8× on first GPU read (n = 30); arenas must be allocated once.

### O7 update (2026-12-07, symmetric-INT4 NPU re-run; `docs/ANTIGRAVITY_LOG.md` §4)
- **NPU drafting settled (fails `≤ 30 ms/tok` bar on 13-TOPS Arrow Lake NPU):** Re-exporting `Qwen/Qwen2.5-0.5B` as valid `int4_sym` sped up the NPU **3.1×–4.3×** (`396.8 ms/tok` → **`129.3–129.8 ms/tok` / `7.7 tok/s`** coherent at `group_size=128`; `88.9–91.7 ms/tok` / `10.8–11.2 tok/s` at channel-wise `group_size=-1`, which collapses `0.5B` output quality on NPU/CPU/GPU). Coherent NPU decode remains **13.3× slower than CPU (`9.71 ms/tok`, `99.8 tok/s`)** and **8.5× slower than iGPU (`15.22 ms/tok`, `66.4 tok/s`)**, while NPU+iGPU concurrency stays interference-free (`0.98–1.05` retention). Per §4 C5, the 13-TOPS NPU is **dropped from the critical path**; Phase 3 drafts on the **CPU** (recording DRAM contention).

---

## 1. Review of Antigravity's findings

| # | Antigravity claim | Verdict | Evidence |
|---|---|---|---|
| A1 | NPU autoregressive drafting is "empirically falsified" (2.48 tok/s vs CPU 101.6, iGPU 81.7) | **Overclaimed.** The measurement is real. The conclusion is not supported. | The model is `int4_asym`, group 128 (`openvino_model.xml` rt_info). OpenVINO's NPU GenAI guide requires symmetric INT4. 349 MB per token at 397 ms is an effective 0.88 GB/s, about 100× below LPDDR5X. ITL barely changes with context (512→128) or `NPU_TURBO` (−1.4%), which points to a fixed per-token overhead, not compute or bandwidth. Public reports show a 1.5B model at about 9 tok/s on the Meteor Lake NPU, which is the same 13-TOPS class. |
| A2 | Break-even α* > 1 for the NPU; CPU needs α* ≈ 0.76–0.84 | **Model inputs are unsourced.** | The "K=1 baseline 30.3 tok/s / 33 ms" does not appear in any result file. The analysis also assumes a serial draft→verify pipeline against an in-RAM target. In SPLICE's target regime, decode is I/O-bound (Gemma at 20%: about 30 ms of I/O per token, by the Phase-2 fit), and a drafter on another engine can run in the I/O shadow. |
| A3 | DRAM budget "84.66 GB/s measured STREAM Triad" | **Mislabeled (minor).** | 84.66 is the iGPU *read* rate. iGPU triad is 85.0 and CPU triad is 81.1 GB/s (`phase2_mem_bandwidth_xpu_*`). The conclusion (CPU drafting costs about 35 GB/s, NPU about 0.9 GB/s) still holds. |
| A4 | Gemma capped-RAM throughput envelopes 13–31 tok/s; 60–120 GB MoEs at 1.4–8 tok/s | **Projection, not a measurement.** | No runtime exists yet. Keep these out of any results section. They are fine as motivation if labeled as a model. |
| A5 | `spec_batch_cache_sim` assumes α = 1 | **Confirmed. This is the most important catch.** | Code reads all K tokens as accepted. Re-derived from our JSON in §5.3: break-even α for bytes is 0.93 (Gemma) and 0.69 (Granite). Rounds always win for α ≳ 0.23. |
| A6 | Router prefetch into LRU raises traffic +70.8% (53.75 → 91.80 fetches/token) via eviction pollution | **Confirmed.** Our A2 row already recorded −38% demand misses at +71% traffic; Antigravity adds the mechanism. | 956,747 prefetches, 572,705 useful (precision 0.599), 384,042 wasted (`prefetch_sim.cap20.lru+router_d1`). The proposed staging-ring fix is sound. |
| A7 | Granite LRU < LFU because the capacity is below one token's working set | **Confirmed, and it changes how Gate 1 should be read.** | Granite cap20 gives C = 6 experts per layer with k = 8. One token cannot fit. The "20% of E" criterion compares models with C/k = 0.75 (Granite) and 3.25 (Gemma). |
| A8 | `bench_control_plane.cpp` bugs | **Two latent, one wrong.** | `need[2]` caps E ≤ 128 and `best[32]` caps k ≤ 32. Every model so far fits, so no result changes, but DeepSeek-V3-class (E = 256) would overflow. `sink == 42` is a deliberate anti-dead-code trick, not a bug. |
| A9 | `next_use_times` ignores sequence boundaries; argsort tie-break bias | **Confirmed, minor.** | Affects only the Belady bound and the degenerate C < k case. |
| A10 | Cold first-touch penalty 2.29× (1052 vs 459 µs per 32 MiB) | **Numbers confirmed; the cause is a hypothesis.** | n = 10 warm runs with a single 1.5 ms outlier. "Cold" also includes the first-launch cost. Needs a repeated cold/warm design. |
| A11 | H3 io_uring PASS on WSL2 | **Valid as a functional test only**, as Antigravity itself flagged (`paper_timing_eligible: false`). The glibc `::splice` name-collision fix is a real portability bug fix worth merging. | |
| A12 | NPU + iGPU run concurrently with no interference (retention 1.00–1.06) | **Confirmed. A useful positive finding.** | `phase0_npu_draft_*` concurrency blocks. |
| A13 | Bibliography corrections (Hybe = ISCA '25, Agent.xpu = arXiv 2506.24045, etc.) | **Accepted pending a spot check** before citing. | |

**Antigravity branches are not merged.** `antigravity/handoff-h1-h3` has 12 commits. It touches `runtime/include/splice/*.hpp` and `run_benchmarks.py`, which need review before merging. `antigravity/license` (Apache-2.0) is waiting for your decision.

---

## 2. Problem, restated with what we now know

Serve an MoE larger than the memory budget on a laptop SoC (CPU + iGPU + NPU sharing LPDDR5X, PCIe 4 NVMe) with bit-exact quality. Measured constraints:

- **The SSD costs about 0.33 ms per round plus 0.43 ms per 2.2 MB expert** (Phase-2 fit, M = 1–32). Bytes dominate once M ≳ 1, so *fetching fewer experts* matters more than *fewer rounds*.
- **Routing locality depends strongly on the model.** Gemma-4 (E128, k8) is reuse-friendly (LRU@20% 0.78). Granite (E32, k8) is near-uniform (0.36, Zipf 0.71). Qwen1.5-MoE (E60, k4, plus a shared expert; full run, 40,960 tokens) is the flattest so far: Zipf 0.22, normalized entropy 0.994, LRU@20% 0.35, static held-out 0.22. **Gate 1 fails on it.** Here C = 12 = 3k, so the cause is genuinely flat routing, not the C < k artifact. **Two of three models have flat routing, so the paper should lead with streaming plus lookahead, not with caching.**
- **Router lookahead is strong on every model:** next-layer recall with a budget of m = k candidates is 0.64 (Gemma), 0.89 (Granite) and 0.76 (Qwen; 0.91 at m = 2k). Markov is far behind: 0.30, 0.62 and 0.40.
- **Measured draft acceptance:** Qwen2.5-0.5B → Qwen1.5-MoE top-1 agreement **α = 0.754** (teacher-forced proxy). At that α a K=4 window costs **+26 to +31% SSD bytes** per accepted token and **−62% synchronous rounds**.
- **The model's own next-layer router is the best zero-training predictor**: recall 0.64 (Gemma) and 0.89 (Granite), against Markov 0.30 / 0.62.
- **DRAM bandwidth is shared** (about 81–85 GB/s). Whatever drafts, verifies and DMAs competes for it.

---

## 3. Existing work, and what SPLICE v2 adds

| Related system | What it shares | Why it is not enough for this setting |
|---|---|---|
| MoE-Infinity, ProMoE, AdapMoE, ExpertFlow, Pre-gated MoE | predictive expert prefetch (gate lookahead, activation tracing) | Discrete-GPU PCIe copies; several train predictors (against invariant 2). None quantifies prefetch *pollution* under a byte-bound SSD. |
| HOBBIT | mixed-precision expert offload on llama.cpp | Dynamic precision by cache state, so outputs depend on cache history (against invariant 5). |
| FlashMoE (2601.17063) | SSD-backed edge MoE, learned cache policy | Learned policy; no speculation; no unified-memory zero-copy path. |
| MoE-SpeQ, SP-MoE, SpecMoEOff, MoE-SpAc | speculative decoding + expert offload | Mostly assume high acceptance or GPU-resident drafts. None reports α-aware I/O break-even, and none truncates windows causally to avoid I/O for rejected drafts. |
| Fiddler, KTransformers, MoE-Lightning | CPU/GPU hybrid MoE execution | Model fits in host RAM; discrete GPU. They are the baselines to beat. |
| llm.npu, HeteroLLM, Dovetail, Mirror-SD | NPU/heterogeneous LLM inference and drafting | Mobile SoCs; none combines NPU drafting with SSD expert streaming. |
| LLM-in-a-flash, PowerInfer-2 | flash-resident weights on client devices | Dense models with ReLU-induced sparsity (against invariant 2). |

---

## 4. Proposed design v2

```
                    ┌─────────────────────────────── LPDDR5X (shared, ~81–85 GB/s) ───────────────────────────────┐
  NPU ──────────────┤ C5 Drafter (if the sym-INT4 re-run is fast)        Tier 0: attention, shared experts, routers │
  CPU ──────────────┤ C4 Speculation controller · C2 residency manager · C6 I/O submit (≤ 25 µs/layer measured)     │
  iGPU ─────────────┤ C7 Verify: dense + router GEMV + expert FFN, zero-copy on USM                                │
                    │   Tier 1: demand cache (dynamic, sized in units of k)  │  prefetch staging ring (fixed, FIFO) │
                    └─────────────────────────▲──────────────────────────────────────────────▲─────────────────────┘
                                              │ DMA (IoRing / io_uring), 4 KiB-aligned packed blobs │
  NVMe (Tier 2) ──────────────────────────────┴── C1 expert store: INT4 hot-capable, INT3 cold (static per expert) ─┘
```

### C1 Expert store (Tier 2)
| Variant | Use when | Status |
|---|---|---|
| Packed 4 KiB-aligned blob, one extent per expert | always (4–15% faster than the GGUF layout) | measured |
| Static per-expert precision INT4 / **INT3** cold | default; INT2 cold costs +32% PPL on HumanEval | preview only; needs task accuracy |
| INT2 cold | only with a measured task-accuracy budget | demoted |

### C2 Residency manager (Tier 1), changed
- **Demand cache:** dynamic LRU/LFU. **Capacity is budgeted globally across layers and in units of k**, not as a per-layer % of E. Rule: no layer below 2k. Layers with flat miss curves get fewer slots. This fixes the C < k degeneracy (Granite).
- **Prefetch staging ring (new):** fixed slots, FIFO. Prefetched experts land here and are promoted to the demand cache only on first use. Wasted prefetches can no longer evict demand-cache experts (fixes A6).
- **Admission threshold τ:** prefetch only the top-m lookahead experts whose router probability exceeds τ. τ is tuned to the SSD's per-expert cost, so expected saved stall time must exceed expected wasted bytes.

### C3 Predictor
- **Router lookahead d = 1** (apply layer l+1's router to layer l's hidden state). No training, so invariant 2 holds. Markov is a fallback only.
- **Run the router GEMV on the iGPU** next to the hidden state. This avoids a CPU↔GPU synchronization per layer (Antigravity's E16 point). The CPU then only consumes the top-k ids.

### C4 Speculation controller, new
- **Adaptive K ∈ {1, …, 5}:** choose K each step from a running α estimate and the predicted miss count. Use K = 1 when predicted α is below the break-even (§5.3).
- **Causal window truncation (proposed new mechanism):** during the layer-by-layer verify pass, if the trailing draft positions would need non-resident experts at layer l and their draft confidence is low, drop those positions from the window *before issuing their I/O*. Because attention is causal, dropping later positions does not change any earlier position's output. Verification of the kept prefix is identical, so output stays bit-exact (invariants 1 and 5 hold). The cost is the compute already spent on the dropped positions in layers < l. This attacks the α = 1 problem directly.
- Exact per-layer dedup of the kept positions' experts stays as is.

### C5 Drafter placement, decided by measurement
| Candidate | Measured | For | Against |
|---|---|---|---|
| CPU (OpenVINO, 0.5B INT4) | 9.6 ms/token | fastest | about 35 GB/s DRAM (~42%) plus CPU cores needed for the control plane and I/O |
| iGPU | 12.1 ms/token | fast | competes with verify on the same engine |
| NPU | 397 ms/token **as exported** | about 0.9 GB/s DRAM; runs in parallel without interference | invalid export; re-run with symmetric INT4 |
- **Decision rule:** the NPU drafts if (K−1) × t_draft fits inside the verify-plus-I/O time of a window. At Gemma@20% that is about 92 ms of I/O per K = 4 window (model), so the NPU qualifies at ≤ 30 ms/token. Otherwise draft on the CPU and record the DRAM contention.
- This changes **invariant 3** ("NPU speculative multi-token coalescing K = 4–5") into "speculative coalescing with an adaptive K; drafter on the NPU when measurements allow." **Adopted by the owner on 2026-11-30** (`START_HERE.md` invariant 3, errata E17).

### C6 I/O engine
IoRing (Windows) and io_uring (Linux), QD from the miss count, NVMe thermal guard at 70 °C (already in place).

### C7 Verify / compute
The iGPU runs dense layers and expert FFNs directly on USM. Zero-copy is now validated with a compute kernel (H1 PASS, 0 bad words, corruption self-test passed). The 4 GiB maximum allocation means Tier 1 must be several USM arenas.

### Invariants check
| Invariant | v2 |
|---|---|
| 1 Zero-copy | kept; the staging ring and cache are both USM arenas, promotion is a metadata move |
| 2 Native sparsity, no trained predictors | kept (router lookahead, Markov) |
| 3 NPU K = 4–5 coalescing | **changed (adopted 2026-11-30)**: adaptive K ∈ {1, …, 5}, measured drafter placement |
| 4 < 0.2 ms control plane | kept (lookup p99 ≤ 25 µs measured; adaptive K adds O(K) work) |
| 5 Deterministic quality | kept; causal truncation and static precision are both exact |

---

## 5. Tradeoffs and negative findings

### 5.1 Negative findings (publishable as such)
1. **Static calibrated hot sets fail on held-out data**: 0.31 (Gemma) and 0.33 (Granite) at 20%. Dynamic LRU reaches 0.78 on Gemma.
2. **Naive router prefetch into an LRU cache increases SSD traffic by 71%** (Gemma) and 50% (Granite: 123.8 → 186.0) while cutting demand misses by 38% and 46%.
3. **Markov lookahead is worse than nothing** under LRU (Gemma +81% traffic, +14% demand misses).
4. **K-token coalescing's byte savings need α ≥ 0.93 (Gemma) or 0.69 (Granite).** Round savings are robust.
5. **The NPU as exported is 40× slower than the CPU for a 0.5B draft.** This finding depends on the export format until the re-run.
6. **The routing skew assumption fails on Granite and Qwen1.5-MoE** (Zipf 0.71 and 0.22; normalized entropy 0.945 and 0.994). It holds only on Gemma-4. SPLICE's caching benefit is model-dependent.
7. **INT2 cold experts cost +32% PPL on HumanEval** (naive fake-quant preview). INT3 costs +6%.
8. **The SN740 is a DRAM-less SSD with 33–148 ms tails** (max 740 ms) and 48 → 77 °C under sweeps. Tail latency, not mean bandwidth, bounds p99.

### 5.2 Tradeoffs
| Choice | Gain | Cost |
|---|---|---|
| Dynamic cache vs static | +46 pp hit rate (Gemma) | precision becomes per-expert static, so cache churn cannot change the precision tier |
| Staging ring | no prefetch pollution | ring slots taken from demand capacity |
| Adaptive K / truncation | avoids paying for rejected drafts | lower peak gain at α ≈ 1; wasted compute on truncated positions |
| NPU drafter | frees CPU and DRAM | slower drafts; extra compile time (8.6–37 s cold load) |
| INT3 vs INT2 cold | about 5× smaller quality loss | +50% cold bytes |
| Global k-unit budget | fixes C < k models | allocator complexity; per-layer miss curves needed at calibration |

### 5.3 Acceptance-aware coalescing (from our JSON plus the Phase-2 latency fit)
K = 4, LRU@20%, geometric acceptance, expected tokens per window = (1−α⁴)/(1−α):

| α | Gemma bytes / accepted token | Gemma rounds | Gemma I/O time (model) | Granite bytes |
|---|---|---|---|---|
| 1.0 | −11% | −67% | −24% | −38% |
| 0.9 | +4% | −62% | −12% | −27% |
| 0.8 | +21% | −56% | +2% | −15% |
| 0.7 | +41% | −49% | +19% | −1% |
| 0.6 | +64% | −40% | +39% | +15% |

Break-even points: bytes α* = 0.93 (Gemma, Qwen) and 0.69 (Granite); I/O time α* ≈ 0.82 (Gemma). The I/O-time column uses 0.33 ms per round plus 0.43 ms per 2.2 MB expert, so it applies to Gemma-sized experts only.

**Measured on Qwen1.5-MoE (α = 0.754, clustered acceptances give 2.75–2.85 tokens per 4-position window):** bytes per accepted token +26 to +31%, rounds −62%. So with a realistic 0.5B draft, coalescing buys latency (fewer synchronous rounds) at a byte cost. That is exactly the regime where adaptive K and causal truncation should pay off.

---

## 6. Real contributions (honest rating)

| # | Contribution | Novelty | Evidence today |
|---|---|---|---|
| 1 | **Unified-memory expert streaming:** NVMe DMA directly into iGPU-visible USM, consumed by a compute kernel with no host→device copy; DMA into USM runs at the same speed as into pageable memory | medium (first on an Intel AI PC that we know of; the idea is natural) | strong (Phase 2 plus H1) |
| 2 | **α-aware analysis of speculative expert coalescing:** closed-form break-even for bytes, rounds and time, measured per model | medium–high (the prior SD+offload papers do not report it) | trace-level; needs measured α |
| 3 | **Causal window truncation:** exact, residency-aware shrinking of the verify window | **not supported** (2026-12-01: equivalent to draft-confidence stopping, which is prior art) | simulated, negative |
| 4 | **Prefetch pollution plus the staging-ring fix** on a byte-bound SSD | low–medium: the fix fails; the measured stall-vs-traffic frontier over prefetch width is the result | simulated |
| 5 | **Cross-architecture locality study** with C/k normalization (Gemma, Granite, Qwen, DeepSeek) | medium (useful methodology; the k-unit framing is new) | 2 of 4 models |
| 6 | **AI-PC characterization:** NPU/iGPU concurrency, NPU draft cost, Level Zero quirks, DRAM-less SSD tails, thermals | low–medium (workshop-grade on its own) | strong |
| 7 | Sub-25 µs control plane | low (an enabling result) | strong |

---

## 7. What can be fixed, ranked by value per effort

1. **Done 2026-12-07 (`ANTIGRAVITY_LOG.md` §4; NPU fails `≤ 30 ms/tok`, dropped from critical path).** **Re-run H2 with a symmetric-INT4 NPU export** (`Qwen/Qwen2.5-0.5B`, `--weight-format int4 --sym --ratio 1.0 --group-size 128` and `-1`). Coherent `g128`: NPU `129.3–129.8 ms/tok` (`7.7 tok/s`) vs CPU `9.71 ms/tok` (`99.8 tok/s`), iGPU `15.22 ms/tok` (`66.4 tok/s`). C5 selects the CPU drafter.
2. **Done 2026-12-01 (`spec_sim.py`).** **Make `spec_batch_cache_sim` acceptance-aware:** feed it the measured per-window accepted runs from `acceptance_stats` (already computed when `--draft-model` is given) and report bytes, rounds and time per *accepted* token. *Ours, in profiling/.*
3. **Done 2026-12-01: the ring fails; prefetch width is the knob.** **Simulate the staging ring and the τ admission threshold** in `simulate_cache`. Target: router-lookahead demand-miss reduction (−38%) with total traffic ≤ LRU's.
4. **Done 2026-12-01: no gain over confidence stopping.** **Simulate causal window truncation** on the traces (needs draft confidence per position; the draft run gives it).
5. **Done 2026-12-01 (`stage1_gate_all_*`).** **Express Gate 1 in C/k units** and re-score Gemma, Granite and Qwen. Keep the original %E criterion in the log as well, so nothing is reported selectively.
6. **Done 2026-12-01, except `next_use_times`, which is correct as is.** **Fix the latent bugs:** `need[]` sized from E, k ≤ 32 assert, `next_use_times` per sequence, plot-script file selection by `created_utc`.
7. **Task accuracy for INT3/INT2 cold experts** (GSM8K exact match, HumanEval pass@1), not only perplexity.
8. **Done 2026-12-01: fresh buffer 1,046 µs, reused 670 µs, warm 582 µs (p50, n = 30).** **Repeat the H1 cold/warm measurement** (n ≥ 30, fresh buffer per cold trial) before quoting a first-touch penalty.

---

## 8. Publication evaluation

| Venue tier | Ready? | What is missing |
|---|---|---|
| Workshop (EuroMLSys, MLSys/ASPLOS workshops, HotStorage-style) | **After items 1–3 and Qwen Gate 1** | A clear story: "what works and what does not for MoE streaming on AI PCs." Negative findings 1–5 plus contributions 1, 2 and 4 are enough. |
| Full paper (MLSys, ATC, EuroSys, ASPLOS) | **No, not yet** | (a) Phase-3 runtime with end-to-end tok/s under 4/8/12/16 GB budgets; (b) a model larger than RAM; (c) baselines: llama.cpp `--n-cpu-moe` (CPU and SYCL/Vulkan), KTransformers, HOBBIT and/or FlashMoE where portable; (d) task accuracy plus energy (J/token, because the SSD-energy threat paper exists); (e) Linux bare-metal numbers; (f) the causal-truncation result. A ≥ 1.5× gain over the best baseline at equal memory budget and quality would be the bar. |

**Risks reviewers will raise:**
- "Why not just use more RAM or a smaller quantization?" Answer this with the larger-than-RAM model.
- "The gains are model-dependent." This is true (Granite), so the paper must present it as a finding.
- A single testbed.
- An NPU story that depends on the export format.

---

## 9. Next steps

1. **Done:** Qwen1.5-MoE Gate 1 (fails on caching, passes on dedup; α = 0.754). Decide how Gate 1 is restated (C/k units; streaming and lookahead as the primary claims) before Phase 3.
2. Review and merge `antigravity/handoff-h1-h3` after a code review; decide the license.
3. Implement items 2–5 of §7 in `profiling/moe_analysis.py`, with tests, and re-score all models.
4. Antigravity: symmetric-INT4 NPU re-run (item 1); bare-metal Linux run if you approve a boot.
5. DeepSeek-V2-Lite download (about 31 GB, about 5.5 h at today's speed) for the fourth model.
6. Invariant 3 is decided (adaptive K, adopted 2026-11-30). Start Phase 3: minimal runtime = C1 + C2 + C6 + C7 at K = 1, then C3, then C4/C5. Each step is an ablation row.
7. Write the workshop paper from the measured findings while Phase 3 proceeds.

### Decisions for you
- ~~**Invariant 3:** keep "NPU, K = 4–5" as stated, or switch to "adaptive K, drafter by measurement"?~~ **Decided 2026-11-30: adaptive K, drafter by measurement.**
- **License:** Apache-2.0 (Antigravity's PR) or another license; the repo is public.
- **Cold precision default:** INT3 instead of INT2 (quality vs +50% cold bytes).
