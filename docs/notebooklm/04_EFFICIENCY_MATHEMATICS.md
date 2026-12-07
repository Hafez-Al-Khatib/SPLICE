# SPLICE Efficiency Mathematics: The Formulas Behind Every Speed Argument

*Source pack for NotebookLM, file 4 of 10. Each section gives a formula, explains it in words, and works it through with the project's real numbers.*

**Evidence labels:**
- **MEASURED** inputs come from result files.
- **MODEL** results are computed from measured inputs.
- **DERIVED HERE** marks a calculation first made in this pack from measured inputs. It should be re-checked before it goes into a paper.

## 0. Notation

| Symbol | Meaning | Gemma-4-26B value |
|---|---|---|
| L | number of MoE layers | 30 |
| E | experts per layer | 128 |
| k | experts chosen per token per layer | 8 |
| B | bytes per expert | 4.34 MB as shipped (Q4_K + Q8_0); 1.54 MB at IQ2 |
| BW | SSD read bandwidth | 5.17 GB/s (MEASURED fit; peak 5.235) |
| t0 | fixed cost of one batched SSD read round | 0.33–0.41 ms (MEASURED fits, see §2) |
| h | Tier-1 cache hit rate | 0.776 for LRU at 20% capacity (MEASURED) |
| C | cache slots per layer | 26 at 20% of E |
| α | draft acceptance rate | 0.754 (MEASURED on Qwen) |
| K | token positions verified per window | 1 to 5 |
| F_K | expert fetches per window of K positions | from traces |
| R_K | synchronous I/O rounds per window | from traces |

## 1. Bytes per token: why MoE makes SSD streaming plausible

**Formula:** expert bytes per token, with no cache = L × k × B.

**Gemma-4 as shipped:** 30 × 8 × 4.34 MB = 1.04 GB of expert weights per token. At 5.17 GB/s that is about 0.2 s per token, or about 5 tok/s from the SSD alone, with no cache.

**With a cache**, only misses go to the SSD:

- misses per token = L × k × (1 − h)
- SSD bytes per token = L × k × (1 − h) × B

**Gemma-4, LRU at 20% capacity:** 240 × (1 − 0.776) ≈ 53.7 misses per token, which matches the MEASURED trace value of 53.7.

- As shipped: 53.7 × 4.34 MB = 233 MB per token.
- At IQ2: 53.7 × 1.54 MB = 82.7 MB per token.

**A dense model** of the same total size would need all of its weights every token, about 18 GB at 4-bit. That is why streaming a dense model from an SSD gives less than one token per second, while an MoE can plausibly reach tens.

## 2. The cost of one SSD read round

**Formula (MEASURED fit):** t_round(M) = t0 + M × B ÷ BW, where M experts are read together in one batch.

There are two fits in the project:

| Fit | t0 | Per-expert term | Used where |
|---|---|---|---|
| Global fit over all block sizes (I/O-budget table) | 0.41 ms | B ÷ 5.17 GB/s | the I/O ceiling tables |
| Fit on packed 2.23 MB blobs, M = 1–32 | 0.33 ms | 0.43 ms per expert | design v2's I/O-time model |

**Check against the measurement:** packed 2.23 MB, M = 8 gives 0.33 + 8 × 0.43 = 3.77 ms. MEASURED: 3.79 ms.

**What the formula says:**
- At M = 1, the fixed cost t0 is about 43% of the round (0.33 of 0.76 ms). Single-expert reads waste much of the SSD's capacity.
- At M = 8 it is under 10%.
- Batching more experts per round is valuable, but only until the bandwidth term dominates.
- This is why "fewer rounds" and "fewer bytes" are separate goals. Fewer rounds removes the fixed cost and the waiting; fewer bytes removes the transfer time.

**Queue depth:** with one read outstanding, a 2 MiB read reaches only 2.60 GB/s. With 2 or more outstanding, it reaches about 5.0–5.2 GB/s (MEASURED). A round with M ≥ 2 experts is therefore issued as M parallel requests.

## 3. The SSD-bound decode speed

**Serial formula** (compute waits for every round):

- I/O time per token: T_io = R × t0 + misses × B ÷ BW
- tok/s ≤ 1 ÷ T_io

**Perfect-overlap formula** (rounds fully hidden behind compute):

- tok/s ≤ BW ÷ (misses × B)

**Gemma-4, LRU 20%, K = 1, IQ2 experts:** R = 22.46 rounds per token (layers with at least one miss) and 53.7 misses per token.

- Round overhead: 22.46 × 0.41 ms = 9.2 ms.
- Transfer: 82.7 MB ÷ 5.17 GB/s = 16.0 ms.
- **Serial:** T_io = 25.2 ms, about **40 tok/s**. The MODEL table gives 39.9.
- **Perfect overlap:** 16.0 ms, about **62.5 tok/s**. The MODEL table gives 62.7.

**With the shipped 4-bit experts (DERIVED HERE):**
- Transfer: 233 MB ÷ 5.17 GB/s = 45.1 ms.
- Serial: 45.1 + 9.2 = 54.3 ms, about 18 tok/s.
- Bytes only: about 22 tok/s.

**The I/O ceiling for other models** (MODEL, from the I/O-budget table, IQ2 experts, K = 1, serial):

| Model | Hit rate 0% | 30% | 50% | 70% |
|---|---|---|---|---|
| Qwen1.5-MoE | 19.5 | 25.8 | 32.8 | 45.1 |
| DeepSeek-V2-Lite | 12.8 | 17.3 | 22.6 | 32.5 |
| Qwen3-30B-A3B | 9.1 | 12.1 | 15.5 | 21.5 |
| Gemma-4-26B | 12.0 | 16.1 | 20.9 | 29.8 |

The hit rates in that table are assumed, not measured, except for Gemma.

**Important:** these are ceilings from SSD I/O alone. They ignore compute, RAM traffic, control-plane time and tail stalls.

## 4. The RAM bandwidth roofline

**Formula:** tok/s ≤ RAM bandwidth ÷ bytes read from RAM per token.

Gemma-4 reads about 1.6 GB of Tier-0 weights per token: attention, dense MLPs and the large tied output layer. It also reads the routed experts: 1.04 GB as shipped, or 0.37 GB at IQ2. The iGPU reads RAM at about 83–85 GB/s (MEASURED; the roofline uses 83 to stay conservative).

- As shipped: 83 ÷ (1.6 + 1.04) ≈ **31 tok/s**.
- IQ2 experts: 83 ÷ (1.6 + 0.37) ≈ **42 tok/s**.

**Combining the SSD and RAM bounds (DERIVED HERE)**, for IQ2 experts with a 20% LRU cache at K = 1:

- RAM time ≈ 1 ÷ 42 = 23.8 ms. SSD time ≈ 25.2 ms.
- **No overlap:** 23.8 + 25.2 = 49 ms, about **20 tok/s**.
- **Full overlap:** max(23.8, 25.2) = 25.2 ms, about **40 tok/s**.

So a realistic envelope for Gemma-4 under SPLICE is roughly **20–40 tok/s before compute inefficiency, against Ollama's measured 14 tok/s with the whole model in RAM**. The two bounds are similar in size, which is why the project says the SSD and RAM are "balanced at about 20% Tier-1". This is a model, not a measurement, and it assumes IQ2 quality is acceptable, which is not yet shown.

## 5. Deduplication across a speculative window

**Formula:** R_dedup = (unique experts needed by K tokens) ÷ (K × k). Lower is better.

**Chance baseline:** if each token picked k of E experts uniformly at random, the expected number of unique experts would be

  E × (1 − (1 − k/E)^K).

| Model, K = 4 | Uniform expectation | Measured unique | Measured R_dedup | Uniform R_dedup |
|---|---|---|---|---|
| Gemma-4 (E 128, k 8) | 128 × (1 − 0.9375⁴) = 29.1 | 19.1 | 0.597 | 0.91 |
| Qwen1.5-MoE (E 60, k 4) | 60 × (1 − (56/60)⁴) = 14.5 | — | 0.816 | 0.904 |
| Granite (E 32, k 8) | 32 × (1 − 0.75⁴) = 21.9 | — | 0.540 | 0.684 |

For Gemma, a second baseline treats tokens as independent but with real expert popularity. It expects 24.5 unique experts, so the observed 19.1 is **22% better than chance**. Consecutive tokens share experts more than popularity alone explains.

**Why dedup helps less once a cache exists:** a cache already captures short-range reuse. At 20% LRU, Gemma's fetches per token fall only from 53.7 (K = 1) to 48.1 (K = 4), −11%, even with every draft accepted. With no cache, they fall 40% (240 → 143).

## 6. Speculation: the acceptance mathematics

**Expected tokens per window.** A window verifies K positions: the current token plus K − 1 drafts. If each draft is accepted with probability α, and acceptance stops at the first rejection (the "geometric" or "iid" model):

  N(α, K) = 1 + α + α² + … + α^(K−1) = (1 − α^K) ÷ (1 − α).

**At α = 0.754, K = 4:** N = 1 + 0.754 + 0.569 + 0.429 = **2.75 tokens per window** (iid model). A 4-position window (3 drafts) was not measured directly. Measured acceptances cluster slightly (with 4 drafts: 3.24 measured vs 3.07 iid), so the project uses 2.75–2.85 as the range (ESTIMATE at the top end).

**Two conventions for K:** the project's acceptance statistics count K as the number of drafts. For K = 4 drafts, the iid prediction is 3.07 tokens per step and the measured value is 3.24. This pack uses K = positions per window throughout.

**Bytes per accepted token:**

  bytes per accepted token = F_K × B ÷ N(α, K), compared with F_1 × B for plain decoding.

**Break-even acceptance** for bytes is where N(α*, K) = F_K ÷ F_1.

| Model (20% cache, K = 4) | F_1 per token | F_4 per window | F_4 ÷ F_1 | Byte break-even α* |
|---|---|---|---|---|
| Gemma-4 | 53.7 | 48.1 × 4 = 192.4 | 3.58 | 0.93 |
| Qwen1.5-MoE | 62.5 | 56.2 × 4 = 224.8 | 3.60 | 0.93 |
| Granite | 123.8 | 77.3 × 4 = 309.2 | 2.50 | 0.69 |

**At the measured α = 0.754 (Qwen):** 224.8 ÷ 2.75 = 81.7 fetches per accepted token, against 62.5. That is **+31%**, or **+26%** at the clustering-adjusted estimate of 2.85 tokens per window.

**Rounds per accepted token:** R_K ÷ N(α, K).
- Qwen: 6.0 × 4 = 24 rounds per window ÷ 2.75 = 8.7, against 23.0. That is **−62%**.
- Gemma: 7.30 × 4 = 29.2 ÷ 2.75 = 10.6, against 22.46. That is −53% (DERIVED HERE).
- Rounds break even when N = 29.2 ÷ 22.46 = 1.30, which happens at α ≈ 0.23. **Speculation reduces rounds at almost any realistic acceptance.**

**I/O time per accepted token** (MODEL, Gemma, with t0 = 0.33 ms and 0.43 ms per expert):
- K = 1: 22.46 × 0.33 + 53.7 × 0.43 = 7.4 + 23.1 = **30.5 ms per token**.
- K = 4 window: 29.2 × 0.33 + 192.4 × 0.43 = 9.6 + 82.7 = **92.4 ms per window**.
- Per accepted token: 92.4 ÷ N(α, 4). This breaks even with 30.5 ms when N = 3.03, so **α* ≈ 0.82**.

| α | N(α, 4) | Gemma bytes vs K = 1 | Gemma rounds vs K = 1 | Gemma I/O time vs K = 1 |
|---|---|---|---|---|
| 1.0 | 4.00 | −11% | −67% | −24% |
| 0.9 | 3.44 | +4% | −62% | −12% |
| 0.8 | 2.95 | +21% | −56% | +2% |
| 0.754 (measured on Qwen) | 2.75 | about +30% | about −53% | about +10% |
| 0.7 | 2.53 | +41% | −49% | +19% |
| 0.6 | 2.18 | +64% | −40% | +39% |

(The α = 0.754 row is DERIVED HERE. The other rows are from design v2.)

**The lesson:** at realistic acceptance, speculation trades extra SSD bytes for fewer synchronous waits. Whether that is a net win depends on how much of the round overhead can be hidden anyway. That is why K must adapt.

## 6b. Simulating speculation with real acceptance (Stage 1, 1 Dec 2026)

The formulas above treat every window as touching K fresh tokens. A trace-driven simulation instead replays Qwen's real per-position acceptance (α = 0.754) and draft confidence through a per-layer LRU cache (20%, C = 12).

One quantity is unknown: which experts a **rejected** draft token would use, because the trace only has the routing of the correct token. So the simulation reports two bounds:
- **Optimistic:** rejected positions route like the correct token. Their experts are needed again in the next window, so they act as free prefetches.
- **Pessimistic:** rejected positions route like a random token from another sequence in the same domain.

| Policy (Qwen, 20% cache) | Bytes vs K = 1 | Rounds vs K = 1 | Modelled time per token with 10 ms per window |
|---|---|---|---|
| K = 1 | — | — | 46.3 ms |
| Fixed K = 4 (pessimistic / optimistic) | +36% / −3% | −61% | 44.0 / 33.7 ms |
| Draft stops when its confidence falls below 0.6 (pess. / opt.) | −1% / −6% | −45% / −47% | 37.2 / 35.7 ms |
| Running-α controller (pess. / opt.) | +12% / −4% | −41% / −43% | 41.4 / 36.9 ms |

The hand calculation above (+26–31% bytes at K = 4) falls between the bounds. The practical rule is to **let the drafter stop on its own confidence**: bytes stay flat and modelled time per token falls 20–29%. Measuring how rejected drafts actually route would narrow the bounds (NOT DONE).

## 7. The adaptive-K rule (PROPOSED formalization)

Choose the K that gives the most accepted tokens per unit of time:

  K* = argmax over K in {1, …, 5} of N(α̂, K) ÷ T(K)

- T(K) = T_verify(K) + T_io(K) + any draft time not hidden behind other work.
- T_io(K) = R_K × t0 + F_K × B ÷ BW, using the *predicted* misses for this window.
- α̂ is a running estimate of acceptance (for example, an exponential moving average).

When α̂ is low, or the predicted misses are high, K* falls to 1.

## 8. Where to run the drafter

**Placement rule:** the drafter can hide behind the target's work if

  (K − 1) × t_draft ≤ T_window (the verify-plus-I/O time of one window).

**Gemma, 20% cache, K = 4 (MODEL):** T_window ≈ 92 ms, so the drafter needs t_draft ≤ 92 ÷ 3 ≈ 30 ms per token.

| Drafter (0.5B INT4) | t_draft (MEASURED) | (K − 1) × t_draft | Fits within 92 ms? |
|---|---|---|---|
| NPU, as exported | 397 ms | 1,191 ms | no, about 13× too slow |
| iGPU | 12.1 ms | 36 ms | yes, but shares the verify engine |
| CPU | 9.6 ms | 29 ms | yes |

**The drafter's RAM traffic:** bytes per draft token × draft tokens per second.
- CPU drafting at full speed: 348.8 MB × 101.6 tok/s ≈ 35 GB/s, about 42% of RAM bandwidth, taken from the iGPU.
- NPU: 348.8 MB × 2.5 tok/s ≈ 0.9 GB/s.
- In practice the drafter only runs K − 1 tokens per window, so its average draw is lower than these peak figures.

## 9. Prefetch economics

**Measured (Gemma, LRU 20%, router lookahead at distance d = 1):**
- 956,747 prefetches, of which 572,705 were used. Precision = 0.60.
- Demand misses fell from 53.7 to 33.4 per token (−38%). Total fetches rose to 91.8 per token (+71%).
- Each wasted prefetch evicted something useful 0.62 times on average (the pollution factor γ).

**Stage 1 result (MODEL, 1 Dec 2026):**
- Neither a separate staging ring nor cold-end insertion beat ordinary insertion at equal capacity.
- What matters is the prefetch width m, meaning how many of the ranked router-lookahead guesses are fetched. The top guesses are precise; the lower ones are not:
  - Qwen: m = 1: −20% stalls for +2% traffic; m = 2: −39% for +6%; m = 4: −68% for +25%.
  - Gemma: m = 2: −13% for +10%; m = 8: −38% for +71%.

So the admission rule below is applied by rank (prefetch the top m), not through a separate ring.

**Admission rule (PROPOSED):** prefetch expert j only if the expected stall saved exceeds the expected cost:

  p_j × S > (1 − p_j) × (B ÷ BW) × (1 + γ)

- p_j is the predicted probability the expert is used.
- S is the stall time saved when the prefetch is useful.
- (B ÷ BW) is the cost of a wasted read; the factor (1 + γ) adds the eviction damage.

A **staging ring** sets γ to zero, because wrong prefetches can no longer evict demand-cached experts. This lowers the threshold and makes prefetching cheaper. Solving the rule for p gives the threshold τ.

**Why lookahead must stay short:** a miss round costs about 0.41 + 2.4 × 1.54 ÷ 5.16 ≈ 1.1 ms (MODEL), about one layer of iGPU decode time at the RAM roofline. Prefetching one or two layers ahead is enough to hide it, and recall falls with distance (0.64, 0.53, 0.45 at d = 1, 2, 3).

## 10. Cache sizing in units of k

**Formula:** C/k = cache slots per layer ÷ experts per token.

| Model | 20% of E | C/k | Consequence |
|---|---|---|---|
| Gemma-4 | 26 | 3.25 | room for about 3 tokens' experts; LRU works |
| Qwen1.5-MoE | 12 | 3.0 | room exists, but routing is flat, so LRU still only reaches 0.35 |
| Granite | 6 | 0.75 | cannot hold one token's experts; LRU degenerates |

The **rule in v2**: budget capacity globally across layers and in units of k, with at least 2k per layer. Layers whose miss curve is flat get fewer slots.

**Working set:** on Gemma-4, a layer touches 49.8 distinct experts in 32 tokens (39% of E), 75.0 in 128 tokens and 96.7 in 512 (MEASURED). Reuse is short-range, which favors LRU over a static set.

**Upper bound:** Belady's optimal policy reaches 0.88 on Gemma at 20% (MEASURED), against LRU's 0.78. That gap is the most any smarter eviction policy could gain.

## 11. The control-plane budget

**Formula:** per-token CPU overhead = L × (per-layer control-plane time).

- The budget is 0.2 ms × 30 layers = 6 ms per token for Gemma.
- MEASURED lookups take ≤ 25 µs p99 per layer, which is ≤ 0.75 ms per token.
- The full CPU router at K = 8 on Gemma takes 435 µs p99 per layer, over budget. This is why router logits come from the iGPU.

## 12. What zero-copy saves (DERIVED HERE)

Staging through ordinary memory moves each streamed byte through RAM twice and reaches the iGPU at only 15.4 GB/s (MEASURED). At 233 MB of misses per token (Gemma, shipped 4-bit, 20% cache), staging would add about 233 MB ÷ 15.4 GB/s ≈ 15 ms per token, plus 233 MB of extra RAM traffic. Zero-copy removes both.

## 13. Statistical confidence

Bootstrap resampling over the 32 evaluation sequences (2,000 resamples, Gemma-4) gives these 95% intervals (MEASURED):

- LRU at 20%: 0.776 [0.769, 0.783]
- Static hot set at 20%: 0.314 [0.292, 0.335]
- K = 4 R_dedup: 0.597 [0.593, 0.600]
- Router lookahead recall: 0.639 [0.634, 0.643]
- Markov recall: 0.300 [0.278, 0.323]

None of the compared intervals overlap, so the main conclusions are not sampling noise for this model and data. Other models have not yet been bootstrapped.
