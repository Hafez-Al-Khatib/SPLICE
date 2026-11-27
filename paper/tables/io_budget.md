Fitted from measured miss rounds (phase2_nvme_usm_run2_20261127T011621Z.json): round latency = 0.41 ms + M*B / 5.17 GB/s. Single-token decode (K=1), Tier-2 IQ2_XXS experts, NVMe I/O only (no compute, no Tier-0 work).

| Model | IQ2 expert | Tier-1 hit rate | misses/layer | MB/token | tok/s (serial I/O) | tok/s (perfect overlap) |
|---|---|---|---|---|---|---|
| Qwen1.5-MoE-A2.7B | 2.23 MB | 0% | 4.0 | 214 | 19.5 | 24.1 |
| Qwen1.5-MoE-A2.7B | 2.23 MB | 30% | 2.8 | 150 | 25.8 | 34.5 |
| Qwen1.5-MoE-A2.7B | 2.23 MB | 50% | 2.0 | 107 | 32.8 | 48.3 |
| Qwen1.5-MoE-A2.7B | 2.23 MB | 70% | 1.2 | 64 | 45.1 | 80.5 |
| Qwen1.5-MoE-A2.7B | 2.23 MB | 90% | 0.4 | 21 | 72.0 | 241.4 |
| DeepSeek-V2-Lite | 2.23 MB | 0% | 6.0 | 348 | 12.8 | 14.9 |
| DeepSeek-V2-Lite | 2.23 MB | 30% | 4.2 | 244 | 17.3 | 21.2 |
| DeepSeek-V2-Lite | 2.23 MB | 50% | 3.0 | 174 | 22.6 | 29.7 |
| DeepSeek-V2-Lite | 2.23 MB | 70% | 1.8 | 104 | 32.5 | 49.5 |
| DeepSeek-V2-Lite | 2.23 MB | 90% | 0.6 | 35 | 57.9 | 148.6 |
| Qwen3-30B-A3B | 1.22 MB | 0% | 8.0 | 467 | 9.1 | 11.1 |
| Qwen3-30B-A3B | 1.22 MB | 30% | 5.6 | 327 | 12.1 | 15.8 |
| Qwen3-30B-A3B | 1.22 MB | 50% | 4.0 | 234 | 15.5 | 22.2 |
| Qwen3-30B-A3B | 1.22 MB | 70% | 2.4 | 140 | 21.5 | 36.9 |
| Qwen3-30B-A3B | 1.22 MB | 90% | 0.8 | 47 | 35.1 | 110.8 |
| Gemma-4-26B-A4B | 1.54 MB | 0% | 8.0 | 369 | 12.0 | 14.0 |
| Gemma-4-26B-A4B | 1.54 MB | 30% | 5.6 | 258 | 16.1 | 20.1 |
| Gemma-4-26B-A4B | 1.54 MB | 50% | 4.0 | 184 | 20.9 | 28.1 |
| Gemma-4-26B-A4B | 1.54 MB | 70% | 2.4 | 111 | 29.8 | 46.8 |
| Gemma-4-26B-A4B | 1.54 MB | 90% | 0.8 | 37 | 51.8 | 140.4 |

## From measured routing traces (Phase 1) x measured NVMe rounds (Phase 2)
K-token windows assume every draft token is accepted; divide by expected accepted tokens per step for a real speculative decoder.

**gemma4-26b-a4b-q4km** (trace `phase1_moe_locality_gemma4-26b-a4b-q4km_chatcalib_20261127T021832Z.json`; IQ2 expert 1.54 MB; all accepted, i.e. upper bound for K>1)

| Tier-1 capacity | K | expert fetches/token | I/O rounds/token | misses/round | tok/s serial I/O | tok/s perfect overlap |
|---|---|---|---|---|---|---|
| 0% | 1 | 240.0 | 30.00 | 8.00 | 12.0 | 14.0 |
| 0% | 2 | 190.2 | 15.00 | 12.68 | 16.0 | 17.7 |
| 0% | 4 | 143.2 | 7.50 | 19.09 | 22.0 | 23.5 |
| 0% | 8 | 102.8 | 3.75 | 27.42 | 31.2 | 32.8 |
| 10% | 1 | 105.8 | 28.76 | 3.68 | 23.2 | 31.8 |
| 10% | 2 | 96.3 | 14.89 | 6.46 | 28.9 | 35.0 |
| 10% | 4 | 87.5 | 7.49 | 11.68 | 34.4 | 38.5 |
| 10% | 8 | 72.2 | 3.75 | 19.26 | 43.6 | 46.6 |
| 20% | 1 | 53.7 | 22.46 | 2.39 | 39.9 | 62.7 |
| 20% | 2 | 51.6 | 13.48 | 3.83 | 48.1 | 65.3 |
| 20% | 4 | 48.1 | 7.30 | 6.59 | 58.0 | 70.1 |
| 20% | 8 | 43.7 | 3.74 | 11.69 | 69.1 | 77.1 |
| 30% | 1 | 32.0 | 16.46 | 1.95 | 61.8 | 105.2 |
| 30% | 2 | 31.1 | 11.08 | 2.81 | 72.8 | 108.3 |
| 30% | 4 | 29.5 | 6.66 | 4.43 | 87.2 | 114.1 |
| 30% | 8 | 27.1 | 3.62 | 7.48 | 105.0 | 124.2 |
