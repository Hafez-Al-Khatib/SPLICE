# packer/ (Phase 3, gated)

`pack_moe_blobs.py` is intentionally **not implemented yet**. START_HERE.md §5 forbids starting Phase 3
before Gate 1 (Phase 1 locality on Qwen1.5-MoE / DeepSeek-V2-Lite) and Gate 2 (Phase 2 zero-copy +
throughput) both pass.

Inputs already available for the design:
- Real expert layout of an existing GGUF (`benchmarks/gguf_expert_extents.py`). Gemma-4-26B stores each
  expert as 2 unaligned extents (Q4_K gate_up 2.23 MB + Q8_0 down 2.11 MB). Packed 4 KiB-aligned
  single blobs cut miss-round latency by 4–15% (`results/raw/phase2_nvme_usm_*.json` →
  `derived.packed_vs_real_layout_p50_speedup`).
- Precision must be a **static** per-expert assignment (calibrated hot set → INT4, rest → INT2),
  independent of cache residency, to keep outputs deterministic (handoff errata E7).
- Tier-1 pools must be sharded into ≤ 4 GiB Level Zero allocations (errata E4).
- Planned index header: `(layer_id, expert_id) -> (file_offset, byte_length, precision)`. Offsets and
  lengths must be multiples of 4096.
