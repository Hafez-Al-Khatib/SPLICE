# Tier-0 Intel AI Boost NPU Draft-Model Benchmark (`H2`)

Measures cold/warm OpenVINO GenAI compile time, TTFT, per-token decode latency (`p50`/`p99`), short speculative draft bursts (`K=4, 5`), and simultaneous `NPU + iGPU` shared-memory contention on `OpenVINO/Qwen2.5-Coder-0.5B-Instruct-int4-ov`.

## Setup (repo-local `.venv`)
```powershell
uv venv .venv --python 3.11
uv pip install --python .venv openvino openvino-genai huggingface_hub numpy
```

## Run (from a committed tree)
```powershell
.venv\Scripts\python.exe -I benchmarks\npu\bench_npu_draft.py
```

Outputs a single provenance-stamped JSON summary under `results/raw/phase0_npu_draft_*.json` and stores compiled OpenVINO blob caches inside `%TEMP%\splice_runs\ov_cache`.
