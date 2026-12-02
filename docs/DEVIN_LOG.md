# Devin Engineering Log

## 2026-12-02 — Step 0: cloud environment and baseline

- **Baseline:** `main` at `c743ec5230fe9dab08c962a9af275130e65571fc`; clean during the checks.
- **VM:** Intel Xeon Processor, 8 cores / 8 logical CPUs; 31.34 GiB RAM (33.66 GB); 109.80 GiB free scratch disk (117.90 GB); Ubuntu 22.04.5 LTS. Python 3.13.18, PyTorch 2.8.0+cpu, transformers 4.56.2.
- **Checks:** All 26 discovered tests passed, but this checkout does not meet the brief’s expected count of 39. The tagged synthetic dry run exited successfully and wrote `results/raw/phase1_moe_locality_dryrun_cloud_20261202T012104Z.json` with `git.dirty: false`. Test and dry-run wall times, Python control-plane timings in microseconds, and process memory are machine-dependent. This VM is not the SPLICE hardware testbed.
- **Capacity and baseline deviations:** Scratch disk is below the requested 150 GB; RAM is also below 32 GiB if the RAM threshold is binary. No model weights or datasets were downloaded during Step 0. The tracer documentation describes one resident decoder layer plus embeddings and activations, not a model-specific peak RSS guarantee. The requested design “Stage-1 update (2026-12-01)” and `docs/notebooklm/01_PROJECT_OVERVIEW.md` were not in this checkout. The maintainer approved proceeding from this commit with the 26-test baseline, running models sequentially and deleting weights after each task.

Commands from the repo root, with the uv-created CPython 3.13 virtual environment activated:

```bash
python -m pip install -r profiling/requirements.txt 'torch @ https://download.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl'
export SPLICE_RUN_DIR=/tmp/splice_runs
python -I -m unittest discover -s profiling/tests
python -I profiling/profile_moe_locality.py --dry-run --tag cloud
```

## 2026-12-02 — T4: GitHub Actions build and test workflow

The Linux job installs the pinned Python requirements with the CPU-only torch wheel, caches pip downloads, runs the profiling tests and synthetic smoke check, and builds the C++ benchmarks with GCC and liburing. The Windows job builds the benchmarks with MSVC, without a Level Zero SDK. Neither job runs a hardware benchmark. The workflow records the exact commands and runs on pull requests and pushes to `main` or `devin/**`.

Verification on the workflow commit is recorded in `results/raw/ci_verification_cloud.json`. All declared Linux benchmark targets built in an Ubuntu 24.04 container. The older Ubuntu 22.04 VM package lacks the `io_uring_sqe_set_data64` and `io_uring_cqe_get_data64` helpers in the unchanged runtime header. GitHub showed no Actions run for the workflow-only push, and dispatch could not find the workflow on the default branch; the hosted Linux and MSVC jobs were not verified.
