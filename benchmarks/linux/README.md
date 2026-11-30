# Linux `io_uring` & Level Zero Validation (`H3`)

## Prerequisites (Ubuntu 24.04+)
```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends build-essential cmake pkg-config liburing-dev python3
```
For native Intel Level Zero GPU/NPU USM validation on bare-metal Ubuntu 24.04, also install the Intel GPU compute runtime / `level-zero` loader (`libze_loader.so.1` + `/dev/dri/renderD*` + `/dev/accel/accel0` permissions).

## Running
From the repository root (committed tree so `git.dirty` is `false`):
```bash
bash benchmarks/linux/run_linux_iouring.sh
```

- **WSL2 (`Ubuntu-24.04`)**: Validates `io_uring` + `threadpool` compilation, `O_DIRECT` async alignment, and zero-error pattern verification on `/tmp/splice_runs` (ext4). Emits `results/raw/phase2_linux_iouring_functional_wsl2_<utc>.json` with `virtualized_io: true` and `paper_timing_eligible: false` so `paper/scripts/*.py` (`phase2_nvme_usm_*.json`) never mix virtualized WSL2 I/O with bare-metal numbers.
- **Native Ubuntu 24.04**: Emits `results/raw/phase2_linux_iouring_functional_linux_native_<utc>.json` with `virtualized_io: false` and `paper_timing_eligible: true`. The Phase 2 paper scripts (`plot_phase2.py`, `io_budget_model.py`) read only `phase2_nvme_usm_*` (Windows IoRing) today; teach them to read this file, filtered by `backend == "io_uring"`, before citing Linux numbers.
- The test file lives in `/tmp/splice_runs`. On distributions where `/tmp` is `tmpfs`, set `SPLICE_RUN_DIR` to a directory on the NVMe drive, since `O_DIRECT` is not supported on `tmpfs`.
