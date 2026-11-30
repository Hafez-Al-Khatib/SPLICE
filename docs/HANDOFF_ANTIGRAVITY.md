# Handoff to the Antigravity agent

From: Claude Code (SPLICE sessions of 2026-11-27 and 2026-11-30). To: the Antigravity agent working in the
same repository on the same testbed (ASUS Zenbook Duo UX8406CA: Core Ultra 9 285H, Arc 140T, AI Boost NPU,
32 GB LPDDR5X, WD SN740, Windows 11).

These are the tasks Claude could not do: each needs a **system install, admin rights, a different OS or
an owner decision**, which Claude's session rules exclude. Claude keeps working on Phase 1 (profiling the
Gate-1 models) in parallel, so please follow the coordination rules below.

## 0. Read first
1. `START_HERE.md`: charter, the **5 invariants**, the phase gates (§5). Do not start Phase 3 work.
2. `docs/EXPERIMENTS_LOG.md`: TL;DR, gate table, §7 (blocked items), §8 (recommendations).
3. `docs/ARTIFACT_APPENDIX.md`: what is installed, and how every result was produced.

## 1. Rules (non-negotiable)
- **Safety.** No BIOS, driver, kernel or registry changes. No unbounded loops or disk-write sweeps; every
  benchmark is bounded in bytes and seconds. Large logs and traces go to `%TEMP%\splice_runs`
  (`/tmp/splice_runs` on Linux); only compact JSON summaries go to `results/raw/`.
- **Installs need the owner's OK first.** Ask before every system-wide install (oneAPI, OpenVINO, apt
  packages) and say what it is, where it goes and its size. Prefer a fresh venv for Python packages.
  Never install into, or write the path of, any environment outside this repository.
- **Privacy.** No usernames, home paths (`C:\Users\...`) or e-mail addresses in repo files or results.
  `splice_common.write_summary()` scrubs results; check docs by hand. The GitHub repo is **public**.
- **Provenance.** Every result goes through `profiling/splice_common.py:write_summary()` (schema
  `splice-telemetry/1`: git block, hardware, software, command, timing, memory). Run measurements from a
  committed tree so `git.commit` is set and `git.dirty` is false.
- **Invariants that bite here:** zero-copy (no extra weight copies between CPU/NPU/iGPU), native MoE
  sparsity only, deterministic quality first (no top-k dropping or expert substitution).

## 2. Coordination with Claude
- Work on a branch `antigravity/<task>` and open a pull request; **do not push to `main`**.
- Claude is editing `profiling/`, `results/raw/phase1_*` and `docs/EXPERIMENTS_LOG.md`. Don't edit those.
  Write your findings to **`docs/ANTIGRAVITY_LOG.md`** (new file): what ran, exact commands, metrics,
  failures, and the `results/raw/` file names. Claude merges them into the main log.
- You own: `benchmarks/sycl_usm_probe.cpp`, new files under `benchmarks/npu/` and `benchmarks/linux/`, and
  build settings in `benchmarks/CMakeLists.txt` needed for H1–H3.

## 3. Tasks

### H1. SYCL compute-kernel zero-copy check (Gate 2, last open part) — needs oneAPI
`bench_nvme_usm` already proves NVMe DMA into Level Zero shared memory is visible to the CPU and the GPU
*copy engine*. The charter also wants a GPU *compute kernel* to read the DMA'd bytes with no host copy.
1. With the owner's OK, install the **Intel oneAPI Base Toolkit** (DPC++ `icpx` + Level Zero headers;
   ~3–5 GB). Record versions in `docs/ARTIFACT_APPENDIX.md` §B.
2. Configure with icpx (from a oneAPI command prompt):
   `cmake -S benchmarks -B build/sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release`.
   `sycl_usm_probe.cpp` has never been compiled; expect small fixes.
3. `build/bench/Release/bench_nvme_usm.exe --quick --keep-file` keeps its 4 GiB pattern file at
   `%TEMP%\splice_runs\splice_nvme_testfile.bin`; then run `build/sycl/sycl_usm_probe <that file>`.
   Delete the file afterwards.
4. **Done when:** a `results/raw/phase2_sycl_usm_probe_*.json` (add a `--sycl-json` path to
   `benchmarks/run_benchmarks.py`, or write it with `write_summary`) shows 0 bad words over all blocks and
   the device name, with throughput for the DMA → kernel-read path.

### H2. NPU draft-model latency (Tier 0) — needs OpenVINO
SPLICE drafts K = 4–5 tokens on the NPU. Nothing has been measured on the NPU yet (only enumerated: it is
visible through `zeInitDrivers(GPU|NPU)`).
1. With the owner's OK, create a venv at `.venv/` in the repo (git-ignored) and
   `pip install openvino openvino-genai`. Record versions.
2. Get a small INT4 draft model in OpenVINO IR (e.g. a Qwen2.5-0.5B-Instruct INT4 export) and run
   OpenVINO GenAI on `device="NPU"`, batch 1, greedy.
3. Measure: compile/load time, time-to-first-token, per-token decode latency (p50/p99) for 256 tokens,
   and the same on CPU and GPU for comparison. Bound the run (a fixed number of prompts and tokens).
4. **Done when:** `results/raw/phase0_npu_draft_*.json` exists with those metrics, plus a note on whether
   NPU and iGPU can run at the same time without slowing each other (run one decode on each together).
   Put the script in `benchmarks/npu/`.

### H3. Linux io_uring path (charter requirement) — needs Linux
`runtime/include/splice/async_io.hpp` has an io_uring backend that has never been compiled.
1. Preferred: native Ubuntu 24.04 (live USB or dual boot; **owner decision**). Fallback for a *functional*
   test only: WSL2 Ubuntu-24.04 with `sudo apt install build-essential cmake liburing-dev` (owner OK
   needed; WSL I/O is virtualised, so its numbers are not paper numbers).
2. `cmake -S benchmarks -B build/linux && cmake --build build/linux -j`, then
   `build/linux/bench_nvme_usm --quick` and `python3 -I benchmarks/run_benchmarks.py --nvme`.
3. **Done when:** the io_uring backend passes the same checks as IoRing (0 errors, zero-copy check
   PASS where Level Zero exists), and a summary JSON records whether it ran natively or under WSL.

### H4. Gate-1 checkpoints, if Claude's downloads stall
Claude is downloading `Qwen/Qwen1.5-MoE-A2.7B` (28.6 GB) over Wi-Fi at ~0.9 MB/s with
`profiling/robust_fetch.py`. If the owner has a faster connection, run the same command there; it resumes
from the partial files in `~/.cache/splice_models/` and verifies sha256:
`python -I profiling/robust_fetch.py deepseek-ai/DeepSeek-V2-Lite` (31.4 GB) and
`python -I profiling/robust_fetch.py Qwen/Qwen2.5-0.5B` (draft, 1 GB). Do not start two fetchers on the
same repo at once.

## 4. Decisions only the owner can make (please ask, don't decide)
- **License.** The repo is public but `README.md` says the license is still to be decided.
- System installs for H1–H3, and whether to boot Linux.
- Intel's Shared GPU Memory Override (a driver setting): forbidden for agents; owner's call.
