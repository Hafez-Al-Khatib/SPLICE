#!/usr/bin/env bash
# SPLICE H3 — Linux io_uring build, functional/native verification, and provenance summary.
# Safe to run on both bare-metal Ubuntu 24.04+ and WSL2 Ubuntu-24.04 (builds & stages test file in
# /tmp/splice_runs on ext4 so O_DIRECT works and Windows/9pfs mounts are never stressed).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="${SPLICE_RUN_DIR:-/tmp/splice_runs}"
BUILD_DIR="${RUN_DIR}/build_linux"
TEST_FILE="${RUN_DIR}/splice_nvme_testfile.bin"
mkdir -p "${RUN_DIR}"

IS_WSL=0
if grep -qiE "microsoft|wsl" /proc/sys/kernel/osrelease 2>/dev/null; then
  IS_WSL=1
fi

echo "[SPLICE H3] repo=${REPO_ROOT} run_dir=${RUN_DIR} is_wsl=${IS_WSL}"
cmake -S "${REPO_ROOT}/benchmarks" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RAW_NVME="${RUN_DIR}/bench_nvme_usm_linux_${STAMP}.json"

# Bounded run: 2 GiB file in /tmp (ext4), 0.25 GiB or 1.5 s per config, deleted at exit.
"${BUILD_DIR}/bench_nvme_usm" \
  --file "${TEST_FILE}" \
  --file-gib 2 \
  --bytes-per-cfg-gib 0.25 \
  --max-secs 1.5 \
  --quick \
  --json "${RAW_NVME}"

if [ -e "${TEST_FILE}" ]; then
  echo "[SPLICE H3] ERROR: test file ${TEST_FILE} was not deleted!" >&2
  rm -f "${TEST_FILE}"
  exit 1
fi

if [ "${IS_WSL}" -eq 1 ]; then
  # WSL2 I/O is virtualised: emit phase2_linux_iouring_functional_wsl2_* so paper scripts'
  # phase2_nvme_usm_* globs never mistake virtualised numbers for native hardware sweeps.
  python3 -I "${REPO_ROOT}/benchmarks/run_benchmarks.py" --linux-functional-json "${RAW_NVME}" --tag wsl2
else
  python3 -I "${REPO_ROOT}/benchmarks/run_benchmarks.py" --nvme-json "${RAW_NVME}" --tag linux_native
fi

echo "[SPLICE H3] complete."
