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

WORK_REPO="${REPO_ROOT}"
LINUX_CLONE=""
if [ "${IS_WSL}" -eq 1 ] && ! git -C "${REPO_ROOT}" rev-parse HEAD >/dev/null 2>&1; then
  # Windows git worktrees embed a Windows path in .git (gitdir: C:/...) that Linux git cannot
  # resolve over /mnt/c; clone the committed branch to ext4 so CMake & splice_common record git.commit.
  # Follow the worktree's own `gitdir:` pointer instead of assuming where the worktree lives.
  WT_GITDIR_WIN="$(sed -n 's|^gitdir: *||p' "${REPO_ROOT}/.git" | tr -d '\r\n')"
  if [ -z "${WT_GITDIR_WIN}" ]; then
    echo "[SPLICE H3] ERROR: ${REPO_ROOT}/.git is not a worktree pointer and git cannot read it" >&2
    exit 1
  fi
  WT_GITDIR="$(wslpath -u "${WT_GITDIR_WIN}")"
  MAIN_REPO="$(cd "${WT_GITDIR}/../../.." && pwd)"   # <main>/.git/worktrees/<id> -> <main>
  BRANCH="$(tr -d '\r\n' < "${WT_GITDIR}/HEAD" | sed 's|^ref: refs/heads/||')"
  echo "[SPLICE H3] note: measuring the committed tip of ${BRANCH}; uncommitted edits are not included"
  LINUX_CLONE="${RUN_DIR}/repo_linux"
  rm -rf "${LINUX_CLONE}"
  git clone --branch "${BRANCH}" --single-branch "${MAIN_REPO}" "${LINUX_CLONE}"
  WORK_REPO="${LINUX_CLONE}"
fi

cleanup() {
  rm -f "${TEST_FILE}"
  if [ -n "${LINUX_CLONE}" ]; then
    rm -rf "${LINUX_CLONE}"
  fi
}
trap cleanup EXIT

echo "[SPLICE H3] repo=${WORK_REPO} run_dir=${RUN_DIR} is_wsl=${IS_WSL}"
cmake -S "${WORK_REPO}/benchmarks" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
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
  exit 1
fi

if [ "${IS_WSL}" -eq 1 ]; then
  # WSL2 I/O is virtualised: emit phase2_linux_iouring_functional_wsl2_* so paper scripts'
  # phase2_nvme_usm_* globs never mistake virtualised numbers for native hardware sweeps.
  python3 -I "${WORK_REPO}/benchmarks/run_benchmarks.py" --linux-functional-json "${RAW_NVME}" --tag wsl2
else
  # Emit under phase2_linux_iouring_functional_linux_native_* to avoid colliding with Windows
  # phase2_nvme_usm_* globs in plot_phase2.py (which filters backend == "ioring").
  python3 -I "${WORK_REPO}/benchmarks/run_benchmarks.py" --linux-functional-json "${RAW_NVME}" --tag linux_native
fi
if [ "${WORK_REPO}" != "${REPO_ROOT}" ]; then
  mkdir -p "${REPO_ROOT}/results/raw"
  cp -f "${WORK_REPO}"/results/raw/phase2_linux_iouring_functional_*.json "${REPO_ROOT}/results/raw/"
fi

echo "[SPLICE H3] complete."
