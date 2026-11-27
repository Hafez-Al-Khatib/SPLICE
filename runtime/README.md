# runtime/

Platform-isolated building blocks shared by the benchmarks and the future engine (Phase 3, gated).

| Header | Purpose | Backends |
|---|---|---|
| `include/splice/async_io.hpp` | `AsyncReader`: enqueue / submit / reap of direct (unbuffered) 4 KiB-aligned reads | Windows **IoRing** (`CreateIoRing`), Windows **IOCP** (overlapped `ReadFile`), Linux **io_uring** (liburing, when headers exist), POSIX thread-pool `pread` fallback |
| `include/splice/level_zero_dyn.hpp` | Level Zero loaded at run time (no oneAPI SDK needed): device/driver enumeration, `zeMemAllocShared/Host/Device`, immediate copy lists; `zeInitDrivers(GPU\|NPU)` for processes that need both iGPU and NPU | `ze_loader.dll` / `libze_loader.so.1` |
| `include/splice/platform.hpp` | timing, page-aligned allocation, deterministic test patterns, JSON writer, storage introspection (sector size, max transfer, NVMe temperature) | Windows / Linux |

Notes learned on the testbed (see docs/EXPERIMENTS_LOG.md):
- `zeInit(0)` silently drops the NPU (its driver returns `ZE_RESULT_ERROR_UNINITIALIZED`), and
  `zeInit(VPU_ONLY)` hides the GPU. Init flags are sticky per process. Use `zeInitDrivers` with
  GPU|NPU flags.
- The iGPU's `maxMemAllocSize` is 4 GiB − 8 KiB, so the Tier-1 cache and ring buffer must be
  multiple ≤ 4 GiB USM pools.
- The NVMe adapter's MaximumTransferLength is 2 MiB, so larger reads are split by the driver. 2–4 MiB
  requests with QD ≥ 2–4 saturate the SSD (~5.2 GB/s).
