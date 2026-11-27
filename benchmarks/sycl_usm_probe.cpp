// SPLICE Gate-2 probe: does an Arc iGPU *SYCL kernel* read storage-DMA'd sycl::malloc_shared memory
// correctly, with no host memcpy?  bench_nvme_usm validates the same idea with the Level Zero copy
// engine; this probe closes the loop with a compute kernel.
//
// Build: only with a SYCL compiler (Intel oneAPI DPC++, `icpx -fsycl`); benchmarks/CMakeLists.txt adds
// the target when CMAKE_CXX_COMPILER_ID is IntelLLVM.
// STATUS 2026-11-27: written against SYCL 2020 but NOT compiled or run — there is no SYCL compiler on
// the testbed (docs/ARTIFACT_APPENDIX.md). Expect small fixes on first build.
//
// Usage: bench_nvme_usm --keep-file ...   (creates the pattern file)
//        sycl_usm_probe <that file>
#include <sycl/sycl.hpp>

#include <cstdio>
#include <random>

#include "splice/async_io.hpp"
#include "splice/platform.hpp"

using namespace splice;

int main(int argc, char** argv) {
  if (argc < 2) { std::puts("usage: sycl_usm_probe <pattern file written by bench_nvme_usm --keep-file>"); return 2; }
  const std::string path = argv[1];
  constexpr uint64_t kSeed = 0x53504c4943450001ull;  // must match bench_nvme_usm kFileSeed
  constexpr size_t kBlk = 2u << 20;
  constexpr int kBlocks = 16;
  constexpr int kLanes = 256;  // work-items per block
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  std::printf("SYCL device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  auto* buf = static_cast<uint8_t*>(sycl::aligned_alloc_shared(65536, kBlk * kBlocks, q));
  auto* offs = sycl::malloc_shared<uint64_t>(kBlocks, q);
  auto* bad = sycl::malloc_shared<unsigned long long>(kBlocks, q);
  std::string err;
  auto rd = make_reader(available_backends().front());
  if (!buf || !offs || !bad || !rd || !rd->open(path, /*direct=*/true, kBlocks + 4, err)) {
    std::printf("setup failed: %s\n", err.c_str());
    return 1;
  }
  // 1) storage DMA straight into USM shared pages (unbuffered async reads, no staging buffer)
  std::mt19937_64 rng(7);
  for (int i = 0; i < kBlocks; ++i) {
    offs[i] = (rng() % ((rd->size() - kBlk) / 4096)) * 4096;
    bad[i] = 0;
    rd->enqueue({offs[i], (uint32_t)kBlk, buf + (size_t)i * kBlk, (uint64_t)i}, err);
  }
  rd->submit(err);
  ReadDone done[64];
  for (int got = 0; got < kBlocks;) {
    int n = rd->reap(done, 64, 1, err);
    if (n < 0) { std::printf("I/O error: %s\n", err.c_str()); return 1; }
    got += n;
  }
  // 2) GPU kernel recomputes the deterministic pattern and counts mismatching 64-bit words
  const uint64_t t0 = now_ns();
  q.parallel_for(sycl::range<1>(kBlocks * kLanes), [=](sycl::id<1> gid) {
     const size_t b = gid[0] / kLanes, lane = gid[0] % kLanes;
     const uint64_t* w = reinterpret_cast<const uint64_t*>(buf + b * kBlk);
     const uint64_t base = offs[b] >> 3;
     const size_t words = kBlk / 8, per = words / kLanes;
     unsigned long long local = 0;
     for (size_t i = lane * per; i < (lane + 1) * per; ++i) {
       uint64_t x = (base + i) ^ kSeed;  // splitmix64, identical to platform.hpp
       x += 0x9E3779B97F4A7C15ull;
       x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
       x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
       x ^= x >> 31;
       local += (w[i] != x);
     }
     sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device> acc(bad[b]);
     acc.fetch_add(local);
   }).wait();
  const double kernel_us = (now_ns() - t0) / 1e3;
  unsigned long long gpu_bad = 0;
  for (int i = 0; i < kBlocks; ++i) gpu_bad += bad[i];
  uint64_t cpu_bad = 0;
  for (int i = 0; i < kBlocks; ++i) cpu_bad += verify_pattern(buf + (size_t)i * kBlk, offs[i], kBlk, kSeed, 1);
  std::printf("zero-copy SYCL check: %s  (gpu bad words %llu, cpu bad words %llu, kernel %.0f us for %d MiB)\n",
              (gpu_bad == 0 && cpu_bad == 0) ? "PASS" : "FAIL", gpu_bad, (unsigned long long)cpu_bad, kernel_us,
              (int)(kBlk * kBlocks >> 20));
  sycl::free(buf, q);
  sycl::free(offs, q);
  sycl::free(bad, q);
  return (gpu_bad == 0 && cpu_bad == 0) ? 0 : 1;
}
