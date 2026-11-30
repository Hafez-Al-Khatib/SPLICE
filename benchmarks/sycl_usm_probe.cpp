// SPLICE Gate-2 probe: does an Arc iGPU *SYCL compute kernel* read storage-DMA'd
// sycl::aligned_alloc_shared memory directly with zero host memcpy?
//
// Measures:
//   1. Separate JIT kernel compile warmup on a 4 KiB scratch shared USM buffer (excluded from DMA timing).
//   2. Unbuffered async storage DMA (IoRing / io_uring) straight into 16 x 2 MiB USM shared pages
//      with ZERO prior CPU read or memcpy on the DMA payload.
//   3. Cold first-touch GPU compute kernel verification pass over all 32 MiB (coalesced work-items
//      per block, recomputing splitmix64 and counting mismatching 64-bit words).
//   4. 10 repeated warm GPU compute kernel verification passes for steady-state USM read bandwidth.
//   5. In-place CPU verification of the same USM pages (0 bad words on both CPU and GPU = PASS).
//
// Usage: sycl_usm_probe <pattern file written by bench_nvme_usm --keep-file> [--json PATH]
#include <sycl/sycl.hpp>

#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "splice/async_io.hpp"
#include "splice/platform.hpp"

using namespace splice;

static sycl::device pick_level_zero_gpu(std::string& backend_name) {
  for (const auto& p : sycl::platform::get_platforms()) {
    const std::string pname = p.get_info<sycl::info::platform::name>();
    if (pname.find("Level-Zero") != std::string::npos || pname.find("Level Zero") != std::string::npos) {
      for (const auto& d : p.get_devices(sycl::info::device_type::gpu)) {
        backend_name = pname;
        return d;
      }
    }
  }
  sycl::device d{sycl::gpu_selector_v};
  backend_name = d.get_platform().get_info<sycl::info::platform::name>();
  return d;
}

static const char* usm_type_str(sycl::usm::alloc t) {
  switch (t) {
    case sycl::usm::alloc::host: return "host";
    case sycl::usm::alloc::device: return "device";
    case sycl::usm::alloc::shared: return "shared";
    default: return "unknown";
  }
}

static double launch_verify_kernel(sycl::queue& q, const uint8_t* buf, const uint64_t* offs,
                                   unsigned long long* bad, int nblocks, size_t blk_bytes,
                                   uint64_t seed) {
  constexpr size_t kWgSize = 256;
  constexpr size_t kWgsPerBlock = 32;  // 8192 threads per 2 MiB block -> coalesced 64-bit loads
  constexpr size_t kThreadsPerBlock = kWgSize * kWgsPerBlock;
  for (int i = 0; i < nblocks; ++i) bad[i] = 0;
  const size_t words = blk_bytes / 8;
  const uint64_t t0 = now_ns();
  q.parallel_for(
       sycl::nd_range<1>(static_cast<size_t>(nblocks) * kThreadsPerBlock, kWgSize),
       [=](sycl::nd_item<1> item) {
         const size_t gid = item.get_global_linear_id();
         const size_t b = gid / kThreadsPerBlock;
         const size_t tid = gid % kThreadsPerBlock;
         const uint64_t* w = reinterpret_cast<const uint64_t*>(buf + b * blk_bytes);
         const uint64_t base = offs[b] >> 3;
         unsigned long long local = 0;
         for (size_t i = tid; i < words; i += kThreadsPerBlock) {
           uint64_t x = (base + i) ^ seed;  // splitmix64, identical to platform.hpp
           x += 0x9E3779B97F4A7C15ull;
           x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
           x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
           x ^= x >> 31;
           local += (w[i] != x);
         }
         if (local) {
           sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::global_space>
               acc(bad[b]);
           acc.fetch_add(local);
         }
       })
      .wait();
  return (now_ns() - t0) / 1e3;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::puts("usage: sycl_usm_probe <pattern file written by bench_nvme_usm --keep-file> [--json PATH]");
    return 2;
  }
  const std::string path = argv[1];
  std::string json_out;
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) == "--json" && i + 1 < argc) json_out = argv[++i];
  }

  constexpr uint64_t kSeed = 0x53504c4943450001ull;  // must match bench_nvme_usm kFileSeed
  constexpr size_t kBlk = 2u << 20;
  constexpr int kBlocks = 16;
  const size_t total_bytes = kBlk * kBlocks;

  std::string backend_name;
  sycl::device dev = pick_level_zero_gpu(backend_name);
  sycl::queue q{dev, sycl::property::queue::in_order{}};
  const std::string dev_name = dev.get_info<sycl::info::device::name>();
  const std::string drv_ver = dev.get_info<sycl::info::device::driver_version>();
  std::printf("SYCL backend: %s | device: %s | driver: %s\n", backend_name.c_str(), dev_name.c_str(), drv_ver.c_str());

  // 0) Separate JIT compilation warmup on a 4 KiB scratch shared buffer
  double jit_warmup_us = 0.0;
  {
    auto* wbuf = static_cast<uint8_t*>(sycl::aligned_alloc_shared(4096, 4096, q));
    auto* woff = sycl::malloc_shared<uint64_t>(1, q);
    auto* wbad = sycl::malloc_shared<unsigned long long>(1, q);
    if (!wbuf || !woff || !wbad) {
      std::puts("warmup USM alloc failed");
      return 1;
    }
    woff[0] = 0;
    fill_pattern(wbuf, 0, 4096, kSeed);
    jit_warmup_us = launch_verify_kernel(q, wbuf, woff, wbad, 1, 4096, kSeed);
    sycl::free(wbuf, q);
    sycl::free(woff, q);
    sycl::free(wbad, q);
  }

  // 1) Allocate fresh USM shared pages (never touched by CPU before DMA)
  auto* buf = static_cast<uint8_t*>(sycl::aligned_alloc_shared(65536, total_bytes, q));
  auto* offs = sycl::malloc_shared<uint64_t>(kBlocks, q);
  auto* bad = sycl::malloc_shared<unsigned long long>(kBlocks, q);
  std::string err;
  const std::string be_name = available_backends().front();
  auto rd = make_reader(be_name);
  if (!buf || !offs || !bad || !rd || !rd->open(path, /*direct=*/true, kBlocks + 4, err)) {
    std::printf("setup failed: %s\n", err.c_str());
    return 1;
  }
  const std::string ptr_type = usm_type_str(sycl::get_pointer_type(buf, q.get_context()));
  if (rd->size() < kBlk + 4096) {
    std::printf("pattern file too small (%llu bytes)\n", (unsigned long long)rd->size());
    rd->close();
    sycl::free(buf, q); sycl::free(offs, q); sycl::free(bad, q);
    return 1;
  }

  // 2) Storage DMA straight into USM shared pages (unbuffered async reads, no host staging buffer)
  std::mt19937_64 rng(7);
  for (int i = 0; i < kBlocks; ++i) {
    offs[i] = (rng() % ((rd->size() - kBlk) / 4096)) * 4096;
    bad[i] = 0;
    if (!rd->enqueue({offs[i], (uint32_t)kBlk, buf + (size_t)i * kBlk, (uint64_t)i}, err)) {
      std::printf("enqueue error: %s\n", err.c_str());
      rd->close();
      sycl::free(buf, q); sycl::free(offs, q); sycl::free(bad, q);
      return 1;
    }
  }
  const uint64_t t_io0 = now_ns();
  if (!rd->submit(err)) {
    std::printf("submit error: %s\n", err.c_str());
    rd->close();
    sycl::free(buf, q); sycl::free(offs, q); sycl::free(bad, q);
    return 1;
  }
  ReadDone done[64];
  uint64_t io_errors = 0;
  for (int got = 0; got < kBlocks;) {
    int n = rd->reap(done, 64, 1, err);
    if (n < 0) {
      std::printf("I/O error: %s\n", err.c_str());
      rd->close();
      sycl::free(buf, q); sycl::free(offs, q); sycl::free(bad, q);
      return 1;
    }
    for (int j = 0; j < n; ++j) {
      if (done[j].error || (uint64_t)done[j].bytes != kBlk) ++io_errors;
    }
    got += n;
  }
  const double dma_us = (now_ns() - t_io0) / 1e3;
  const double dma_gbps = total_bytes / (dma_us * 1e-6) / 1e9;

  // 3) Cold first-touch GPU compute kernel reads freshly DMA'd USM pages with zero prior CPU read/copy
  const double cold_us = launch_verify_kernel(q, buf, offs, bad, kBlocks, kBlk, kSeed);
  const double cold_gbps = total_bytes / (cold_us * 1e-6) / 1e9;
  unsigned long long gpu_bad = 0;
  for (int i = 0; i < kBlocks; ++i) gpu_bad += bad[i];

  // 4) 10 warm GPU compute kernel reads over the same USM buffer
  std::vector<double> warm_us, warm_gbps;
  unsigned long long warm_bad = 0;
  for (int rep = 0; rep < 10; ++rep) {
    const double dt_us = launch_verify_kernel(q, buf, offs, bad, kBlocks, kBlk, kSeed);
    warm_us.push_back(dt_us);
    warm_gbps.push_back(total_bytes / (dt_us * 1e-6) / 1e9);
    for (int i = 0; i < kBlocks; ++i) warm_bad += bad[i];
  }
  const Stats warm_us_stats = summarize(warm_us);
  const Stats warm_gbps_stats = summarize(warm_gbps);

  // 5) CPU verifies the exact same USM shared pages in place
  uint64_t cpu_bad = 0;
  for (int i = 0; i < kBlocks; ++i) cpu_bad += verify_pattern(buf + (size_t)i * kBlk, offs[i], kBlk, kSeed, 1);

  const bool pass = (io_errors == 0 && gpu_bad == 0 && warm_bad == 0 && cpu_bad == 0 && ptr_type == "shared");
  std::printf(
      "zero-copy SYCL check: %s (ptr=%s, io_err=%llu, gpu_bad=%llu, cpu_bad=%llu)\n"
      "  jit_warmup=%.0f us | dma_32MiB=%.0f us (%.2f GB/s) | cold_kernel=%.0f us (%.2f GB/s) | warm_kernel_p50=%.0f us (%.2f GB/s)\n",
      pass ? "PASS" : "FAIL", ptr_type.c_str(), (unsigned long long)io_errors, gpu_bad, (unsigned long long)cpu_bad,
      jit_warmup_us, dma_us, dma_gbps, cold_us, cold_gbps, warm_us_stats.p50, warm_gbps_stats.p50);

  if (!json_out.empty()) {
    Json J;
    J.obj()
        .kv("status", pass ? "PASS" : "FAIL")
        .kv("backend", backend_name)
        .kv("device", dev_name)
        .kv("driver_version", drv_ver)
        .kv("async_io_backend", be_name)
        .kv("usm_pointer_type", ptr_type)
        .kv("blocks", kBlocks)
        .kv("block_bytes", (uint64_t)kBlk)
        .kv("total_bytes", (uint64_t)total_bytes)
        .kv("io_errors", io_errors)
        .kv("gpu_bad_words", (uint64_t)gpu_bad)
        .kv("warm_gpu_bad_words", (uint64_t)warm_bad)
        .kv("cpu_bad_words", cpu_bad)
        .kv("jit_warmup_us", jit_warmup_us)
        .kv("dma_us", dma_us)
        .kv("dma_GBps", dma_gbps)
        .kv("cold_dma_to_kernel_us", cold_us)
        .kv("cold_dma_to_kernel_GBps", cold_gbps)
        .stats("warm_kernel_read_us", warm_us_stats)
        .stats("warm_kernel_read_GBps", warm_gbps_stats)
        .kv("peak_rss_bytes", peak_rss_bytes())
        .end();
    std::ofstream jf(json_out);
    if (!jf) {
      std::printf("failed to open JSON output: %s\n", json_out.c_str());
      rd->close();
      sycl::free(buf, q); sycl::free(offs, q); sycl::free(bad, q);
      return 1;
    }
    jf << J.str() << '\n';
    std::printf("JSON -> %s\n", json_out.c_str());
  }

  rd->close();
  sycl::free(buf, q);
  sycl::free(offs, q);
  sycl::free(bad, q);
  return pass ? 0 : 1;
}
