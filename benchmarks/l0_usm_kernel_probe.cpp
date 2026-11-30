// SPLICE Gate-2 native Level Zero compute-kernel zero-copy probe (no SYCL runtime).
//
// Proves that an Arc iGPU compute kernel compiled from SPIR-V (`zeModuleCreate`) directly reads
// `zeMemAllocShared` USM memory filled by unbuffered async storage DMA (`IoRing` / `io_uring`),
// with zero host memcpy and zero SYCL wrapper overhead.
//
// Usage: l0_usm_kernel_probe <pattern file> [--spv PATH] [--json PATH]
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "l0_verify_spirv.hpp"
#include "splice/async_io.hpp"
#include "splice/level_zero_dyn.hpp"
#include "splice/platform.hpp"

using namespace splice;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::puts("usage: l0_usm_kernel_probe <pattern file> [--spv PATH] [--json PATH]");
    return 2;
  }
  const std::string data_path = argv[1];
  std::string spv_path, json_out;
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--spv" && i + 1 < argc) spv_path = argv[++i];
    else if (k == "--json" && i + 1 < argc) json_out = argv[++i];
  }

  std::vector<uint8_t> spv_file;
  const uint8_t* spv_ptr = reinterpret_cast<const uint8_t*>(kVerifySpirv);
  size_t spv_bytes = sizeof(kVerifySpirv);
  if (!spv_path.empty()) {
    std::ifstream sf(spv_path, std::ios::binary | std::ios::ate);
    if (!sf) {
      std::printf("cannot open SPIR-V module: %s\n", spv_path.c_str());
      return 1;
    }
    const std::streamoff sz = sf.tellg();
    if (sz <= 0) {
      std::printf("empty SPIR-V module: %s\n", spv_path.c_str());
      return 1;
    }
    spv_bytes = static_cast<size_t>(sz);
    sf.seekg(0);
    spv_file.resize(spv_bytes);
    if (!sf.read(reinterpret_cast<char*>(spv_file.data()), static_cast<std::streamsize>(spv_bytes))) {
      std::printf("failed reading SPIR-V module: %s\n", spv_path.c_str());
      return 1;
    }
    spv_ptr = spv_file.data();
  }

  l0::LevelZero L;
  if (!L.load() || !L.init()) {
    std::printf("Level Zero unavailable: %s\n", L.error.c_str());
    return 1;
  }
  if (!L.api.zeModuleCreate || !L.api.zeKernelCreate || !L.api.zeCommandListAppendLaunchKernel) {
    std::puts("Level Zero loader missing module/kernel entry points");
    return 1;
  }

  std::string err;
  auto cl = L.make_compute_list(err);
  if (!cl) {
    std::printf("make_compute_list failed: %s\n", err.c_str());
    return 1;
  }

  l0::module_desc_t md{l0::ST_MODULE_DESC, nullptr, l0::MOD_FMT_IL_SPIRV, spv_bytes, spv_ptr, nullptr, nullptr};
  l0::ze_module_handle_t mod = nullptr;
  l0::ze_module_build_log_handle_t blog = nullptr;
  const uint64_t t_mod0 = now_ns();
  l0::ze_result_t rc = L.api.zeModuleCreate(L.ctx, L.devices[L.gpu].device, &md, &mod, &blog);
  const double mod_compile_us = (now_ns() - t_mod0) / 1e3;
  if (rc != 0) {
    std::string log_txt;
    if (blog && L.api.zeModuleBuildLogGetString) {
      size_t sz = 0;
      L.api.zeModuleBuildLogGetString(blog, &sz, nullptr);
      log_txt.resize(sz);
      if (sz) L.api.zeModuleBuildLogGetString(blog, &sz, &log_txt[0]);
      if (L.api.zeModuleBuildLogDestroy) L.api.zeModuleBuildLogDestroy(blog);
    }
    std::printf("zeModuleCreate failed (%s): %s\n", l0::hex(rc).c_str(), log_txt.c_str());
    L.destroy_list(cl);
    return 1;
  }
  if (blog && L.api.zeModuleBuildLogDestroy) L.api.zeModuleBuildLogDestroy(blog);

  l0::kernel_desc_t kd{l0::ST_KERNEL_DESC, nullptr, 0, "verify_pattern_l0"};
  l0::ze_kernel_handle_t krn = nullptr;
  rc = L.api.zeKernelCreate(mod, &kd, &krn);
  if (rc != 0) {
    std::printf("zeKernelCreate failed: %s\n", l0::hex(rc).c_str());
    L.api.zeModuleDestroy(mod);
    L.destroy_list(cl);
    return 1;
  }
  if (L.api.zeKernelSetIndirectAccess) {
    if ((rc = L.api.zeKernelSetIndirectAccess(krn, l0::INDIRECT_SHARED)) != 0) {
      std::printf("zeKernelSetIndirectAccess failed: %s\n", l0::hex(rc).c_str());
      L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
      return 1;
    }
  }

  constexpr uint64_t kSeed = 0x53504c4943450001ull;
  constexpr size_t kBlk = 2u << 20;
  constexpr int kBlocks = 16;
  const size_t total_bytes = kBlk * kBlocks;
  const uint32_t wg = 256;
  const uint32_t wgs_per_blk = 32;  // 8192 threads per block
  if ((rc = L.api.zeKernelSetGroupSize(krn, wg, 1, 1)) != 0) {
    std::printf("zeKernelSetGroupSize failed: %s\n", l0::hex(rc).c_str());
    L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
    return 1;
  }

  auto launch = [&](const uint8_t* buf, const uint64_t* offs, uint64_t* bad, uint32_t nblk, uint32_t blk_b,
                    l0::ze_result_t* out_rc) -> double {
    for (uint32_t i = 0; i < nblk; ++i) bad[i] = 0;
    const uint64_t words = blk_b / 8;
    const uint32_t tpb = wg * wgs_per_blk;
    l0::ze_result_t r = 0;
    r |= L.api.zeKernelSetArgumentValue(krn, 0, sizeof(buf), &buf);
    r |= L.api.zeKernelSetArgumentValue(krn, 1, sizeof(offs), &offs);
    r |= L.api.zeKernelSetArgumentValue(krn, 2, sizeof(bad), &bad);
    r |= L.api.zeKernelSetArgumentValue(krn, 3, sizeof(words), &words);
    r |= L.api.zeKernelSetArgumentValue(krn, 4, sizeof(kSeed), &kSeed);
    r |= L.api.zeKernelSetArgumentValue(krn, 5, sizeof(tpb), &tpb);
    if (r != 0) { *out_rc = r; return -1.0; }
    l0::group_count_t gc{nblk * wgs_per_blk, 1, 1};
    const uint64_t t0 = now_ns();
    *out_rc = L.api.zeCommandListAppendLaunchKernel(cl, krn, &gc, nullptr, 0, nullptr);
    return *out_rc == 0 ? (now_ns() - t0) / 1e3 : -1.0;
  };

  // Warmup dispatch + anti-false-pass bit-flip corruption self-test on 4 KiB
  bool selftest_ok = false;
  {
    auto* wbuf = static_cast<uint8_t*>(L.alloc_shared(4096, 4096));
    auto* woff = static_cast<uint64_t*>(L.alloc_shared(sizeof(uint64_t), 64));
    auto* wbad = static_cast<uint64_t*>(L.alloc_shared(sizeof(uint64_t), 64));
    if (!wbuf || !woff || !wbad) {
      std::puts("warmup alloc_shared failed");
      L.free(wbuf); L.free(woff); L.free(wbad);
      L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
      return 1;
    }
    woff[0] = 0;
    fill_pattern(wbuf, 0, 4096, kSeed);
    wbuf[137] ^= 0x01;  // inject single-bit corruption
    l0::ze_result_t wrc1 = 0, wrc2 = 0;
    (void)launch(wbuf, woff, wbad, 1, 4096, &wrc1);
    const uint64_t bad_flipped = wbad[0];
    wbuf[137] ^= 0x01;  // restore clean pattern
    (void)launch(wbuf, woff, wbad, 1, 4096, &wrc2);
    const uint64_t bad_clean = wbad[0];
    L.free(wbuf); L.free(woff); L.free(wbad);
    selftest_ok = (wrc1 == 0 && wrc2 == 0 && bad_flipped == 1 && bad_clean == 0);
    if (!selftest_ok) {
      std::printf("corruption selftest FAILED: rc=(%s,%s) flipped=%llu clean=%llu\n",
                  l0::hex(wrc1).c_str(), l0::hex(wrc2).c_str(),
                  (unsigned long long)bad_flipped, (unsigned long long)bad_clean);
      L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
      return 1;
    }
  }

  auto* buf = static_cast<uint8_t*>(L.alloc_shared(total_bytes, 65536));
  auto* offs = static_cast<uint64_t*>(L.alloc_shared(kBlocks * sizeof(uint64_t), 64));
  auto* bad = static_cast<uint64_t*>(L.alloc_shared(kBlocks * sizeof(uint64_t), 64));
  const std::string be_name = available_backends().front();
  auto rd = make_reader(be_name);
  if (!buf || !offs || !bad || !rd || !rd->open(data_path, true, kBlocks + 4, err) || rd->size() <= kBlk) {
    std::printf("setup failed: %s\n", err.empty() ? "alloc or file too small" : err.c_str());
    if (rd) rd->close();
    L.free(buf); L.free(offs); L.free(bad);
    L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
    return 1;
  }

  std::mt19937_64 rng(11);
  for (int i = 0; i < kBlocks; ++i) {
    offs[i] = (rng() % ((rd->size() - kBlk) / 4096)) * 4096;
    bad[i] = 0;
    if (!rd->enqueue({offs[i], (uint32_t)kBlk, buf + (size_t)i * kBlk, (uint64_t)i}, err)) {
      std::printf("enqueue error: %s\n", err.c_str());
      rd->close(); L.free(buf); L.free(offs); L.free(bad);
      L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
      return 1;
    }
  }
  const uint64_t t_io0 = now_ns();
  if (!rd->submit(err)) {
    std::printf("submit error: %s\n", err.c_str());
    rd->close(); L.free(buf); L.free(offs); L.free(bad);
    L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
    return 1;
  }
  ReadDone done[64];
  uint64_t io_err = 0;
  for (int got = 0; got < kBlocks;) {
    int n = rd->reap(done, 64, 1, err);
    if (n < 0) {
      std::printf("I/O error: %s\n", err.c_str());
      rd->close(); L.free(buf); L.free(offs); L.free(bad);
      L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
      return 1;
    }
    for (int j = 0; j < n; ++j) if (done[j].error || (uint64_t)done[j].bytes != kBlk) ++io_err;
    got += n;
  }
  const double dma_us = (now_ns() - t_io0) / 1e3;
  const double dma_gbps = dma_us > 0 ? (total_bytes / (dma_us * 1e-6) / 1e9) : 0.0;

  l0::ze_result_t cold_rc = 0;
  const double cold_us = launch(buf, offs, bad, kBlocks, (uint32_t)kBlk, &cold_rc);
  const double cold_gbps = cold_us > 0 ? (total_bytes / (cold_us * 1e-6) / 1e9) : 0.0;
  uint64_t gpu_bad = 0;
  for (int i = 0; i < kBlocks; ++i) gpu_bad += bad[i];

  std::vector<double> warm_us, warm_gbps;
  uint64_t warm_bad = 0;
  l0::ze_result_t warm_rc = 0;
  for (int rep = 0; rep < 10; ++rep) {
    l0::ze_result_t r = 0;
    double dt = launch(buf, offs, bad, kBlocks, (uint32_t)kBlk, &r);
    if (r != 0 && warm_rc == 0) warm_rc = r;
    warm_us.push_back(dt);
    warm_gbps.push_back(dt > 0 ? total_bytes / (dt * 1e-6) / 1e9 : 0.0);
    for (int i = 0; i < kBlocks; ++i) warm_bad += bad[i];
  }
  Stats ws = summarize(warm_us), wb = summarize(warm_gbps);

  uint64_t cpu_bad = 0;
  for (int i = 0; i < kBlocks; ++i) cpu_bad += verify_pattern(buf + (size_t)i * kBlk, offs[i], kBlk, kSeed, 1);

  const std::string ptr_type = L.alloc_type(buf);
  const bool pass = (selftest_ok && cold_rc == 0 && warm_rc == 0 && io_err == 0 &&
                     gpu_bad == 0 && warm_bad == 0 && cpu_bad == 0 && ptr_type == "shared");
  std::printf(
      "zero-copy Level Zero SPIR-V check: %s (device=%s, ptr=%s, selftest=%s, gpu_bad=%llu, cpu_bad=%llu)\n"
      "  module_compile=%.0f us | dma_32MiB=%.0f us (%.2f GB/s) | cold_kernel=%.0f us (%.2f GB/s) | warm_kernel_p50=%.0f us (%.2f GB/s)\n",
      pass ? "PASS" : "FAIL", L.devices[L.gpu].name.c_str(), ptr_type.c_str(), selftest_ok ? "PASS" : "FAIL",
      (unsigned long long)gpu_bad, (unsigned long long)cpu_bad, mod_compile_us, dma_us, dma_gbps, cold_us, cold_gbps, ws.p50, wb.p50);

  if (!json_out.empty()) {
    Json J;
    J.obj()
        .kv("status", pass ? "PASS" : "FAIL")
        .kv("corruption_selftest_passed", selftest_ok)
        .kv("device", L.devices[L.gpu].name)
        .kv("driver_version", l0::hex(L.devices[L.gpu].driver_version))
        .kv("async_io_backend", be_name)
        .kv("usm_pointer_type", ptr_type)
        .kv("blocks", kBlocks)
        .kv("block_bytes", (uint64_t)kBlk)
        .kv("total_bytes", (uint64_t)total_bytes)
        .kv("io_errors", io_err)
        .kv("gpu_bad_words", gpu_bad)
        .kv("warm_gpu_bad_words", warm_bad)
        .kv("cpu_bad_words", cpu_bad)
        .kv("module_compile_us", mod_compile_us)
        .kv("dma_us", dma_us)
        .kv("dma_GBps", dma_gbps)
        .kv("cold_dma_to_kernel_us", cold_us)
        .kv("cold_dma_to_kernel_GBps", cold_gbps)
        .stats("warm_kernel_read_us", ws)
        .stats("warm_kernel_read_GBps", wb)
        .kv("peak_rss_bytes", peak_rss_bytes())
        .end();
    std::ofstream jf(json_out);
    if (!jf) {
      std::printf("failed to open JSON output: %s\n", json_out.c_str());
      rd->close(); L.free(buf); L.free(offs); L.free(bad);
      L.api.zeKernelDestroy(krn); L.api.zeModuleDestroy(mod); L.destroy_list(cl);
      return 1;
    }
    jf << J.str() << '\n';
    std::printf("JSON -> %s\n", json_out.c_str());
  }

  rd->close();
  L.free(buf); L.free(offs); L.free(bad);
  L.api.zeKernelDestroy(krn);
  L.api.zeModuleDestroy(mod);
  L.destroy_list(cl);
  return pass ? 0 : 1;
}
