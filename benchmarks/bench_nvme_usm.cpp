// SPLICE Phase 2 micro-benchmark: asynchronous NVMe reads into (zero-copy) unified shared memory.
//
// Measures, with direct (unbuffered) I/O and 4 KiB-aligned blocks:
//   A. streaming throughput / latency for 2-8 MiB blocks (incl. exact expert-blob sizes) across
//      queue depths {1..32}, sequential vs. scattered, per async backend (Windows IoRing / IOCP,
//      Linux io_uring / threadpool) and per destination buffer (pageable host, L0 host USM, L0
//      shared USM — the latter is the SPLICE ring-buffer target: storage DMA lands directly in
//      memory the iGPU can read);
//   B. "miss rounds": latency to fetch M experts issued together (the unit the SPLICE control plane
//      submits per layer after K-token de-duplication), for packed 4 KiB-aligned blobs and, if an
//      extents CSV is given, for the real tensor layout of an existing checkpoint (read-only);
//   C. zero-copy validation: data DMA'd into zeMemAllocShared pages is verified by the CPU and
//      then consumed by the GPU copy engine (no host memcpy) and verified again.
// Everything is bounded (bytes and seconds per configuration); the only write is the optional
// creation of one temporary test file, deleted at exit unless --keep-file.
//
// Output: one JSON document (--json PATH, default <tmp>/splice_runs/bench_nvme_usm_<time>.json).
#include <algorithm>
#include <cctype>
#include <ctime>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <map>
#include <random>
#include <set>

#include "splice/async_io.hpp"
#include "splice/level_zero_dyn.hpp"
#include "splice/platform.hpp"

#ifndef SPLICE_GIT_HASH
#define SPLICE_GIT_HASH "unknown"
#endif

using namespace splice;

static const uint64_t kFileSeed = 0x53504c4943450001ull;  // "SPLICE" pattern seed
static const uint64_t kAlign = 4096;

// ------------------------------------------------------------------------------------------------
struct Args {
  std::string file, json_out, extents_csv, extents_file, git = SPLICE_GIT_HASH;
  double file_gib = 4.0, bytes_per_cfg_gib = 1.0, max_secs = 3.0, usm_probe_max_gib = 8.0;
  int max_temp_c = 70, cool_to_c = 60;  // thermal guard: pause before a config if the NVMe is hotter than max_temp_c
  bool keep_file = false, verify = true, no_l0 = false, quick = false, probe_only = false, npu_probe = false,
       init_drivers = false;
  std::vector<std::string> backends, dests = {"host", "usm_host", "usm_shared"}, patterns = {"seq", "rand"};
  std::vector<uint64_t> blocks = {2ull << 20, 2232320, 4ull << 20, 4866048, 8ull << 20};
  std::vector<uint64_t> round_blob_sizes = {2232320, 4866048};
  std::vector<int> qds = {1, 2, 4, 8, 16, 32}, round_m = {1, 2, 4, 8, 12, 16, 24, 32};
  int rounds = 150;
};

static uint64_t parse_size(const std::string& s) {
  double v = std::stod(s);
  char u = s.empty() ? 0 : (char)toupper((unsigned char)s.back());
  if (u == 'K') v *= 1024; else if (u == 'M') v *= 1024 * 1024; else if (u == 'G') v *= 1024.0 * 1024 * 1024;
  return (uint64_t)v;
}
template <class T, class F>
static std::vector<T> split(const std::string& s, F conv) {
  std::vector<T> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(conv(tok));
  return out;
}
static std::string default_run_dir() {
#if defined(_WIN32)
  wchar_t t[MAX_PATH] = {0};
  GetTempPathW(MAX_PATH, t);
  std::wstring w = std::wstring(t) + L"splice_runs";
  CreateDirectoryW(w.c_str(), nullptr);
  int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
  std::string s(n - 1, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, nullptr, nullptr);
  return s;
#else
  mkdir("/tmp/splice_runs", 0755);
  return "/tmp/splice_runs";
#endif
}
static std::string path_join(const std::string& a, const std::string& b) {
#if defined(_WIN32)
  return a + "\\" + b;
#else
  return a + "/" + b;
#endif
}
static std::string utc_stamp() {
  time_t t = time(nullptr);
  tm g{};
#if defined(_WIN32)
  gmtime_s(&g, &t);
#else
  gmtime_r(&t, &g);
#endif
  char b[32];
  strftime(b, sizeof b, "%Y%m%dT%H%M%SZ", &g);
  return b;
}

static void usage() {
  std::puts(
      "bench_nvme_usm [options]\n"
      "  --file PATH            test file (default <tmp>/splice_runs/splice_nvme_testfile.bin)\n"
      "  --file-gib N           test file size if it must be created (default 4)\n"
      "  --keep-file            do not delete the test file at exit\n"
      "  --backends a,b         ioring,iocp | io_uring,threadpool (default: all available)\n"
      "  --dests a,b            host,usm_host,usm_shared (default all)\n"
      "  --blocks 2M,4M,...     block sizes (4 KiB multiples)\n"
      "  --qd 1,2,4,...         queue depths\n"
      "  --patterns seq,rand    access patterns\n"
      "  --bytes-per-cfg-gib N  per-configuration byte bound (default 1)\n"
      "  --max-secs S           per-configuration time bound (default 3)\n"
      "  --rounds N             rounds per miss-round size (default 150)\n"
      "  --extents-csv PATH --extents-file PATH   real checkpoint expert extents (read-only)\n"
      "  --max-temp-c C --cool-to-c C   NVMe thermal guard (default 70 / 60)\n"
      "  --no-verify | --no-l0 | --quick | --probe-only | --json PATH | --git-hash H");
}

static bool parse(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + k); return argv[++i]; };
    if (k == "--file") a.file = next();
    else if (k == "--file-gib") a.file_gib = std::stod(next());
    else if (k == "--keep-file") a.keep_file = true;
    else if (k == "--backends") a.backends = split<std::string>(next(), [](const std::string& s) { return s; });
    else if (k == "--dests") a.dests = split<std::string>(next(), [](const std::string& s) { return s; });
    else if (k == "--patterns") a.patterns = split<std::string>(next(), [](const std::string& s) { return s; });
    else if (k == "--blocks") a.blocks = split<uint64_t>(next(), parse_size);
    else if (k == "--qd") a.qds = split<int>(next(), [](const std::string& s) { return std::stoi(s); });
    else if (k == "--round-m") a.round_m = split<int>(next(), [](const std::string& s) { return std::stoi(s); });
    else if (k == "--round-blobs") a.round_blob_sizes = split<uint64_t>(next(), parse_size);
    else if (k == "--bytes-per-cfg-gib") a.bytes_per_cfg_gib = std::stod(next());
    else if (k == "--max-secs") a.max_secs = std::stod(next());
    else if (k == "--rounds") a.rounds = std::stoi(next());
    else if (k == "--usm-probe-max-gib") a.usm_probe_max_gib = std::stod(next());
    else if (k == "--extents-csv") a.extents_csv = next();
    else if (k == "--extents-file") a.extents_file = next();
    else if (k == "--json") a.json_out = next();
    else if (k == "--git-hash") a.git = next();
    else if (k == "--no-verify") a.verify = false;
    else if (k == "--no-l0") a.no_l0 = true;
    else if (k == "--quick") a.quick = true;
    else if (k == "--probe-only") a.probe_only = true;
    else if (k == "--npu-probe") a.npu_probe = true;
    else if (k == "--init-drivers") a.init_drivers = true;
    else if (k == "--max-temp-c") a.max_temp_c = std::stoi(next());
    else if (k == "--cool-to-c") a.cool_to_c = std::stoi(next());
    else if (k == "-h" || k == "--help") { usage(); return false; }
    else throw std::runtime_error("unknown option " + k);
  }
  return true;
}

// ------------------------------------------------------------------------------------------------
// Destination buffer pools
// ------------------------------------------------------------------------------------------------
struct Pool {
  std::string kind;
  uint8_t* base = nullptr;
  size_t bytes = 0;
  std::string alloc_type;
};
static Pool make_pool(const std::string& kind, size_t bytes, l0::LevelZero* L, std::string& err) {
  Pool p;
  p.kind = kind;
  p.bytes = bytes;
  if (kind == "host") { p.base = (uint8_t*)page_alloc(bytes); p.alloc_type = "pageable (VirtualAlloc/posix_memalign)"; }
  else if (!L) { err = "Level Zero unavailable for " + kind; return p; }
  else {
    l0::ze_result_t rc = 0;
    if (kind == "usm_host") p.base = (uint8_t*)L->alloc_host(bytes, 65536, &rc);
    else if (kind == "usm_shared") p.base = (uint8_t*)L->alloc_shared(bytes, 65536, &rc);
    if (!p.base) { err = "USM alloc (" + kind + ") failed: " + l0::hex(rc); return p; }
    p.alloc_type = L->alloc_type(p.base);
  }
  if (!p.base) err = "allocation failed for " + kind;
  else std::memset(p.base, 0, bytes);  // fault pages in before timing (fair to all pool kinds)
  return p;
}
static void free_pool(Pool& p, l0::LevelZero* L) {
  if (!p.base) return;
  if (p.kind == "host") page_free(p.base);
  else if (L) L->free(p.base);
  p.base = nullptr;
}

// ------------------------------------------------------------------------------------------------
// Test file
// ------------------------------------------------------------------------------------------------
struct FileSetup { bool created = false, reused = false; double write_secs = 0, write_gbps = 0; uint64_t size = 0; std::string error; };

static bool sample_verify_file(const std::string& path, uint64_t size) {
  std::string err;
  auto r = make_reader(available_backends().back());
  if (!r || !r->open(path, true, 4, err) || r->size() != size) return false;
  uint8_t* b = (uint8_t*)page_alloc(1 << 20);
  bool ok = true;
  const uint64_t check_offs[3] = {0, (size / 2) & ~(kAlign - 1), (size - (uint64_t{1} << 20)) & ~(kAlign - 1)};
  for (uint64_t off : check_offs) {
    ReadDone d{};
    r->enqueue({off, 1u << 20, b, 1}, err);
    r->submit(err);
    if (r->reap(&d, 1, 1, err) != 1 || d.error || verify_pattern(b, off, 1 << 20, kFileSeed, 7) != 0) ok = false;
  }
  page_free(b);
  r->close();
  return ok;
}

static FileSetup ensure_test_file(const std::string& path, uint64_t size) {
  FileSetup fs;
  fs.size = size;
#if defined(_WIN32)
  WIN32_FILE_ATTRIBUTE_DATA fa{};
  if (GetFileAttributesExW(widen(path).c_str(), GetFileExInfoStandard, &fa)) {
    uint64_t cur = ((uint64_t)fa.nFileSizeHigh << 32) | fa.nFileSizeLow;
    if (cur == size && sample_verify_file(path, size)) { fs.reused = true; return fs; }
  }
  if (free_disk_bytes(path.substr(0, path.find_last_of("\\/") + 1)) < size + (10ull << 30)) {
    fs.error = "not enough free disk space (need test file + 10 GiB margin)";
    return fs;
  }
  HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, nullptr);
  if (h == INVALID_HANDLE_VALUE) { fs.error = win_err("CreateFileW(test file)"); return fs; }
  const size_t chunk = 8u << 20;
  uint8_t* buf = (uint8_t*)page_alloc(chunk);
  uint64_t t0 = now_ns();
  for (uint64_t off = 0; off < size; off += chunk) {
    fill_pattern(buf, off, chunk, kFileSeed);
    DWORD wrote = 0;
    if (!WriteFile(h, buf, (DWORD)chunk, &wrote, nullptr) || wrote != chunk) { fs.error = win_err("WriteFile"); break; }
  }
  FlushFileBuffers(h);
  CloseHandle(h);
  page_free(buf);
#else
  struct stat st{};
  if (stat(path.c_str(), &st) == 0 && (uint64_t)st.st_size == size && sample_verify_file(path, size)) { fs.reused = true; return fs; }
  std::string parent = path.find_last_of('/') != std::string::npos ? path.substr(0, path.find_last_of('/')) : ".";
  if (free_disk_bytes(parent) < size + (10ull << 30)) {
    fs.error = "not enough free disk space (need test file + 10 GiB margin)";
    return fs;
  }
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC
#ifdef O_DIRECT
                                    | O_DIRECT
#endif
                  , 0644);
  if (fd < 0) { fs.error = "open(test file) failed"; return fs; }
  const size_t chunk = 8u << 20;
  uint8_t* buf = (uint8_t*)page_alloc(chunk);
  uint64_t t0 = now_ns();
  for (uint64_t off = 0; off < size; off += chunk) {
    fill_pattern(buf, off, chunk, kFileSeed);
    if (pwrite(fd, buf, chunk, (off_t)off) != (ssize_t)chunk) { fs.error = "pwrite failed"; break; }
  }
  fsync(fd);
  ::close(fd);
  page_free(buf);
#endif
  fs.write_secs = (now_ns() - t0) / 1e9;
  fs.write_gbps = size / fs.write_secs / 1e9;
  fs.created = fs.error.empty();
  return fs;
}

// ------------------------------------------------------------------------------------------------
// Thermal guard (START_HERE.md: log NVMe temperature, do not trust throughput from a throttling drive)
// ------------------------------------------------------------------------------------------------
static int nvme_temp(int disk) {
#if defined(_WIN32)
  return query_disk_temperature(disk);
#else
  (void)disk;
  return -1000;
#endif
}
static double cool_down(int disk, int max_c, int cool_c, int* temp_before) {
  int t = nvme_temp(disk);
  *temp_before = t;
  if (t <= -1000 || t <= max_c) return 0.0;
  const uint64_t t0 = now_ns();
  std::printf("  [thermal] NVMe at %d C > %d C, pausing until <= %d C ...\n", t, max_c, cool_c);
  while (t > cool_c && (now_ns() - t0) < 180ull * 1000000000ull) {
#if defined(_WIN32)
    Sleep(2000);
#else
    sleep(2);
#endif
    t = nvme_temp(disk);
  }
  return (now_ns() - t0) / 1e9;
}

// ------------------------------------------------------------------------------------------------
// A. Streaming sweep
// ------------------------------------------------------------------------------------------------
struct StreamResult {
  std::string backend, dest, pattern;
  uint64_t block = 0;
  int qd = 0;
  uint64_t bytes = 0, completions = 0, errors = 0, verify_fail = 0;
  double secs = 0, gbps = 0, iops = 0, cpu_cores = 0;
  Stats lat_us;
  std::string error;
};

static StreamResult run_stream(AsyncReader& rd, Pool& pool, uint64_t block, int qd, bool rnd, const Args& a, uint64_t seed) {
  StreamResult R;
  R.block = block; R.qd = qd; R.pattern = rnd ? "rand" : "seq";
  const uint64_t fsize = rd.size();
  const uint64_t slots = (fsize - block) / kAlign;
  std::mt19937_64 rng(seed);
  uint64_t seq_next = (rng() % slots) * kAlign;
  std::vector<uint64_t> t_sub(qd), off(qd);
  std::vector<double> lat;
  lat.reserve(1 << 16);
  const uint64_t target = (uint64_t)(a.bytes_per_cfg_gib * (1ull << 30));
  uint64_t issued = 0, inflight = 0;
  std::string err;
  auto next_off = [&]() -> uint64_t {
    if (rnd) return (rng() % slots) * kAlign;
    uint64_t o = seq_next;
    seq_next += block;
    if (seq_next + block > fsize) seq_next = 0;
    return o;
  };
  auto issue = [&](int s) {
    off[s] = next_off();
    rd.enqueue({off[s], (uint32_t)block, pool.base + (size_t)s * block, (uint64_t)s}, err);
    t_sub[s] = now_ns();
    issued += block;
    ++inflight;
  };
  const double cpu0 = process_cpu_seconds();
  const uint64_t t0 = now_ns();
  for (int s = 0; s < qd; ++s) issue(s);
  if (!rd.submit(err)) { R.error = err; return R; }
  ReadDone done[64];
  while (inflight > 0) {
    int n = rd.reap(done, 64, 1, err);
    if (n < 0) { R.error = err; break; }
    const uint64_t tn = now_ns();
    const bool stop = issued >= target || (tn - t0) > (uint64_t)(a.max_secs * 1e9);
    for (int i = 0; i < n; ++i) {
      const int s = (int)done[i].tag;
      --inflight;
      ++R.completions;
      lat.push_back((tn - t_sub[s]) / 1e3);
      if (done[i].error || (uint64_t)done[i].bytes != block) ++R.errors;
      else {
        R.bytes += block;
        if (a.verify) R.verify_fail += verify_pattern(pool.base + (size_t)s * block, off[s], block, kFileSeed, (block / 8) / 16 + 1);
      }
      if (!stop) issue(s);
    }
    if (!stop && !rd.submit(err)) { R.error = err; break; }
  }
  R.secs = (now_ns() - t0) / 1e9;
  R.cpu_cores = (process_cpu_seconds() - cpu0) / R.secs;
  R.gbps = R.bytes / R.secs / 1e9;
  R.iops = R.completions / R.secs;
  R.lat_us = summarize(lat);
  return R;
}

// ------------------------------------------------------------------------------------------------
// B. Miss rounds: M experts submitted together, wait for all (one SPLICE control-plane I/O round)
// ------------------------------------------------------------------------------------------------
struct Extent { uint64_t off, len; };
using Expert = std::vector<Extent>;

struct RoundResult {
  std::string layout, backend, dest;
  int m = 0;
  uint64_t expert_bytes = 0, reads_per_expert = 0, bytes = 0, errors = 0;
  Stats round_us;
  double gbps = 0;
};

static RoundResult run_rounds(AsyncReader& rd, Pool& pool, const std::vector<Expert>& experts, int M, int rounds,
                              uint64_t seed, size_t slot_bytes) {
  RoundResult R;
  R.m = M;
  std::mt19937_64 rng(seed);
  std::vector<double> lat;
  std::string err;
  uint64_t busy_ns = 0;
  ReadDone done[64];
  for (int r = 0; r < rounds; ++r) {
    std::set<size_t> pick;
    while ((int)pick.size() < M) pick.insert(rng() % experts.size());
    std::vector<ReadReq> reqs;
    size_t slot = 0;
    for (size_t e : pick)
      for (const Extent& x : experts[e]) {
        uint64_t a0 = x.off & ~(kAlign - 1), a1 = (x.off + x.len + kAlign - 1) & ~(kAlign - 1);
        reqs.push_back({a0, (uint32_t)(a1 - a0), pool.base + slot * slot_bytes, (uint64_t)slot});
        ++slot;
        R.bytes += a1 - a0;
      }
    const uint64_t t0 = now_ns();
    for (auto& q : reqs) rd.enqueue(q, err);
    rd.submit(err);
    size_t got = 0;
    while (got < reqs.size()) {
      int n = rd.reap(done, 64, 1, err);
      if (n < 0) break;
      for (int i = 0; i < n; ++i) if (done[i].error) ++R.errors;
      got += (size_t)n;
    }
    const uint64_t dt = now_ns() - t0;
    busy_ns += dt;
    lat.push_back(dt / 1e3);
  }
  R.round_us = summarize(lat);
  R.gbps = R.bytes / (busy_ns / 1e9) / 1e9;
  return R;
}

static std::vector<Expert> packed_experts(uint64_t file_size, uint64_t blob) {
  std::vector<Expert> v;
  const uint64_t stride = (blob + kAlign - 1) & ~(kAlign - 1);
  for (uint64_t o = 0; o + stride <= file_size; o += stride) v.push_back({{o, blob}});
  return v;
}

static std::vector<Expert> load_extents(const std::string& csv, std::string& err) {
  std::ifstream f(csv);
  if (!f) { err = "cannot open extents csv"; return {}; }
  std::map<std::pair<int, int>, Expert> m;
  std::string line;
  std::getline(f, line);  // header: layer,expert,offset,length
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::string a, b, c, d;
    std::getline(ss, a, ','); std::getline(ss, b, ','); std::getline(ss, c, ','); std::getline(ss, d, ',');
    m[{std::stoi(a), std::stoi(b)}].push_back({std::stoull(c), std::stoull(d)});
  }
  std::vector<Expert> v;
  for (auto& kv : m) v.push_back(kv.second);
  return v;
}

// ------------------------------------------------------------------------------------------------
int main(int argc, char** argv) {
  Args a;
  try {
    if (!parse(argc, argv, a)) return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "argument error: %s\n", e.what());
    usage();
    return 2;
  }
  const std::string rd_dir = default_run_dir();
  if (a.file.empty()) a.file = path_join(rd_dir, "splice_nvme_testfile.bin");
  if (a.json_out.empty()) a.json_out = path_join(rd_dir, "bench_nvme_usm_" + utc_stamp() + ".json");
  if (a.backends.empty()) a.backends = available_backends();
  if (a.quick) { a.blocks = {2ull << 20, 2232320, 8ull << 20}; a.qds = {1, 4, 16, 32}; a.rounds = 60; a.round_m = {1, 4, 8, 16}; }
  const uint64_t t_start = now_ns();

  Json J;
  J.obj();
  J.kv("schema", "splice-telemetry/1").kv("kind", "phase2_nvme_usm").kv("created_utc", utc_stamp());
  J.obj("git").kv("commit", a.git).end();

  // ---- system ------------------------------------------------------------------------------
  SystemInfo si = system_info(rd_dir);
  std::printf("SPLICE bench_nvme_usm  |  %s  |  %s  |  %.1f GiB RAM  |  disk %s %s (%s, %u/%u B sectors, max xfer %u KiB, %d C)\n",
              si.os.c_str(), si.cpu.c_str(), si.ram_bytes / double(1ull << 30), si.storage.vendor.c_str(),
              si.storage.product.c_str(), si.storage.bus.c_str(), si.storage.logical_sector, si.storage.physical_sector,
              si.storage.max_transfer_bytes / 1024, si.storage.temperature_c);
  J.obj("hardware").kv("os", si.os).kv("cpu", si.cpu).kv("ram_bytes", si.ram_bytes).kv("logical_cpus", si.logical_cpus);
  J.obj("storage").kv("vendor", si.storage.vendor).kv("product", si.storage.product).kv("firmware", si.storage.revision)
      .kv("bus", si.storage.bus).kv("logical_sector", si.storage.logical_sector).kv("physical_sector", si.storage.physical_sector)
      .kv("max_transfer_bytes", si.storage.max_transfer_bytes);
  if (si.storage.temperature_c > -1000) J.kv("temperature_c_start", si.storage.temperature_c); else J.null("temperature_c_start");
  J.end().end();
  J.obj("software").kv("compiler",
#if defined(_MSC_VER)
                       ("MSVC " + std::to_string(_MSC_FULL_VER)).c_str()
#elif defined(__clang__)
                       "clang " __clang_version__
#else
                       "gcc " __VERSION__
#endif
                       ).arr("async_backends_compiled");
  for (auto& b : available_backends()) J.v(b);
  J.end().end();

  // ---- Level Zero probe ----------------------------------------------------------------------------
  std::unique_ptr<l0::LevelZero> L;
  J.obj("level_zero");
  if (a.no_l0) {
    J.kv("status", "skipped (--no-l0)");
  } else {
    // NPU visibility check. Level Zero init flags are sticky per process (a VPU_ONLY init hides the
    // GPU and vice versa), so the NPU is probed in a separate invocation: --npu-probe.
    if (a.npu_probe) {
      l0::LevelZero npu;
      const bool npu_ok = a.init_drivers ? (npu.load() && npu.init(0, false, true)) : (npu.load() && npu.init(2, false));
      J.kv("init_api", a.init_drivers ? "zeInitDrivers(GPU|NPU)" : "zeInit(VPU_ONLY)");
      int n_npu = 0;
      for (auto& d : npu.devices) n_npu += d.type == l0::DEV_VPU;
      J.obj("npu_probe").kv("zeInit_flags", "ZE_INIT_FLAG_VPU_ONLY").kv("init_ok", npu_ok).kv("npu_devices", n_npu)
          .kv("error", npu.error);
      J.arr("devices");
      for (auto& d : npu.devices)
        J.obj().kv("name", d.name).kv("type", d.type_name()).kv("vendor_id", l0::hex(d.vendor)).kv("device_id", l0::hex(d.device_id))
            .kv("driver_version", l0::hex(d.driver_version))
            .kv("api_version", std::to_string(d.api_version >> 16) + "." + std::to_string(d.api_version & 0xffff))
            .kv("max_mem_alloc_bytes", d.max_alloc).kv("memory_total_bytes", d.mem_total).end();
      J.end();
      J.end();
      std::printf("L0 NPU probe (%s): %s, %d NPU device(s)\n", a.init_drivers ? "zeInitDrivers(GPU|NPU)" : "zeInit(VPU_ONLY)",
                  npu_ok ? "ok" : "failed", n_npu);
      for (auto& d : npu.devices)
        std::printf("L0 device: %-9s %-40s maxAlloc %.2f GiB, api %u.%u, driver %s\n", d.type_name(), d.name.c_str(),
                    d.max_alloc / double(1ull << 30), d.api_version >> 16, d.api_version & 0xffff, l0::hex(d.driver_version).c_str());
      J.end().kv("status", "npu-probe").end();
      std::ofstream(a.json_out) << J.str();
      std::printf("JSON -> %s\n", a.json_out.c_str());
      return 0;
    }
    L = std::make_unique<l0::LevelZero>();
    bool ok = L->load() && L->init();
    J.kv("loader", L->loader_path).kv("status", ok ? "ok" : "unavailable").kv("error", L->error);
    J.arr("devices");
    for (auto& d : L->devices) {
      J.obj().kv("name", d.name).kv("type", d.type_name()).kv("vendor_id", l0::hex(d.vendor)).kv("device_id", l0::hex(d.device_id))
          .kv("driver_version", l0::hex(d.driver_version)).kv("api_version", std::to_string(d.api_version >> 16) + "." + std::to_string(d.api_version & 0xffff))
          .kv("max_mem_alloc_bytes", d.max_alloc).kv("memory_total_bytes", d.mem_total)
          .kv("copy_engine_ordinal", d.copy_ordinal).kv("compute_ordinal", d.compute_ordinal).end();
      std::printf("L0 device: %-9s %-40s maxAlloc %.2f GiB, mem %.2f GiB, api %u.%u\n", d.type_name(), d.name.c_str(),
                  d.max_alloc / double(1ull << 30), d.mem_total / double(1ull << 30), d.api_version >> 16, d.api_version & 0xffff);
    }
    J.end();
    if (ok) {
      // Largest single zeMemAllocShared that succeeds (allocate + free immediately; pages are not touched).
      J.arr("shared_alloc_probe");
      uint64_t largest = 0;
      for (double g : {0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0}) {
        if (g > a.usm_probe_max_gib) break;
        l0::ze_result_t rc = 0;
        void* p = L->alloc_shared((size_t)(g * (1ull << 30)), 65536, &rc);
        J.obj().kv("gib", g).kv("ok", p != nullptr).kv("result", l0::hex(rc)).end();
        if (p) { largest = (uint64_t)(g * (1ull << 30)); L->free(p); }
      }
      J.end().kv("largest_single_shared_alloc_bytes", largest);
      std::printf("L0 largest single zeMemAllocShared: %.1f GiB (probe max %.1f)\n", largest / double(1ull << 30), a.usm_probe_max_gib);
    } else {
      std::printf("Level Zero unavailable: %s\n", L->error.c_str());
      L.reset();
    }
  }
  J.end();

  if (a.probe_only) {
    J.kv("status", "probe-only").end();
    std::ofstream(a.json_out) << J.str();
    std::printf("JSON -> %s\n", a.json_out.c_str());
    return 0;
  }

  // ---- test file ----------------------------------------------------------------------------------
  const uint64_t fsize = ((uint64_t)(a.file_gib * (1ull << 30))) & ~((8ull << 20) - 1);
  FileSetup fs = ensure_test_file(a.file, fsize);
  J.obj("test_file").kv("bytes", fsize).kv("created", fs.created).kv("reused", fs.reused).kv("write_secs", fs.write_secs)
      .kv("write_GBps", fs.write_gbps).kv("error", fs.error).end();
  if (!fs.error.empty()) {
    std::printf("test file error: %s\n", fs.error.c_str());
    J.kv("status", "failed").end();
    std::ofstream(a.json_out) << J.str();
    return 1;
  }
  std::printf("test file: %.1f GiB %s (write %.2f GB/s)\n", fsize / double(1ull << 30), fs.reused ? "reused" : "created", fs.write_gbps);

  // ---- A. streaming sweep ------------------------------------------------------------------------------
  const uint64_t max_block = *std::max_element(a.blocks.begin(), a.blocks.end());
  const int max_qd = std::max(*std::max_element(a.qds.begin(), a.qds.end()), 64);
  J.arr("stream");
  std::vector<StreamResult> all;
  std::printf("\n%-7s %-10s %-4s %9s %3s %8s %9s %9s %9s %6s\n", "backend", "dest", "pat", "block", "QD", "GB/s", "p50(us)", "p99(us)", "IOPS", "cores");
  for (const auto& bname : a.backends) {
    for (const auto& dest : a.dests) {
      std::string err;
      Pool pool = make_pool(dest, (size_t)max_block * max_qd, L.get(), err);
      if (!pool.base) { std::printf("skip %s/%s: %s\n", bname.c_str(), dest.c_str(), err.c_str()); J.obj().kv("backend", bname).kv("dest", dest).kv("error", err).end(); continue; }
      auto rd = make_reader(bname);
      if (!rd || !rd->open(a.file, true, (unsigned)max_qd, err)) {
        std::printf("skip backend %s: %s\n", bname.c_str(), err.c_str());
        J.obj().kv("backend", bname).kv("dest", dest).kv("error", err.empty() ? "backend not compiled" : err).end();
        free_pool(pool, L.get());
        continue;
      }
      for (uint64_t blk : a.blocks)
        for (int qd : a.qds)
          for (const auto& pat : a.patterns) {
            int temp_before = -1000;
            const double paused = cool_down(si.storage.disk_number, a.max_temp_c, a.cool_to_c, &temp_before);
            StreamResult r = run_stream(*rd, pool, blk, qd, pat == "rand", a, 0xC0FFEEull ^ blk ^ (uint64_t)qd);
            r.backend = bname; r.dest = dest;
            const int temp_after = nvme_temp(si.storage.disk_number);
            std::printf("%-7s %-10s %-4s %9llu %3d %8.3f %9.0f %9.0f %9.0f %6.2f %3d->%3dC%s\n", bname.c_str(), dest.c_str(), pat.c_str(),
                        (unsigned long long)blk, qd, r.gbps, r.lat_us.p50, r.lat_us.p99, r.iops, r.cpu_cores, temp_before, temp_after,
                        (r.errors || r.verify_fail) ? "  <-- ERRORS" : "");
            J.obj().kv("backend", bname).kv("dest", dest).kv("dest_alloc_type", pool.alloc_type).kv("pattern", pat)
                .kv("nvme_temp_c_before", temp_before).kv("nvme_temp_c_after", temp_after).kv("thermal_pause_s", paused)
                .kv("block_bytes", blk).kv("qd", qd).kv("bytes", r.bytes).kv("secs", r.secs).kv("GBps", r.gbps).kv("iops", r.iops)
                .kv("cpu_cores", r.cpu_cores).kv("errors", r.errors).kv("verify_fail_words", r.verify_fail).stats("latency_us", r.lat_us);
            if (!r.error.empty()) J.kv("error", r.error);
            J.end();
            all.push_back(r);
          }
      rd->close();
      free_pool(pool, L.get());
    }
  }
  J.end();

  // ---- B. miss rounds ------------------------------------------------------------------------------------
  std::string best_backend = a.backends.front();
  std::string round_dest = L ? "usm_shared" : "host";
  J.arr("miss_rounds");
  {
    std::string err;
    std::vector<std::pair<std::string, std::vector<Expert>>> layouts;
    for (uint64_t blob : a.round_blob_sizes)
      layouts.push_back({"packed_4k_aligned_" + std::to_string(blob), packed_experts(fsize, blob)});
    std::vector<Expert> real;
    if (!a.extents_csv.empty() && !a.extents_file.empty()) {
      real = load_extents(a.extents_csv, err);
      if (!real.empty()) layouts.push_back({"real_checkpoint_layout", real});
      else std::printf("extents: %s\n", err.c_str());
    }
    std::printf("\nmiss rounds (%s -> %s): latency to fetch M experts submitted together\n", best_backend.c_str(), round_dest.c_str());
    for (auto& lay : layouts) {
      const bool is_real = lay.first == "real_checkpoint_layout";
      const std::string& target = is_real ? a.extents_file : a.file;
      uint64_t max_ext = 0, eb = 0;
      for (auto& e : lay.second) for (auto& x : e) max_ext = std::max(max_ext, x.len + 2 * kAlign);
      for (auto& x : lay.second.front()) eb += x.len;
      const int maxm = *std::max_element(a.round_m.begin(), a.round_m.end());
      const size_t per_expert = lay.second.front().size();
      Pool pool = make_pool(round_dest, (size_t)max_ext * maxm * per_expert, L.get(), err);
      auto rd = make_reader(best_backend);
      if (!pool.base || !rd || !rd->open(target, true, (unsigned)(maxm * per_expert + 8), err)) {
        std::printf("skip layout %s: %s\n", lay.first.c_str(), err.c_str());
        free_pool(pool, L.get());
        continue;
      }
      for (int m : a.round_m) {
        if ((size_t)m > lay.second.size()) continue;
        RoundResult r = run_rounds(*rd, pool, lay.second, m, a.rounds, 0xABCDull + m, (size_t)max_ext);
        std::printf("  %-34s M=%2d  expert=%8llu B x%zu reads  p50 %8.0f us  p95 %8.0f us  p99 %8.0f us  %6.2f GB/s%s\n",
                    lay.first.c_str(), m, (unsigned long long)eb, per_expert, r.round_us.p50, r.round_us.p95, r.round_us.p99, r.gbps,
                    r.errors ? " <-- ERRORS" : "");
        J.obj().kv("layout", lay.first).kv("backend", best_backend).kv("dest", round_dest).kv("M", m).kv("expert_bytes", eb)
            .kv("reads_per_expert", (uint64_t)per_expert).kv("rounds", a.rounds).kv("GBps", r.gbps).kv("errors", r.errors)
            .stats("round_latency_us", r.round_us).end();
      }
      rd->close();
      free_pool(pool, L.get());
    }
  }
  J.end();

  // ---- C. zero-copy validation ------------------------------------------------------------------------------
  J.obj("zero_copy_validation");
  if (!L) {
    J.kv("status", "skipped: Level Zero unavailable");
  } else {
    std::string err;
    const size_t blk = 2u << 20;
    const int nblk = 16;
    uint8_t* shared = (uint8_t*)L->alloc_shared(blk * nblk, 65536);
    uint8_t* dev = (uint8_t*)L->alloc_device(blk * nblk, 65536);
    uint8_t* check = (uint8_t*)L->alloc_host(blk * nblk, 65536);
    auto rd = make_reader(best_backend);
    auto cl = L->make_copy_list(err);
    if (!shared || !dev || !check || !rd || !rd->open(a.file, true, nblk + 4, err) || !cl) {
      J.kv("status", "failed to set up: " + err);
    } else {
      std::memset(check, 0, blk * nblk);
      std::mt19937_64 rng(42);
      std::vector<uint64_t> offs(nblk);
      std::vector<double> consume_us;
      uint64_t cpu_bad = 0, gpu_bad = 0, io_err = 0;
      for (int i = 0; i < nblk; ++i) {
        offs[i] = (rng() % ((fsize - blk) / kAlign)) * kAlign;
        rd->enqueue({offs[i], (uint32_t)blk, shared + (size_t)i * blk, (uint64_t)i}, err);
      }
      rd->submit(err);
      ReadDone done[64];
      int got = 0;
      while (got < nblk) {
        int n = rd->reap(done, 64, 1, err);
        if (n < 0) break;
        for (int j = 0; j < n; ++j) {
          const int i = (int)done[j].tag;
          if (done[j].error) { ++io_err; continue; }
          // GPU consumes the freshly DMA'd USM block directly (copy engine reads shared pages; no host memcpy)
          const uint64_t t0 = now_ns();
          l0::ze_result_t rc = L->copy(cl, dev + (size_t)i * blk, shared + (size_t)i * blk, blk);
          consume_us.push_back((now_ns() - t0) / 1e3);
          if (rc != 0) ++gpu_bad;
        }
        got += n;
      }
      for (int i = 0; i < nblk; ++i) cpu_bad += verify_pattern(shared + (size_t)i * blk, offs[i], blk, kFileSeed, 1);
      l0::ze_result_t rc = L->copy(cl, check, dev, blk * nblk);
      for (int i = 0; i < nblk; ++i) gpu_bad += verify_pattern(check + (size_t)i * blk, offs[i], blk, kFileSeed, 1);
      // Bulk copy bandwidth shared -> device (GPU reading USM shared memory)
      std::vector<double> bw;
      for (int rep = 0; rep < 10; ++rep) {
        const uint64_t t0 = now_ns();
        L->copy(cl, dev, shared, blk * nblk);
        bw.push_back(blk * nblk / ((now_ns() - t0) / 1e9) / 1e9);
      }
      Stats bws = summarize(bw);
      const bool pass = cpu_bad == 0 && gpu_bad == 0 && io_err == 0 && rc == 0;
      J.kv("status", pass ? "PASS" : "FAIL").kv("blocks", nblk).kv("block_bytes", (uint64_t)blk)
          .kv("dma_destination_alloc_type", L->alloc_type(shared)).kv("device_alloc_type", L->alloc_type(dev))
          .kv("io_errors", io_err).kv("cpu_verify_fail_words", cpu_bad).kv("gpu_roundtrip_verify_fail_words", gpu_bad)
          .stats("gpu_consume_2MiB_us", summarize(consume_us)).stats("gpu_copy_shared_to_device_GBps", bws)
          .kv("method", "unbuffered async read -> zeMemAllocShared pages; CPU verifies in place; GPU copy engine reads the "
                        "same pages into device memory; device -> host USM copy verified on CPU (no host memcpy in the path)");
      std::printf("\nzero-copy validation: %s (cpu bad words %llu, gpu bad words %llu); GPU consume 2 MiB p50 %.0f us; "
                  "GPU copy from shared %.1f GB/s\n", pass ? "PASS" : "FAIL", (unsigned long long)cpu_bad,
                  (unsigned long long)gpu_bad, summarize(consume_us).p50, bws.p50);
    }
    if (cl) L->destroy_list(cl);
    if (rd) rd->close();
    L->free(shared); L->free(dev); L->free(check);
  }
  J.end();

  // ---- wrap up ------------------------------------------------------------------------------------------------
  const int temp_end = si.storage.disk_number >= 0 ?
#if defined(_WIN32)
      query_disk_temperature(si.storage.disk_number)
#else
      -1000
#endif
      : -1000;
  J.obj("run").kv("total_secs", (now_ns() - t_start) / 1e9).kv("peak_rss_bytes", peak_rss_bytes());
  if (temp_end > -1000) J.kv("nvme_temperature_c_end", temp_end); else J.null("nvme_temperature_c_end");
  J.end();
  bool deleted = false;
  if (!a.keep_file && fs.created) {
#if defined(_WIN32)
    deleted = DeleteFileW(widen(a.file).c_str()) != 0;
#else
    deleted = ::unlink(a.file.c_str()) == 0;
#endif
  }
  J.obj("cleanup").kv("test_file_deleted", deleted).kv("kept", a.keep_file || fs.reused).end();
  J.kv("status", "ok").end();
  std::ofstream(a.json_out) << J.str();
  std::printf("\nJSON -> %s\n", a.json_out.c_str());
  return 0;
}
