// SPLICE runtime — platform utilities shared by benchmarks and the future runtime.
// Timing, page-aligned allocation, deterministic test patterns, process stats, a tiny JSON writer,
// and system / storage-device introspection.  OS-specific code is confined to this header and to
// async_io.hpp / level_zero_dyn.hpp (START_HERE.md: isolate platform APIs behind clean interfaces).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#include <psapi.h>
#include <intrin.h>
#else
// glibc exposes `ssize_t splice(...)` in <fcntl.h> when _GNU_SOURCE is active (which libstdc++
// defines by default), colliding with `namespace splice`. Rename the C symbol during inclusion
// while keeping _GNU_SOURCE intact so O_DIRECT remains defined.
#define splice __glibc_splice_syscall
#include <fcntl.h>
#undef splice
#include <fstream>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#endif

namespace splice {

inline uint64_t now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------------------------
// Page-aligned host memory (stand-in for a pinned staging pool; USM allocations come from L0)
// ---------------------------------------------------------------------------------------------
inline void* page_alloc(size_t bytes) {
#if defined(_WIN32)
  return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
  void* p = nullptr;
  if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
  return p;
#endif
}
inline void page_free(void* p) {
  if (!p) return;
#if defined(_WIN32)
  VirtualFree(p, 0, MEM_RELEASE);
#else
  free(p);
#endif
}

// ---------------------------------------------------------------------------------------------
// Deterministic file pattern: 64-bit word at byte offset o is splitmix64((o/8) ^ seed), so any
// block can be verified after DMA without keeping a reference copy.
// ---------------------------------------------------------------------------------------------
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline void fill_pattern(void* buf, uint64_t file_off, size_t bytes, uint64_t seed) {
  uint64_t* w = static_cast<uint64_t*>(buf);
  const uint64_t base = file_off >> 3;
  for (size_t i = 0; i < bytes / 8; ++i) w[i] = splitmix64((base + i) ^ seed);
}
// Returns the number of mismatching words among those checked (stride in words; 1 = full check).
inline uint64_t verify_pattern(const void* buf, uint64_t file_off, size_t bytes, uint64_t seed, size_t stride = 1) {
  const volatile uint64_t* w = static_cast<const volatile uint64_t*>(buf);
  const uint64_t base = file_off >> 3;
  uint64_t bad = 0;
  const size_t n = bytes / 8;
  for (size_t i = 0; i < n; i += stride) bad += (w[i] != splitmix64((base + i) ^ seed));
  if (n && (n - 1) % stride) bad += (w[n - 1] != splitmix64((base + n - 1) ^ seed));
  return bad;
}

// ---------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------
struct Stats {
  double mean = 0, p50 = 0, p95 = 0, p99 = 0, min = 0, max = 0;
  size_t n = 0;
};
inline Stats summarize(std::vector<double> v) {
  Stats s;
  s.n = v.size();
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto q = [&](double p) { return v[std::min(v.size() - 1, (size_t)std::floor(p * (v.size() - 1) + 0.5))]; };
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / v.size(); s.p50 = q(0.50); s.p95 = q(0.95); s.p99 = q(0.99); s.min = v.front(); s.max = v.back();
  return s;
}

// ---------------------------------------------------------------------------------------------
// Minimal JSON writer (no dependencies)
// ---------------------------------------------------------------------------------------------
class Json {
 public:
  Json& obj(const char* key = nullptr) { open(key, '{'); return *this; }
  Json& arr(const char* key = nullptr) { open(key, '['); return *this; }
  Json& end() {
    char c = stack_.back() == '{' ? '}' : ']';
    stack_.pop_back(); first_.pop_back();
    os_ << c;
    return *this;
  }
  Json& kv(const char* key, const std::string& v) { sep(key); str(v); return *this; }
  Json& kv(const char* key, const char* v) { sep(key); if (v) str(v); else os_ << "null"; return *this; }
  Json& kv(const char* key, bool v) { sep(key); os_ << (v ? "true" : "false"); return *this; }
  Json& kv(const char* key, double v) { sep(key); num(v); return *this; }
  Json& kv(const char* key, int v) { sep(key); os_ << v; return *this; }
  Json& kv(const char* key, unsigned v) { sep(key); os_ << v; return *this; }
  Json& kv(const char* key, int64_t v) { sep(key); os_ << v; return *this; }
  Json& kv(const char* key, uint64_t v) { sep(key); os_ << v; return *this; }
  Json& null(const char* key) { sep(key); os_ << "null"; return *this; }
  Json& v(double x) { sep(nullptr); num(x); return *this; }
  Json& v(const std::string& s) { sep(nullptr); str(s); return *this; }
  Json& stats(const char* key, const Stats& s) {
    obj(key).kv("n", (uint64_t)s.n).kv("mean", s.mean).kv("p50", s.p50).kv("p95", s.p95).kv("p99", s.p99)
        .kv("min", s.min).kv("max", s.max).end();
    return *this;
  }
  std::string str() const { return os_.str(); }

 private:
  std::ostringstream os_;
  std::vector<char> stack_;
  std::vector<bool> first_;
  void sep(const char* key) {
    if (!first_.empty()) {
      if (!first_.back()) os_ << ',';
      first_.back() = false;
    }
    if (key) { str(key); os_ << ':'; }
  }
  void open(const char* key, char c) { sep(key); os_ << c; stack_.push_back(c); first_.push_back(true); }
  void num(double v) {
    if (std::isfinite(v)) { char b[64]; std::snprintf(b, sizeof b, "%.6g", v); os_ << b; }
    else os_ << "null";
  }
  void str(const std::string& s) {
    os_ << '"';
    for (unsigned char ch : s) {
      switch (ch) {
        case '"': os_ << "\\\""; break;
        case '\\': os_ << "\\\\"; break;
        case '\n': os_ << "\\n"; break;
        case '\r': os_ << "\\r"; break;
        case '\t': os_ << "\\t"; break;
        default:
          if (ch < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", ch); os_ << b; }
          else os_ << ch;
      }
    }
    os_ << '"';
  }
};

// ---------------------------------------------------------------------------------------------
// Process statistics
// ---------------------------------------------------------------------------------------------
inline double process_cpu_seconds() {
#if defined(_WIN32)
  FILETIME c, e, k, u;
  if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return 0;
  auto to_s = [](FILETIME f) { return (double)(((uint64_t)f.dwHighDateTime << 32) | f.dwLowDateTime) * 1e-7; };
  return to_s(k) + to_s(u);
#else
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_utime.tv_sec + ru.ru_stime.tv_sec + 1e-6 * (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
#endif
}
inline uint64_t peak_rss_bytes() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return pmc.PeakWorkingSetSize;
  return 0;
#else
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  return (uint64_t)ru.ru_maxrss * 1024ull;
#endif
}

// ---------------------------------------------------------------------------------------------
// System / storage introspection
// ---------------------------------------------------------------------------------------------
struct StorageInfo {
  std::string vendor, product, revision, bus;
  int disk_number = -1;
  uint32_t logical_sector = 0, physical_sector = 0;
  uint32_t max_transfer_bytes = 0;
  int temperature_c = -1000;  // -1000 = unavailable
};

struct SystemInfo {
  std::string os, cpu;
  uint64_t ram_bytes = 0;
  unsigned logical_cpus = 0;
  StorageInfo storage;
};

inline std::string cpu_brand() {
  char brand[49] = {0};
#if defined(_WIN32)
  int r[4];
  for (int i = 0; i < 3; ++i) { __cpuid(r, 0x80000002 + i); std::memcpy(brand + 16 * i, r, 16); }
#elif defined(__x86_64__) || defined(__i386__)
  unsigned r[4];
  for (unsigned i = 0; i < 3; ++i) { __get_cpuid(0x80000002 + i, &r[0], &r[1], &r[2], &r[3]); std::memcpy(brand + 16 * i, r, 16); }
#endif
  std::string s(brand);
  s.erase(0, s.find_first_not_of(' '));
  return s;
}

#if defined(_WIN32)
inline std::wstring widen(const std::string& s) {
  int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
  std::wstring w(n > 0 ? n - 1 : 0, L'\0');
  if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
  return w;
}
inline const char* bus_name(STORAGE_BUS_TYPE t) {
  switch (t) {
    case BusTypeNvme: return "NVMe";
    case BusTypeSata: return "SATA";
    case BusTypeUsb: return "USB";
    case BusTypeScsi: return "SCSI";
    case BusTypeRAID: return "RAID";
    default: return "other";
  }
}
inline int query_disk_temperature(int disk_number) {
  if (disk_number < 0) return -1000;
  std::wstring dev = L"\\\\.\\PhysicalDrive" + std::to_wstring(disk_number);
  HANDLE h = CreateFileW(dev.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
  if (h == INVALID_HANDLE_VALUE) return -1000;
  STORAGE_PROPERTY_QUERY q{};
  q.PropertyId = StorageDeviceTemperatureProperty;
  q.QueryType = PropertyStandardQuery;
  alignas(8) unsigned char buf[1024] = {0};
  DWORD ret = 0;
  int t = -1000;
  if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buf, sizeof buf, &ret, nullptr)) {
    auto* d = reinterpret_cast<STORAGE_TEMPERATURE_DATA_DESCRIPTOR*>(buf);
    if (d->InfoCount > 0) t = d->TemperatureInfo[0].Temperature;
  }
  CloseHandle(h);
  return t;
}
#endif

inline StorageInfo storage_info_for(const std::string& path) {
  StorageInfo si;
#if defined(_WIN32)
  wchar_t vol[MAX_PATH] = {0};
  if (!GetVolumePathNameW(widen(path).c_str(), vol, MAX_PATH)) return si;
  std::wstring v(vol);
  if (!v.empty() && v.back() == L'\\') v.pop_back();
  HANDLE hv = CreateFileW((L"\\\\.\\" + v).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
  if (hv == INVALID_HANDLE_VALUE) return si;
  alignas(8) unsigned char ebuf[512] = {0};
  DWORD ret = 0;
  if (DeviceIoControl(hv, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, nullptr, 0, ebuf, sizeof ebuf, &ret, nullptr)) {
    auto* ext = reinterpret_cast<VOLUME_DISK_EXTENTS*>(ebuf);
    if (ext->NumberOfDiskExtents > 0) si.disk_number = (int)ext->Extents[0].DiskNumber;
  }
  CloseHandle(hv);
  if (si.disk_number < 0) return si;
  std::wstring dev = L"\\\\.\\PhysicalDrive" + std::to_wstring(si.disk_number);
  HANDLE hd = CreateFileW(dev.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
  if (hd == INVALID_HANDLE_VALUE) return si;
  alignas(8) unsigned char buf[4096];
  STORAGE_PROPERTY_QUERY q{};
  q.QueryType = PropertyStandardQuery;
  q.PropertyId = StorageDeviceProperty;
  std::memset(buf, 0, sizeof buf);
  if (DeviceIoControl(hd, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buf, sizeof buf, &ret, nullptr)) {
    auto* d = reinterpret_cast<STORAGE_DEVICE_DESCRIPTOR*>(buf);
    auto at = [&](DWORD off) { return off ? std::string(reinterpret_cast<char*>(buf) + off) : std::string(); };
    si.vendor = at(d->VendorIdOffset); si.product = at(d->ProductIdOffset); si.revision = at(d->ProductRevisionOffset);
    si.bus = bus_name(d->BusType);
    auto trim = [](std::string& s) { s.erase(s.find_last_not_of(' ') + 1); s.erase(0, s.find_first_not_of(' ')); };
    trim(si.vendor); trim(si.product); trim(si.revision);
  }
  q.PropertyId = StorageAccessAlignmentProperty;
  std::memset(buf, 0, sizeof buf);
  if (DeviceIoControl(hd, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buf, sizeof buf, &ret, nullptr)) {
    auto* a = reinterpret_cast<STORAGE_ACCESS_ALIGNMENT_DESCRIPTOR*>(buf);
    si.logical_sector = a->BytesPerLogicalSector; si.physical_sector = a->BytesPerPhysicalSector;
  }
  q.PropertyId = StorageAdapterProperty;
  std::memset(buf, 0, sizeof buf);
  if (DeviceIoControl(hd, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buf, sizeof buf, &ret, nullptr)) {
    auto* a = reinterpret_cast<STORAGE_ADAPTER_DESCRIPTOR*>(buf);
    si.max_transfer_bytes = a->MaximumTransferLength;
  }
  CloseHandle(hd);
  si.temperature_c = query_disk_temperature(si.disk_number);
#else
  auto read_line = [](const std::string& p) -> std::string {
    std::ifstream f(p);
    std::string s;
    if (std::getline(f, s)) {
      while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    }
    return s;
  };
  std::string rel = read_line("/proc/sys/kernel/osrelease");
  const bool is_wsl = (rel.find("microsoft") != std::string::npos || rel.find("WSL") != std::string::npos);
  // Resolve the block device that holds `path` (or its directory, if the file does not exist yet):
  // st_dev -> /sys/dev/block/MAJ:MIN -> whole disk (a partition's parent) -> model and sector sizes.
  struct stat st{};
  if (stat(path.c_str(), &st) != 0) {
    const size_t cut = path.find_last_of('/');
    const std::string dir = cut == std::string::npos ? "." : (cut == 0 ? "/" : path.substr(0, cut));
    if (stat(dir.c_str(), &st) != 0) st.st_dev = 0;
  }
  std::string disk;
  if (st.st_dev != 0) {
    const std::string link = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    if (char* rp = realpath(link.c_str(), nullptr)) {
      disk = rp;
      std::free(rp);
      struct stat pst{};
      if (stat((disk + "/partition").c_str(), &pst) == 0) disk = disk.substr(0, disk.find_last_of('/'));
    }
  }
  const std::string name = disk.empty() ? "" : disk.substr(disk.find_last_of('/') + 1);
  if (!name.empty()) {
    si.product = read_line(disk + "/device/model");
    si.revision = read_line(disk + "/device/firmware_rev");
    if (si.revision.empty()) si.revision = read_line(disk + "/device/rev");
    const std::string lbs = read_line(disk + "/queue/logical_block_size");
    const std::string pbs = read_line(disk + "/queue/physical_block_size");
    if (!lbs.empty()) si.logical_sector = (uint32_t)std::stoul(lbs);
    if (!pbs.empty()) si.physical_sector = (uint32_t)std::stoul(pbs);
    if (is_wsl) si.bus = "virtualized(WSL2:" + name + ")";
    else if (name.rfind("nvme", 0) == 0) si.bus = "NVMe";
    else si.bus = "block(" + name + ")";
  } else {
    si.bus = is_wsl ? "virtualized(WSL2)" : "unknown(linux: no block device for path)";
  }
#endif
  return si;
}

inline SystemInfo system_info(const std::string& probe_path) {
  SystemInfo s;
  s.cpu = cpu_brand();
#if defined(_WIN32)
  typedef LONG(WINAPI * RtlGetVersionFn)(PRTL_OSVERSIONINFOW);
  RTL_OSVERSIONINFOW vi{};
  vi.dwOSVersionInfoSize = sizeof vi;
  if (auto fn = (RtlGetVersionFn)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion")) fn(&vi);
  s.os = "Windows " + std::to_string(vi.dwMajorVersion) + "." + std::to_string(vi.dwMinorVersion) + " build " +
         std::to_string(vi.dwBuildNumber);
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof ms;
  GlobalMemoryStatusEx(&ms);
  s.ram_bytes = ms.ullTotalPhys;
  s.logical_cpus = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
  utsname u{};
  uname(&u);
  s.os = std::string(u.sysname) + " " + u.release;
  if (s.os.find("microsoft") != std::string::npos || s.os.find("WSL") != std::string::npos) {
    s.os += " (WSL2)";
  }
  s.ram_bytes = (uint64_t)sysconf(_SC_PHYS_PAGES) * (uint64_t)sysconf(_SC_PAGE_SIZE);
  s.logical_cpus = (unsigned)sysconf(_SC_NPROCESSORS_ONLN);
#endif
  s.storage = storage_info_for(probe_path);
  return s;
}

inline uint64_t free_disk_bytes(const std::string& dir) {
#if defined(_WIN32)
  ULARGE_INTEGER avail{};
  if (GetDiskFreeSpaceExW(widen(dir).c_str(), &avail, nullptr, nullptr)) return avail.QuadPart;
  return 0;
#else
  struct statvfs sv{};
  const std::string target = dir.empty() ? "." : dir;
  if (statvfs(target.c_str(), &sv) == 0) return (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
  return UINT64_MAX;
#endif
}

}  // namespace splice
