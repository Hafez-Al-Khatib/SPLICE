// SPLICE runtime — Level Zero (oneAPI) unified-shared-memory probe, loaded dynamically.
//
// The Level Zero *loader* ships with the Intel GPU/NPU drivers (Windows: System32\ze_loader.dll;
// Linux: libze_loader.so.1), but the development headers come with the oneAPI SDK, which is not
// installed on every machine.  To keep the benchmark buildable everywhere we declare the small,
// stable subset of the Level Zero 1.x C ABI we use and resolve it at run time.  When the official
// headers are present (SPLICE_USE_ZE_HEADERS), the same names map to the real declarations.
//
// Safety: every properties struct is passed inside a zeroed, over-sized buffer so that a newer
// driver writing extra fields can never overrun our stack; results are sanity-checked
// (vendor id, printable name) before use.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace splice::l0 {

// ---- minimal ABI subset (Level Zero spec 1.x; values from ze_api.h) -------------------------
using ze_result_t = uint32_t;
struct _drv; struct _dev; struct _ctx; struct _cl; struct _ev; struct _mod; struct _krn;
using ze_driver_handle_t = _drv*;
using ze_device_handle_t = _dev*;
using ze_context_handle_t = _ctx*;
using ze_command_list_handle_t = _cl*;
using ze_event_handle_t = _ev*;
using ze_module_handle_t = _mod*;
using ze_kernel_handle_t = _krn*;
using ze_module_build_log_handle_t = void*;

enum : uint32_t {
  ST_DRIVER_PROPERTIES = 0x1, ST_DEVICE_PROPERTIES = 0x3, ST_COMMAND_QUEUE_GROUP_PROPERTIES = 0x6,
  ST_DEVICE_MEMORY_PROPERTIES = 0x7, ST_CONTEXT_DESC = 0xd, ST_COMMAND_QUEUE_DESC = 0xe,
  ST_DEVICE_MEM_ALLOC_DESC = 0x15, ST_HOST_MEM_ALLOC_DESC = 0x16, ST_MEMORY_ALLOCATION_PROPERTIES = 0x17,
  // 0x18-0x1a are the external-memory export/import descriptors; MODULE_PROPERTIES is 0x1c.
  ST_MODULE_DESC = 0x1b, ST_KERNEL_DESC = 0x1d,
};
enum : uint32_t { DEV_GPU = 1, DEV_CPU = 2, DEV_FPGA = 3, DEV_MCA = 4, DEV_VPU = 5 };
enum : uint32_t { QG_COMPUTE = 1, QG_COPY = 2 };
enum : uint32_t { QMODE_SYNCHRONOUS = 1 };
enum : uint32_t { MEM_UNKNOWN = 0, MEM_HOST = 1, MEM_DEVICE = 2, MEM_SHARED = 3 };
enum : uint32_t { MOD_FMT_IL_SPIRV = 0, MOD_FMT_NATIVE = 1 };
enum : uint32_t { INDIRECT_HOST = 1u << 0, INDIRECT_DEVICE = 1u << 1, INDIRECT_SHARED = 1u << 2 };
struct module_desc_t {
  uint32_t stype; const void* pNext; uint32_t format; size_t inputSize;
  const uint8_t* pInputModule; const char* pBuildFlags; const void* pConstants;
};
struct kernel_desc_t { uint32_t stype; const void* pNext; uint32_t flags; const char* pKernelName; };
struct group_count_t { uint32_t groupCountX, groupCountY, groupCountZ; };

struct driver_properties_t { uint32_t stype; void* pNext; uint8_t uuid[16]; uint32_t driverVersion; };
struct device_properties_t {
  uint32_t stype; void* pNext; uint32_t type, vendorId, deviceId, flags, subdeviceId, coreClockRate;
  uint64_t maxMemAllocSize;
  uint32_t maxHardwareContexts, maxCommandQueuePriority, numThreadsPerEU, physicalEUSimdWidth, numEUsPerSubslice,
      numSubslicesPerSlice, numSlices;
  uint64_t timerResolution;
  uint32_t timestampValidBits, kernelTimestampValidBits;
  uint8_t uuid[16];
  char name[256];
};
struct device_memory_properties_t {
  uint32_t stype; void* pNext; uint32_t flags, maxClockRate, maxBusWidth; uint64_t totalSize; char name[256];
};
struct context_desc_t { uint32_t stype; const void* pNext; uint32_t flags; };
struct device_mem_alloc_desc_t { uint32_t stype; const void* pNext; uint32_t flags, ordinal; };
struct host_mem_alloc_desc_t { uint32_t stype; const void* pNext; uint32_t flags; };
struct memory_allocation_properties_t { uint32_t stype; void* pNext; uint32_t type; uint64_t id; uint64_t pageSize; };
struct command_queue_group_properties_t {
  uint32_t stype; void* pNext; uint32_t flags; size_t maxMemoryFillPatternSize; uint32_t numQueues;
};
struct command_queue_desc_t {
  uint32_t stype; const void* pNext; uint32_t ordinal, index, flags, mode, priority;
};
static_assert(sizeof(device_properties_t) == 368, "ze_device_properties_t layout");
static_assert(offsetof(device_properties_t, maxMemAllocSize) == 40, "ze_device_properties_t layout");
static_assert(offsetof(device_properties_t, name) == 112, "ze_device_properties_t layout");
static_assert(offsetof(device_memory_properties_t, totalSize) == 32, "ze_device_memory_properties_t layout");
static_assert(offsetof(memory_allocation_properties_t, id) == 24, "ze_memory_allocation_properties_t layout");

// Over-sized, zero-initialised carrier for driver-written structs.
template <class T>
struct Padded {
  alignas(16) unsigned char bytes[4096];
  Padded() { std::memset(bytes, 0, sizeof bytes); }
  T* get() { return reinterpret_cast<T*>(bytes); }
};

struct Api {
  ze_result_t (*zeInit)(uint32_t) = nullptr;
  ze_result_t (*zeDriverGet)(uint32_t*, ze_driver_handle_t*) = nullptr;
  ze_result_t (*zeDriverGetApiVersion)(ze_driver_handle_t, uint32_t*) = nullptr;
  ze_result_t (*zeDriverGetProperties)(ze_driver_handle_t, driver_properties_t*) = nullptr;
  ze_result_t (*zeDeviceGet)(ze_driver_handle_t, uint32_t*, ze_device_handle_t*) = nullptr;
  ze_result_t (*zeDeviceGetProperties)(ze_device_handle_t, device_properties_t*) = nullptr;
  ze_result_t (*zeDeviceGetMemoryProperties)(ze_device_handle_t, uint32_t*, device_memory_properties_t*) = nullptr;
  ze_result_t (*zeDeviceGetCommandQueueGroupProperties)(ze_device_handle_t, uint32_t*, command_queue_group_properties_t*) = nullptr;
  ze_result_t (*zeContextCreate)(ze_driver_handle_t, const context_desc_t*, ze_context_handle_t*) = nullptr;
  ze_result_t (*zeContextDestroy)(ze_context_handle_t) = nullptr;
  ze_result_t (*zeMemAllocShared)(ze_context_handle_t, const device_mem_alloc_desc_t*, const host_mem_alloc_desc_t*, size_t,
                                  size_t, ze_device_handle_t, void**) = nullptr;
  ze_result_t (*zeMemAllocDevice)(ze_context_handle_t, const device_mem_alloc_desc_t*, size_t, size_t, ze_device_handle_t,
                                  void**) = nullptr;
  ze_result_t (*zeMemAllocHost)(ze_context_handle_t, const host_mem_alloc_desc_t*, size_t, size_t, void**) = nullptr;
  ze_result_t (*zeMemFree)(ze_context_handle_t, void*) = nullptr;
  ze_result_t (*zeMemGetAllocProperties)(ze_context_handle_t, const void*, memory_allocation_properties_t*,
                                         ze_device_handle_t*) = nullptr;
  ze_result_t (*zeCommandListCreateImmediate)(ze_context_handle_t, ze_device_handle_t, const command_queue_desc_t*,
                                              ze_command_list_handle_t*) = nullptr;
  ze_result_t (*zeCommandListAppendMemoryCopy)(ze_command_list_handle_t, void*, const void*, size_t, ze_event_handle_t,
                                               uint32_t, ze_event_handle_t*) = nullptr;
  ze_result_t (*zeCommandListDestroy)(ze_command_list_handle_t) = nullptr;
  // Optional (loader >= 1.18): initialise several driver types in one process.
  ze_result_t (*zeInitDrivers)(uint32_t*, ze_driver_handle_t*, void*) = nullptr;
  // Optional compute-kernel execution (used by l0_usm_kernel_probe)
  ze_result_t (*zeModuleCreate)(ze_context_handle_t, ze_device_handle_t, const module_desc_t*, ze_module_handle_t*,
                                ze_module_build_log_handle_t*) = nullptr;
  ze_result_t (*zeModuleDestroy)(ze_module_handle_t) = nullptr;
  ze_result_t (*zeModuleBuildLogGetString)(ze_module_build_log_handle_t, size_t*, char*) = nullptr;
  ze_result_t (*zeModuleBuildLogDestroy)(ze_module_build_log_handle_t) = nullptr;
  ze_result_t (*zeKernelCreate)(ze_module_handle_t, const kernel_desc_t*, ze_kernel_handle_t*) = nullptr;
  ze_result_t (*zeKernelDestroy)(ze_kernel_handle_t) = nullptr;
  ze_result_t (*zeKernelSetIndirectAccess)(ze_kernel_handle_t, uint32_t) = nullptr;
  ze_result_t (*zeKernelSetGroupSize)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) = nullptr;
  ze_result_t (*zeKernelSetArgumentValue)(ze_kernel_handle_t, uint32_t, size_t, const void*) = nullptr;
  ze_result_t (*zeCommandListAppendLaunchKernel)(ze_command_list_handle_t, ze_kernel_handle_t, const group_count_t*,
                                                 ze_event_handle_t, uint32_t, ze_event_handle_t*) = nullptr;
};
// ze_init_driver_type_desc_t {stype, pNext, flags}; GPU = 1, NPU = 2. The stype constant is the
// value we believe ze_api.h assigns to ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC (unverified without
// the SDK headers; the loader is expected to read only `flags`).
struct init_driver_type_desc_t { uint32_t stype; const void* pNext; uint32_t flags; };
constexpr uint32_t ST_INIT_DRIVER_TYPE_DESC_GUESS = 0x00020021;

struct DeviceInfo {
  ze_driver_handle_t driver = nullptr;
  ze_device_handle_t device = nullptr;
  uint32_t type = 0, vendor = 0, device_id = 0, driver_version = 0, api_version = 0;
  uint64_t max_alloc = 0, mem_total = 0;
  std::string name;
  int copy_ordinal = -1, compute_ordinal = -1;
  const char* type_name() const {
    switch (type) {
      case DEV_GPU: return "GPU";
      case DEV_VPU: return "NPU(VPU)";
      case DEV_CPU: return "CPU";
      default: return "other";
    }
  }
};

inline std::string hex(uint32_t v) { char b[16]; std::snprintf(b, sizeof b, "0x%08x", v); return b; }

class LevelZero {
 public:
  std::string loader_path, error;
  std::vector<DeviceInfo> devices;
  ze_context_handle_t ctx = nullptr;
  int gpu = -1;  // index into devices of the GPU used for USM
  Api api;

  bool load() {
#if defined(_WIN32)
    lib_ = (void*)LoadLibraryW(L"ze_loader.dll");
    if (lib_) { wchar_t p[MAX_PATH] = {0}; GetModuleFileNameW((HMODULE)lib_, p, MAX_PATH); loader_path = narrow(p); }
#else
    lib_ = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
    loader_path = lib_ ? "libze_loader.so.1" : "";
#endif
    if (!lib_) { error = "Level Zero loader not found (install the Intel GPU driver / level-zero package)"; return false; }
    bool ok = true;
#define SPLICE_ZE_SYM(n) ok &= bind(api.n, #n)
    SPLICE_ZE_SYM(zeInit); SPLICE_ZE_SYM(zeDriverGet); SPLICE_ZE_SYM(zeDriverGetApiVersion);
    SPLICE_ZE_SYM(zeDriverGetProperties); SPLICE_ZE_SYM(zeDeviceGet); SPLICE_ZE_SYM(zeDeviceGetProperties);
    SPLICE_ZE_SYM(zeDeviceGetMemoryProperties); SPLICE_ZE_SYM(zeDeviceGetCommandQueueGroupProperties);
    SPLICE_ZE_SYM(zeContextCreate); SPLICE_ZE_SYM(zeContextDestroy); SPLICE_ZE_SYM(zeMemAllocShared);
    SPLICE_ZE_SYM(zeMemAllocDevice); SPLICE_ZE_SYM(zeMemAllocHost); SPLICE_ZE_SYM(zeMemFree);
    SPLICE_ZE_SYM(zeMemGetAllocProperties); SPLICE_ZE_SYM(zeCommandListCreateImmediate);
    SPLICE_ZE_SYM(zeCommandListAppendMemoryCopy); SPLICE_ZE_SYM(zeCommandListDestroy);
#undef SPLICE_ZE_SYM
    bind(api.zeInitDrivers, "zeInitDrivers");  // optional
    bind(api.zeModuleCreate, "zeModuleCreate");
    bind(api.zeModuleDestroy, "zeModuleDestroy");
    bind(api.zeModuleBuildLogGetString, "zeModuleBuildLogGetString");
    bind(api.zeModuleBuildLogDestroy, "zeModuleBuildLogDestroy");
    bind(api.zeKernelCreate, "zeKernelCreate");
    bind(api.zeKernelDestroy, "zeKernelDestroy");
    bind(api.zeKernelSetIndirectAccess, "zeKernelSetIndirectAccess");
    bind(api.zeKernelSetGroupSize, "zeKernelSetGroupSize");
    bind(api.zeKernelSetArgumentValue, "zeKernelSetArgumentValue");
    bind(api.zeCommandListAppendLaunchKernel, "zeCommandListAppendLaunchKernel");
    if (!ok) error = "ze_loader is missing required entry points";
    return ok;
  }

  // Enumerate every driver/device (GPU and NPU), then create a context on the first GPU driver.
  // init_flags: 0 = all driver types, 1 = ZE_INIT_FLAG_GPU_ONLY, 2 = ZE_INIT_FLAG_VPU_ONLY (NPU).
  // use_init_drivers: use zeInitDrivers(GPU|NPU) instead of zeInit (multi-driver-type processes).
  bool init(uint32_t init_flags = 0, bool require_gpu = true, bool use_init_drivers = false) {
    ze_result_t r = 0;
    uint32_t nd = 0;
    std::vector<ze_driver_handle_t> drivers;
    if (use_init_drivers) {
      if (!api.zeInitDrivers) { error = "zeInitDrivers not exported by this loader"; return false; }
      init_driver_type_desc_t desc{ST_INIT_DRIVER_TYPE_DESC_GUESS, nullptr, 3u};
      if ((r = api.zeInitDrivers(&nd, nullptr, &desc)) != 0 || nd == 0) { error = "zeInitDrivers = " + hex(r) + " count=" + std::to_string(nd); return false; }
      drivers.resize(nd);
      api.zeInitDrivers(&nd, drivers.data(), &desc);
    } else {
      r = api.zeInit(init_flags);
      if (r != 0) { error = "zeInit(" + std::to_string(init_flags) + ") = " + hex(r); return false; }
      if ((r = api.zeDriverGet(&nd, nullptr)) != 0 || nd == 0) { error = "zeDriverGet = " + hex(r) + " count=" + std::to_string(nd); return false; }
      drivers.resize(nd);
      api.zeDriverGet(&nd, drivers.data());
    }
    for (auto drv : drivers) {
      uint32_t apiv = 0;
      api.zeDriverGetApiVersion(drv, &apiv);
      Padded<driver_properties_t> dp;
      dp.get()->stype = ST_DRIVER_PROPERTIES;
      api.zeDriverGetProperties(drv, dp.get());
      uint32_t ndev = 0;
      api.zeDeviceGet(drv, &ndev, nullptr);
      std::vector<ze_device_handle_t> devs(ndev);
      if (ndev) api.zeDeviceGet(drv, &ndev, devs.data());
      for (auto dev : devs) {
        DeviceInfo di;
        di.driver = drv; di.device = dev; di.api_version = apiv; di.driver_version = dp.get()->driverVersion;
        Padded<device_properties_t> p;
        p.get()->stype = ST_DEVICE_PROPERTIES;
        if (api.zeDeviceGetProperties(dev, p.get()) == 0) {
          di.type = p.get()->type; di.vendor = p.get()->vendorId; di.device_id = p.get()->deviceId;
          di.max_alloc = p.get()->maxMemAllocSize;
          p.get()->name[255] = 0;
          di.name = printable(p.get()->name);
        }
        uint32_t nm = 0;
        api.zeDeviceGetMemoryProperties(dev, &nm, nullptr);
        if (nm > 0) {
          uint32_t want = nm > 8 ? 8 : nm;
          // The API writes an array; give it a contiguous over-sized region.
          std::vector<device_memory_properties_t> arr(want + 4);
          std::memset(arr.data(), 0, arr.size() * sizeof(device_memory_properties_t));
          for (uint32_t i = 0; i < want; ++i) arr[i].stype = ST_DEVICE_MEMORY_PROPERTIES;
          if (api.zeDeviceGetMemoryProperties(dev, &want, arr.data()) == 0)
            for (uint32_t i = 0; i < want; ++i) di.mem_total += arr[i].totalSize;
        }
        uint32_t ng = 0;
        api.zeDeviceGetCommandQueueGroupProperties(dev, &ng, nullptr);
        if (ng > 0 && ng < 64) {
          std::vector<command_queue_group_properties_t> g(ng + 4);
          std::memset(g.data(), 0, g.size() * sizeof(command_queue_group_properties_t));
          for (uint32_t i = 0; i < ng; ++i) g[i].stype = ST_COMMAND_QUEUE_GROUP_PROPERTIES;
          if (api.zeDeviceGetCommandQueueGroupProperties(dev, &ng, g.data()) == 0)
            for (uint32_t i = 0; i < ng; ++i) {
              if ((g[i].flags & QG_COPY) && !(g[i].flags & QG_COMPUTE) && di.copy_ordinal < 0) di.copy_ordinal = (int)i;
              if ((g[i].flags & QG_COMPUTE) && di.compute_ordinal < 0) di.compute_ordinal = (int)i;
            }
        }
        devices.push_back(di);
      }
    }
    for (size_t i = 0; i < devices.size(); ++i)
      if (devices[i].type == DEV_GPU && devices[i].vendor == 0x8086) { gpu = (int)i; break; }
    if (gpu < 0) { error = "no Intel GPU device enumerated"; return !require_gpu; }
    context_desc_t cd{ST_CONTEXT_DESC, nullptr, 0};
    r = api.zeContextCreate(devices[gpu].driver, &cd, &ctx);
    if (r != 0) { error = "zeContextCreate = " + hex(r); ctx = nullptr; return false; }
    return true;
  }

  void* alloc_shared(size_t bytes, size_t align, ze_result_t* rc = nullptr) {
    if (gpu < 0 || !ctx) { if (rc) *rc = 0x78000001u; return nullptr; }
    device_mem_alloc_desc_t dd{ST_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    host_mem_alloc_desc_t hd{ST_HOST_MEM_ALLOC_DESC, nullptr, 0};
    void* p = nullptr;
    ze_result_t r = api.zeMemAllocShared(ctx, &dd, &hd, bytes, align, devices[gpu].device, &p);
    if (rc) *rc = r;
    return r == 0 ? p : nullptr;
  }
  void* alloc_host(size_t bytes, size_t align, ze_result_t* rc = nullptr) {
    if (!ctx) { if (rc) *rc = 0x78000001u; return nullptr; }
    host_mem_alloc_desc_t hd{ST_HOST_MEM_ALLOC_DESC, nullptr, 0};
    void* p = nullptr;
    ze_result_t r = api.zeMemAllocHost(ctx, &hd, bytes, align, &p);
    if (rc) *rc = r;
    return r == 0 ? p : nullptr;
  }
  void* alloc_device(size_t bytes, size_t align, ze_result_t* rc = nullptr) {
    if (gpu < 0 || !ctx) { if (rc) *rc = 0x78000001u; return nullptr; }
    device_mem_alloc_desc_t dd{ST_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    void* p = nullptr;
    ze_result_t r = api.zeMemAllocDevice(ctx, &dd, bytes, align, devices[gpu].device, &p);
    if (rc) *rc = r;
    return r == 0 ? p : nullptr;
  }
  void free(void* p) { if (p && ctx) api.zeMemFree(ctx, p); }
  const char* alloc_type(const void* p) {
    Padded<memory_allocation_properties_t> m;
    m.get()->stype = ST_MEMORY_ALLOCATION_PROPERTIES;
    ze_device_handle_t d = nullptr;
    if (api.zeMemGetAllocProperties(ctx, p, m.get(), &d) != 0) return "error";
    switch (m.get()->type) {
      case MEM_HOST: return "host";
      case MEM_DEVICE: return "device";
      case MEM_SHARED: return "shared";
      default: return "unknown(not a USM pointer)";
    }
  }
  // Synchronous immediate command list on the copy engine (falls back to the compute queue).
  ze_command_list_handle_t make_copy_list(std::string& err) {
    if (gpu < 0 || !ctx) { err = "no GPU context"; return nullptr; }
    const DeviceInfo& d = devices[gpu];
    int ord = d.copy_ordinal >= 0 ? d.copy_ordinal : d.compute_ordinal;
    if (ord < 0) ord = 0;
    command_queue_desc_t qd{ST_COMMAND_QUEUE_DESC, nullptr, (uint32_t)ord, 0, 0, QMODE_SYNCHRONOUS, 0};
    ze_command_list_handle_t cl = nullptr;
    ze_result_t r = api.zeCommandListCreateImmediate(ctx, d.device, &qd, &cl);
    if (r != 0) { err = "zeCommandListCreateImmediate = " + hex(r); return nullptr; }
    return cl;
  }
  ze_command_list_handle_t make_compute_list(std::string& err) {
    if (gpu < 0 || !ctx) { err = "no GPU context"; return nullptr; }
    const DeviceInfo& d = devices[gpu];
    int ord = d.compute_ordinal >= 0 ? d.compute_ordinal : 0;
    command_queue_desc_t qd{ST_COMMAND_QUEUE_DESC, nullptr, (uint32_t)ord, 0, 0, QMODE_SYNCHRONOUS, 0};
    ze_command_list_handle_t cl = nullptr;
    ze_result_t r = api.zeCommandListCreateImmediate(ctx, d.device, &qd, &cl);
    if (r != 0) { err = "zeCommandListCreateImmediate(compute) = " + hex(r); return nullptr; }
    return cl;
  }
  ze_result_t copy(ze_command_list_handle_t cl, void* dst, const void* src, size_t n) {
    return api.zeCommandListAppendMemoryCopy(cl, dst, src, n, nullptr, 0, nullptr);
  }
  void destroy_list(ze_command_list_handle_t cl) { if (cl) api.zeCommandListDestroy(cl); }

  ~LevelZero() {
    if (ctx) api.zeContextDestroy(ctx);
    // the loader stays loaded until process exit (unloading drivers mid-process is not worth the risk)
  }

 private:
  void* lib_ = nullptr;
  template <class F>
  bool bind(F& fn, const char* sym) {
#if defined(_WIN32)
    fn = reinterpret_cast<F>(GetProcAddress((HMODULE)lib_, sym));
#else
    fn = reinterpret_cast<F>(dlsym(lib_, sym));
#endif
    return fn != nullptr;
  }
  static std::string printable(const char* s) {
    std::string out;
    for (const char* c = s; *c && out.size() < 255; ++c) out += (*c >= 32 && *c < 127) ? *c : '?';
    return out;
  }
#if defined(_WIN32)
  static std::string narrow(const wchar_t* w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    return s;
  }
#endif
};

}  // namespace splice::l0
