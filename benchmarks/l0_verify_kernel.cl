#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
// OpenCL C source for the SPLICE Gate-2 Level Zero SPIR-V zero-copy verification kernel.
// Compiled offline to SPIR-V (`verify_kernel.spv`) and launched directly by
// `l0_usm_kernel_probe` via `zeModuleCreate` + `zeCommandListAppendLaunchKernel`.
__kernel void verify_pattern_l0(__global const ulong* buf,
                                __global const ulong* offs,
                                __global ulong* bad,
                                ulong words_per_block,
                                ulong seed,
                                uint threads_per_block) {
  ulong gid = (ulong)get_global_id(0);
  ulong b = gid / (ulong)threads_per_block;
  ulong tid = gid % (ulong)threads_per_block;
  __global const ulong* w = buf + b * words_per_block;
  ulong base = offs[b] >> 3;
  ulong local_bad = 0;
  for (ulong i = tid; i < words_per_block; i += (ulong)threads_per_block) {
    ulong x = (base + i) ^ seed;
    x += 0x9E3779B97F4A7C15UL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
    x ^= (x >> 31);
    local_bad += (ulong)(w[i] != x);
  }
  if (local_bad != 0) {
    atom_add((__global volatile ulong*)(bad + b), local_bad);
  }
}
