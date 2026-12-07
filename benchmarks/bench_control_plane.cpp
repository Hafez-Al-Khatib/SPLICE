// SPLICE control-plane micro-benchmark (invariant 4: < 0.2 ms host CPU work per layer).
//
// Per MoE layer and speculative window of K draft tokens the host control plane must:
//   1. router GEMV   logits[K][E] = X[K][H] . W_gate[E][H]        (fp32)
//   2. top-k         k experts per token
//   3. de-duplicate  union of the K tokens' experts (bitmask)
//   4. Markov        score[j] = sum_{i in union} P_l[i][j]; top-m lookahead set for layer l+1
//   5. cache lookup  misses = union & ~resident_l (bitmask) -> I/O submission list
// We time the full per-layer step and the "lookup-only" part (steps 2-5, i.e. when the router GEMV
// is fused into the iGPU/NPU layer kernel and the CPU only receives logits).  Single thread.
#include <array>
#include <random>

#include <immintrin.h>

#include "splice/platform.hpp"

using namespace splice;

struct Model { const char* name; int H, E, k, L; };

// Fixed-size per-token scratch (top-k lists). Checked for every model in main(); larger k needs a bigger bound.
constexpr int kMaxK = 32;

static inline void topk_insert(const float* v, int n, int k, int* out) {
  float best[kMaxK];
  int idx[kMaxK];
  int m = 0;
  for (int j = 0; j < n; ++j) {
    float x = v[j];
    if (m < k) {
      int p = m++;
      while (p > 0 && best[p - 1] < x) { best[p] = best[p - 1]; idx[p] = idx[p - 1]; --p; }
      best[p] = x; idx[p] = j;
    } else if (x > best[k - 1]) {
      int p = k - 1;
      while (p > 0 && best[p - 1] < x) { best[p] = best[p - 1]; idx[p] = idx[p - 1]; --p; }
      best[p] = x; idx[p] = j;
    }
  }
  for (int i = 0; i < k; ++i) out[i] = idx[i];
}

static inline int popcount64(uint64_t x) {
#if defined(_MSC_VER)
  return (int)__popcnt64(x);
#else
  return __builtin_popcountll(x);
#endif
}

// ---- explicit AVX2 router GEMV kernels: logits[t][e] = x_t . W[e] for K <= 8 tokens --------------------
static inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 sh = _mm_movehdup_ps(lo), s = _mm_add_ps(lo, sh);
  sh = _mm_movehl_ps(sh, s);
  return _mm_cvtss_f32(_mm_add_ss(s, sh));
}
enum class WFmt { F32, BF16, I8 };
template <WFmt F>
static inline __m256 load_w8(const void* Wv, size_t off) {
  if constexpr (F == WFmt::F32) {
    return _mm256_loadu_ps(static_cast<const float*>(Wv) + off);
  } else if constexpr (F == WFmt::BF16) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const uint16_t*>(Wv) + off));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
  } else {
    __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(static_cast<const int8_t*>(Wv) + off));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
  }
}
template <WFmt F>
static inline float load_w1(const void* Wv, size_t off) {
  if constexpr (F == WFmt::F32) {
    return static_cast<const float*>(Wv)[off];
  } else if constexpr (F == WFmt::BF16) {
    const uint32_t u = (uint32_t)static_cast<const uint16_t*>(Wv)[off] << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  } else {
    return (float)static_cast<const int8_t*>(Wv)[off];
  }
}
// Compile-time K tokens x U-way unroll over h: K*U independent accumulators stay in YMM registers and break
// the FMA dependency chain (U chosen so that K*U ~= 8). Each weight vector is converted once, used K times.
template <WFmt F, int K, int U>
static void router_gemv_k(const void* Wv, const float* scale, int E, int H, const float* X, float* out) {
  for (int e = 0; e < E; ++e) {
    __m256 acc[K][U];
    for (int t = 0; t < K; ++t)
      for (int u = 0; u < U; ++u) acc[t][u] = _mm256_setzero_ps();
    const size_t row = (size_t)e * H;
    const int Hv = H - H % (8 * U);  // vectorised part; the remainder (H not a multiple of 8U) is done in scalar code
    for (int h = 0; h < Hv; h += 8 * U) {
      for (int u = 0; u < U; ++u) {
        const __m256 wv = load_w8<F>(Wv, row + h + 8 * u);
        for (int t = 0; t < K; ++t)
          acc[t][u] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(X + (size_t)t * H + h + 8 * u), acc[t][u]);
      }
    }
    const float s = (F == WFmt::I8) ? scale[e] : 1.f;
    for (int t = 0; t < K; ++t) {
      __m256 a = acc[t][0];
      for (int u = 1; u < U; ++u) a = _mm256_add_ps(a, acc[t][u]);
      float tail = 0.f;
      for (int h = Hv; h < H; ++h) tail += load_w1<F>(Wv, row + h) * X[(size_t)t * H + h];
      out[(size_t)t * E + e] = (hsum256(a) + tail) * s;
    }
  }
}
template <WFmt F>
static void router_gemv_f(const void* Wv, const float* scale, int E, int H, const float* X, int K, float* out) {
  switch (K) {  // any H; multiples of 64 (2048, 2816) take the fully vectorised path
    case 1: router_gemv_k<F, 1, 8>(Wv, scale, E, H, X, out); break;
    case 4: router_gemv_k<F, 4, 2>(Wv, scale, E, H, X, out); break;
    case 8: router_gemv_k<F, 8, 1>(Wv, scale, E, H, X, out); break;
    default:
      for (int t = 0; t < K; ++t) router_gemv_k<F, 1, 8>(Wv, scale, E, H, X + (size_t)t * H, out + (size_t)t * E);
  }
}
static void router_gemv(WFmt fmt, const void* Wv, const float* scale, int E, int H, const float* X, int K, float* out) {
  if (fmt == WFmt::F32) router_gemv_f<WFmt::F32>(Wv, scale, E, H, X, K, out);
  else if (fmt == WFmt::BF16) router_gemv_f<WFmt::BF16>(Wv, scale, E, H, X, K, out);
  else router_gemv_f<WFmt::I8>(Wv, scale, E, H, X, K, out);
}

// Pin the control-plane thread to performance cores (hybrid Intel CPUs: P-cores report the highest
// EfficiencyClass). Returns a description of the placement for the JSON record.
static std::string pin_to_performance_cores() {
#if defined(_WIN32)
  ULONG len = 0;
  GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
  std::vector<unsigned char> buf(len);
  if (!GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()), len, &len, GetCurrentProcess(), 0))
    return "unpinned (GetSystemCpuSetInformation failed)";
  std::vector<ULONG> ids;
  BYTE best = 0;
  for (size_t off = 0; off < len;) {
    auto* e = reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data() + off);
    if (e->Type == CpuSetInformation) best = std::max(best, e->CpuSet.EfficiencyClass);
    off += e->Size;
  }
  for (size_t off = 0; off < len;) {
    auto* e = reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data() + off);
    if (e->Type == CpuSetInformation && e->CpuSet.EfficiencyClass == best) ids.push_back(e->CpuSet.Id);
    off += e->Size;
  }
  if (ids.empty() || !SetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), (ULONG)ids.size()))
    return "unpinned (SetThreadSelectedCpuSets failed)";
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  return "pinned to " + std::to_string(ids.size()) + " CPU sets of efficiency class " + std::to_string(best) +
         " (performance cores), THREAD_PRIORITY_HIGHEST";
#else
  return "unpinned (linux: use taskset to select P-cores)";
#endif
}

// Self-test for shapes the timed models do not cover: H not a multiple of the vector width (scalar tail)
// and E > 128 (multi-word expert bitmasks). Returns false on mismatch.
static bool self_test() {
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int E = 256, H = 1000, k = 8;
  std::vector<float> W((size_t)E * H), X((size_t)4 * H), out((size_t)4 * E);
  for (auto& w : W) w = nd(rng);
  for (auto& x : X) x = nd(rng);
  for (int K : {1, 4}) {
    router_gemv(WFmt::F32, W.data(), nullptr, E, H, X.data(), K, out.data());
    for (int t = 0; t < K; ++t)
      for (int e = 0; e < E; ++e) {
        double ref = 0;
        for (int h = 0; h < H; ++h) ref += (double)W[(size_t)e * H + h] * X[(size_t)t * H + h];
        if (std::fabs(ref - out[(size_t)t * E + e]) > 1e-3 * (1 + std::fabs(ref))) return false;
      }
  }
  // bitmask union over 4 words: experts 3, 64, 130, 255 (+ a duplicate) -> 4 distinct, 2 of them resident
  std::vector<uint64_t> need((E + 63) / 64, 0), res((E + 63) / 64, 0);
  int ids[kMaxK] = {3, 64, 130, 255, 3, 64, 130, 255};
  for (int i = 0; i < k; ++i) need[ids[i] >> 6] |= 1ull << (ids[i] & 63);
  res[1] = 1ull;           // expert 64
  res[3] = 1ull << 63;     // expert 255
  int distinct = 0, misses = 0;
  for (size_t w = 0; w < need.size(); ++w) { distinct += popcount64(need[w]); misses += popcount64(need[w] & ~res[w]); }
  return distinct == 4 && misses == 2;
}

int main(int argc, char** argv) {
  int steps = argc > 1 ? std::atoi(argv[1]) : 400;
  if (!self_test()) {
    std::fprintf(stderr, "self-test FAILED (scalar tail or multi-word bitmask)\n");
    return 3;
  }
  const std::string placement = pin_to_performance_cores();
  std::printf("thread placement: %s\n", placement.c_str());
  const Model models[] = {{"granite-3.1-1b-a400m", 1024, 32, 8, 24},
                          {"qwen1.5-moe-a2.7b", 2048, 60, 4, 24},
                          {"deepseek-v2-lite", 2048, 64, 6, 26},
                          {"qwen3-30b-a3b", 2048, 128, 8, 48},
                          {"gemma4-26b-a4b", 2816, 128, 8, 30}};
  const int Ks[] = {1, 4, 5, 8};
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  // Anti-dead-code sink: results feed it so the optimiser cannot drop the timed work. The exit code tests it
  // against an arbitrary value only so that it is "used"; it is not an error check.
  volatile int sink = 0;
  Json J;
  J.obj().kv("schema", "splice-telemetry/1").kv("kind", "control_plane_cpp").kv("cpu", cpu_brand())
      .kv("budget_us_per_layer", 200.0).kv("threads", 1).kv("thread_placement", placement).arr("results");
  std::printf("%-22s %2s | %-28s | %-28s\n", "model", "K", "full step per layer (us)", "lookup-only per layer (us)");
  for (const Model& M : models) {
    if (M.k > kMaxK || M.k > M.E) {
      std::fprintf(stderr, "model %s: k=%d exceeds kMaxK=%d or E=%d\n", M.name, M.k, kMaxK, M.E);
      return 2;
    }
  }
  for (const Model& M : models) {
    const int nw = (M.E + 63) / 64;  // 64-bit words per expert bitmask (any E)
    std::vector<float> W((size_t)M.L * M.E * M.H), P((size_t)M.L * M.E * M.E);
    for (auto& w : W) w = nd(rng) * 0.02f;
    for (auto& p : P) p = (float)(rng() % 1000) / 1000.f;
    std::vector<std::vector<uint64_t>> resident(M.L, std::vector<uint64_t>(nw));
    for (auto& r : resident)
      for (auto& wd : r) { wd = rng() | ((uint64_t)rng() << 32); wd &= wd >> 1; }
    for (int K : Ks) {
      std::vector<float> X((size_t)K * M.H), logits((size_t)K * M.E), score(M.E);
      for (auto& x : X) x = nd(rng);
      std::vector<double> full, lookup;
      full.reserve((size_t)steps * M.L);
      lookup.reserve((size_t)steps * M.L);
      int ids[kMaxK], pred[kMaxK];
      std::vector<uint64_t> need(nw);
      for (int s = 0; s < steps; ++s) {
        for (int l = 0; l < M.L; ++l) {
          const float* Wl = &W[(size_t)l * M.E * M.H];
          const uint64_t t0 = now_ns();
          // expert-outer / token-inner: each router row is streamed from memory once per window
          for (int e = 0; e < M.E; ++e) {
            const float* w = Wl + (size_t)e * M.H;
            for (int t = 0; t < K; ++t) {
              const float* x = &X[(size_t)t * M.H];
              float acc = 0.f;
              for (int h = 0; h < M.H; ++h) acc += x[h] * w[h];
              logits[(size_t)t * M.E + e] = acc;
            }
          }
          const uint64_t t1 = now_ns();
          std::fill(need.begin(), need.end(), 0ull);
          for (int t = 0; t < K; ++t) {
            topk_insert(&logits[(size_t)t * M.E], M.E, M.k, ids);
            for (int i = 0; i < M.k; ++i) need[ids[i] >> 6] |= 1ull << (ids[i] & 63);
          }
          std::fill(score.begin(), score.end(), 0.f);
          const float* Pl = &P[(size_t)l * M.E * M.E];
          for (int w = 0; w < nw; ++w)
            for (uint64_t b = need[w]; b; b &= b - 1) {
#if defined(_MSC_VER)
              unsigned long bit; _BitScanForward64(&bit, b);
#else
              int bit = __builtin_ctzll(b);
#endif
              const float* row = Pl + (size_t)(w * 64 + (int)bit) * M.E;
              for (int j = 0; j < M.E; ++j) score[j] += row[j];
            }
          topk_insert(score.data(), M.E, M.k, pred);
          int misses = 0;
          for (int w = 0; w < nw; ++w) misses += popcount64(need[w] & ~resident[l][w]);
          const uint64_t t2 = now_ns();
          sink = sink + misses + pred[0];
          full.push_back((t2 - t0) / 1e3);
          lookup.push_back((t2 - t1) / 1e3);
        }
      }
      Stats f = summarize(full), u = summarize(lookup);
      std::printf("%-22s %2d | p50 %7.2f  p99 %7.2f | p50 %7.2f  p99 %7.2f\n", M.name, K, f.p50, f.p99, u.p50, u.p99);
      J.obj().kv("model", M.name).kv("H", M.H).kv("E", M.E).kv("k", M.k).kv("L", M.L).kv("K", K)
          .stats("full_step_us_per_layer", f).stats("lookup_only_us_per_layer", u)
          .kv("within_budget_p99", f.p99 < 200.0).end();
    }
  }
  J.end();

  // ---- router GEMV weight formats (all L layers streamed, as in a real decode step) -------------------
  J.arr("router_variants");
  std::printf("\n%-22s %2s | %-26s %-26s %-26s | top-k agree bf16 / int8\n", "router GEMV", "K", "fp32 p50/p99 (us/layer)",
              "bf16 p50/p99", "int8 p50/p99");
  for (const Model& M : models) {
    if (M.E < 64) continue;
    const size_t n = (size_t)M.L * M.E * M.H;
    std::vector<float> W(n), sc((size_t)M.L * M.E);
    std::vector<uint16_t> W16(n);
    std::vector<int8_t> W8(n);
    for (auto& w : W) w = nd(rng) * 0.02f;
    for (size_t r = 0; r < (size_t)M.L * M.E; ++r) {
      float mx = 1e-12f;
      for (int h = 0; h < M.H; ++h) mx = std::max(mx, std::fabs(W[r * M.H + h]));
      sc[r] = mx / 127.f;
      for (int h = 0; h < M.H; ++h) {
        const float w = W[r * M.H + h];
        uint32_t u;
        std::memcpy(&u, &w, 4);
        W16[r * M.H + h] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);  // round-to-nearest-even bf16
        W8[r * M.H + h] = (int8_t)std::lround(w / sc[r]);
      }
    }
    for (int K : {1, 4, 8}) {
      std::vector<float> X((size_t)K * M.H), lf((size_t)K * M.E), lq((size_t)K * M.E);
      Stats st[3];
      const void* bufs[3] = {W.data(), W16.data(), W8.data()};
      const WFmt fmts[3] = {WFmt::F32, WFmt::BF16, WFmt::I8};
      const size_t esz[3] = {4, 2, 1};
      for (int f = 0; f < 3; ++f) {
        std::vector<double> ts;
        for (int s = 0; s < steps; ++s)
          for (int l = 0; l < M.L; ++l) {
            for (auto& x : X) x = nd(rng);
            const uint64_t t0 = now_ns();
            router_gemv(fmts[f], static_cast<const char*>(bufs[f]) + (size_t)l * M.E * M.H * esz[f], &sc[(size_t)l * M.E],
                        M.E, M.H, X.data(), K, lq.data());
            ts.push_back((now_ns() - t0) / 1e3);
            sink = sink + (lq[0] > 1e30f);
          }
        st[f] = summarize(ts);
      }
      // top-k agreement of quantized routers vs fp32 on random activations (proxy; real logits have larger gaps)
      double agree[3] = {0, 0, 0};
      const int trials = 400;
      for (int tr = 0; tr < trials; ++tr) {
        const int l = tr % M.L;
        for (auto& x : X) x = nd(rng);
        router_gemv(WFmt::F32, W.data() + (size_t)l * M.E * M.H, nullptr, M.E, M.H, X.data(), 1, lf.data());
        int ref[kMaxK], got[kMaxK];
        topk_insert(lf.data(), M.E, M.k, ref);
        std::sort(ref, ref + M.k);
        for (int f = 1; f < 3; ++f) {
          router_gemv(fmts[f], static_cast<const char*>(bufs[f]) + (size_t)l * M.E * M.H * esz[f], &sc[(size_t)l * M.E], M.E,
                      M.H, X.data(), 1, lq.data());
          topk_insert(lq.data(), M.E, M.k, got);
          std::sort(got, got + M.k);
          agree[f] += std::equal(ref, ref + M.k, got) ? 1.0 : 0.0;
        }
      }
      std::printf("%-22s %2d | %8.1f / %8.1f          %8.1f / %8.1f          %8.1f / %8.1f          | %.3f / %.3f\n",
                  M.name, K, st[0].p50, st[0].p99, st[1].p50, st[1].p99, st[2].p50, st[2].p99, agree[1] / trials, agree[2] / trials);
      J.obj().kv("model", M.name).kv("E", M.E).kv("H", M.H).kv("L", M.L).kv("K", K)
          .stats("fp32_us_per_layer", st[0]).stats("bf16_us_per_layer", st[1]).stats("int8_us_per_layer", st[2])
          .kv("topk_set_agreement_bf16_vs_fp32", agree[1] / trials).kv("topk_set_agreement_int8_vs_fp32", agree[2] / trials)
          .kv("note", "random Gaussian router weights/activations; agreement is a pessimistic proxy").end();
    }
  }
  J.end();  // results
  J.obj("run").kv("peak_rss_bytes", peak_rss_bytes()).end();
  J.end();
  std::printf("%s\n", J.str().c_str());
  return sink == 42 ? 1 : 0;
}
