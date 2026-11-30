// Test-only VNNI candidates. The baseline's production translation units are
// compiled from their original source. Include the baseline machinery under
// private comparison symbols to reuse its internal formats without a second
// copy of the production source. No candidate is linked into the engine.
#include "basalt/kernels/cpu/iq_avx2.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include <immintrin.h>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::cpu {
void iq256_gu_rows_mode_qfn_snapshot(int, int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int);
void iq256_rows_mode_qfn_snapshot(int, int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
}
#define BASALT_IQ_VNNI 1
#define BASALT_IQ_BMI2 1
#define BASALT_IQ_EXPORT(name) name##_qfn_snapshot
#include "../../../src/kernels/cpu/iq_avx2_rows.inc"
#undef BASALT_IQ_EXPORT

namespace basalt::kernels::cpu {
namespace {
// Test-only lookup variants. L=0 is the existing half decoder, L=1
// gathers a half at a time, L=2 uses scalar indices without PDEP even in
// the VNNI build. Keep the sign/scale arithmetic and accumulator lanes.
template <int TY, int L>
inline void decode_half(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
    if constexpr (L == 0 || (L == 2 && TY == 18)) {
        Fmt32<TY>::decode(b, j, half, g, sgn, sc);
    } else if constexpr (TY == 22) {
        const uint8_t* q = b + 2 + 8 * j + 4 * half;
        const unsigned h = b[66 + 2 * j + half];
        if constexpr (L == 1) {
            const __m128i lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) u32(q)));
            const __m128i hi = _mm_and_si128(
                _mm_sllv_epi32(_mm_set1_epi32((int) h), _mm_setr_epi32(8, 6, 4, 2)), _mm_set1_epi32(0x300));
            g = _mm256_i32gather_epi64((const long long*) iq2s_grid, _mm_or_si128(lo, hi), 8);
        } else {
            g = _mm256_set_epi64x((long long) iq2s_grid[q[3] | ((h << 2) & 0x300)],
                                  (long long) iq2s_grid[q[2] | ((h << 4) & 0x300)],
                                  (long long) iq2s_grid[q[1] | ((h << 6) & 0x300)],
                                  (long long) iq2s_grid[q[0] | ((h << 8) & 0x300)]);
        }
        sgn = sgn_vec(u32(b + 34 + 8 * j + 4 * half));
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    } else if constexpr (TY == 21) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const unsigned h = b[66 + 2 * j + half];
        if constexpr (L == 1) {
            const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
            const __m256i hi = _mm256_and_si256(
                _mm256_sllv_epi32(_mm256_set1_epi32((int) h), _mm256_setr_epi32(8,7,6,5,4,3,2,1)),
                _mm256_set1_epi32(0x100));
            g = _mm256_i32gather_epi32((const int*) iq3s_grid, _mm256_or_si256(lo, hi), 4);
        } else {
#define QFN_G3(k) (int) iq3s_grid[q[k] | ((h << (8 - (k))) & 0x100)]
            g = _mm256_set_epi32(QFN_G3(7), QFN_G3(6), QFN_G3(5), QFN_G3(4),
                                 QFN_G3(3), QFN_G3(2), QFN_G3(1), QFN_G3(0));
#undef QFN_G3
        }
        sgn = sgn_vec(u32(b + 74 + 8 * j + 4 * half));
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    } else if constexpr (TY == 18) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_i32gather_epi32((const int*) iq3xxs_grid,
                                  _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)), 4);
        const uint32_t w = u32(b + 66 + 8 * j + 4 * half);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w >> 21) & 127],
                                (long long) even_signs.v[(w >> 14) & 127],
                                (long long) even_signs.v[(w >> 7) & 127], (long long) even_signs.v[w & 127]);
        sc = sc32(2 * (int) (w >> 28) + 1);
    } else {
        Fmt32<TY>::decode(b, j, half, g, sgn, sc);
    }
}

template <int TY, int NT, bool Exact = false, int L = 0>
inline void row_dot_trial(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt32<TY>::bytes;
        rows_ahead(blk + prefetch_ahead);
        __m256i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m256i g, sgn, sc;
                decode_half<TY, L>(blk, j, half, g, sgn, sc);
                const int off = 64 * j + 32 * half;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acci[t] = iq_acc(acci[t], _mm256_maddubs_epi16(g, ys), sc);
                }
            }
        }
        const float dx = Exact ? h2f(u16(blk)) : h2f(u16(blk)) * Fmt32<TY>::K;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
    }
    if constexpr (Exact) {
        for (int t = 0; t < NT; ++t) res[t] = Fmt32<TY>::K * hsum8_ggml(accf[t]);
    } else {
        for (int t = 0; t < NT; ++t) res[t] = hsum8(accf[t]);
    }
}


// Experimental paired modes 2/3/5, only called by the CPU comparison test. Keep the integer
// and floating reduction order of row_dot for each projection. Share the activation
// load between two independent dots; no weight expansion or model-format change.
template <int TY, int NT, int L>
void gu_rows_pair(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                  float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gate = blob + (size_t) r * gu_row;
        const uint8_t* up = gate + up_off;
        __m256 fg[NT], fu[NT];
        for (int t = 0; t < NT; ++t) fg[t] = fu[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = gate + (size_t) i * Fmt32<TY>::bytes;
            const uint8_t* bu = up + (size_t) i * Fmt32<TY>::bytes;
            rows_ahead(bg + prefetch_ahead);
            rows_ahead(bu + prefetch_ahead);
            __m256i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                for (int half = 0; half < 2; ++half) {
                    __m256i gg, sg, cg, gu, su, cu;
                    decode_half<TY, L>(bg, j, half, gg, sg, cg);
                    decode_half<TY, L>(bu, j, half, gu, su, cu);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i a = _mm256_loadu_si256(
                            (const __m256i*) (y[t][i].qs + 64 * j + 32 * half));
                        ag[t] = iq_acc(ag[t], _mm256_maddubs_epi16(gg, _mm256_sign_epi8(a, sg)), cg);
                        au[t] = iq_acc(au[t], _mm256_maddubs_epi16(gu, _mm256_sign_epi8(a, su)), cu);
                    }
                }
            }
            const float dg = h2f(u16(bg)) * Fmt32<TY>::K;
            const float du = h2f(u16(bu)) * Fmt32<TY>::K;
            for (int t = 0; t < NT; ++t) {
                fg[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg * y[t][i].d), _mm256_cvtepi32_ps(ag[t]), fg[t]);
                fu[t] = _mm256_fmadd_ps(_mm256_set1_ps(du * y[t][i].d), _mm256_cvtepi32_ps(au[t]), fu[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float g = hsum8(fg[t]), u = hsum8(fu[t]);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

template <int TY, int L>
void gu_rows_pair_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                     float* const* ff, int r0, int r1) {
    if (nt == 1) gu_rows_pair<TY, 1, L>(blob, gu_row, up_off, n, act, ff, r0, r1);
    else if (nt == 2) gu_rows_pair<TY, 2, L>(blob, gu_row, up_off, n, act, ff, r0, r1);
    else gu_rows_nt<TY, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
}

// Control: identical half decoder to the paired candidate, but two separate
// dots. This isolates fusion from a change in lookup/grouping.
template <int TY, int NT, int L>
void gu_rows_lookup(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                    float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_trial<TY, NT, false, L>(blob + (size_t) r * gu_row, n / QK_K, y, g);
        row_dot_trial<TY, NT, false, L>(blob + up_off + (size_t) r * gu_row, n / QK_K, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int L>
void gu_rows_lookup_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                       float* const* ff, int r0, int r1) {
    if (nt == 1) gu_rows_lookup<TY, 1, L>(blob, gu_row, up_off, n, act, ff, r0, r1);
    else if (nt == 2) gu_rows_lookup<TY, 2, L>(blob, gu_row, up_off, n, act, ff, r0, r1);
    else gu_rows_nt<TY, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
}


} // namespace

void qfn_trial_gu(int mode, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                  const void* const* act, int nt, float* const* ff, int r0, int r1) {
    // Mode 0/1 compiled in this TU are code-generation controls, not new algorithms.
    if (mode == 0 || mode == 1) {
        iq256_gu_rows_mode_qfn_snapshot(mode, type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
        return;
    }
    switch (type) {
        case 18:
            switch (mode) {
                case 2: gu_rows_pair_nt<18, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 3: gu_rows_pair_nt<18, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 4: gu_rows_lookup_nt<18, 2>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 5: gu_rows_pair_nt<18, 2>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 6: gu_rows_lookup_nt<18, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
            }
            break;
        case 21:
            switch (mode) {
                case 2: gu_rows_pair_nt<21, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 3: gu_rows_pair_nt<21, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 4: gu_rows_lookup_nt<21, 2>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 5: gu_rows_pair_nt<21, 2>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 6: gu_rows_lookup_nt<21, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
            }
            break;
        case 22:
            switch (mode) {
                case 2: gu_rows_pair_nt<22, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 3: gu_rows_pair_nt<22, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 4: gu_rows_lookup_nt<22, 2>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 5: gu_rows_pair_nt<22, 2>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
                case 6: gu_rows_lookup_nt<22, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); return;
            }
            break;
    }
    iq256_gu_rows_mode_qfn_snapshot(0, type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}
} // namespace basalt::kernels::cpu
