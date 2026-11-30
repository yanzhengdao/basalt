// E-core paired gate/up IQ rows, isolated from the existing AVX2/VNNI TUs.
// The v3 microbench selected trial5 (IQ2_S/IQ3_S) and trial2 (IQ3_XXS).
// Reuse the baseline non-PDEP Fmt32 decoders and VNNI accumulator. Keep
// each projection's accumulation/reduction order and the original SwiGLU.
#include "basalt/kernels/cpu/iq_avx2.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/platform/compiler.hpp"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#define BASALT_IQ_VNNI 1
#define BASALT_IQ_BMI2 0
#define BASALT_IQ_PAIR_HELPERS_ONLY
#include "iq_avx2_rows.inc"

namespace basalt::kernels::cpu {
namespace {
template <int TY, int NT>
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
                    Fmt32<TY>::decode(bg, j, half, gg, sg, cg);
                    Fmt32<TY>::decode(bu, j, half, gu, su, cu);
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


template <int TY>
void pair_nt(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
             int nt, float* const* ff, int r0, int r1) {
    if (nt == 1) gu_rows_pair<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1);
    else gu_rows_pair<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1);
}
}  // namespace

bool iq256_gu_rows_pair_vnni(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt != 1 && nt != 2) return false;
    switch (type) {
        case 22: pair_nt<22>(blob, gu_row, up_off, n, act, nt, ff, r0, r1); return true;
        case 18: pair_nt<18>(blob, gu_row, up_off, n, act, nt, ff, r0, r1); return true;
        case 21: pair_nt<21>(blob, gu_row, up_off, n, act, nt, ff, r0, r1); return true;
        default: return false;
    }
}
}  // namespace basalt::kernels::cpu
