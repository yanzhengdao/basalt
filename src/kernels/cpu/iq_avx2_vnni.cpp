// src/kernels/cpu/iq_avx2_vnni.cpp - iq_avx2_rows.inc built for AVX-VNNI: the same rows, the int16 products summed by the
// one instruction that does the `madd` and the `add`.  Only called behind cpu_avxvnni_ok().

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

#define BASALT_IQ_VNNI 1
#define BASALT_IQ_BMI2 1
#define BASALT_IQ_EXPORT(name) name##_vnni
#include "iq_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool iq256_gu_rows_try_ecore(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if ((nt != 1 && nt != 2) || (type != 22 && type != 18 && type != 21)) return false;
    // gather_here() is false on other vendors as well, so restrict this
    // experiment to Intel hybrid CPUs. Reuse the existing 64-call core cache.
    static const bool intel_hybrid = [] {
        unsigned r[4]{};
        platform::cpuid(0, 0, r);
        if (r[0] < 0x1a || r[1] != 0x756e6547u || r[3] != 0x49656e69u || r[2] != 0x6c65746eu) return false;
        platform::cpuid(7, 0, r);
        return (r[3] & (1u << 15)) != 0;
    }();
    if (!intel_hybrid || gather_here()) return false;
    return iq256_gu_rows_pair_vnni(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

}  // namespace basalt::kernels::cpu
