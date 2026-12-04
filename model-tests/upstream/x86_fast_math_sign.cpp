// Compile against ncnn's private x86 headers, with optimization and fast math.
// This is a header-level check, not a bridge or model smoke test.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>

#ifndef NCNN_FORCEINLINE
#define NCNN_FORCEINLINE __attribute__((always_inline)) inline
#endif
// This unused helper is normally declared through ncnn/mat.h.
namespace ncnn { float bfloat16_to_float32(unsigned short); }
#include "sse_mathfun.h"
#if defined(__AVX2__)
#include "avx_mathfun.h"
#endif
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include "avx512_mathfun.h"
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define VECTOR __m512
#define LANES 16
#define LOAD _mm512_loadu_ps
#define STORE _mm512_storeu_ps
#define ASIN asin512_ps
#define ACOS acos512_ps
#define ATAN atan512_ps
#define ASINH asinh512_ps
#define ATAN2 atan2512_ps
#elif defined(__AVX2__)
#define VECTOR __m256
#define LANES 8
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define ASIN asin256_ps
#define ACOS acos256_ps
#define ATAN atan256_ps
#define ASINH asinh256_ps
#define ATAN2 atan2256_ps
#else
#define VECTOR __m128
#define LANES 4
#define LOAD _mm_loadu_ps
#define STORE _mm_storeu_ps
#define ASIN asin_ps
#define ACOS acos_ps
#define ATAN atan_ps
#define ASINH asinh_ps
#define ATAN2 atan2_ps
#endif

static bool near_finite(float value, double expected)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    // Finite-only compiler modes may fold std::isfinite to true.
    if ((bits & 0x7f800000u) == 0x7f800000u)
        return false;
    return std::abs(static_cast<double>(value) - expected) < 4e-5;
}

int main()
{
    volatile float negative[] = {-0.125f, -0.375f, -0.625f, -0.875f};
    float xs[LANES], ys[LANES], out[5][LANES];
    int tested = 0, failed = 0;
    for (int shift = 0; shift < 4; ++shift)
    {
        for (int i = 0; i < LANES; ++i)
        {
            ys[i] = negative[(shift + i) % 4];
            xs[i] = (i % 2 ? 1.0f : -1.0f) * (0.125f + 0.25f * ((i + 2 * shift) % 4));
        }
        const VECTOR x = LOAD(xs), y = LOAD(ys);
        STORE(out[0], ASIN(y));
        STORE(out[1], ACOS(y));
        STORE(out[2], ATAN(y));
        STORE(out[3], ASINH(y));
        STORE(out[4], ATAN2(y, x));
        for (int i = 0; i < LANES; ++i)
        {
            const double sx = xs[i], sy = ys[i];
            const double expected[] = {std::asin(sy), std::acos(sy), std::atan(sy),
                                       std::asinh(sy), std::atan2(sy, sx)};
            for (int j = 0; j < 5; ++j)
            {
                ++tested;
                if (!near_finite(out[j][i], expected[j]))
                    ++failed;
            }
        }
    }
    std::printf("%d lanes: %d/%d passed\n", LANES, tested - failed, tested);
    return failed ? 1 : 0;
}
