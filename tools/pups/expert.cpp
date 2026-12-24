// Decode an integral number of Pack of Pups expert rows into the ordinary
// Qwen4 basis. start counts weights, not bytes. Five trits share one byte.
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

extern "C" int restore_rows(const uint8_t *packed, size_t bytes, const float *scales,
                            const uint8_t *ratios, const float *signs, const float *levels,
                            int64_t start, int64_t rows, int width, float *out) {
    if ((width != 512 && width != 2048) || start < 0 || start % width ||
        rows < 1 || rows > 2048 || uint64_t(start) + rows * width > bytes * 5) {
        return 1;
    }
    float steps[4][5];
    for (int code = 0; code < 4; ++code) {
        for (int used = 0; used <= 4; ++used) {
            steps[code][used] = std::clamp(
                1.0f + levels[code] / std::sqrt(float(std::max(used, 1))), 0.125f, 2.0f);
        }
    }
    constexpr int n = 512;
    const float inv = 1.0f / std::sqrt(float(n));
    for (int64_t j = 0; j < rows * width; j += n) {
        const int64_t base = start + j;
        float *x = out + j;
        int8_t trits[n];
        // Successive rows can share a byte, even though no scale or step
        // crosses a row boundary.
        for (int i = 0; i < n;) {
            const int64_t offset = base + i;
            int value = packed[offset / 5];
            if (value >= 243) return 2;
            const int begin = offset % 5;
            for (int k = 0; k < begin; ++k) value /= 3;
            for (int k = begin; k < 5 && i < n; ++k) {
                trits[i++] = int8_t(value % 3 - 1);
                value /= 3;
            }
        }
        for (int i = 0; i < n; i += 4) {
            int used = 0;
            for (int k = 0; k < 4; ++k) used += trits[i+k] != 0;
            const int code = (ratios[(base+i)/16] >> (2*((i/4) % 4))) & 3;
            const float s = scales[(base+i)/256] * steps[code][used];
            for (int k = 0; k < 4; ++k) {
                x[i+k] = trits[i+k] * s * signs[(j % width)+i+k];
            }
        }
        // Sylvester Hadamard, normalized once. All arithmetic here is F32.
        for (int stride = 1; stride < n; stride *= 2) {
            for (int off = 0; off < n; off += 2*stride) {
                for (int i = off; i < off + stride; ++i) {
                    const float a = x[i], b = x[i+stride];
                    x[i] = a+b;
                    x[i+stride] = a-b;
                }
            }
        }
        for (int i = 0; i < n; ++i) x[i] *= inv;
    }
    return 0;
}

static bool allowed(int type) {
    switch (type) {
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_PTQ1_0: return true;
        default: return false;
    }
}

extern "C" int encode_rows(int type, const float *src, const float *imatrix, int64_t rows,
                           int64_t width, uint8_t *dst, size_t size, float *restored) {
    if (!allowed(type) || rows < 1 || width < 1 || rows > 65536 || width > 16384) return 1;
    const auto t = ggml_type(type);
    if (width % ggml_blck_size(t) || size != rows * ggml_row_size(t, width)) return 2;
    if (!imatrix && ggml_quantize_requires_imatrix(t)) return 3;
    if (ggml_quantize_chunk(t, src, dst, 0, rows, width, imatrix) != size) return 4;
    if (!ggml_validate_row_data(t, dst, size)) return 5;
    if (restored) ggml_get_type_traits(t)->to_float(dst, restored, rows * width);
    return 0;
}
