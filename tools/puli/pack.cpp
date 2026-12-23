// Decode Loyal Puli's rotated projections, one GGUF row at a time.
// The scale arrays are expanded by the caller. No dense checkpoint is needed.
#include "ggml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using TritTable = std::array<std::array<float, 5>, 243>;

TritTable trits() {
    TritTable t{};
    for (int v = 0; v < 243; ++v) {
        int n = v;
        for (auto & x : t[v]) {
            x = float(n % 3 - 1);
            n /= 3;
        }
    }
    return t;
}

// Apply the normalized 512-point Sylvester transform to contiguous blocks,
// then undo the input-channel multipliers. Some are much larger than one.
void invert(float * x, const float * diag, int n) {
    for (int start = 0; start < n; start += 512) {
        float * block = x + start;
        for (int half = 1; half < 512; half *= 2) {
            for (int base = 0; base < 512; base += 2 * half) {
                for (int i = 0; i < half; ++i) {
                    const float a = block[base + i];
                    const float b = block[base + half + i];
                    block[base + i] = a + b;
                    block[base + half + i] = a - b;
                }
            }
        }
    }
    const float inv = 1.0f / std::sqrt(512.0f);
    for (int i = 0; i < n; ++i) x[i] = (x[i] * inv) * diag[i];
}

bool decode(const uint8_t * q, const float * scales, const uint8_t * gains,
            int bits, int row, int width, float * x) {
    const int64_t first = int64_t(row) * width;
    if (bits == 2) {
        // Base-3 digits cross row boundaries, so restart at the *global* offset.
        static const auto lut = trits();
        constexpr float gain[] = {0.62f, 0.86f, 1.12f, 1.48f};
        int j = 0;
        for (int64_t b = first / 5; j < width; ++b) {
            if (q[b] >= lut.size()) return false;
            const auto & digits = lut[q[b]];
            const int start = j == 0 ? int(first % 5) : 0;
            const int count = std::min(5 - start, width - j);
            std::copy_n(digits.data() + start, count, x + j);
            j += count;
        }
        gains += first / 64;
        scales += first / 128;
        for (int i = 0; i < width; i += 16) {
            const auto level = (gains[i / 64] >> (2 * ((i / 16) % 4))) & 3;
            const float s = gain[level] * scales[i / 128];
            for (int k = 0; k < 16; ++k) x[i + k] *= s;
        }
    } else {
        const auto * src = q + first * bits / 8;
        scales += first / 64;
        if (bits == 3) {
            for (int i = 0; i < width; i += 8, src += 3) {
                const uint32_t v = src[0] | (src[1] << 8) | (src[2] << 16);
                for (int k = 0; k < 8; ++k) x[i + k] = (float((v >> (3*k)) & 7) - 3.5f) * scales[i/64];
            }
        } else if (bits == 4) {
            for (int i = 0; i < width; i += 2) {
                x[i]   = (float(src[i/2] & 15) - 7.5f) * scales[i/64];
                x[i+1] = (float(src[i/2] >> 4) - 7.5f) * scales[i/64];
            }
        } else if (bits == 8) {
            const auto * vals = reinterpret_cast<const int8_t *>(src);
            for (int i = 0; i < width; ++i) x[i] = float(vals[i]) * scales[i/64];
        } else return false;
    }
    return true;
}
} // namespace

// 'bits' is 2 for packed trits, 3/4 for unsigned tables, 8 for signed int8.
// stats accumulates sum(x^2), sum(error^2), max(abs(error)), in float64.
extern "C" int puli_rows(const uint8_t * codes, const float * scales, const uint8_t * gains,
                         const float * diag, int bits, int width, int height, int first,
                         int count, int rope, int type, uint8_t * dst, size_t capacity,
                         double * stats, float * inspect) {
    if (!codes || !scales || !diag || !stats || !dst || (bits == 2 && !gains) ||
        width <= 0 || width % 512 || width > 19968 || height < 1 || height > 202048 ||
        first < 0 || count < 1 || count > height || first > height-count ||
        (rope && height % 128) || (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q4_K &&
        type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K)) return 1;
    const auto fmt = ggml_type(type);
    const auto bytes = ggml_row_size(fmt, width);
    if (capacity != bytes * count) return 2;
    const auto dequant = ggml_get_type_traits(fmt)->to_float;
    if (!dequant) return 3;
    std::vector<float> x(width), y(width);
    std::vector<ggml_bf16_t> bf(width);
    for (int i = 0; i < count; ++i) {
        const int row = first+i;
        const int source = rope ? (row/128)*128 + (row%2)*64 + (row%128)/2 : row;
        if (!decode(codes, scales, gains, bits, source, width, x.data())) return 4;
        invert(x.data(), diag, width);
        if (inspect) std::copy_n(x.data(), width, inspect + int64_t(i)*width);
        ggml_fp32_to_bf16_row_ref(x.data(), bf.data(), width);
        ggml_bf16_to_fp32_row(bf.data(), x.data(), width);
        auto * out = dst + i*bytes;
        if (ggml_quantize_chunk(fmt, x.data(), out, 0, 1, width, nullptr) != bytes) return 5;
        dequant(out, y.data(), width);
        double energy = 0, loss = 0, peak = 0;
        for (int j = 0; j < width; ++j) {
            const double value = x[j];
            const double err = value - y[j];
            energy += value * value;
            loss += err * err;
            peak = std::max(peak, std::abs(err));
        }
        stats[0] += energy;
        stats[1] += loss;
        stats[2] = std::max(stats[2], peak);
    }
    return (!std::isfinite(stats[0]) || !std::isfinite(stats[1]) ||
            !ggml_validate_row_data(fmt, dst, capacity)) ? 6 : 0;
}
