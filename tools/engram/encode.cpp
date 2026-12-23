// Encode 128-value Qwen4 embedding rows into stock llama.cpp Q2_0 and PTQ1_0.
// Reads raw little-endian BF16 from stdin, writes 36 + 28 bytes per row.
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
constexpr int N = 128;
constexpr int B = N / 2;
using values = std::array<float, N>;
using sorted_block = std::array<float, B>;

struct fit {
    double dot = 0;
    int norm = 0;
    double best = 0;
    double scale = 0;

    // For fixed integer codes c, the best scale is dot(x,c) / dot(c,c).
    // Compare the reduction in squared error with that of the best assignment.
    void add(double magnitude, int delta) {
        dot += magnitude;
        norm += delta;
        if (dot * dot > best * norm) {
            scale = dot / norm;
            best = dot * scale;
        }
    }
};

float q2_scale(const sorted_block & order) {
    // At decreasing positive scale d, a value gains its first unit at
    // d=2*abs(x) and a second at d=2*abs(x)/3 on the side with two levels.
    // Merge those two sorted event streams. Test both signs of the scale.
    fit plus, minus;
    int a = 0, b = 0;
    while (b < B) {
        if (a < B && 3.0f * std::abs(order[a]) >= std::abs(order[b])) {
            double x = std::abs(order[a++]);
            plus.add(x, 1);
            minus.add(x, 1);
        } else {
            const float x = order[b++];
            (x < 0 ? minus : plus).add(std::abs(x), 3);
        }
    }
    return float(plus.best >= minus.best ? plus.scale : -minus.scale);
}

float trit_scale(const sorted_block & left, const sorted_block & right) {
    // The nonzero trits at any scale are the k largest magnitudes.
    fit ternary;
    int a = 0, b = 0;
    while (a < B || b < B) {
        if (b == B || (a < B && std::abs(left[a]) >= std::abs(right[b]))) {
            ternary.add(std::abs(left[a++]), 1);
        } else {
            ternary.add(std::abs(right[b++]), 1);
        }
    }
    return float(ternary.scale);
}

float store_scale(unsigned char * dest, float value) {
    auto h = ggml_fp32_to_fp16(value);
    std::memcpy(dest, &h, sizeof h);
    const float d = ggml_fp16_to_fp32(h);
    if (!std::isfinite(d)) throw std::runtime_error("scale overflow");
    return d;
}

void pack_q2(const float * x, unsigned char * dest, float scale, float * check) {
    const float d = store_scale(dest, scale);
    const float sign = d < 0 ? -1.0f : 1.0f;
    const float h = 0.5f * std::abs(d);
    for (int i = 0; i < B; i += 4) {
        unsigned byte = 0;
        for (int j = 0; j < 4; ++j) {
            const float v = x[i+j] * sign;
            const int code = int(v >= -h) + int(v > h) + int(v > 3*h);
            byte |= unsigned(code) << (j*2);
            check[i+j] = (code-1) * d;
        }
        dest[2+i/4] = static_cast<unsigned char>(byte);
    }
}

struct summary {
    double squares = 0, error2 = 0, error3 = 0;
    int64_t rows = 0, reversed = 0;
};

void convert(const values & x, unsigned char * out, summary & stats) {
    static const auto q2 = ggml_get_type_traits(GGML_TYPE_Q2_0);
    static const auto trit = ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    sorted_block order[2];
    values expect, levels, decoded2, decoded3;
    for (int k = 0; k < 2; ++k) {
        std::copy_n(x.data() + k*B, B, order[k].data());
        std::sort(order[k].begin(), order[k].end(), [](float a, float b) {
            return std::abs(a) > std::abs(b);
        });
        float scale = q2_scale(order[k]);
        stats.reversed += scale < 0;
        pack_q2(x.data()+k*B, out+k*18, scale, expect.data()+k*B);
    }
    const float d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(trit_scale(order[0], order[1])));
    for (int i = 0; i < N; ++i) {
        levels[i] = float(int(x[i] > d*0.5f) - int(x[i] < -d*0.5f));
    }
    trit->from_float_ref(levels.data(), out+36, N);
    store_scale(out+62, d);
    // Decode every row through the pinned runtime before accepting it.
    q2->to_float(out, decoded2.data(), N);
    trit->to_float(out+36, decoded3.data(), N);
    double ref = 0, err2 = 0, err3 = 0;
    for (int i = 0; i < N; ++i) {
        if (decoded2[i] != expect[i] || decoded3[i] != levels[i]*d) {
            throw std::runtime_error("inconsistent native dequantization");
        }
        const double val = x[i], a = val - decoded2[i], b = val - decoded3[i];
        ref += val*val;
        err2 += a*a;
        err3 += b*b;
    }
    ++stats.rows;
    stats.squares += ref;
    stats.error2 += err2;
    stats.error3 += err3;
}
} // namespace

int main() try {
    if (ggml_blck_size(GGML_TYPE_Q2_0) != B || ggml_type_size(GGML_TYPE_Q2_0) != 18 ||
        ggml_blck_size(GGML_TYPE_PTQ1_0) != N || ggml_type_size(GGML_TYPE_PTQ1_0) != 28) return 2;
    std::array<ggml_bf16_t, N> in;
    alignas(64) std::array<unsigned char, 64> out;
    values row;
    summary stats;
    const uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char *>(&one) != 1) return 3;
    while (true) {
        const size_t count = std::fread(in.data(), 1, sizeof in, stdin);
        if (!count && std::feof(stdin)) break;
        if (count != sizeof in) return 4;
        ggml_bf16_to_fp32_row(in.data(), row.data(), N);
        if (!std::all_of(row.begin(), row.end(), [](float x){ return std::isfinite(x); })) return 5;
        convert(row, out.data(), stats);
        if (std::fwrite(out.data(), 1, out.size(), stdout) != out.size()) return 6;
    }
    if (std::fflush(stdout) != 0 || !stats.rows) return 7;
    std::cerr << std::setprecision(17) << stats.rows << " " << stats.reversed << " " << stats.squares
              << " " << stats.error2 << " " << stats.error3 << "\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 8;
}
