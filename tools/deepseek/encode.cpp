// Read 264-byte DeepSeek V4.1 Engram MXFP8 rows. Emit two PTQ1_0 blocks per row.
// Use the public ggml decoder for a separate, element-by-element check of every block.
#include "ggml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
constexpr int N = 128;
using Input = std::array<unsigned char, 132>;
using Output = std::array<unsigned char, 28>;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(ggml_fp16_t) == 2);

struct Stats {
    uint64_t groups = 0, zeros = 0, active = 0;
    double squares = 0, error = 0, decoded = 0;
};

struct Encoder {
    const ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    // F8 E4M3 magnitudes scaled by a power of two have at most 3 fraction
    // bits. The exponent and those 3 bits give a compact ordered histogram.
    // Only the occupied bins are visited in the least-squares search.
    std::array<uint8_t, 2048> counts{};
    std::array<uint64_t, 32> bits{};
    std::array<float, 2048> values{};
    std::array<std::array<uint16_t, 128>, 256> lut{};

    Encoder() {
        if (!traits || !traits->to_float || traits->blck_size != N || traits->type_size != sizeof(Output)) {
            throw std::runtime_error("Need stock PTQ1_0 blocks");
        }
        for (int s = 0; s < 255; ++s) {
            for (int a = 1; a < 127; ++a) {
                const int e = a >> 3;
                const int m = (a & 7) + (e ? 8 : 0);
                const float v = std::ldexp(float(m), std::max(e, 1) - 10 + s - 127);
                // Reject values outside the range of this conversion.
                if (!std::isnormal(v) || v > 65504.0f) continue;
                uint32_t word;
                std::memcpy(&word, &v, sizeof(word));
                if (word & 0xFFFFFU) throw std::runtime_error("Non-dyadic magnitude");
                const unsigned k = word >> 20;
                values.at(k) = v;
                lut[s][a] = uint16_t(k);
            }
        }
    }

    void block(const Input & in, Output & out, Stats & stats) {
        alignas(32) float x[N], decoded[N];
        uint32_t used = 0;
        for (int part = 0; part < 4; ++part) {
            const unsigned char * p = in.data() + part * 33;
            if (p[0] == 255) throw std::runtime_error("Invalid MX scale");
            const auto & map = lut[p[0]];
            for (int j = 0; j < 32; ++j) {
                const unsigned byte = p[j+1];
                const unsigned a = byte & 127U;
                const int k = map[a];
                x[32*part+j] = byte & 128U ? -values[k] : values[k];
                if (!k) {
                    if (a) throw std::runtime_error("Non-finite or out-of-range value");
                    continue;
                }
                ++counts[k];
                bits[k >> 6] |= uint64_t(1) << (k & 63);
                used |= uint32_t(1) << (k >> 6);
            }
        }
        // For each possible cutoff, minimize ||x - d * sign(x) * keep||^2.
        // Entries of equal magnitude can be grouped. They have identical
        // marginal cost for any fixed d. Check both adjacent half values.
        double sum = 0, best = 0;
        int n = 0;
        ggml_fp16_t scale = 0;
        while (used) {
            const int hi = 31 - __builtin_clz(used);
            uint64_t word = bits[hi];
            while (word) {
                const int bit = 63 - __builtin_clzll(word);
                const int k = hi * 64 + bit;
                const int count = counts[k];
                sum += double(values[k]) * count;
                n += count;
                if (sum * sum > best * n) {
                    const double mean = sum / n;
                    const ggml_fp16_t h = ggml_fp32_to_fp16(float(mean));
                    const float rounded = ggml_fp16_to_fp32(h);
                    const int other = int(h) + (rounded < mean ? 1 : -1);
                    auto score = [&](ggml_fp16_t code) {
                        const double d = ggml_fp16_to_fp32(code);
                        const double improvement = d * (2 * sum - d * n);
                        if (improvement > best || (improvement == best && code < scale)) {
                            scale = code;
                            best = improvement;
                        }
                    };
                    score(h);
                    if (other >= 0 && other < 0x7c00 && rounded != mean) score(ggml_fp16_t(other));
                }
                counts[k] = 0;
                word ^= uint64_t(1) << bit;
            }
            bits[hi] = 0;
            used ^= uint32_t(1) << hi;
        }
        stats.zeros += !n;
        ++stats.groups;
        const float d = ggml_fp16_to_fp32(scale);
        const float half = d * 0.5f;
        alignas(32) uint8_t levels[N];
        for (int j = 0; j < N; ++j) {
            levels[j] = uint8_t(1 + (x[j] > half) - (x[j] < -half));
        }
        auto pack = [&](int start, int dest, int stride, int digits) {
            for (int i = 0; i < stride; ++i) {
                unsigned v = 0;
                for (int j = 0; j < digits; ++j) v = 3*v + levels[start + i + stride*j];
                if (digits == 4) v *= 3;
                out[dest+i] = uint8_t((v*256+242)/243);
            }
        };
        pack(0, 0, 16, 5);
        pack(80, 16, 8, 5);
        pack(120, 24, 2, 4);
        std::memcpy(out.data()+26, &scale, sizeof(scale));
        traits->to_float(out.data(), decoded, N);
        double squares = 0, error = 0, norm = 0;
        int active = 0;
        for (int j = 0; j < N; ++j) {
            if (decoded[j] != d * (int(levels[j])-1)) throw std::runtime_error("PTQ1_0 round trip");
            const double delta = double(x[j]) - decoded[j];
            squares += double(x[j])*x[j];
            error += delta*delta;
            norm += double(decoded[j])*decoded[j];
            active += decoded[j] != 0;
        }
        if (std::abs(squares - error - best) > 1e-10 * (squares + 1e-20)) {
            throw std::runtime_error("Inconsistent scale selection");
        }
        stats.active += active;
        stats.squares += squares;
        stats.error += error;
        stats.decoded += norm;
    }
};
}

int main() {
    try {
        const uint16_t one = 1;
        if (*reinterpret_cast<const unsigned char *>(&one) != 1) return 1;
        Encoder encoder;
        Stats stats;
        static std::array<Input, 2048> in;
        static std::array<Output, 2048> out;
        for (;;) {
            size_t bytes = std::fread(in.data(), 1, sizeof(in), stdin);
            if (std::ferror(stdin) || bytes % 264) throw std::runtime_error("Incomplete row");
            if (!bytes) break;
            const size_t count = bytes / sizeof(Input);
            for (size_t j = 0; j < count; ++j) encoder.block(in[j], out[j], stats);
            if (std::fwrite(out.data(), sizeof(Output), count, stdout) != count) throw std::runtime_error("Write error");
        }
        if (!stats.groups || std::fflush(stdout)) return 3;
        std::cerr << std::setprecision(17)
                  << "{\"rows\":" << stats.groups/2 << ",\"empty_blocks\":" << stats.zeros
                  << ",\"nonzero\":" << stats.active << ",\"squares\":" << stats.squares
                  << ",\"error\":" << stats.error << ",\"decoded\":" << stats.decoded << "}\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
