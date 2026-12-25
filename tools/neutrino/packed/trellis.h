// AVX2 path for Daniel Oliveira's packed Neutrino-2 CPU operators.
// Same 16-bit lookups and float reduction order as the v1.1.1 AVX2 build.
// Powered by Neutrino, Fermion Research.
#pragma once

#include <immintrin.h>

#include <array>
#include <cstdint>
#include <cstring>

namespace n2 {

// A 256 KiB table per codebook avoids recomputing the rotation and signs of
// each quartet. Key the cache by contents: models can be replaced in place.
struct table {
    alignas(64) int entries[1 << 16];
    int8_t source[4096];
    bool filled = false;
    bool valid = false;

    bool load(const int8_t * bytes) {
        if (filled && std::memcmp(source, bytes, 4096) == 0) {
            return valid;
        }
        std::memcpy(source, bytes, 4096);
        filled = true;
        valid = std::memchr(source, 128, 4096) == nullptr;
        if (!valid) {
            return false; // -(-128) needs a wider signed type
        }
        for (uint32_t key = 0; key < 65536; ++key) {
            uint32_t m = key;
            m ^= m >> 8;
            m = (m * 0x88B5u) & 65535;
            m ^= m >> 7;
            m = (m * 0xDB2Du) & 65535;
            m ^= m >> 9;
            const auto * pick = source + 4*(m & 1023);
            int8_t group[4];
            for (int j = 0; j < 4; ++j) {
                int value = pick[(j + (m >> 14)) & 3];
                group[j] = int8_t((m >> (10 + j)) & 1 ? -value : value);
            }
            std::memcpy(entries + key, group, sizeof(group));
        }
        return true;
    }
};

inline const int * lookup(const int8_t * data, bool output) {
    static thread_local table cache[2];
    auto & book = cache[output];
    return book.load(data) ? book.entries : nullptr;
}

inline __m256 floats(__m128i x) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x));
}

inline float reduce(__m256 a, __m256 b, __m256 c, __m256 d) {
    const auto v = _mm256_add_ps(_mm256_add_ps(a, c), _mm256_add_ps(b, d));
    const auto pair = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const auto two = _mm_hadd_ps(pair, pair);
    return _mm_cvtss_f32(_mm_hadd_ps(two, two));
}

// A group contains eight 16-bit windows ending R bits apart. At most three
// 32-bit words touch those windows. The previous word wraps for the first
// group of an even rate. Odd rates store that prefix in word zero.
template<int R, int I> struct windows {
    static constexpr int words = (144*R + 31)/32;
    static constexpr int lead = (R & 1)*16;
    static constexpr int first = lead + (8*I + 1)*R;
    static constexpr int index = (first + 16)/32 - 1;
    static constexpr int end = first - 32*index;
    static_assert(end >= 16 && end + 7*R <= 96, "tile window out of range");

    static constexpr std::array<uint8_t, 32> shuffle() {
        std::array<uint8_t, 32> mask{};
        for (int i = 0; i < 8; ++i) {
            const int last = (end + i*R - 1)/8;
            for (int b = 0; b < 4; ++b) {
                mask[i*4 + b] = b < 3 && last >= b ? uint8_t((last - b) ^ 3) : 0x80;
            }
        }
        return mask;
    }
    static constexpr std::array<uint32_t, 8> shifts() {
        std::array<uint32_t, 8> values{};
        for (int i = 0; i < 8; ++i) {
            values[i] = (8 - ((end + i*R) & 7)) & 7;
        }
        return values;
    }
    static inline __m256i decode(const uint32_t * tile, const int * book) {
        static constexpr auto mask = shuffle();
        static constexpr auto bits = shifts();
        const int a = index < 0 ? words - 1 : index;
        const int b = index + 1;
        const int c = index + 2;
        const auto src = _mm_setr_epi32(tile[32*a], b < words ? tile[32*b] : 0,
                                         c < words ? tile[32*c] : 0, 0);
        const auto bytes = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(src),
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(mask.data())));
        const auto shifted = _mm256_srlv_epi32(bytes,
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bits.data())));
        auto keys = _mm256_and_si256(shifted, _mm256_set1_epi32(65535));
        return _mm256_i32gather_epi32(book, keys, 4);
    }
};

template<int R, bool Dot, int I = 0>
inline void group(const uint32_t * tile, const int * book, float * result, const float * x, __m256 * sums) {
    const auto v = windows<R, I>::decode(tile, book);
    const auto lo = _mm256_castsi256_si128(v);
    const auto hi = _mm256_extracti128_si256(v, 1);
    const __m256 f[] = {floats(lo), floats(_mm_srli_si128(lo, 8)), floats(hi), floats(_mm_srli_si128(hi, 8))};
    for (int j = 0; j < 4; ++j) {
        if constexpr (Dot) {
            sums[j] = _mm256_fmadd_ps(f[j], _mm256_loadu_ps(x + I*32 + j*8), sums[j]);
        } else {
            _mm256_storeu_ps(result + I*32 + j*8, f[j]);
        }
    }
    if constexpr (I < 17) {
        group<R, Dot, I + 1>(tile, book, result, x, sums);
    }
}

using Decode = void (*)(const uint32_t *, const int *, float *);
using Dot = float (*)(const uint32_t *, const int *, const float *);

template<int R> void decode(const uint32_t * tile, const int * book, float * out) {
    group<R, false>(tile, book, out, nullptr, nullptr);
}

template<int R> float dot(const uint32_t * tile, const int * book, const float * x) {
    __m256 accum[4] = {};
    group<R, true>(tile, book, nullptr, x, accum);
    return reduce(accum[0], accum[1], accum[2], accum[3]);
}

constexpr Decode unpack[] = {decode<4>, decode<5>, decode<6>, decode<7>, decode<8>};
constexpr Dot multiply[] = {dot<4>, dot<5>, dot<6>, dot<7>, dot<8>};
} // namespace n2
