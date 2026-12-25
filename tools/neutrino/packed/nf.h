// Decode normal-float groups for Neutrino-2 by Fermion Research.
// Input and centroids follow Daniel Oliveira's opt-3-native-bits.patch.
#pragma once

#include <immintrin.h>

#include <array>
#include <cstdint>

namespace n2 {
struct centroids {
    __m256i low, high;
    centroids(const uint32_t * table, int bits) {
        alignas(16) uint8_t data[32] = {};
        for (int i = 0; i < (1 << bits); ++i) {
            data[i] = uint8_t(table[i]); // first member of the pair
        }
        low = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *) data));
        high = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *) (data + 16)));
    }
};

// Two 128-bit lanes hold sixteen little-endian codes each. For each code
// gather two consecutive bytes, then multiply by a power of two to move its
// high bit to bit 15. The final right shift strips all neighboring codes.
template<int Bits, int Start>
inline __m256i codes(__m256i bytes) {
    constexpr auto mask = [] {
        std::array<uint8_t, 32> m{};
        for (int i = 0; i < 32; ++i) {
            m[i] = uint8_t(((i%16/2 + Start)*Bits)/8 + i%2);
        }
        return m;
    }();
    constexpr auto factor = [] {
        std::array<uint16_t, 16> f{};
        for (int i = 0; i < 16; ++i) {
            f[i] = uint16_t(1u << (16 - Bits - (i*Bits)%8));
        }
        return f;
    }();
    const auto parts = _mm256_shuffle_epi8(bytes,
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(mask.data())));
    const auto aligned = _mm256_mullo_epi16(parts,
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(factor.data())));
    return _mm256_srli_epi16(aligned, 16 - Bits);
}

template<int Bits>
inline __m256i nf_block(const uint32_t * w, const centroids & table) {
    const auto lo = _mm_setr_epi32(w[0], w[32], w[64], Bits > 3 ? w[96] : 0);
    if constexpr (Bits == 4) {
        const auto upper = _mm_srli_epi16(lo, 4);
        const auto id = _mm256_set_m128i(_mm_unpackhi_epi8(lo, upper), _mm_unpacklo_epi8(lo, upper));
        return _mm256_shuffle_epi8(table.low, _mm256_and_si256(id, _mm256_set1_epi8(15)));
    } else {
        const auto hi = Bits == 5 ? _mm_srli_si128(_mm_setr_epi32(w[64], w[96], w[128], 0), 2)
                                   : _mm_srli_si128(lo, 6);
        const auto bytes = _mm256_set_m128i(hi, lo);
        const auto id = _mm256_packus_epi16(codes<Bits, 0>(bytes), codes<Bits, 8>(bytes));
        const auto first = _mm256_shuffle_epi8(table.low, id);
        if constexpr (Bits == 3) {
            return first;
        } else {
            const auto second = _mm256_shuffle_epi8(table.high, id);
            return _mm256_blendv_epi8(first, second, _mm256_slli_epi16(id, 3));
        }
    }
}

struct nf_group {
    __m256i part[4];
    int count;

    template<int Bits> void decode(const uint32_t * w, int group, const centroids & table) {
        count = group / 32;
        for (int i = 0; i < count; ++i) {
            part[i] = nf_block<Bits>(w + 32*Bits*i, table);
        }
    }

    // The rotation stage rounds activations to [-127, 127]. Even for an
    // int8 weight of -128 the two products fit int16: 2*128*127 = 32512.
    int32_t dot(const int8_t * x) const {
        auto sum = _mm256_setzero_si256();
        for (int i = 0; i < count; ++i) {
            const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + i*32));
            const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(part[i]), _mm256_sign_epi8(v, part[i]));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        const auto half = _mm_add_epi32(_mm256_extracti128_si256(sum, 1), _mm256_castsi256_si128(sum));
        const auto two = _mm_add_epi32(half, _mm_srli_si128(half, 8));
        return _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_srli_si128(two, 4)));
    }
};
} // namespace n2
