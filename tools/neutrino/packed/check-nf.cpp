// Compare byte unpacking and the integer sums with the scalar NF loop.
// Synthetic inputs only. Powered by Neutrino, Fermion Research.
#include "nf.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <random>
#include <vector>

static double cpu() {
    timespec stamp{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &stamp)) std::abort();
    return stamp.tv_sec + 1e-9*stamp.tv_nsec;
}

static int scalar(const uint32_t * words, int bits, int group, const uint32_t * table,
                  const int8_t * x, int8_t * w) {
    // Read one pair at a time as in opt-3-native-bits.patch (Daniel Oliveira, MIT).
    for (int i = 0; i < group; i += 2) {
        const int pos = i*bits;
        uint64_t code = words[pos/32*32];
        if (pos%32 + 2*bits > 32) code |= uint64_t(words[(pos/32 + 1)*32]) << 32;
        const uint32_t pair = table[(code >> (pos%32)) & ((1u << (2*bits)) - 1)];
        w[i]     = int8_t(pair & 255);
        w[i + 1] = int8_t(pair >> 8);
    }
    int32_t sum = 0;
    for (int i = 0; i < group; ++i) sum += w[i]*x[i];
    return sum;
}

static n2::nf_group decode(const uint32_t * w, int bits, int group, const n2::centroids & lookup) {
    n2::nf_group nf;
    if (bits == 3) nf.decode<3>(w, group, lookup);
    else if (bits == 4) nf.decode<4>(w, group, lookup);
    else nf.decode<5>(w, group, lookup);
    return nf;
}

int main() {
    std::mt19937 rand(219);
    std::puts("bits,group,rows,scalar_s,avx2_s");
    for (int bits : {3, 4, 5}) for (int group : {64, 128}) {
        const int n = 1 << bits;
        int8_t centers[32], x[128], w[128], avx[128];
        for (auto & c : centers) c = int(rand()%256)-128;
        centers[0] = -128;
        centers[1] = 127;
        for (auto & v : x) v = int(rand()%255)-127;
        x[0] = -127;
        x[1] = 127;
        std::vector<uint32_t> pairs(n*n);
        for (int i = 0; i < n*n; ++i) {
            pairs[i] = uint8_t(centers[i%n]) | uint32_t(uint8_t(centers[i/n])) << 8;
        }
        n2::centroids table(pairs.data(), bits);
        constexpr int count = 16384;
        std::vector<uint32_t> data(count/32 * bits * group);
        for (auto & v : data) v = rand();
        std::fill_n(data.begin(), bits*group, 0);
        std::fill_n(data.end()-bits*group, bits*group, ~0u);
        std::vector<int> result(count);
        for (int j = 0; j < count; ++j) {
            const auto * p = data.data() + j/32*group*bits + j%32;
            result[j] = scalar(p,bits,group,pairs.data(),x,w);
            auto nf = decode(p,bits,group,table);
            for (int i = 0; i < nf.count; ++i) _mm256_storeu_si256((__m256i *)(avx+32*i),nf.part[i]);
            if (!std::equal(w, w+group, avx) || result[j] != nf.dot(x)) {
                std::fprintf(stderr, "mismatch bits=%d group=%d row=%d\n", bits, group, j);
                return 1;
            }
        }
        for (int round = 0; round < 3; ++round) {
            constexpr int repeats = 16;
            double seconds[2]{};
            for (int k = 0; k < 2; ++k) {
                int method = (round+k)%2;
                double start = cpu();
                for (int i = 0; i < repeats; ++i) {
                    for (int j = 0; j < count; ++j) {
                        const auto * p = data.data() + j/32*group*bits + j%32;
                        int y = method ? decode(p,bits,group,table).dot(x) : scalar(p,bits,group,pairs.data(),x,w);
                        if (y != result[j]) return 1;
                    }
                }
                seconds[method] = cpu() - start;
            }
            std::printf("%d,%d,%d,%.8f,%.8f\n", bits,group,count*repeats,seconds[0],seconds[1]);
        }
    }
}
