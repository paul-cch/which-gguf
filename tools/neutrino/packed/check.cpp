// Test AVX2 decode against the scalar implementation in Daniel Oliveira's patch.
// Simulated inputs only. Powered by Neutrino, Fermion Research.
#include "trellis.h"
#include "reference.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <vector>

static double cpu() {
    timespec stamp{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &stamp)) std::abort();
    return stamp.tv_sec + 1e-9*stamp.tv_nsec;
}

static float dot(const float * w, const float * x) {
    // Match ggml_vec_dot_f32 for 576 inputs at v1.1.1 with AVX2 and FMA.
    __m256 sum[4] = {};
    for (int i = 0; i < 576; i += 32) {
        for (int j = 0; j < 4; ++j) {
            sum[j] = _mm256_fmadd_ps(_mm256_loadu_ps(w+i+8*j), _mm256_loadu_ps(x+i+8*j), sum[j]);
        }
    }
    const auto both = _mm256_add_ps(_mm256_add_ps(sum[0], sum[2]), _mm256_add_ps(sum[1], sum[3]));
    const auto pair = _mm_add_ps(_mm256_castps256_ps128(both), _mm256_extractf128_ps(both, 1));
    const auto two = _mm_hadd_ps(pair, pair);
    return _mm_cvtss_f32(_mm_hadd_ps(two, two));
}

static void check(bool passed, const char * what) {
    if (!passed) {
        std::fprintf(stderr, "Mismatch in %s\n", what);
        std::exit(1);
    }
}

int main() {
    std::mt19937 rand(713);
    constexpr int groups = 128;
    int8_t src[4096];
    for (auto & c : src) c = int(rand()%255)-127;
    const auto * a = n2::lookup(src, false);
    check(a != nullptr, "first table");
    auto saved = std::vector<int>(a, a+65536);
    src[1234] = -128;
    check(n2::lookup(src, false) == nullptr, "signed fallback");
    src[1234] = -127;
    src[1235] = 127;
    a = n2::lookup(src, false);
    check(a != nullptr && !std::equal(saved.begin(), saved.end(), a), "codebook replacement");
    check(n2::lookup(src, true) != a, "separate head table");
    std::puts("rate,rows,scalar_s,decode_s,fused_s");
    for (int rate = 4; rate <= 8; ++rate) {
        const int words = (144*rate + 31)/32;
        // Arbitrary wraparound bits test all alignments, including odd rates.
        std::vector<uint32_t> data(groups*32*words);
        for (auto & v : data) v = rand();
        float input[576], first[576], second[576];
        for (auto & x : input) x = (int(rand()%2000001)-1000000)/32768.0f;
        const auto decode = n2::unpack[rate-4];
        const auto fused = n2::multiply[rate-4];
        std::vector<float> results(32*groups);
        for (int j = 0; j < groups*32; ++j) {
            const uint32_t * p = data.data() + j/32*words*32 + j%32;
            ggml_tb_decode_tile(p, rate, src, first);
            decode(p, a, second);
            check(std::equal(first, first+576, second), "decode");
            results[j] = dot(first, input);
            const float actual = fused(p, a, input);
            check(std::memcmp(&actual, &results[j], sizeof(float)) == 0, "FMA dot");
        }
        // Repeat each method in a different order each round. Report all times.
        for (int round = 0; round < 3; ++round) {
            constexpr int repeats = 8;
            double seconds[3]{};
            for (int k = 0; k < 3; ++k) {
                int method = (round+k)%3;
                double start = cpu();
                for (int i = 0; i < repeats; ++i) {
                    for (int j = 0; j < groups*32; ++j) {
                        const uint32_t * p = data.data() + j/32*words*32 + j%32;
                        float actual;
                        if (method == 2) {
                            actual = fused(p, a, input);
                        } else {
                            if (method == 0) ggml_tb_decode_tile(p, rate, src, first);
                            else decode(p, a, first);
                            actual = dot(first, input);
                        }
                        check(actual == results[j], "timing run");
                    }
                }
                seconds[method] = cpu() - start;
            }
            std::printf("%d,%d,%.8f,%.8f,%.8f\n", rate, groups*32*repeats, seconds[0], seconds[1], seconds[2]);
        }
    }
}
