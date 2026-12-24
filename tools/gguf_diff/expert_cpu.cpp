// Synthetic, single-thread ggml MUL_MAT_ID. See expert-protocol.md.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
static constexpr int active = 6;
static constexpr int bank = 256;
static constexpr int32_t ids[active] = {5, 0, 2, 3, 1, 4};
static constexpr std::array<ggml_type, 9> formats = {
    GGML_TYPE_MXFP4, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
};

static void check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

static int64_t nanos(clockid_t clock) {
    timespec t{};
    check(clock_gettime(clock, &t) == 0, "clock_gettime");
    return static_cast<int64_t>(t.tv_sec) * 1000000000 + t.tv_nsec;
}

static rusage usage() {
    rusage data{};
    check(getrusage(RUSAGE_SELF, &data) == 0, "getrusage");
    return data;
}

static Floats values(int count, unsigned seed) {
    std::mt19937 rng(seed);
    Floats v(count);
    for (float &f : v) f = (static_cast<int>(rng() >> 8) - 8388608) / 8388608.f;
    return v;
}

struct Case {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    const ggml_backend_t cpu;
    const ggml_type type;
    const int cols, rows, slots;
    const size_t stride;
    Context ctx{nullptr, ggml_free};
    Buffer buffer{nullptr, ggml_backend_buffer_free};
    ggml_cgraph *graph;
    ggml_tensor *out;
    Floats baseline, observed;

    Case(ggml_backend_t cpu_, ggml_type t, int k, int r, int s,
         const Floats &weights, const Floats &x)
        : cpu(cpu_), type(t), cols(k), rows(r), slots(s), stride(ggml_row_size(type, k)),
          baseline(rows * active), observed(rows * active) {
        ctx.reset(ggml_init({2 * 1024 * 1024, nullptr, true}));
        check(ctx != nullptr, "ggml_init");
        auto *as = ggml_new_tensor_3d(ctx.get(), type, cols, rows, active);
        auto *b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, cols, slots, 1);
        auto *route = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, active, 1);
        graph = ggml_new_graph_custom(ctx.get(), 32, false);
        out = ggml_mul_mat_id(ctx.get(), as, b, route);
        ggml_build_forward_expand(graph, out);
        check(ggml_backend_supports_op(cpu, out), "CPU does not support this operator");
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
        check(buffer != nullptr, "CPU buffer allocation");
        check(ggml_nbytes(as) == stride * rows * active &&
              ggml_nbytes(b) == x.size() * sizeof(float) &&
              ggml_nbytes(route) == sizeof(ids) &&
              ggml_nbytes(out) == baseline.size() * sizeof(float), "unexpected dimensions");

        Floats importance(cols, 1.f);
        Bytes compressed(stride * bank);
        auto *imatrix = ggml_quantize_requires_imatrix(type) ? importance.data() : nullptr;
        size_t used = ggml_quantize_chunk(type, weights.data(), compressed.data(), 0, bank, cols, imatrix);
        check(used == compressed.size() && ggml_validate_row_data(type, compressed.data(), used),
              "invalid quantized weight bank");
        for (int e = 0; e < active; e++) {
            for (int j = 0; j < rows; j++) {
                const auto *from = compressed.data() + bank_row(e, j) * stride;
                ggml_backend_tensor_set(as, from, (e * rows + j) * stride, stride);
            }
        }
        ggml_backend_tensor_set(b, x.data(), 0, ggml_nbytes(b));
        ggml_backend_tensor_set(route, ids, 0, sizeof(ids));

        run();
        read(baseline);
        check(std::all_of(baseline.begin(), baseline.end(), [](float v) { return std::isfinite(v); }),
              "non-finite output");
        // Independent double accumulator, using the original float activations.
        auto dequant = ggml_get_type_traits(type)->to_float;
        check(dequant != nullptr, "missing decoder");
        double err2 = 0, ref2 = 0;
        Floats decoded(cols);
        for (int i = 0; i < active; i++) {
            for (int j = 0; j < 32; j++) {
                const int row = (j * 337 + i * 17) % rows;
                const auto *data = compressed.data() + bank_row(ids[i], row) * stride;
                dequant(data, decoded.data(), cols);
                const auto *v = x.data() + (i % slots) * cols;
                double ref = 0;
                for (int c = 0; c < cols; c++) ref += double(decoded[c]) * v[c];
                const double err = baseline[i * rows + row] - ref;
                err2 += err * err;
                ref2 += ref * ref;
            }
        }
        const double relative = std::sqrt(err2 / ref2);
        check(ref2 > 0 && relative < 0.05, "float reference disagrees");
        std::fprintf(stderr, "%s %s %zu bytes, 192 checked rows, relative RMS %.9f\n",
                     shape(), ggml_type_name(type), ggml_nbytes(as), relative);
    }

    int bank_row(int expert, int row) const { return (row + expert * 37) % bank; }
    const char *shape() const { return slots == 1 ? "gate_up" : "down"; }
    void run() {
        check(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "graph evaluation");
    }
    void read(Floats &v) const {
        ggml_backend_tensor_get(out, v.data(), 0, v.size() * sizeof(float));
    }
    int64_t measure(int round, int position, int repetition) {
        const auto before = usage();
        const int64_t start = nanos(CLOCK_MONOTONIC);
        const int64_t begin = nanos(CLOCK_PROCESS_CPUTIME_ID);
        run();
        const auto cpu_time = nanos(CLOCK_PROCESS_CPUTIME_ID) - begin;
        const auto elapsed = nanos(CLOCK_MONOTONIC) - start;
        const auto after = usage();
        read(observed);
        if (observed != baseline || elapsed <= 0 || cpu_time < 0) {
            const auto first = std::mismatch(baseline.begin(), baseline.end(), observed.begin());
            const auto i = size_t(first.first - baseline.begin());
            std::fprintf(stderr,
                         "%s %s round %d position %d cpu_ns %lld wall_ns %lld changed %d\n",
                         shape(), ggml_type_name(type), round, position, (long long) cpu_time,
                         (long long) elapsed, int(i < baseline.size()));
            if (i < baseline.size()) {
                std::fprintf(stderr, "output %zu: expected %a, observed %a\n", i, baseline[i], observed[i]);
            }
            throw std::runtime_error("unstable timing or result");
        }
        std::printf("%s,%d,%d,%d,%s,%d,%d,%d,%d,%zu,%lld,%lld,%ld,%ld,%ld,%ld\n",
                    shape(), round, position, repetition, ggml_type_name(type), cols, rows, active, slots,
                    stride * rows * active, (long long) cpu_time, (long long) elapsed,
                    after.ru_minflt - before.ru_minflt, after.ru_majflt - before.ru_majflt,
                    after.ru_nvcsw - before.ru_nvcsw, after.ru_nivcsw - before.ru_nivcsw);
        return cpu_time;
    }
};

static void project(ggml_backend_t cpu, int cols, int rows, int slots, bool timed) {
    std::vector<std::unique_ptr<Case>> tests;
    const auto weights = values(cols * bank, 1214 + cols);
    const auto x = values(cols * slots, 20261224 + cols);
    for (auto type : formats) {
        tests.emplace_back(new Case(cpu, type, cols, rows, slots, weights, x));
    }
    if (!timed) return;
    // Rotations and reversals balance ordinal positions and first-order carryover.
    constexpr int n = int(formats.size());
    constexpr int order[n] = {0, 1, 8, 2, 7, 3, 6, 4, 5};
    for (int round = 0; round < 4 * n; round++) {
        const int rotation = (round / 2 + (round >= 2 * n ? 4 : 0)) % n;
        for (int pos = 0; pos < n; pos++) {
            const int column = round % 2 ? n - pos - 1 : pos;
            auto &test = tests[(order[column] + rotation) % n];
            int64_t total = 0;
            for (int rep = 0; rep < 16; rep++) total += test->measure(round, pos, rep);
            check(total > 0, "nonpositive CPU time for a complete block");
        }
        check(std::fflush(stdout) == 0, "output stream");
    }
}

int main(int argc, char **argv) {
    if (argc != 2 || (std::string(argv[1]) != "--check" && std::string(argv[1]) != "--run")) {
        std::fputs("Usage: expert-cpu --check | --run\n", stderr);
        return 2;
    }
    try {
        bool timed = std::string(argv[1]) == "--run";
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
            ggml_backend_cpu_init(), ggml_backend_free);
        check(cpu != nullptr, "CPU backend unavailable");
        ggml_backend_cpu_set_n_threads(cpu.get(), 1);
        if (timed) std::puts("shape,round,position,rep,type,cols,rows,active,slots,bytes,cpu_ns,wall_ns,"
                             "minor_faults,major_faults,voluntary,involuntary");
        project(cpu.get(), 5120, 2304, 1, timed);
        project(cpu.get(), 2304, 5120, active, timed);
        ggml_quantize_free();
        std::fprintf(stderr, "Peak RSS (Linux KiB) %ld\n", usage().ru_maxrss);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Cannot finish: %s\n", e.what());
        return 1;
    }
}
