// Convert BF16 rows through ggml, decode the bytes again, then collect squared errors.
// Importance affects the encoder only. Audit weights are never passed to it.
#include "ggml.h"
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int convert_rows(
        const ggml_bf16_t * input, uint8_t * output, size_t capacity,
        int type, int rows, int width, const float * importance, const float * audit,
        double * stats, float * first_decoded) {
    if (!input || !output || !stats || !first_decoded || rows < 1 || rows > 256 ||
        width < 256 || width > 12288 || width % 256 ||
        (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q8_0)) return 1;
    const auto kind = static_cast<ggml_type>(type);
    const auto n = int64_t(rows) * width;
    if (size_t(rows) * ggml_row_size(kind, width) != capacity) return 2;
    const auto * traits = ggml_get_type_traits(kind);
    if (!traits || !traits->to_float) return 3;
    std::vector<float> x(n), y(n);
    ggml_bf16_to_fp32_row(input, x.data(), n);
    for (float v : x) if (!std::isfinite(v)) return 4;
    for (int j = 0; j < width; ++j) {
        if (importance && !(std::isfinite(importance[j]) && importance[j] > 0)) return 5;
        if (audit && !(std::isfinite(audit[j]) && audit[j] >= 0)) return 6;
    }
    const size_t wrote = ggml_quantize_chunk(kind, x.data(), output, 0, rows, width, importance);
    if (wrote != capacity || !ggml_validate_row_data(kind, output, wrote)) return 7;
    traits->to_float(output, y.data(), n);
    double energy = 0.0, sse = 0.0, weighted_energy = 0.0, weighted_sse = 0.0, peak = 0.0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < width; ++j) {
            const auto idx = i * width + j;
            const double a = x[idx], b = y[idx], delta = a - b;
            if (!std::isfinite(b)) return 8;
            energy += a * a;
            sse += delta * delta;
            if (audit) {
                weighted_energy += a * a * audit[j];
                weighted_sse += delta * delta * audit[j];
            }
            if (std::abs(delta) > peak) peak = std::abs(delta);
            if (!i) first_decoded[j] = y[j];
        }
    }
    stats[0] = energy;
    stats[1] = sse;
    stats[2] = weighted_energy;
    stats[3] = weighted_sse;
    stats[4] = peak;
    return 0;
}
