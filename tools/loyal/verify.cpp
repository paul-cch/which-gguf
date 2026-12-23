// Verify the complete sign-folding conversion independently of the JS codec.
// Build against the official ggml-base library from llama.cpp b13638.
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using File = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

void check(bool pass, const char *why) {
    if (!pass) throw std::runtime_error(why);
}

int64_t field(gguf_context *ctx, const char *key, gguf_type type) {
    const auto index = gguf_find_key(ctx, key);
    check(index >= 0 && gguf_get_kv_type(ctx, index) == type, "Missing or mistyped field");
    return index;
}

std::string value(gguf_context *ctx, const char *key) {
    return gguf_get_val_str(ctx, field(ctx, key, GGUF_TYPE_STRING));
}

std::vector<int32_t> array(gguf_context *ctx, const char *key) {
    const auto i = field(ctx, key, GGUF_TYPE_ARRAY);
    check(gguf_get_arr_type(ctx, i) == GGUF_TYPE_INT32, "Expected int32 array");
    const auto *p = static_cast<const int32_t *>(gguf_get_arr_data(ctx, i));
    return {p, p + gguf_get_arr_n(ctx, i)};
}

std::vector<uint8_t> common_metadata(gguf_context *ctx) {
    for (const char *name : {"general.name", "general.description", "general.source.url",
                             "general.source.huggingface.repository", "general.license",
                             "prism.hadamard.sign_mode", "prism.hadamard.sign_widths",
                             "prism.hadamard.sign_values"}) {
        if (gguf_find_key(ctx, name) >= 0) gguf_remove_key(ctx, name);
    }
    std::vector<uint8_t> data(gguf_get_meta_size(ctx));
    gguf_get_meta_data(ctx, data.data());
    return data;
}

void read_slice(std::ifstream &in, std::vector<uint8_t> &data, size_t count) {
    in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(count));
    check(bool(in), "Truncated tensor");
}

void verify(const char *original, const char *modified) {
    File a(gguf_init_from_file(original, {true, nullptr}), gguf_free);
    File b(gguf_init_from_file(modified, {true, nullptr}), gguf_free);
    check(a && b && gguf_get_n_tensors(a.get()) == 851 && gguf_get_n_tensors(b.get()) == 851,
          "Unexpected GGUF");
    check(value(a.get(), "prism.hadamard.sign_mode") == "explicit-post" &&
          value(b.get(), "prism.hadamard.sign_mode") == "identity", "Wrong transform");
    check(value(b.get(), "general.license") == "apache-2.0" &&
          value(b.get(), "general.source.huggingface.repository") == "LoyalAI/loyal-6gb",
          "Unexpected attribution");
    const auto widths = array(a.get(), "prism.hadamard.sign_widths");
    const auto signs = array(a.get(), "prism.hadamard.sign_values");
    check(gguf_find_key(b.get(), "prism.hadamard.sign_widths") == -1 &&
          gguf_find_key(b.get(), "prism.hadamard.sign_values") == -1, "Signs not removed");
    std::map<int64_t, std::vector<float>> by_width;
    size_t index = 0;
    for (const auto width : widths) {
        check(width > 0 && width % 256 == 0 && index + width <= signs.size() && !by_width.count(width),
              "Invalid sign widths");
        auto &map = by_width[width];
        for (int i = 0; i < width; ++i) {
            const auto s = signs.at(index++);
            check(s == 1 || s == -1, "Invalid column sign");
            map.push_back(float(s));
        }
    }
    check(index == signs.size(), "Unused column signs");
    const auto key = field(a.get(), "prism.hadamard.weight_names", GGUF_TYPE_ARRAY);
    check(gguf_get_arr_type(a.get(), key) == GGUF_TYPE_STRING, "Invalid weight list");
    std::set<std::string> rotated;
    for (size_t j = 0; j < gguf_get_arr_n(a.get(), key); ++j) {
        rotated.emplace(gguf_get_arr_str(a.get(), key, j));
    }
    check(rotated.size() == 400 && gguf_get_arr_n(a.get(), key) == 400, "Invalid weight names");
    const auto start_a = gguf_get_data_offset(a.get()), start_b = gguf_get_data_offset(b.get());
    check(common_metadata(a.get()) == common_metadata(b.get()), "Metadata or tensor directory changed");
    std::ifstream src(original, std::ios::binary), dst(modified, std::ios::binary);
    const auto decode = ggml_get_type_traits(GGML_TYPE_TQ1_0)->to_float;
    check(decode && ggml_type_size(GGML_TYPE_TQ1_0) == 54, "TQ1_0 decoder missing");
    constexpr size_t limit = 2 << 20;
    std::vector<uint8_t> x(limit), y(limit);
    std::vector<float> from(limit / 54 * 256), to(from.size());
    uint64_t copied = 0, blocks = 0, weights = 0, tensors = 0;
    for (int64_t t = 0; t < gguf_get_n_tensors(a.get()); ++t) {
        const std::string name = gguf_get_tensor_name(a.get(), t);
        const auto offset = gguf_get_tensor_offset(a.get(), t);
        const auto type = gguf_get_tensor_type(a.get(), t);
        const int64_t *shape = gguf_get_tensor_ne(a.get(), t);
        const size_t width = shape[0];
        const size_t n = gguf_get_tensor_size(a.get(), t);
        src.seekg(start_a + offset);
        dst.seekg(start_b + offset);
        const bool changed = rotated.erase(name) > 0;
        check(changed == (type == GGML_TYPE_TQ1_0), "Mismatch in transformation set");
        if (!changed) {
            for (size_t pos = 0; pos < n; pos += limit) {
                const auto size = std::min(n - pos, limit);
                read_slice(src, x, size);
                read_slice(dst, y, size);
                check(std::memcmp(x.data(), y.data(), size) == 0, "Untouched tensor differs");
                copied += size;
            }
            continue;
        }
        check(by_width.count(width) && shape[2] == 1 && shape[3] == 1, "Bad tensor dimension");
        const auto &s = by_width.at(width);
        const size_t stride = width / 256 * 54;
        const size_t step = limit / stride * stride;
        check(step && n == stride * shape[1], "Unexpected row length");
        for (size_t pos = 0; pos < n; pos += step) {
            const auto size = std::min(n - pos, step);
            read_slice(src, x, size);
            read_slice(dst, y, size);
            check(ggml_validate_row_data(type, x.data(), size) &&
                  ggml_validate_row_data(type, y.data(), size), "Invalid TQ1_0 block");
            for (size_t j = 52; j < size; j += 54) {
                check(x[j] == y[j] && x[j+1] == y[j+1], "Scale changed");
            }
            const auto count = size / 54 * 256;
            decode(x.data(), from.data(), count);
            decode(y.data(), to.data(), count);
            for (size_t row = 0; row < count; row += width) {
                for (size_t col = 0; col < width; ++col) {
                    check(from[row + col] * s[col] == to[row + col], "Decoded weight differs");
                }
            }
            blocks += size / 54;
            weights += count;
        }
        ++tensors;
    }
    check(rotated.empty() && tensors == 400, "Missing transformed weights");
    std::cout << "{\"transformed_tensors\":" << tensors << ",\"unmodified_tensors\":" << 851 - tensors
              << ",\"unchanged_tensor_bytes\":" << copied << ",\"unchanged_scales\":" << blocks
              << ",\"signed_values_checked\":" << weights << ",\"mismatches\":0}\n";
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 3) throw std::runtime_error("Usage: verify ORIGINAL CONVERTED");
    verify(argv[1], argv[2]);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
