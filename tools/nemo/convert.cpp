// Use ggml's stock quantizers for both the sample and the final projector.
// The input weights are the per-channel mean squares from activations.cpp.
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using File = std::unique_ptr<FILE, decltype(&fclose)>;
using Header = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Moments = std::map<std::string, std::vector<float>>;
using Layout = std::map<std::string, ggml_type>;
constexpr int matrices = 212;
constexpr int sample = 192;
constexpr ggml_type candidates[] = {
    GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K
};

static void check(bool valid, const char * message) {
    if (!valid) throw std::runtime_error(message);
}

static Moments read_moments(const char * path) {
    std::ifstream in(path);
    Moments result;
    std::string name;
    int64_t rows, width;
    while (in >> name) {
        check(in >> rows >> width && rows > 0 && width > 0 && width <= 6144 &&
              !result.count(name) && result.size() < matrices, "invalid moment header");
        auto & weights = result[name];
        weights.resize(width);
        for (auto & weight : weights) {
            check(in >> weight && std::isfinite(weight) && weight >= 0, "invalid input energy");
        }
        check(*std::max_element(weights.begin(), weights.end()) > 0, "inactive matrix");
    }
    check(in.eof() && result.size() == matrices, "expected 212 matrices");
    return result;
}

static Layout read_layout(const char * path) {
    std::ifstream in(path);
    std::string name, type;
    Layout result;
    while (in >> name) {
        check(in >> type && !result.count(name) && result.size() < matrices, "invalid layout");
        for (auto t : candidates) {
            if (type == ggml_type_name(t)) result[name] = t;
        }
        check(result.count(name), "unsupported quantizer");
    }
    check(in.eof() && result.size() == matrices, "incomplete layout");
    return result;
}

static uint32_t number(gguf_context * in, const char * key) {
    const auto i = gguf_find_key(in, key);
    check(i >= 0 && gguf_get_kv_type(in, i) == GGUF_TYPE_UINT32, "invalid metadata");
    return gguf_get_val_u32(in, i);
}

static Header open_header(const char * path, const Moments & moments) {
    Header src(gguf_init_from_file(path, {true, nullptr}), gguf_free);
    check(src && gguf_get_n_tensors(src.get()) == 277 &&
          std::filesystem::file_size(path) == 3375479264ULL &&
          number(src.get(), "clip.vision.block_count") == 30 &&
          number(src.get(), "clip.vision.embedding_length") == 2048 &&
          number(src.get(), "clip.vision.feed_forward_length") == 6144 &&
          number(src.get(), "clip.vision.projection_dim") == 3072 &&
          number(src.get(), "general.file_type") == LLAMA_FTYPE_MOSTLY_BF16,
          "expected the pinned BF16 Mistral 5 Nano Preview projector");
    size_t converted = 0, fixed_bytes = 0;
    for (int i = 0; i < gguf_get_n_tensors(src.get()); ++i) {
        const auto type = gguf_get_tensor_type(src.get(), i);
        const auto dims = gguf_get_tensor_ne(src.get(), i);
        const auto it = moments.find(gguf_get_tensor_name(src.get(), i));
        if (type == GGML_TYPE_BF16) {
            check(it != moments.end() && it->second.size() == size_t(dims[0]) &&
                  dims[0] % 256 == 0 && dims[1] >= sample && dims[2] == 1 && dims[3] == 1,
                  "matrix or activation size mismatch");
            ++converted;
        } else {
            check(type == GGML_TYPE_F32 && it == moments.end(), "unexpected tensor");
            fixed_bytes += gguf_get_tensor_size(src.get(), i);
        }
    }
    check(converted == matrices && fixed_bytes == 72445952, "unexpected precision counts");
    return src;
}

static std::vector<char> read(std::ifstream & stream, gguf_context * src, int i) {
    std::vector<char> bytes(gguf_get_tensor_size(src, i));
    stream.seekg(gguf_get_data_offset(src) + gguf_get_tensor_offset(src, i));
    stream.read(bytes.data(), bytes.size());
    check(stream && ggml_validate_row_data(gguf_get_tensor_type(src, i), bytes.data(), bytes.size()),
          "bad source tensor");
    return bytes;
}

static std::vector<char> quantize(const std::vector<float> & x, const std::vector<float> & importance,
                                  ggml_type type) {
    const size_t width = importance.size(), rows = x.size() / width;
    const auto stride = ggml_row_size(type, width);
    std::vector<char> data(rows * stride);
    size_t wrote = 0;
    constexpr int batch = 32;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:wrote) schedule(static)
#endif
    for (int base = 0; base < int(rows); base += batch) {
        const auto n = std::min(int(rows) - base, batch);
        wrote += ggml_quantize_chunk(type, x.data(), data.data(), base * width, n, width,
                                     importance.data());
    }
    check(wrote == data.size() && ggml_validate_row_data(type, data.data(), wrote),
          "invalid quantized tensor");
    return data;
}

static void score(std::ifstream & in, gguf_context * src, const Moments & moments) {
    std::cout << "name,format,bytes,weighted_error\n" << std::setprecision(17);
    for (int i = 0; i < gguf_get_n_tensors(src); ++i) {
        if (gguf_get_tensor_type(src, i) != GGML_TYPE_BF16) continue;
        const auto * name = gguf_get_tensor_name(src, i);
        const auto * dims = gguf_get_tensor_ne(src, i);
        const int width = int(dims[0]);
        const auto & importance = moments.at(name);
        const auto data = read(in, src, i);
        const auto * original = reinterpret_cast<const ggml_bf16_t *>(data.data());
        std::vector<float> x(sample * width);
        for (int r = 0; r < sample; ++r) {
            const auto idx = (2 * r + 1) * dims[1] / (2 * sample);
            ggml_bf16_to_fp32_row(original + idx * width, x.data() + r * width, width);
        }
        for (auto type : candidates) {
            const auto packed = quantize(x, importance, type);
            const auto to_float = ggml_get_type_traits(type)->to_float;
            check(to_float, "missing reference decoder");
            std::vector<float> y(x.size());
            to_float(packed.data(), y.data(), y.size());
            double noise = 0, energy = 0;
            for (size_t j = 0; j < y.size(); ++j) {
                const double w = importance[j % width];
                const double diff = double(x[j]) - y[j];
                noise += w * diff * diff;
                energy += w * x[j] * x[j];
            }
            check(energy > 0 && std::isfinite(noise / energy), "invalid distortion");
            std::cout << name << ',' << ggml_type_name(type) << ','
                      << ggml_row_size(type, width) * dims[1] << ',' << noise / energy << '\n';
        }
    }
    std::cout.flush();
    check(bool(std::cout), "score write failed");
}

static void convert(std::ifstream & in, gguf_context * src, const Moments & moments,
                    const Layout & layout, const char * dest) {
    Header out(gguf_init_empty(), gguf_free);
    check(bool(out), "header allocation failed");
    gguf_set_kv(out.get(), src);
    std::ifstream notice("LICENSE.md", std::ios::binary);
    const std::string license((std::istreambuf_iterator<char>(notice)), {});
    check(license.size() == 3010 && license.find("2026 - Mistral") != std::string::npos,
          "run in the directory containing the Mistral model LICENSE.md");
    gguf_set_val_str(out.get(), "general.license.notice", license.c_str());
    gguf_set_val_str(out.get(), "general.quantized_by", "Which GGUF? (paulccg)");
    gguf_set_val_str(out.get(), "general.repo_url", "https://github.com/paul-cch/which-gguf");
    gguf_set_val_str(out.get(), "general.source.url",
        "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/mmproj-BF16.gguf");
    gguf_set_val_str(out.get(), "general.description",
        "Mistral 5 Nano Preview vision projector only. Mixed quantization calibrated on eight images.");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({2 * 1024 * 1024, nullptr, true}), ggml_free);
    check(bool(ctx), "tensor context allocation failed");
    std::map<ggml_type, size_t> bytes;
    for (int i = 0; i < gguf_get_n_tensors(src); ++i) {
        const auto * name = gguf_get_tensor_name(src, i);
        auto type = gguf_get_tensor_type(src, i);
        if (type == GGML_TYPE_BF16) type = layout.at(name);
        auto * t = ggml_new_tensor(ctx.get(), type, 4, gguf_get_tensor_ne(src, i));
        ggml_set_name(t, name);
        gguf_add_tensor(out.get(), t);
        bytes[type] += ggml_nbytes(t);
    }
    auto primary = std::max_element(bytes.begin(), bytes.end(), [](const auto & a, const auto & b) {
        return a.second < b.second;
    });
    const std::map<ggml_type, llama_ftype> types = {
        {GGML_TYPE_IQ4_XS, LLAMA_FTYPE_MOSTLY_IQ4_XS}, {GGML_TYPE_Q4_K, LLAMA_FTYPE_MOSTLY_Q4_K_M},
        {GGML_TYPE_Q5_K, LLAMA_FTYPE_MOSTLY_Q5_K_M}, {GGML_TYPE_Q6_K, LLAMA_FTYPE_MOSTLY_Q6_K},
        {GGML_TYPE_Q3_K, LLAMA_FTYPE_MOSTLY_Q3_K_M}
    };
    check(primary != bytes.end() && types.count(primary->first), "unsupported primary format");
    gguf_set_val_u32(out.get(), "general.file_type", types.at(primary->first));
    for (const auto & [type, size] : bytes) {
        std::cout << ggml_type_name(type) << " " << size << " bytes\n";
    }
    std::vector<char> header(gguf_get_meta_size(out.get()));
    check(header.size() <= 65536, "header exceeds the reserved space");
    gguf_get_meta_data(out.get(), header.data());
    File output(fopen(dest, "wbx"), fclose);
    check(bool(output), "cannot create new output");
    check(fwrite(header.data(), 1, header.size(), output.get()) == header.size(), "header write failed");
    for (int i = 0; i < gguf_get_n_tensors(src); ++i) {
        auto data = read(in, src, i);
        const auto type = gguf_get_tensor_type(out.get(), i);
        const auto * name = gguf_get_tensor_name(src, i);
        if (type != GGML_TYPE_F32) {
            std::vector<float> x(data.size() / sizeof(ggml_bf16_t));
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(data.data()), x.data(), x.size());
            data = quantize(x, moments.at(name), type);
        }
        check(data.size() == gguf_get_tensor_size(out.get(), i) &&
              data.size() % gguf_get_alignment(out.get()) == 0 &&
              size_t(ftell(output.get())) == header.size() + gguf_get_tensor_offset(out.get(), i),
              "unexpected tensor layout");
        check(fwrite(data.data(), 1, data.size(), output.get()) == data.size(), "write failed");
    }
    check(fclose(output.release()) == 0, "close failed");
    std::cout << "total " << std::filesystem::file_size(dest) << " bytes\n";
}

int main(int argc, char ** argv) try {
    if (argc != 3 && argc != 5) {
        std::cerr << "usage: convert BF16.gguf MOMENTS.tsv [LAYOUT.tsv OUTPUT.gguf]\n";
        return 2;
    }
    const auto moments = read_moments(argv[2]);
    const auto src = open_header(argv[1], moments);
    std::ifstream in(argv[1], std::ios::binary);
    if (argc == 3) score(in, src.get(), moments);
    else convert(in, src.get(), moments, read_layout(argv[3]), argv[4]);
    ggml_quantize_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
