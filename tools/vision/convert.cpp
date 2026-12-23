// Convert the pinned Qwen4 BF16 projector with ggml's native quantizers.
// The extra hidden channels have zero input weights, zero bias and zero output weights.
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
constexpr int original = 4304;
constexpr int padded = 4352;
constexpr int hidden = 1152;
constexpr int blocks = 27;

static void check(bool valid, const char * message) {
    if (!valid) throw std::runtime_error(message);
}

struct Recipe {
    std::string name;
    ggml_type main, down, merger;
    llama_ftype file_type;
};

static const Recipe recipes[] = {
    {"pad", GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16, LLAMA_FTYPE_MOSTLY_BF16},
    {"q8", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FTYPE_MOSTLY_Q8_0},
    {"q5", GGML_TYPE_Q5_0, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, LLAMA_FTYPE_MOSTLY_Q5_0},
    {"q4", GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, LLAMA_FTYPE_MOSTLY_Q4_0},
};

static bool ends(const std::string & s, const std::string & tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

static uint32_t number(gguf_context * in, const char * key) {
    auto idx = gguf_find_key(in, key);
    check(idx >= 0 && gguf_get_kv_type(in, idx) == GGUF_TYPE_UINT32, "invalid metadata");
    return gguf_get_val_u32(in, idx);
}

static void convert(const char * src, const char * dest, const Recipe & recipe) {
    check(!std::filesystem::exists(dest), "destination exists");
    Gguf in(gguf_init_from_file(src, {true, nullptr}), gguf_free);
    Gguf out(gguf_init_empty(), gguf_free);
    check(in && out && gguf_get_n_tensors(in.get()) == 334 &&
        number(in.get(), "clip.vision.block_count") == blocks &&
        number(in.get(), "clip.vision.embedding_length") == hidden &&
        number(in.get(), "clip.vision.feed_forward_length") == original &&
        number(in.get(), "clip.vision.projection_dim") == 2048 &&
        number(in.get(), "general.file_type") == LLAMA_FTYPE_MOSTLY_BF16,
        "expected the pinned Qwen4-35B-A3B BF16 vision projector");
    gguf_set_kv(out.get(), in.get());
    gguf_set_val_u32(out.get(), "clip.vision.feed_forward_length", padded);
    gguf_set_val_u32(out.get(), "general.file_type", recipe.file_type);
    gguf_set_val_str(out.get(), "general.quantized_by", "Which GGUF? (paulccg)");
    gguf_set_val_str(out.get(), "general.repo_url", "https://github.com/paul-cch/which-gguf");
    gguf_set_val_str(out.get(), "general.source.url",
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-BF16.gguf");
    gguf_set_val_str(out.get(), "general.description",
        "Qwen4-35B-A3B vision only. FFN zero-padded from 4304 to 4352 before conversion.");
    gguf_set_val_str(out.get(), "which_gguf.recipe", recipe.name.c_str());

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1024*1024, nullptr, true}), ggml_free);
    check(bool(ctx), "tensor context allocation failed");
    int n_up = 0, n_down = 0, n_bias = 0, n_linear = 0;
    for (int i = 0; i < gguf_get_n_tensors(in.get()); ++i) {
        const std::string name = gguf_get_tensor_name(in.get(), i);
        const auto shape = gguf_get_tensor_ne(in.get(), i);
        const auto type = gguf_get_tensor_type(in.get(), i);
        const bool up = ends(name, ".ffn_up.weight");
        const bool down = ends(name, ".ffn_down.weight");
        const bool bias = ends(name, ".ffn_up.bias");
        const bool merger = name == "mm.0.weight" || name == "mm.2.weight";
        const bool linear = up || down || merger || ends(name, ".attn_qkv.weight") || ends(name, ".attn_out.weight");
        check(type == (linear ? GGML_TYPE_BF16 : GGML_TYPE_F32), "unexpected source tensor type");
        check(!up || (shape[0] == hidden && shape[1] == original), "up projection shape");
        check(!down || (shape[0] == original && shape[1] == hidden), "down projection shape");
        check(!bias || (shape[0] == original && shape[1] == 1), "up bias shape");
        std::array<int64_t, 4> dims;
        std::copy_n(shape, dims.size(), dims.begin());
        if (up) dims[1] = padded;
        if (down || bias) dims[0] = padded;
        auto target = !linear ? type : down ? recipe.down : merger ? recipe.merger : recipe.main;
        check(dims[0] % ggml_blck_size(target) == 0, "row not aligned to quantization block");
        auto tensor = ggml_new_tensor(ctx.get(), target, 4, dims.data());
        ggml_set_name(tensor, name.c_str());
        gguf_add_tensor(out.get(), tensor);
        n_up += up;
        n_down += down;
        n_bias += bias;
        n_linear += linear;
    }
    check(n_up == blocks && n_down == blocks && n_bias == blocks && n_linear == blocks*4+2,
          "unexpected FFN or linear tensor count");

    // Stream one matrix at a time. GGUF computes the new offsets and stores all metadata.
    std::ifstream input(src, std::ios::binary);
    std::ofstream output(dest, std::ios::binary);
    std::vector<char> header(gguf_get_meta_size(out.get()));
    gguf_get_meta_data(out.get(), header.data());
    output.write(header.data(), header.size());
    const auto alignment = gguf_get_alignment(out.get());
    std::vector<char> zeros(alignment, 0);
    for (int i = 0; i < gguf_get_n_tensors(in.get()); ++i) {
        const auto source = gguf_get_tensor_type(in.get(), i);
        const auto target = gguf_get_tensor_type(out.get(), i);
        const auto src_dims = gguf_get_tensor_ne(in.get(), i);
        const auto dst_dims = gguf_get_tensor_ne(out.get(), i);
        const auto bytes = gguf_get_tensor_size(in.get(), i);
        std::vector<char> data(bytes);
        input.seekg(gguf_get_data_offset(in.get()) + gguf_get_tensor_offset(in.get(), i));
        input.read(data.data(), bytes);
        check(input && ggml_validate_row_data(source, data.data(), bytes), "bad input values");
        if (src_dims[0] != dst_dims[0] || src_dims[1] != dst_dims[1]) {
            const size_t before = ggml_row_size(source, src_dims[0]);
            const size_t after = ggml_row_size(source, dst_dims[0]);
            std::vector<char> widened(after * dst_dims[1], 0);
            for (int row = 0; row < src_dims[1]; ++row) {
                std::memcpy(widened.data() + row*after, data.data() + row*before, before);
            }
            data.swap(widened);
        }
        const auto size = gguf_get_tensor_size(out.get(), i);
        if (target != source) {
            check(source == GGML_TYPE_BF16 && dst_dims[2] == 1 && dst_dims[3] == 1, "expected BF16 matrix");
            std::vector<float> fp32(dst_dims[0] * dst_dims[1]);
            check(data.size() == fp32.size() * sizeof(ggml_bf16_t), "bad padded matrix");
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(data.data()), fp32.data(), fp32.size());
            data.resize(size);
            const auto used = ggml_quantize_chunk(target, fp32.data(), data.data(), 0, dst_dims[1], dst_dims[0], nullptr);
            check(used == size, "bad quantized size");
        }
        check(data.size() == size && ggml_validate_row_data(target, data.data(), size), "invalid output tensor");
        check(size_t(output.tellp()) == header.size() + gguf_get_tensor_offset(out.get(), i), "unexpected offset");
        output.write(data.data(), size);
        output.write(zeros.data(), (alignment - size % alignment) % alignment);
        check(bool(output), "write failed");
    }
    output.close();
    check(bool(output), "close failed");
    std::cout << recipe.name << " " << std::filesystem::file_size(dest) << " bytes\n";
}

int main(int argc, char ** argv) try {
    if (argc != 4) {
        std::cerr << "usage: convert SOURCE.gguf DESTINATION.gguf pad|q8|q5|q4\n";
        return 2;
    }
    for (const Recipe & r : recipes) {
        if (argv[3] == r.name) {
            convert(argv[1], argv[2], r);
            ggml_quantize_free();
            return 0;
        }
    }
    throw std::runtime_error("unknown recipe");
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
