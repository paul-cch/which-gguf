// Derive the new tensor offsets and metadata with the same GGUF library as the runtime.
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <array>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

static void check(bool valid, const char * message) {
    if (!valid) throw std::runtime_error(message);
}

static ggml_type select_type(const std::string & name, ggml_type src, const int64_t * ne,
                             const std::string & pattern) {
    if (src == GGML_TYPE_F32) return src;
    check(src == GGML_TYPE_BF16 && ne[0] % 256 == 0 && ne[1] > 1 && ne[2] == 1 && ne[3] == 1,
          "expected a BF16 matrix");
    if (name == "output.weight") return GGML_TYPE_Q5_K;
    if (name.find("loop_") != std::string::npos || name.find("ssm_alpha.") != std::string::npos ||
        name.find("ssm_beta.") != std::string::npos || name == "state_update.weight") return GGML_TYPE_Q8_0;
    if (name.find(".attn_q.") != std::string::npos || name.find(".attn_k.") != std::string::npos) {
        const auto layer = std::stoul(name.substr(4, name.find('.', 4) - 4));
        if (pattern.at(layer) == '*' || (layer >= 14 && layer < 38)) return GGML_TYPE_Q5_K;
    }
    return GGML_TYPE_Q4_K;
}

int main(int argc, char ** argv) try {
    check(argc == 3, "usage: dory-header SOURCE OUTPUT_HEADER");
    gguf_init_params params{};
    params.no_alloc = true;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> doc(
        gguf_init_from_file(argv[1], params), gguf_free);
    auto * g = doc.get();
    check(g && gguf_get_n_tensors(g) == 774 && gguf_get_data_offset(g) == 7917024, "unexpected file");
    auto str = [&](const char * key) {
        const auto id = gguf_find_key(g, key);
        check(id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING, "missing string");
        return std::string(gguf_get_val_str(g, id));
    };
    check(str("general.architecture") == "dory2" && str("dory2.recurrent_kv_cache_mode") == "per_loop",
          "unexpected model or cache mode");
    const auto pattern = str("dory2.layer_pattern");
    check(pattern.size() == 52, "wrong layer count");
    const auto loop_id = gguf_find_key(g, "dory2.num_loops");
    check(loop_id >= 0 && gguf_get_kv_type(g, loop_id) == GGUF_TYPE_UINT32 &&
          gguf_get_val_u32(g, loop_id) == 4, "expected four loops");

    std::map<ggml_type, int> counts;
    size_t before = 0, after = 0;
    for (int i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        const auto src = gguf_get_tensor_type(g, i);
        const auto dst = select_type(name, src, gguf_get_tensor_ne(g, i), pattern);
        check(gguf_get_tensor_offset(g, i) == after, "unexpected padding");
        before += gguf_get_tensor_size(g, i);
        if (src != dst) gguf_set_tensor_type(g, name.c_str(), dst);
        after += gguf_get_tensor_size(g, i);
        ++counts[dst];
    }
    check(before + 7917024 == 8243634912ULL && after == 2485388544ULL &&
          counts[GGML_TYPE_F32] == 306 && counts[GGML_TYPE_Q4_K] == 152 &&
          counts[GGML_TYPE_Q5_K] == 35 && counts[GGML_TYPE_Q8_0] == 281, "unexpected tensor layout");

    gguf_set_val_str(g, "dory2.recurrent_kv_cache_mode", "last_loop");
    gguf_set_val_str(g, "general.name", "Nemotron Labs Dory2.0 4B Last Loop Q4_K Mix");
    gguf_set_val_str(g, "general.quantized_by", "paulccg");
    gguf_set_val_str(g, "general.license", "openmdw-1.1");
    gguf_set_val_str(g, "general.license.link", "https://openmdw.ai/license/1-1/");
    gguf_set_val_u32(g, "general.file_type", LLAMA_FTYPE_MOSTLY_Q4_K_M);
    gguf_set_val_str(g, "general.description",
        "Independent Q4_K mix from NVIDIA BF16. Four loops with last-loop attention. "
        "Calibration from roman220220 and netprojects. See the accompanying model card.");
    const auto len = gguf_get_meta_size(g);
    check(len + after < 2500000000ULL, "file exceeds budget");
    auto header = std::make_unique<char[]>(len);
    gguf_get_meta_data(g, header.get());
    FILE * out = std::fopen(argv[2], "wbx");
    check(out != nullptr, "use a new header path");
    const auto written = std::fwrite(header.get(), 1, len, out);
    check(std::fclose(out) == 0 && written == len, "cannot write header");
    std::cout << len << " header bytes and " << after << " tensor bytes\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
