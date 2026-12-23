// Make a sizing template. No weight data, original vocabulary, merges or chat template.
#include "gguf.h"
#include <cstdint>
#include <iostream>
#include <memory>
#include <regex>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) return 1;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> data(
        gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
    auto * g = data.get();
    if (!g) return 2;
    const auto tensor_count = gguf_get_n_tensors(g);
    const auto old_header = gguf_get_data_offset(g);
    const auto key = gguf_find_key(g, "general.architecture");
    const auto tokens = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (key >= 0 && gguf_get_kv_type(g, key) != GGUF_TYPE_STRING) return 3;
    const std::string arch = key < 0 ? "" : gguf_get_val_str(g,key);
    if (!arch.empty() && !std::regex_match(arch, std::regex("[a-z0-9_-]+"))) return 4;
    uint32_t vocab = 0;
    if (tokens >= 0) {
        if (gguf_get_kv_type(g,tokens) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(g,tokens) != GGUF_TYPE_STRING ||
            gguf_get_arr_n(g,tokens) > 2000000) return 5;
        vocab = gguf_get_arr_n(g,tokens);
    }
    const std::regex name("[A-Za-z0-9_.-]{1,128}");
    for (int j=0; j<tensor_count; ++j) {
        if (!std::regex_match(gguf_get_tensor_name(g,j),name)) return 6;
    }
    size_t token_map = 0;
    for (int64_t j=gguf_get_n_kv(g)-1; j>=0; --j) {
        const std::string k = gguf_get_key(g,j);
        const auto type = gguf_get_kv_type(g,j);
        bool keep = k=="general.alignment" || k=="general.file_type" || k=="general.quantization_version"
                  || k=="split.no" || k=="split.count" || k=="split.tensors.count"
                  || (!arch.empty() && k.rfind(arch+".",0)==0);
        if (k=="deepseek41.engram.token_map" && type==GGUF_TYPE_ARRAY) {
            token_map = gguf_get_arr_n(g,j);
            if (token_map>2000000) return 7;
            keep=false;
        }
        if (type==GGUF_TYPE_STRING || (type==GGUF_TYPE_ARRAY && gguf_get_arr_type(g,j)==GGUF_TYPE_STRING)) {
            keep = k=="general.architecture";
            if ((k==arch+".rope.scaling.type" || k=="nemochonk.router_bias_space") && type==GGUF_TYPE_STRING) {
                const std::string s = gguf_get_val_str(g,j);
                if (!std::regex_match(s,name)) return 7;
                keep = true;
            }
        }
        if (keep && (!std::regex_match(k,name) ||
            (type==GGUF_TYPE_ARRAY && gguf_get_arr_n(g,j)>4096))) return 8;
        if (!keep) gguf_remove_key(g,k.c_str());
    }
    if (!arch.empty()) {
        gguf_set_val_str(g,"general.name","Sizing template only (no weights)");
        // The graph needs the length of this array, not the original token IDs.
        if (token_map) {
            std::vector<int32_t> zeros(token_map);
            gguf_set_arr_data(g,"deepseek41.engram.token_map",GGUF_TYPE_INT32,zeros.data(),zeros.size());
        }
        // XIELU values do not change shapes. Use scalar placeholders.
        if (arch=="apertus") {
            for (auto k : {"xielu.alpha_n","xielu.alpha_p","xielu.beta","xielu.eps"}) {
                gguf_set_val_f32(g,k,1.0f);
            }
        }
        if ((arch=="inkling2_loop" || arch=="inkling2") && vocab) {
            // The token count is unpadded but the embedding width is padded.
            // These placeholders contain no original token strings.
            std::vector<std::string> ids;
            ids.reserve(vocab);
            for (uint32_t j=0; j<vocab; j++) ids.emplace_back("t"+std::to_string(j));
            std::vector<const char *> ptrs;
            for (const auto & id : ids) ptrs.push_back(id.c_str());
            gguf_set_val_str(g,"tokenizer.ggml.model","llama");
            gguf_set_arr_str(g,"tokenizer.ggml.tokens",ptrs.data(),ptrs.size());
        } else {
            gguf_set_val_str(g,"tokenizer.ggml.model","no_vocab");
        }
        if (vocab && gguf_find_key(g,(arch+".vocab_size").c_str())<0)
            gguf_set_val_u32(g,(arch+".vocab_size").c_str(),vocab);
    }
    if (!gguf_write_to_file(g,argv[2],true)) return 9;
    std::cout << tensor_count << ' ' << vocab << ' ' << old_header << ' ' << gguf_get_meta_size(g) << '\n';
    return 0;
}
