// Read only public GGUF metadata and tensor descriptors. No model allocations.
// See llama_model_base::nextn_flags and the model-specific graph constructors
// in llama.cpp b13638. A declaration by itself does not imply a usable block.
#pragma once

#include "gguf.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <string>

namespace nextn {

struct Directory {
    int64_t blocks = 0;
    int64_t declared = 0;
    int64_t tensors = 0;
    int64_t bytes = 0;
    bool trunk = false;
    bool projection = false;
    bool embedding_norm = false;
    bool hidden_norm = false;
    bool own_output_norm = false;
    bool own_output = false;
    bool own_embedding = false;
    bool other_projection = false;

    const char * status() const {
        if (declared == 0) return other_projection ? "unexpected" : "none";
        if (declared != 1 || other_projection) return "unresolved";
        if (!trunk && projection) return "draft";
        if (!tensors) return "empty";
        return trunk && projection && embedding_norm && hidden_norm ? "embedded" : "partial";
    }

    void print(std::ostream & out) const {
        out << "nextn " << status() << ' ' << blocks << ' ' << declared << ' '
            << tensors << ' ' << bytes << ' ' << trunk << ' ' << projection << ' '
            << embedding_norm << ' ' << hidden_norm << ' ' << own_embedding << ' '
            << own_output_norm << ' ' << own_output << ' ' << other_projection << '\n';
    }
};

inline int64_t integer(const gguf_context * g, const std::string & key, int fallback) {
    const auto i = gguf_find_key(g, key.c_str());
    if (i < 0) return fallback;
    switch (gguf_get_kv_type(g, i)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, i);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, i);
        default:               return -1;
    }
}

inline bool inspect(int count, char ** files, Directory & d) {
    if (count < 1 || count > 32) return false;
    std::string prefix;
    for (int i = 0; i < count; ++i) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(
            gguf_init_from_file(files[i], {true, nullptr}), gguf_free);
        if (!g) return false;
        if (!i) {
            const auto idx = gguf_find_key(g.get(), "general.architecture");
            if (idx < 0 || gguf_get_kv_type(g.get(), idx) != GGUF_TYPE_STRING) return false;
            const std::string arch = gguf_get_val_str(g.get(), idx);
            if (arch.empty() || arch.size() > 100) return false;
            d.blocks = integer(g.get(), arch + ".block_count", -1);
            d.declared = integer(g.get(), arch + ".nextn_predict_layers", 0);
            if (d.blocks < 1 || d.blocks > 65536 || d.declared < 0 || d.declared > d.blocks) return false;
            prefix = "blk." + std::to_string(d.blocks - d.declared) + ".";
        }
        const int64_t n = gguf_get_n_tensors(g.get());
        for (int64_t j = 0; j < n; ++j) {
            const std::string name = gguf_get_tensor_name(g.get(), j);
            if (name.compare(0, 6, "blk.0.") == 0) d.trunk = true;
            if (d.declared != 1 || name.compare(0, prefix.size(), prefix) != 0) {
                if (name.find(".nextn.eh_proj.weight") != std::string::npos) d.other_projection = true;
                continue;
            }
            const auto size = gguf_get_tensor_size(g.get(), j);
            if (!size || size > uint64_t(std::numeric_limits<int64_t>::max() - d.bytes)) return false;
            d.tensors++;
            d.bytes += size;
            const std::string suffix = name.substr(prefix.size());
            if (suffix == "nextn.eh_proj.weight")          d.projection = true;
            if (suffix == "nextn.enorm.weight")            d.embedding_norm = true;
            if (suffix == "nextn.hnorm.weight")            d.hidden_norm = true;
            if (suffix == "nextn.shared_head_norm.weight") d.own_output_norm = true;
            if (suffix == "nextn.shared_head_head.weight") d.own_output = true;
            if (suffix == "nextn.embed_tokens.weight")     d.own_embedding = true;
        }
    }
    return true;
}

} // namespace nextn
