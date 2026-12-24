// Read GGUF tensor descriptors without allocating weights.
#include "gguf.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>

// GGUF shard indices and counts are normally uint16. The overall tensor
// count uses int32. Preserve the distinction between absent and invalid fields.
static int64_t integer(const gguf_context * g, const char * key, int fallback) {
    const auto i = gguf_find_key(g, key);
    if (i < 0) return fallback;
    switch (gguf_get_kv_type(g, i)) {
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, i);
        case GGUF_TYPE_INT16: return gguf_get_val_i16(g, i);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, i);
        case GGUF_TYPE_INT32: return gguf_get_val_i32(g, i);
        default: return -2;
    }
}

static int inspect(const char * path, bool layout) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!g) return 2;
    const auto count = gguf_get_n_tensors(g.get());
    if (layout && (count < 0 || count > 100000)) return 3;
    std::cout << count << '\t' << gguf_get_data_offset(g.get()) << '\t'
              << gguf_get_alignment(g.get());
    if (layout) {
        std::string arch = "-";
        const auto id = gguf_find_key(g.get(), "general.architecture");
        if (id >= 0) {
            if (gguf_get_kv_type(g.get(), id) != GGUF_TYPE_STRING) return 3;
            arch = gguf_get_val_str(g.get(), id);
            if (arch.empty() || arch.size() > 100 || arch.find_first_not_of(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-") != std::string::npos) return 3;
        }
        std::cout << '\t' << integer(g.get(), "split.no", 0)
                  << '\t' << integer(g.get(), "split.count", 1)
                  << '\t' << integer(g.get(), "split.tensors.count", -1)
                  << '\t' << arch;
    }
    std::cout << '\n';
    for (int64_t j = 0; j < count; ++j) {
        const std::string name = gguf_get_tensor_name(g.get(), j);
        if (name.empty() || name.find_first_of("\t\r\n") != std::string::npos) return 3;
        const auto shape = gguf_get_tensor_ne(g.get(), j);
        uint64_t elements = 1;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (shape[i] < 1 || elements > std::numeric_limits<uint64_t>::max() / shape[i]) return 4;
            elements *= shape[i];
        }
        const auto type = gguf_get_tensor_type(g.get(), j);
        std::cout << name << '\t' << ggml_type_name(type) << '\t' << elements << '\t'
                  << gguf_get_tensor_offset(g.get(), j) << '\t' << gguf_get_tensor_size(g.get(), j);
        if (layout) {
            for (int i = 0; i < GGML_MAX_DIMS; ++i) std::cout << '\t' << shape[i];
            std::cout << '\t' << ggml_blck_size(type) << '\t' << ggml_type_size(type);
        }
        std::cout << '\n';
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 2) return inspect(argv[1], false);
    if (argc < 3 || argc > 34 || std::string(argv[1]) != "--layout") {
        std::cerr << "usage: tensors GGUF_HEADER | tensors --layout HEADER [HEADER ...]\n";
        return 1;
    }
    for (int i = 2; i < argc; ++i) {
        const auto result = inspect(argv[i], true);
        if (result != 0) return result;
    }
    return 0;
}
