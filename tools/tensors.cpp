// Read tensor descriptors from one cached GGUF header, without allocating weights.
#include "gguf.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "usage: tensors GGUF_HEADER\n";
        return 1;
    }
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(
        gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
    if (!g) return 2;
    const auto count = gguf_get_n_tensors(g.get());
    std::cout << count << '\t' << gguf_get_data_offset(g.get()) << '\t'
              << gguf_get_alignment(g.get()) << '\n';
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
                  << gguf_get_tensor_offset(g.get(), j) << '\t' << gguf_get_tensor_size(g.get(), j) << '\n';
    }
    return 0;
}
