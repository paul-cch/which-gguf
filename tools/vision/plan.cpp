// CPU buffer estimates using the multimodal library shipped with llama.cpp.
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>

static size_t total(const mtmd_memory_usage & usage) {
    size_t result = 0;
    for (const auto & pair : usage.backend_mem_usage) result += pair.second;
    return result;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "usage: plan PROJECTOR.gguf MAX_IMAGE_TOKENS (0 for default)\n";
        return 2;
    }
    const auto cap = std::stoi(argv[2]);
    if (cap < 0 || cap > 4096) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) return 3;
    auto info = mtmd_get_cap_from_file(argv[1]);
    if (!info.inp_vision) return 4;
    auto params = mtmd_context_params_default();
    params.use_gpu = false;
    params.n_threads = 2;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (cap) params.image_max_tokens = cap;
    params.warmup = false;
    const auto weights = total(mtmd_get_memory_usage(argv[1], params));
    params.warmup = true;
    const auto planned = mtmd_get_memory_usage(argv[1], params);
    const auto bytes = total(planned);
    if (!weights || bytes <= weights) return 5;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> in(
        gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
    if (!in) return 6;
    std::map<std::string, size_t> types;
    size_t tensors = 0;
    for (int i = 0; i < gguf_get_n_tensors(in.get()); ++i) {
        auto type = gguf_get_tensor_type(in.get(), i);
        const size_t size = gguf_get_tensor_size(in.get(), i);
        types[ggml_type_name(type)] += size;
        tensors += size;
    }
    if (!tensors) return 7;
    std::cout << planned.image_max_tokens << " " << planned.use_non_causal << " "
              << info.inp_audio << " " << info.gen_audio << " "
              << weights << " " << bytes << " " << gguf_get_n_tensors(in.get()) << "\n";
    for (const auto & item : types) std::cout << item.first << " " << item.second << "\n";
    return 0;
}
