// Compare the b13638 C API's sliding-window default with the CLI's default.
// Use the same context settings as kv_suffix.cpp, with no weight allocation.
#include "ggml-backend.h"
#include "llama-ext.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void measure(llama_model * model, unsigned n, bool full, ggml_type k, ggml_type v) {
    auto cp = llama_context_default_params();
    require(cp.swa_full && !cp.kv_unified, "Different library defaults");
    cp.n_ctx = n;
    cp.n_seq_max = 1;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_outputs_max = 512;
    cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = k;
    cp.type_v = v;
    cp.swa_full = full;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, cp), llama_free);
    auto * c = ctx.get();
    require(c && llama_n_ctx(c) == n && llama_n_seq_max(c) == 1 && llama_n_ubatch(c) == 128 &&
            llama_n_batch(c) == 512, "Unexpected context");
    size_t bytes = 0;
    for (const auto & item : llama_get_memory_breakdown(c)) bytes += item.second.context;
    require(bytes > 0, "Empty allocation");
    std::cout << n << '\t' << full << '\t' << ggml_type_name(k) << '\t'
              << ggml_type_name(v) << '\t' << bytes << '\n';
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 2, "usage: matched-plans FIRST_GGUF");
    const auto * path = std::getenv("GGML_BACKEND_PATH");
    require(path && *path && ggml_backend_load(path), "Point GGML_BACKEND_PATH at the Haswell backend");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(model && llama_model_n_ctx_train(model.get()) >= 16384, "Check the GGUF and its parts");
    constexpr ggml_type formats[] = {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0};
    std::cout << "context_tokens\tswa_full\tkey_type\tvalue_type\tcontext_bytes\n";
    for (unsigned n : {2048, 16384}) {
        for (bool full : {false, true}) {
            for (auto k : formats) {
                for (auto v : formats) measure(model.get(), n, full, k, v);
            }
        }
    }
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
