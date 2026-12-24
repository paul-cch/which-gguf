// Plan a full microbatch and one chat output side by side, without reading weights.
// Use fit.h, llama.h and libraries from the same llama.cpp build.
#include "fit.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static ggml_type format(const std::string & type) {
    if (type == "f16")  return GGML_TYPE_F16;
    if (type == "q8_0") return GGML_TYPE_Q8_0;
    if (type == "q4_0") return GGML_TYPE_Q4_0;
    throw std::invalid_argument("Choose f16, q8_0 or q4_0");
}

static void measure(llama_model * model, const std::string & type, int n, int outputs) {
    auto params = llama_context_default_params();
    params.n_ctx = n;
    params.n_batch = 512;
    params.n_ubatch = 128;
    params.n_seq_max = 1;
    params.n_rs_seq = 0;
    params.n_outputs_max = outputs;
    params.n_outputs_max_per_seq = 1;
    params.n_threads = params.n_threads_batch = 2;
    params.type_k = params.type_v = format(type);
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.kv_unified = false;
    params.swa_full = false;
    using handle = std::unique_ptr<llama_context, decltype(&llama_free)>;
    handle ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx || llama_n_ctx(ctx.get()) != static_cast<uint32_t>(n) || llama_n_batch(ctx.get()) != 512 ||
            llama_n_ubatch(ctx.get()) != 128 || llama_n_seq_max(ctx.get()) != 1) {
        throw std::runtime_error("Invalid context configuration");
    }
    const auto rows = common_memory_breakdown_rows(ctx.get());
    if (rows.size() != 2 || rows[0].kind != common_memory_breakdown_row::DEVICE || rows[0].name != "MTL0" ||
            rows[1].kind != common_memory_breakdown_row::HOST || !rows[0].model) {
        throw std::runtime_error("Expected one Metal device and host memory");
    }
    std::cout << type << ' ' << n << ' ' << outputs;
    for (const auto & r : rows) std::cout << ' ' << r.model << ' ' << r.context << ' ' << r.compute;
    std::cout << '\n';
}

static void plan(int argc, char ** argv) {
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("MTL0"), nullptr};
    if (!devices[0]) throw std::runtime_error("MTL0 unavailable");
    auto params = llama_model_default_params();
    params.devices = devices;
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.n_gpu_layers = -2; // -ngl all
    params.use_extra_bufts = true;
    using handle = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    handle model(llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model) throw std::runtime_error("Cannot read model metadata");
    for (int i = 2; i < argc; i += 2) {
        const int n = std::stoi(argv[i+1]);
        if (n < 2048 || n > 262144 || n % 256 != 0) throw std::invalid_argument("Invalid context");
        // Zero lets llama.cpp use n_batch, then graph reservation clips that at n_ubatch.
        for (int outputs : {0, 1}) measure(model.get(), argv[i], n, outputs);
    }
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc % 2) {
        std::cerr << "usage: outputs MODEL.gguf f16 2048 [q8_0 2048 ...]\n";
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    int status = 0;
    try {
        plan(argc, argv);
    } catch (const std::exception & exception) {
        std::cerr << exception.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
