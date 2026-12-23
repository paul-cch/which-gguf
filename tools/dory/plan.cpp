// Compare the CPU buffers for one chat slot and llama-fit-params.
#include "llama.h"
#include "llama-ext.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static void check(bool valid, const char * error) {
    if (!valid) throw std::runtime_error(error);
}

static void sweep(const char * path, int loops, const char * mode, bool batch_outputs) {
    llama_model_kv_override kv[3]{};
    kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(kv[0].key, "dory2.num_loops");
    kv[0].val_i64 = loops;
    kv[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::strcpy(kv[1].key, "dory2.recurrent_kv_cache_mode");
    std::strcpy(kv[1].val_str, mode);

    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.kv_overrides = kv;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    auto * m = model.get();
    char arch[64] = {};
    // The public API counts physical layers. The cache dimensions in replay.py
    // independently check that the requested loop count was applied.
    check(m && llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch)) > 0 &&
          std::string(arch) == "dory2" && llama_model_n_ctx_train(m) == 262144 &&
          llama_model_n_layer(m) == 52, "unexpected Dory model");

    for (unsigned n = 2048; n <= 262144; n *= 2) {
        for (auto cache : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            auto cp = llama_context_default_params();
            cp.n_ctx = n;
            cp.n_seq_max = 1;
            cp.n_batch = cp.n_ubatch = 512;
            cp.n_threads = cp.n_threads_batch = 2;
            // llama-server sets the limit from its slot and speculation counts.
            // llama-fit-params keeps the batch-sized default (0).
            cp.n_outputs_max = batch_outputs ? 0 : 1;
            cp.n_outputs_max_per_seq = 1;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k = cp.type_v = cache;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(m, cp), llama_free);
            check(ctx && llama_n_ctx(ctx.get()) == n && llama_n_ubatch(ctx.get()) == 512,
                  "unexpected context");
            llama_memory_breakdown_data sum{};
            for (const auto & [buffer, bytes] : llama_get_memory_breakdown(ctx.get())) {
                check(std::string(ggml_backend_buft_name(buffer)) != "CPU_REPACK" || !bytes.model,
                      "unexpected weight repacking");
                sum.model += bytes.model;
                sum.context += bytes.context;
                sum.compute += bytes.compute;
            }
            check(sum.model && sum.context && sum.compute, "missing allocation");
            std::cout << loops << ',' << mode << ',' << n << ',' << ggml_type_name(cache) << ','
                      << sum.model << ',' << sum.context << ',' << sum.compute << ',' << sum.total() << '\n';
        }
    }
}

int main(int argc, char ** argv) try {
    const bool batch_outputs = argc == 3 && std::string(argv[2]) == "--batch-outputs";
    check(argc == 2 || batch_outputs, "usage: dory-plan MODEL.gguf [--batch-outputs]");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    check(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    std::cout << "loops,mode,context_tokens,cache,model_bytes,context_bytes,compute_bytes,total_bytes\n";
    for (int loops = 1; loops <= 4; ++loops) {
        for (auto mode : {"per_loop", "last_loop"}) sweep(argv[1], loops, mode, batch_outputs);
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
