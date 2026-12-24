// Plan a CPU-only server with the same metadata override as the prompt test.
#include "../mtp/contexts.h"
#include <cstring>

using namespace sizing;

int main(int argc, char ** argv) try {
    require(argc == 2, "usage: memory FIRST.gguf");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");

    llama_model_kv_override kv[2]{};
    kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
    std::strcpy(kv[0].key, "tokenizer.ggml.add_bos_token");
    kv[0].val_bool = false;
    auto mp = llama_model_default_params();
    mp.kv_overrides = kv;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mtp = false;
    Model model(llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(bool(model), "model loader rejected the layout");
    char arch[64] = {};
    require(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
            std::string(arch) == "nemotron_h_moe", "unexpected architecture");
    require(!llama_vocab_get_add_bos(llama_model_get_vocab(model.get())), "BOS override failed");
    const uint32_t cap = llama_model_n_ctx_train(model.get());
    std::cout << llama_model_n_layer(model.get()) << ',' << llama_model_n_params(model.get()) << ',' << cap << '\n';
    for (auto k : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (auto v : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            for (uint32_t n = 2048; n <= cap && n <= 1048576; n *= 2) {
                auto cp = llama_context_default_params();
                cp.n_ctx = n;
                cp.n_batch = 512;
                cp.n_ubatch = 128;
                cp.n_seq_max = 1;
                cp.n_threads = cp.n_threads_batch = 4;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.type_k = k;
                cp.type_v = v;
                cp.swa_full = false;
                cp.n_rs_seq = 0;
                cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
                Context ctx(llama_init_from_model(model.get(), cp), llama_free);
                require(ctx && llama_n_ctx(ctx.get()) == n && llama_n_ubatch(ctx.get()) == 128 &&
                        llama_n_batch(ctx.get()) == 512, "unexpected context");
                Memory plan(ctx.get());
                std::cout << ggml_type_name(k) << ',' << ggml_type_name(v) << ',' << n << ','
                          << plan.weights << ',' << plan.state << ',' << plan.compute << '\n';
            }
        }
    }
    std::cout.flush();
    return std::cout ? 0 : 1;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
