// Plan a single b13638 server slot. Use the same paths as "-m FIRST --ple TABLE".
#include "../mtp/contexts.h"

using namespace sizing;

int main(int argc, char ** argv) try {
    require(argc == 3, "usage: server-plan FIRST.gguf TABLE.gguf_file");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mtp = false;
    const char * paths[] = {argv[1], argv[2]};
    Model model(llama_model_load_from_splits(paths, 2, mp), llama_model_free);
    auto * m = model.get();
    char arch[64] = {};
    require(m && llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch)) > 0 &&
            std::string(arch) == "deepseek41" && llama_model_n_layer(m) == 40 &&
            llama_model_n_params(m) == 748494643824ULL && llama_model_n_ctx_train(m) == 1048576 &&
            llama_vocab_n_tokens(llama_model_get_vocab(m)) == 129280 && llama_model_lazy_size(m) > 0,
            "expected DeepSeek V4.1 Flash 1214");
    constexpr ggml_type types[] = {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0};
    std::cout << "context_tokens,cache,model_bytes,lazy_bytes,context_bytes,compute_bytes,total_bytes\n";
    for (unsigned n = 8192; n <= 1048576; n *= 2) {
        for (auto kv : types) {
            // No draft. Only the next output position is needed.
            auto ctx = make(m, kv, n, 0);
            const Memory mem(ctx.get());
            std::cout << n << ',' << ggml_type_name(kv) << ',' << mem.weights << ','
                      << llama_model_lazy_size(m) << ',' << mem.state << ',' << mem.compute << ','
                      << (mem.weights + mem.state + mem.compute) << '\n';
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
