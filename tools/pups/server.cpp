// Plan the launcher's CPU buffers with the same limits as one b13638 chat slot.
// The 4.17 GiB lookup table counts in full, even though its pages load on demand.
#include "../mtp/contexts.h"

using namespace sizing;

static void measure(llama_model * model, ggml_type k, ggml_type v, unsigned n) {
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
    Context ctx(llama_init_from_model(model, cp), llama_free);
    require(ctx && llama_n_ctx(ctx.get()) == n && llama_n_ubatch(ctx.get()) == 128 &&
            llama_n_batch(ctx.get()) == 512 && llama_n_seq_max(ctx.get()) == 1,
            "unexpected server settings");
    const Memory m(ctx.get());
    std::cout << n << ',' << ggml_type_name(k) << ',' << ggml_type_name(v) << ','
              << m.weights << ',' << llama_model_lazy_size(model) << ',' << m.state << ','
              << m.compute << ',' << (m.weights + m.state + m.compute) << '\n';
}

int main(int argc, char ** argv) try {
    require(argc == 2, "usage: server-plan FIRST.gguf");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    // sizing::load sets no_alloc, LLAMA_LOAD_MODE_NONE and disables repacking.
    auto model = load(argv[1], false);
    auto * m = model.get();
    char arch[64] = {};
    require(llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch)) > 0 &&
            std::string(arch) == "qwen4exp" && llama_model_n_layer(m) == 40 &&
            llama_model_n_params(m) == 55518065792ULL && llama_model_lazy_size(m) == 4480100352ULL &&
            llama_model_n_ctx_train(m) == 1048576 && llama_model_n_layer_nextn(m) == 0 &&
            llama_vocab_n_tokens(llama_model_get_vocab(m)) == 248320, "expected Pack of Pups");
    constexpr ggml_type types[] = {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0};
    std::cout << "context_tokens,key_type,value_type,model_bytes,lazy_bytes,context_bytes,compute_bytes,total_bytes\n";
    for (unsigned n = 2048; n <= 262144; n *= 2) {
        for (auto k : types) {
            for (auto v : types) measure(m, k, v, n);
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
