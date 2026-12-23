// CPU buffer plans for one sequence, no repacking, llama.cpp b13638.
#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

static void check(bool valid, const char * msg) {
    if (!valid) throw std::runtime_error(msg);
}

static Model load(const char * name, bool mtp) {
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mtp = mtp;
    Model model(llama_model_load_from_file(name, mp), llama_model_free);
    check(model && llama_model_n_layer(model.get()) == 64 &&
          llama_model_n_layer_nextn(model.get()) == 1 &&
          llama_model_n_ctx_train(model.get()) == 262144 &&
          llama_model_n_embd(model.get()) == 5120, "expected Loyal or Qwen3.8 27B metadata");
    return model;
}

static Context make_context(llama_model * model, ggml_type kv, int n, int limit,
                            llama_context * other = nullptr) {
    auto cp = llama_context_default_params();
    cp.n_ctx = n;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = kv;
    cp.n_rs_seq = other ? 0 : limit;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = other ? 1 : 1 + limit;
    if (other) {
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = other;
    }
    Context ctx(llama_init_from_model(model, cp), llama_free);
    check(ctx && llama_n_ctx(ctx.get()) == uint32_t(n) &&
          llama_n_ubatch(ctx.get()) == 128 && llama_n_batch(ctx.get()) == 512 &&
          llama_n_rs_seq(ctx.get()) == cp.n_rs_seq, "server context mismatch");
    return ctx;
}

struct Memory {
    size_t model = 0;
    size_t cache = 0;
    size_t compute = 0;
    explicit Memory(llama_context * ctx) {
        if (!ctx) return;
        for (const auto & [buffer, bytes] : llama_get_memory_breakdown(ctx)) {
            check(ggml_backend_buft_is_host(buffer), "non-host buffer");
            model += bytes.model;
            cache += bytes.context;
            compute += bytes.compute;
        }
        check(model && cache && compute, "missing context sizes");
    }
};

int main(int argc, char ** argv) try {
    check(argc == 4, "usage: plan LOYAL.gguf FUSED.gguf MTP.gguf");
    llama_log_set([](ggml_log_level level, const char * line, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << line;
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    check(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    // All four loads use the same CPU backend. An inactive prediction head is skipped.
    auto plain = load(argv[1], false);
    auto off   = load(argv[2], false);
    auto full  = load(argv[2], true);
    auto sep   = load(argv[3], true);
    std::cout << "variant,kv_type,context_tokens,draft_max,model_bytes,context_bytes,compute_bytes,"
                 "draft_model_bytes,draft_context_bytes,draft_compute_bytes,shared_compute_bytes,total_bytes\n";
    for (auto kv : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int n = 2048; n <= 262144; n *= 2) {
            for (int limit : {0, 1, 2, 3}) {
                for (bool paired : {false,true}) {
                    auto * target = !limit ? (paired ? off : plain).get() : (paired ? full : plain).get();
                    auto * draft = paired ? full.get() : sep.get();
                    auto main = make_context(target, kv, n, limit);
                    auto aux = limit ? make_context(draft, GGML_TYPE_F16, n, limit, main.get())
                                     : Context(nullptr, llama_free);
                    Memory a(main.get()), b(aux.get());
                    if (paired) b.model = 0; // the paired contexts point at one model
                    const bool shared = aux && llama_get_compute_shareable(main.get()) &&
                                               llama_get_compute_shareable(aux.get());
                    const size_t overlap = shared ? std::min(a.compute, b.compute) : 0;
                    const size_t total = a.model + a.cache + a.compute + b.model + b.cache + b.compute - overlap;
                    const char * mode = !limit ? (paired ? "fused_off" : "plain") : (paired ? "fused" : "separate");
                    std::cout << mode << ',' << ggml_type_name(kv) << ',' << n << ',' << limit << ','
                              << a.model << ',' << a.cache << ',' << a.compute << ',' << b.model << ','
                              << b.cache << ',' << b.compute << ',' << overlap << ',' << total << '\n';
                }
            }
        }
        std::cout.flush();
    }
    check(bool(std::cout), "write failed");
    sep.reset(); full.reset(); off.reset(); plain.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
