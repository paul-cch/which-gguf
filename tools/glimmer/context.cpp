// Plan a Muse Glimmer 1.5 30B text model and its optional DFlash-2 draft on CPU.
// Like llama-fit-params, these are no_alloc contexts. No model weights are read.
#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

static Model load(const char * path, bool draft) {
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    Model model(llama_model_load_from_file(path, mp), llama_model_free);
    char arch[128] = {};
    require(model && llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0,
            "unable to read model");
    require(std::string(arch) == (draft ? "dflash" : "muse-glimmer") &&
            llama_model_n_layer(model.get()) == (draft ? 5 : 52) &&
            llama_model_n_layer_swa(model.get()) == (draft ? 5 : 39) &&
            llama_model_n_swa(model.get()) == 2048 &&
            llama_model_n_ctx_train(model.get()) == 1048576 &&
            llama_model_lazy_size(model.get()) == 0, "unexpected model architecture");
    if (draft) require(llama_model_dflash_variant(model.get()) == LLAMA_DFLASH_VARIANT_DFLASH2,
                       "expected DFlash-2 weights");
    return model;
}

static Context plan(llama_model * model, uint32_t n, ggml_type k, ggml_type v,
                    uint32_t outputs, uint32_t rollback, llama_context * other = nullptr) {
    auto cp = llama_context_default_params();
    cp.n_ctx = n;
    cp.n_seq_max = 1;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full = false;
    cp.type_k = k;
    cp.type_v = v;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = outputs;
    cp.n_rs_seq = rollback;
    cp.ctx_other = other;
    Context ctx(llama_init_from_model(model, cp), llama_free);
    require(ctx && llama_n_ctx(ctx.get()) == n && llama_n_ubatch(ctx.get()) == cp.n_ubatch &&
            llama_n_batch(ctx.get()) == cp.n_batch, "unexpected context");
    return ctx;
}

struct Breakdown {
    size_t model = 0;
    size_t cache = 0;
    size_t compute = 0;
    size_t repacked = 0;

    explicit Breakdown(const llama_context * ctx) {
        for (const auto & [buffer, bytes] : llama_get_memory_breakdown(ctx)) {
            const bool repack = std::string(ggml_backend_buft_name(buffer)) == "CPU_REPACK";
            require(ggml_backend_buft_is_host(buffer) || repack, "expected CPU buffers only");
            model += bytes.model;
            cache += bytes.context;
            compute += bytes.compute;
            if (repack) repacked += bytes.model;
        }
        require(model && cache && compute && model >= repacked, "incomplete memory breakdown");
    }

    void print() const {
        std::cout << ',' << model << ',' << cache << ',' << compute << ',' << repacked;
    }
};

int main(int argc, char ** argv) try {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: context TARGET.gguf [DFLASH2.gguf]\n";
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    auto target = load(argv[1], false);
    auto draft = argc == 3 ? load(argv[2], true) : Model(nullptr, llama_model_free);
    const std::vector<std::pair<ggml_type, ggml_type>> caches = {
        {GGML_TYPE_F16, GGML_TYPE_F16}, {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}, {GGML_TYPE_Q4_0, GGML_TYPE_Q4_0}
    };
    std::cout << "k,v,tokens,mode,model,context,compute,repacked,draft_model,draft_context,"
                 "draft_compute,draft_repacked,shared,total\n";
    for (auto [k, v] : caches) {
        for (uint32_t n = 2048; n <= 1048576; n *= 2) {
            for (const std::string mode : {"fit", "server", "dflash2"}) {
                const bool paired = mode == "dflash2";
                if (paired && !draft) continue;
                // b13638 server_output_limits, one sequence. Request three draft tokens.
                const uint32_t rollback = paired ? 3 : 0;
                const uint32_t outputs = mode == "fit" ? 0 : 1 + rollback;
                auto ctx = plan(target.get(), n, k, v, outputs, rollback);
                const Breakdown main(ctx.get());
                std::cout << ggml_type_name(k) << ',' << ggml_type_name(v) << ',' << n << ',' << mode;
                main.print();
                size_t total = main.model + main.cache + main.compute;
                if (paired) {
                    // Same context length, separate F16 draft KV and no draft rollback slots.
                    auto aux = plan(draft.get(), n, GGML_TYPE_F16, GGML_TYPE_F16, outputs, 0, ctx.get());
                    const Breakdown extra(aux.get());
                    extra.print();
                    const bool shared = llama_get_compute_shareable(ctx.get()) &&
                                        llama_get_compute_shareable(aux.get());
                    total += extra.model + extra.cache + extra.compute;
                    if (shared) total -= std::min(main.compute, extra.compute);
                    std::cout << ',' << int(shared);
                } else {
                    std::cout << ",0,0,0,0,0";
                }
                std::cout << ',' << total << '\n';
            }
        }
    }
    std::cout.flush();
    require(bool(std::cout), "write failed");
    draft.reset();
    target.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
