// Size the same primary GGUF against distinct draft files in its repository.
// Reuse each target graph across drafts. Never execute it or allocate weights.
#include "contexts.h"

#include <vector>

using namespace sizing;

static void match(const llama_model * target, const llama_model * draft) {
    require(llama_model_n_embd_nextn(target) == llama_model_n_embd_nextn(draft),
            "different NextN feature widths");
    require(llama_model_n_layer_nextn(draft) > 0, "missing draft layers");
    require(llama_vocab_n_tokens(llama_model_get_vocab(target)) ==
            llama_vocab_n_tokens(llama_model_get_vocab(draft)), "different vocab sizes");
}

static void plan(llama_model * target, const std::vector<Model> & drafts, int n, ggml_type kv, int limit) {
    auto parent = make(target, kv, n, limit);
    Memory a(parent.get());
    for (size_t i = 0; i < drafts.size(); ++i) {
        auto child = limit ? make(drafts[i].get(), GGML_TYPE_F16, n, limit, parent.get())
                           : Context(nullptr, llama_free);
        Memory b(child.get());
        const bool shared_kv = child && llama_get_ctx_other(child.get()) == parent.get();
        if (child) {
            require(llama_get_compute_shareable(parent.get()) && llama_get_compute_shareable(child.get()),
                    "different compute reservation");
            require(shared_kv || llama_model_n_layer_nextn(drafts[i].get()) == 1,
                    "draft has multiple unshared heads");
        }
        const uint64_t overlap = std::min(a.compute, b.compute);
        const uint64_t total = a.weights + b.weights + a.state + b.state + a.compute + b.compute - overlap;
        std::cout << i << ',' << ggml_type_name(kv) << ',' << n << ',' << limit << ','
                  << llama_n_rs_seq(parent.get()) << ',' << a.weights << ',' << a.state << ','
                  << a.compute << ',' << b.weights << ',' << b.state << ',' << b.compute << ','
                  << shared_kv << ',' << overlap << ',' << total << '\n';
    }
}

int main(int argc, char ** argv) try {
    const bool probe = argc > 1 && std::string(argv[1]) == "--probe";
    if (probe) { --argc; ++argv; }
    require(argc >= 3 && argc <= 12, "usage: paired [--probe] TARGET-FIRST-PART DRAFT [DRAFT...]");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    std::cout << "draft_index,kv_type,context_tokens,draft_max,rollback_rows,model_bytes,"
                 "target_context_bytes,target_compute_bytes,draft_model_bytes,draft_context_bytes,"
                 "draft_compute_bytes,shared_kv,shared_compute_bytes,total_bytes\n";
    std::vector<Model> drafts;
    for (int i = 2; i < argc; ++i) drafts.emplace_back(load(argv[i], true));
    for (bool active : {false,true}) {
        auto target = load(argv[1], active);
        require(llama_model_n_layer_nextn(target.get()) == 0, "a plain target is required");
        for (const auto & draft : drafts) match(target.get(), draft.get());
        const int train = llama_model_n_ctx_train(target.get());
        for (auto kv : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            for (int n = 2048; n <= 262144 && n <= train; n *= 2) {
                for (int limit : {0, 1, 2, 4, 8}) {
                    if ((limit > 0) != active) continue;
                    if (probe && (n != 2048 || (limit != 0 && limit != 2))) continue;
                    plan(target.get(), drafts, n, kv, limit);
                }
            }
        }
        std::cout.flush();
    }
    drafts.clear();
    llama_backend_free();
    return std::cout ? 0 : 1;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
