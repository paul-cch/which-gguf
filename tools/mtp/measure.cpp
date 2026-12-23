// CPU buffer plans for one paired target and MTP draft, llama.cpp b13638.
// Both contexts refer to one model. Inspect every shard before planning.
#include "directory.h"
#include "contexts.h"

using namespace sizing;

namespace {
void measure(llama_model * model, int n, ggml_type kv, int limit) {
    auto main = make(model, kv, n, limit);
    auto aux = limit ? make(model, GGML_TYPE_F16, n, limit, main.get()) : Context(nullptr, llama_free);
    Memory a(main.get()), b(aux.get());
    // On this single CPU backend both schedulers share the larger compute
    // reservation when neither needs a private buffer. Never count weights twice.
    require(!aux || b.weights == a.weights, "different model attached to draft");
    const bool shared = aux && llama_get_compute_shareable(main.get()) && llama_get_compute_shareable(aux.get());
    const uint64_t overlap = shared ? std::min(a.compute, b.compute) : 0;
    const uint64_t total = a.weights + a.state + b.state + a.compute + b.compute - overlap;
    std::cout << ggml_type_name(kv) << ',' << n << ',' << limit << ',' << llama_n_rs_seq(main.get()) << ','
              << a.weights << ',' << a.state << ',' << a.compute << ',' << b.state << ',' << b.compute
              << ',' << overlap << ',' << total << '\n';
}
} // namespace

int main(int argc, char ** argv) try {
    nextn::Directory d;
    require(nextn::inspect(argc-1, argv+1, d) && std::string(d.status()) == "embedded",
            "pass the complete model with one embedded NextN block, in shard order");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    std::cout << "kv_type,context_tokens,draft_max,rollback_rows,model_bytes,target_context_bytes,"
                 "target_compute_bytes,draft_context_bytes,draft_compute_bytes,shared_compute_bytes,total_bytes\n";
    for (bool active : {false,true}) {
        auto model = load(argv[1], active);
        require(llama_model_n_layer_nextn(model.get()) == 1, "expected one NextN block");
        const int train = llama_model_n_ctx_train(model.get());
        require(llama_model_n_layer(model.get()) == d.blocks-1 && train >= 2048, "layer/context mismatch");
        for (auto kv : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            for (int n = 2048; n <= 262144 && n <= train; n *= 2) {
                for (int limit : {0, 1, 2, 4, 8}) {
                    if ((limit > 0) != active) continue;
                    measure(model.get(), n, kv, limit);
                }
            }
        }
        std::cout.flush();
    }
    llama_backend_free();
    return std::cout ? 0 : 1;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
