// CPU context sizes for Mistral 5 Nano Preview up through its native 1M limit.
// Split discovery, weight inclusion and graph sizes all come from llama.cpp.
#include "../mtp/contexts.h"
#include <vector>

using namespace sizing;

static void measure(llama_model * target, llama_model * draft, ggml_type kv, int n, int limit) {
    auto parent = make(target, kv, n, limit);
    auto child = limit ? make(draft, GGML_TYPE_F16, n, limit, parent.get())
                       : Context(nullptr, llama_free);
    Memory a(parent.get()), b(child.get());
    bool shared = child && llama_get_compute_shareable(parent.get()) &&
                  llama_get_compute_shareable(child.get());
    const bool linked = child && llama_get_ctx_other(child.get()) == parent.get();
    const uint64_t overlap = shared ? std::min(a.compute, b.compute) : 0;
    const uint64_t extra = target == draft ? 0 : b.weights;
    require(!child || target != draft || a.weights == b.weights, "embedded weight mismatch");
    const auto total = a.weights + extra + a.state + b.state + a.compute + b.compute - overlap;
    std::cout << ggml_type_name(kv) << ',' << n << ',' << limit << ',' << llama_n_rs_seq(parent.get())
              << ',' << a.weights << ',' << a.state << ',' << a.compute << ',' << extra << ','
              << b.state << ',' << b.compute << ',' << linked << ',' << overlap << ',' << total << '\n';
}

int main(int argc, char ** argv) try {
    require(argc == 3, "usage: context TARGET.gguf off|embedded|DRAFT.gguf");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    const auto mode = std::string(argv[2]);
    const bool active = mode != "off";
    auto target = load(argv[1], active);
    char arch[64] = {};
    require(llama_model_meta_val_str(target.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
            std::string(arch) == "nemochonk", "unexpected architecture");
    require(llama_model_n_ctx_train(target.get()) == 1048576 && llama_model_n_layer(target.get()) == 40 &&
            llama_vocab_n_tokens(llama_model_get_vocab(target.get())) == 262144, "unexpected model");
    Model other(nullptr, llama_model_free);
    if (active && mode != "embedded") {
        require(llama_model_n_layer_nextn(target.get()) == 0, "use the embedded head");
        other = load(argv[2], true);
    }
    llama_model * draft = other ? other.get() : target.get();
    if (active) {
        require(llama_model_n_layer_nextn(draft) == 1, "expected one draft head");
        require(llama_model_n_embd_nextn(target.get()) == llama_model_n_embd_nextn(draft) &&
                llama_vocab_n_tokens(llama_model_get_vocab(draft)) == 262144, "mismatched draft");
    }
    std::cout << "kv_type,context_tokens,draft_max,rollback_rows,model_bytes,target_context_bytes,"
                 "target_compute_bytes,draft_model_bytes,draft_context_bytes,draft_compute_bytes,"
                 "shared_kv,shared_compute_bytes,total_bytes\n";
    for (auto kv : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int n = 2048; n <= 1048576; n *= 2) {
            for (int limit : {0, 1, 2, 4, 8}) {
                if (active == (limit > 0)) measure(target.get(), draft, kv, n, limit);
            }
        }
    }
    std::cout.flush();
    return std::cout ? 0 : 1;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
