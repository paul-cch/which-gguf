// Feed known text one token at a time on CPU. Record only selected expert IDs.
// These are CPU routes, not GPU observations. The file may reveal prompt details.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {
void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int positive(const char *text, int maximum) {
    const char *end = text + std::strlen(text);
    int value = 0;
    auto parsed = std::from_chars(text, end, value);
    require(parsed.ec == std::errc{} && parsed.ptr == end && value > 0 && value <= maximum,
            "Expected a positive integer in range");
    return value;
}

struct routes {
    std::vector<int32_t> words;
    std::vector<int> order;
    int count = 0;
    bool ok = true;

    static bool record(ggml_tensor *t, bool ask, void *user) {
        auto &self = *static_cast<routes *>(user);
        const char *name = ggml_get_name(t);
        const char prefix[] = "ffn_moe_topk-";
        if (ask) return std::strncmp(name, prefix, sizeof(prefix)-1) == 0;
        int layer = -1;
        const char *end = name + std::strlen(name);
        if (std::strncmp(name, prefix, sizeof(prefix)-1)) return self.ok = false;
        const auto parsed = std::from_chars(name + sizeof(prefix)-1, end, layer);
        if (parsed.ec != std::errc{} || parsed.ptr != end || layer < 0 || layer >= 4096 ||
            t->type != GGML_TYPE_I32 || t->ne[0] < 1 || t->ne[0] > 64 ||
            t->ne[0] != ggml_nelements(t) || t->nb[0] != sizeof(int32_t) ||
            self.words.size() + 3 + t->ne[0] > 4*1024*1024) return self.ok = false;
        int32_t ids[64];
        const int n = int(t->ne[0]);
        ggml_backend_tensor_get(t, ids, 0, sizeof(int32_t)*n);
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= 8192 || std::find(ids, ids+i, ids[i]) != ids+i)
                return self.ok = false;
        }
        self.order.push_back(layer);
        self.words.insert(self.words.end(), {layer, n, n});
        self.words.insert(self.words.end(), ids, ids+n);
        self.count++;
        return true;
    }
};

void capture(char **argv) {
    const int steps = positive(argv[3], 2048);
    const int threads = positive(argv[4], 64);
    const int32_t endian = 1;
    require(*reinterpret_cast<const unsigned char *>(&endian) == 1, "Use a little-endian host");
    std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
    const auto len = input.tellg();
    require(input && len > 0 && len <= 262144, "Use a text file of 1 to 262144 bytes");
    std::string text(size_t(len), '\0');
    input.seekg(0);
    require(bool(input.read(text.data(), len)), "Incomplete input");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(bool(model), "Model could not be opened");
    const auto *vocab = llama_model_get_vocab(model.get());
    const int total = -llama_tokenize(vocab, text.data(), len, nullptr, 0, true, false);
    require(total >= steps && total <= 524288, "Provide text with at least the requested token count");
    std::vector<llama_token> ids(total);
    require(llama_tokenize(vocab, text.data(), len, ids.data(), total, true, false) == total,
            "Unexpected tokenizer length");

    routes recorder;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_seq_max = 1;
    cp.n_ubatch = cp.n_batch = 32;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = routes::record;
    cp.cb_eval_user_data = &recorder;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    require(ctx && llama_n_ctx(ctx.get()) == cp.n_ctx && llama_n_threads(ctx.get()) == threads,
            "Check the context and thread count");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(bool(batch), "Missing batch");
    std::vector<int> layout;
    for (llama_pos pos = 0; pos < steps; ++pos) {
        recorder.order.clear();
        llama_batch_ext_clear(batch.get());
        const int idx = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
        require(idx == 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                llama_batch_ext_set_output_logits(batch.get(), idx, true), "Cannot construct a batch");
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Decode failed");
        const float *logits = llama_get_logits_ith(ctx.get(), 0);
        require(logits && std::isfinite(logits[0]) && recorder.ok, "Invalid expert selection or logits");
        if (!pos) layout = recorder.order;
        require(!layout.empty() && layout == recorder.order, "Expected the same MoE layers for each token");
    }
    require(recorder.count == int(layout.size())*steps, "Missing lookups");
    std::unique_ptr<FILE, decltype(&fclose)> output(std::fopen(argv[5], "wbx"), fclose);
    require(bool(output), "Use a new private output file");
    require(std::fwrite(recorder.words.data(), sizeof(int32_t), recorder.words.size(), output.get())
                == recorder.words.size() && std::fclose(output.release()) == 0, "Output incomplete");
    std::cout << "steps=" << steps << " layers=" << layout.size() << " records=" << recorder.count << "\n";
}
}

int main(int argc, char **argv) try {
    umask(0077);
    require(argc == 6, "usage: capture MODEL.gguf INPUT.txt STEPS THREADS OUTPUT.records");
    const char *path = std::getenv("GGML_BACKEND_PATH");
    require(path && *path && ggml_backend_load(path), "Set GGML_BACKEND_PATH to a trusted CPU backend");
    llama_backend_init();
    capture(argv);
    llama_backend_free();
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
