// Short greedy checks with a common prompt prefix on llama.cpp b13638.
// Provide one tokenized prompt per line on stdin. Keep generated IDs private.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void evaluate(const char * path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    require(bool(model), "Cannot load GGUF");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int width = llama_vocab_n_tokens(vocab);
    std::vector<std::vector<llama_token>> prompts;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream input(line);
        auto & prompt = prompts.emplace_back();
        for (int id; input >> id;) {
            require(id >= 0 && id < width, "Invalid token");
            prompt.push_back(id);
        }
        require(input.eof() && prompt.size() > 1 && prompt.size() <= 220, "Unexpected prompt");
    }
    const int count = int(prompts.size());
    require(count >= 1 && count <= 8, "Supply one to eight prompts");
    int prefix = int(prompts[0].size()) - 1;
    for (const auto & tokens : prompts) {
        int n = 0;
        while (n < prefix && n+1 < int(tokens.size()) && tokens[n] == prompts[0][n]) ++n;
        prefix = n;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.kv_unified = true;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_seq_max = count;
    cp.n_outputs_max = count;
    cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    auto * c = ctx.get();
    require(c && llama_n_ctx(c) == cp.n_ctx && llama_n_seq_max(c) == cp.n_seq_max &&
            llama_n_batch(c) == cp.n_batch && llama_n_ubatch(c) == cp.n_ubatch, "Unexpected context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(c), llama_batch_ext_free);
    require(bool(batch), "Missing batch");
    auto * b = batch.get();
    auto add = [b,count](int seq, llama_pos pos, llama_token id, bool shared, bool output) {
        const int i = llama_batch_ext_add_token(b, seq, id);
        require(i >= 0, "Batch too large");
        if (shared) {
            for (int j = 1; j < count; ++j) require(llama_batch_ext_add_seq(b, i, j), "Cannot share token");
        }
        require(llama_batch_ext_set_pos(b, i, &pos) &&
                llama_batch_ext_set_output_logits(b, i, output), "Batch construction failed");
        return i;
    };

    std::vector<int> last(count, -1), active(count, 1);
    std::vector<llama_token> proposed(count, LLAMA_TOKEN_NULL);
    for (int pos = 0; pos < prefix; ++pos) add(0, pos, prompts[0][pos], true, false);
    for (int s = 0; s < count; ++s) {
        const int n = int(prompts[s].size());
        for (int pos = prefix; pos < n; ++pos) last[s] = add(s, pos, prompts[s][pos], false, pos+1 == n);
    }
    std::cerr << "Shared " << prefix << " tokens across " << count << " sequences.\n";
    for (int step = 0; step < 16; ++step) {
        require(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b) == 0, "Decode failed");
        int remaining = 0;
        for (int s = 0; s < count; ++s) {
            if (!active[s]) continue;
            const auto * row = llama_get_logits_ith(c, last[s]);
            require(row && std::all_of(row, row+width, [](float x) { return std::isfinite(x); }), "Invalid logits");
            const int id = int(std::max_element(row, row+width) - row);
            active[s] = !llama_vocab_is_eog(vocab, id);
            proposed[s] = id;
            std::cout << s << " " << step << " " << id << " " << (1-active[s]) << "\n";
            remaining += active[s];
        }
        std::cout.flush();
        std::cerr << "Pass " << step+1 << " finished, " << remaining << " still active.\n";
        if (!remaining) break;
        llama_batch_ext_clear(b);
        for (int s = 0; s < count; ++s) {
            if (active[s]) last[s] = add(s, int(prompts[s].size()) + step, proposed[s], false, true);
        }
    }
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 2, "usage: puli-batch MODEL.gguf");
    std::cerr << "Based on Loyal Puli 1.5 by Loyal (https://loyal.ai). "
                 "Converted to mixed Q4_K_M GGUF by Which GGUF?\n";
    const char * path = std::getenv("GGML_BACKEND_PATH");
    require(path && *path && ggml_backend_load(path), "Set GGML_BACKEND_PATH to the pinned CPU backend");
    llama_backend_init();
    evaluate(argv[1]);
    llama_backend_free();
    return 0;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
