// Compare the scalar and AVX2 builds on the same local Neutrino-2 file.
// Emits timings, sampled token IDs and one logit vector per step to a pipe.
// Inputs follow llama.cpp v1.1.1 examples/simple/simple.cpp (MIT).
// Powered by Neutrino, Fermion Research.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <memory>
#include <vector>

using Clock = std::chrono::steady_clock;

namespace {
[[noreturn]] void fail(const char * text) {
    std::fprintf(stderr, "%s\n", text);
    std::exit(1);
}

void silent(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

template<class T> void send(const T * data, size_t count) {
    if (std::fwrite(data, sizeof(T), count, stdout) != count) fail("short pipe write");
}
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fputs("Usage: profile MODEL THREADS PROMPTS | ...\n", stderr);
        return 2;
    }
    const int threads = std::atoi(argv[2]);
    std::ifstream input(argv[3]);
    if (threads < 1 || threads > 128 || !input) fail("check prompts or threads");
    std::fprintf(stderr, "Powered by Neutrino, Fermion Research\n");
    llama_log_set(silent, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) fail("model load failed");
    auto * vocab = llama_model_get_vocab(model.get());
    const int size = llama_vocab_n_tokens(vocab);
    if (size != 200058) fail("unexpected vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_seq_max = 1;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) fail("context creation failed");
    auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) fail("batch allocation failed");
    int count;
    if (!(input >> count) || count < 1 || count > 32) fail("invalid number of cases");
    for (int test = 0; test < count; ++test) {
        int n, cap;
        if (!(input >> n >> cap) || n < 1 || n > 512 || cap < 1 || cap > 128) fail("invalid case");
        std::vector<llama_token> ids(n);
        for (auto & id : ids) if (!(input >> id) || id < 0 || id >= size) fail("invalid token");
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        int pos = 0;
        for (int step = 0; step < cap; ++step) {
            llama_batch_ext_clear(batch.get());
            for (auto id : ids) {
                const int idx = llama_batch_ext_add_token(batch.get(), 0, id);
                if (idx < 0) fail("batch append");
                const llama_pos i = pos++;
                llama_batch_ext_set_pos(batch.get(), idx, &i);
            }
            llama_batch_ext_set_output_logits(batch.get(), int(ids.size()) - 1, true);
            const auto before = Clock::now();
            const auto start = std::clock();
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) fail("decode failure");
            const auto * y = llama_get_logits_ith(ctx.get(), -1);
            if (!y) fail("missing logits");
            const double times[] = {std::chrono::duration<double>(Clock::now()-before).count(),
                                    double(std::clock()-start)/CLOCKS_PER_SEC};
            const llama_token token = llama_token(std::max_element(y,y+size) - y);
            const bool stop = llama_vocab_is_eog(vocab, token);
            const int32_t info[] = {test,step,int32_t(ids.size()),size,token,stop ? 1 : 0};
            send(info, 6);
            send(times, 2);
            send(y, size);
            if (std::fflush(stdout) != 0) fail("pipe closed");
            if (stop) break;
            ids.assign(1, token);
        }
    }
    int leftover;
    if (input >> leftover || !input.eof()) fail("unexpected input");
    batch.reset();
    ctx.reset();
    model.reset();
    llama_backend_free();
}
