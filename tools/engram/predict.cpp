// Compare the original and swapped PLE tables with one unchanged Qwen4 backbone.
// User-supplied weights, text, tokens and logits stay in the local working directory.
#include "ggml-backend.h"
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int sections = 16;
constexpr int length = 512;
constexpr int first = 256;
#ifndef GGUF_PREDICT_PARAMETERS
#define GGUF_PREDICT_PARAMETERS 56376690560ULL
#endif
constexpr uint64_t parameters = GGUF_PREDICT_PARAMETERS;
using clock_type = std::chrono::steady_clock;

void check(bool valid, const char * message) {
    if (!valid) throw std::runtime_error(message);
}

void examine(const char * backbone, const char * extra, uint64_t table_bytes,
             const char * corpus, const char * dest) {
    static_assert(sizeof(float) == 4 && sizeof(llama_token) == 4);
    const bool planning = !corpus;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    mp.no_alloc = planning;
    if (planning) mp.load_mode = LLAMA_LOAD_MODE_NONE;
    const char * paths[] = {backbone, extra};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        std::string(extra) == "-" ? llama_model_load_from_file(backbone, mp)
                                  : llama_model_load_from_splits(paths, 2, mp), llama_model_free);
    check(model != nullptr, "Model load failed");
    check(llama_model_n_params(model.get()) == parameters, "Unexpected parameter count");
    const auto lazy = llama_model_lazy_size(model.get());
    check(lazy == table_bytes, "Expected table is not the active lazy tensor");
    auto vocab = llama_model_get_vocab(model.get());
    const int size = llama_vocab_n_tokens(vocab);
    check(size > 0 && size <= 300000, "Unexpected vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_seq_max = 1;
    cp.n_batch = length;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    const bool bos = llama_vocab_get_add_bos(vocab);

    std::vector<llama_token> all;
    std::ofstream out;
    if (!planning) {
        std::ifstream input(corpus, std::ios::binary);
        check(bool(input), "Cannot read corpus");
        const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        check(!text.empty() && text.size() < 2 * 1024 * 1024, "Unexpected corpus");
        const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, false);
        check(count >= sections * length, "Insufficient text");
        all.resize(count);
        check(llama_tokenize(vocab, text.data(), text.size(), all.data(), count, false, false) == count,
              "Token count changed");
        out.open(dest, std::ios::binary | std::ios::trunc);
        check(bool(out), "Cannot write comparison");
    }
    std::cout << lazy << ' ' << size << ' ' << all.size() << ' ' << int(bos) << std::endl;
    for (int section = 0; section < sections; ++section) {
        // Fresh context for each section, retaining only the read-only model.
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        check(ctx && llama_n_ctx(ctx.get()) == cp.n_ctx && llama_n_ubatch(ctx.get()) == cp.n_ubatch,
              "Unexpected context or microbatch");
        if (planning) return;
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        check(bool(batch), "No input batch");
        const size_t start = all.size() * section / sections;
        std::vector<llama_token> ids;
        if (bos) ids.push_back(llama_vocab_bos(vocab));
        ids.insert(ids.end(), all.begin() + start, all.begin() + start + length - int(bos));
        check(ids.size() == length, "Invalid section");
        for (llama_pos pos = 0; pos < length; ++pos) {
            check(ids[pos] >= 0 && ids[pos] < size, "Invalid token");
            const int i = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
            check(i == pos && llama_batch_ext_set_pos(batch.get(), i, &pos) &&
                llama_batch_ext_set_output_logits(batch.get(), i, pos + 1 >= first && pos + 1 < length),
                "Input batch failed");
        }
        const auto began = clock_type::now();
        check(!llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()), "Decode failed");
        llama_synchronize(ctx.get());
        const double seconds = std::chrono::duration<double>(clock_type::now() - began).count();
        out.write(reinterpret_cast<const char *>(ids.data()), length * sizeof(llama_token));
        for (int prefix = first; prefix < length; ++prefix) {
            const auto row = llama_get_logits_ith(ctx.get(), prefix - 1);
            check(row && std::all_of(row, row + size, [](float x) { return std::isfinite(x); }),
                  "Non-finite or missing logits");
            out.write(reinterpret_cast<const char *>(row), size * sizeof(float));
        }
        out.flush();
        check(bool(out), "Scratch write failed");
        std::cout << section << ' ' << start << ' ' << seconds << std::endl;
    }
    out.close();
    check(bool(out), "Scratch close failed");
}
} // namespace

int main(int argc, char ** argv) try {
    if (argc != 4 && argc != 6) {
        std::cerr << "usage: predict FIRST.gguf PLE.gguf|- TABLE_BYTES [CORPUS PRIVATE_OUTPUT]\n";
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    check(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend unavailable");
    examine(argv[1], argv[2], std::stoull(argv[3]), argc == 6 ? argv[4] : nullptr,
            argc == 6 ? argv[5] : nullptr);
    llama_backend_free();
    return 0;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
