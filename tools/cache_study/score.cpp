// Score the same next-token positions with each model/cache pair at the pinned llama.cpp revision.
// Writes the input token IDs once, then sampled float32 logit rows, to a private scratch file.
#include "llama.h"
#include "llama-ext.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int window = 8192;
constexpr int batch_size = 512;
constexpr int first = 1024;
constexpr int stride = 8;
constexpr int windows = 8;
constexpr bool selected(int prefix) {
    return prefix >= first && prefix < window && prefix % stride == 0;
}

static int score(const char * gguf, const std::string & kv, const char * corpus,
                 int section, const char * output) {
    static_assert(sizeof(float) == 4 && sizeof(llama_token) == 4);
    if (section < 0 || section >= windows) return 2;
    ggml_type type;
    if      (kv == "f16")  type = GGML_TYPE_F16;
    else if (kv == "q8_0") type = GGML_TYPE_Q8_0;
    else if (kv == "q4_0") type = GGML_TYPE_Q4_0;
    else return 3;
    std::ifstream input(corpus, std::ios::binary);
    if (!input) return 4;
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (text.empty() || text.size() > 2 * 1024 * 1024) return 5;

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(gguf, mp), llama_model_free);
    if (!model || llama_model_n_ctx_train(model.get()) < window) return 6;
    auto vocab = llama_model_get_vocab(model.get());
    const int size = llama_vocab_n_tokens(vocab);
    const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, false);
    if (count < windows * window || size < 2 || size > 300000) return 7;
    std::vector<llama_token> all(count);
    if (llama_tokenize(vocab, text.data(), text.size(), all.data(), count, false, false) != count) return 8;
    const int start = section * count / windows;
    const bool bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> ids;
    if (bos) ids.push_back(llama_vocab_bos(vocab));
    ids.insert(ids.end(), all.begin() + start, all.begin() + start + window - int(bos));
    if (ids.size() != window || std::any_of(ids.begin(), ids.end(), [size](int t) { return t < 0 || t >= size; })) return 9;

    auto cp = llama_context_default_params();
    cp.n_ctx = window;
    cp.n_seq_max = 1;
    cp.n_batch = batch_size;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full = false;
    cp.type_k = cp.type_v = type;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx || llama_n_ctx(ctx.get()) != window) return 10;
    llama_memory_breakdown_data total{};
    for (const auto & pair : llama_get_memory_breakdown(ctx.get())) {
        total.model   += pair.second.model;
        total.context += pair.second.context;
        total.compute += pair.second.compute;
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    std::ofstream out(output, std::ios::binary | std::ios::trunc);
    if (!out || !batch) return 11;
    out.write(reinterpret_cast<const char *>(ids.data()), window * sizeof(llama_token));
    int scored = 0;
    for (int base = 0; base < window; base += batch_size) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < batch_size; ++i) {
            const llama_pos pos = base + i;
            const int idx = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
            if (idx != i || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, selected(pos + 1))) return 12;
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return 13;
        for (int i = 0; i < batch_size; ++i) {
            if (!selected(base + i + 1)) continue;
            const auto row = llama_get_logits_ith(ctx.get(), i);
            if (!row || !std::all_of(row, row + size, [](float x) { return std::isfinite(x); })) return 14;
            out.write(reinterpret_cast<const char *>(row), size * sizeof(float));
            ++scored;
        }
        if (!out) return 15;
    }
    llama_synchronize(ctx.get());
    out.close();
    if (!out || scored != (window - first) / stride) return 16;
    std::cout << size << ' ' << count << ' ' << start << ' ' << int(bos) << ' ' << scored << ' '
              << total.model << ' ' << total.context << ' ' << total.compute << '\n';
    return 0;
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::cerr << "usage: score FILE.gguf CACHE CORPUS WINDOW_INDEX SCRATCH_FILE\n";
        return 1;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    const int status = score(argv[1], argv[2], argv[3], std::stoi(argv[4]), argv[5]);
    llama_backend_free();
    return status;
}
