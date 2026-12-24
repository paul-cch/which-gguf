// Score identical suffixes with different amounts of preceding text.
// Linux CPU, llama.cpp b13638. The output contains token IDs. Keep it private.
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
constexpr int batch_size = 512;

void require(bool ok, const char * error) {
    if (!ok) throw std::runtime_error(error);
}

int integer(const char * input, int min, int max) {
    int value = 0;
    const auto * end = input + std::strlen(input);
    const auto result = std::from_chars(input, end, value);
    require(result.ec == std::errc{} && result.ptr == end && value >= min && value <= max,
            "Expected an integer within range");
    return value;
}

ggml_type format(const std::string & name) {
    if (name == "f16")  return GGML_TYPE_F16;
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("Choose f16, q8_0 or q4_0");
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const char * path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto n = input.tellg();
    require(input && n > 0 && n <= (64 << 20), "Supply a text file of at most 64 MiB");
    std::string text(size_t(n), ' ');
    input.seekg(0);
    require(bool(input.read(text.data(), n)), "Cannot read corpus");
    const int size = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, false);
    require(size < 0 && size >= -(128 << 20), "Tokenizer failed");
    std::vector<llama_token> tokens(-size);
    require(llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false) == -size,
            "Tokenizer count changed");
    return tokens;
}

void evaluate(char ** argv) {
    const auto k = format(argv[3]), v = format(argv[4]);
    const int n = integer(argv[5], 2048, 262144);
    const int span = integer(argv[6], n, 262144);
    const int passages = integer(argv[7], 1, 256);
    const int threads = integer(argv[8], 1, 256);
    const int tail = integer(argv[9], 2, n - 1);
    const int repack = integer(argv[10], 0, 1);
    require(n % 256 == 0, "Use a context aligned to 256 tokens");

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = repack != 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(bool(model), "Cannot load GGUF");
    require(n <= llama_model_n_ctx_train(model.get()), "Context exceeds declared model limit");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int width = llama_vocab_n_tokens(vocab);
    require(width > 1 && !llama_vocab_get_add_eos(vocab), "Unsupported vocabulary");
    const auto tokens = tokenize(vocab, argv[2]);
    require(tokens.size() >= size_t(span) * passages, "Corpus too short for the requested windows");
    auto cp = llama_context_default_params();
    cp.n_ctx = n;
    cp.n_seq_max = 1;
    cp.n_batch = batch_size;
    cp.n_ubatch = 128;
    cp.n_outputs_max = batch_size;
    cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = k;
    cp.type_v = v;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    auto * c = ctx.get();
    require(c && llama_n_ctx(c) == cp.n_ctx && llama_n_seq_max(c) == 1 &&
            llama_n_batch(c) == cp.n_batch && llama_n_ubatch(c) == cp.n_ubatch &&
            llama_n_threads(c) == threads && llama_n_threads_batch(c) == threads, "Unexpected context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(c), llama_batch_ext_free);
    require(bool(batch), "Missing batch");
    std::unique_ptr<FILE, decltype(&fclose)> output(std::fopen(argv[11], "wx"), fclose);
    require(bool(output), "Choose a new private output file");
    auto * out = output.get();
    require(std::fprintf(out, "passage\tposition\ttarget\tpredicted\tnll\n") > 0, "Output error");
    int count = 0;
    double sum = 0;
    for (int passage = 1; passage <= passages; ++passage) {
        const int start = passage * span - n;
        llama_memory_clear(llama_get_memory(c), true);
        for (int offset = 0; offset < n; offset += batch_size) {
            const int size = std::min(n - offset, batch_size);
            llama_batch_ext_clear(batch.get());
            for (int i = 0; i < size; ++i) {
                llama_pos pos = offset + i;
                const auto id = pos == 0 && llama_vocab_get_add_bos(vocab)
                    ? llama_vocab_bos(vocab) : tokens[start + pos];
                const int item = llama_batch_ext_add_token(batch.get(), 0, id);
                // Request the last row too, as in the stock evaluator. It has no target.
                require(item == i && llama_batch_ext_set_pos(batch.get(), i, &pos) &&
                        llama_batch_ext_set_output_logits(batch.get(), i, pos >= n - tail),
                        "Batch construction failed");
            }
            require(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Decode failed");
            const int first = std::max(n - tail - offset, 0);
            for (int i = first; i < size && offset + i + 1 < n; ++i) {
                const int pos = start + offset + i + 1;
                const auto target = tokens[pos];
                const float * row = llama_get_logits_ith(c, i);
                require(row && target >= 0 && target < width, "Invalid prediction");
                const int best = int(std::max_element(row, row + width) - row);
                const float peak = row[best];
                double norm = 0;
                for (int j = 0; j < width; ++j) norm += std::exp(row[j] - peak);
                const double loss = std::log(norm) - (row[target] - peak);
                require(std::isfinite(loss) && loss >= 0, "Invalid loss");
                require(std::fprintf(out, "%d\t%d\t%d\t%d\t%.17g\n", passage, pos, target, best, loss) > 0,
                        "Cannot record prediction");
                sum += loss;
                count++;
            }
        }
        require(count == passage * (tail - 1) && std::fflush(out) == 0, "Incomplete passage");
        std::printf("passage=%d predictions=%d cumulative_ppl=%.8f\n", passage, count, std::exp(sum / count));
        std::fflush(stdout);
    }
    require(std::fclose(output.release()) == 0, "Unable to close output");
}
} // namespace

int main(int argc, char ** argv) try {
    umask(0077);
    require(argc == 12, "usage: kv-suffix MODEL TEXT KEY VALUE CTX SPAN PASSAGES THREADS TAIL REPACK OUTPUT.tsv");
    const char * path = std::getenv("GGML_BACKEND_PATH");
    require(path && *path && ggml_backend_load(path), "Set GGML_BACKEND_PATH to the pinned CPU backend");
    llama_backend_init();
    evaluate(argv);
    llama_backend_free();
    return 0;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
