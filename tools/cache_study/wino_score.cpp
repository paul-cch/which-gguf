// Score the same ending after two independent prefixes. llama.cpp b13638.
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
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {
constexpr int batch_size = 128;
using tokens = std::vector<llama_token>;

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int integer(const char * input, int limit) {
    int value = 0;
    const auto * end = input + std::strlen(input);
    const auto parsed = std::from_chars(input, end, value);
    require(parsed.ec == std::errc{} && parsed.ptr == end && value > 0 && value <= limit,
            "Expected a positive integer in range");
    return value;
}

ggml_type format(const std::string & name) {
    if (name == "f16")  return GGML_TYPE_F16;
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("Choose f16, q8_0 or q4_0");
}

tokens encode(const llama_vocab * vocab, const std::string & text) {
    require(!text.empty() && text.size() < 65536, "Missing or long input");
    const int n = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, false);
    require(n < 0 && -n <= batch_size + 1, "Use up to 129 tokens per option");
    tokens result(-n);
    require(llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), true, false) == -n,
            "Unexpected tokenizer length");
    return result;
}

struct option {
    int row;
    int side;
    int start;
    tokens full;
    int length() const { return int(full.size()) - 1; } // no decode for the final target
};

std::vector<option> read_options(const char * path, const llama_vocab * vocab) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto bytes = input.tellg();
    require(input && bytes > 0 && bytes < (4 << 20), "Supply a TSV smaller than 4 MiB");
    input.seekg(0);
    std::vector<option> result;
    std::string line;
    int row = 0;
    while (std::getline(input, line)) {
        const auto first = line.find('\t');
        const auto second = line.rfind('\t');
        require(first != second && line.find('\t', first + 1) == second &&
                line.find('\r') == std::string::npos && line.find('\0') == std::string::npos,
                "Expected two prefixes and a common suffix");
        const std::string prefixes[] = {line.substr(0, first), line.substr(first + 1, second - first - 1)};
        const auto suffix = line.substr(second + 1);
        require(!suffix.empty() && prefixes[0] != prefixes[1] && row < 10000, "Invalid item");
        tokens targets;
        for (int j = 0; j < 2; ++j) {
            const auto context = encode(vocab, prefixes[j]);
            auto all = encode(vocab, prefixes[j] + " " + suffix);
            require(all.size() > context.size() && std::equal(context.begin(), context.end(), all.begin()),
                    "Tokenization changed at the boundary");
            const tokens tail(all.begin() + context.size(), all.end());
            if (!j) targets = tail;
            require(tail == targets, "Candidate targets differ");
            result.push_back({row, j + 1, int(context.size()), std::move(all)});
        }
        ++row;
    }
    require(input.eof() && row, "Input read failed");
    return result;
}

double loss(const float * logits, int width, llama_token next) {
    require(logits && next >= 0 && next < width, "Invalid score row");
    const double peak = *std::max_element(logits, logits + width);
    double norm = 0;
    for (int j = 0; j < width; ++j) norm += std::exp(double(logits[j]) - peak);
    const double nll = std::log(norm) + (peak - logits[next]);
    require(std::isfinite(nll) && nll >= 0, "Invalid log probability");
    return nll;
}

void score(char ** argv) {
    const auto cache = format(argv[3]);
    const int threads = integer(argv[4], 256);
    const int lanes = integer(argv[5], 16);
    const bool inspect = std::string(argv[6]) == "--inspect";
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.vocab_only = mp.no_alloc = inspect;
    mp.load_mode = inspect ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(bool(model), "Cannot load model");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int width = llama_vocab_n_tokens(vocab);
    require(width > 1 && !llama_vocab_get_add_eos(vocab), "Unsupported vocabulary");
    const auto options = read_options(argv[2], vocab);

    // Pack equal lengths without padding or shared prefixes. Each sequence starts at position zero.
    std::map<int, std::vector<const option *>> groups;
    int decode = 0, targets = 0;
    for (const auto & item : options) {
        groups[item.length()].push_back(&item);
        decode += item.length();
        targets += item.length() - item.start + 1;
    }
    std::printf("items=%zu vocabulary=%d decode=%d targets=%d longest=%d\n",
                options.size()/2, width, decode, targets, groups.rbegin()->first + 1);
    std::fflush(stdout);
    if (inspect) return;

    auto cp = llama_context_default_params();
    cp.n_ctx = 256 * lanes;
    cp.n_seq_max = lanes;
    cp.n_batch = cp.n_ubatch = cp.n_outputs_max = cp.n_outputs_max_per_seq = batch_size;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = cache;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    auto * c = ctx.get();
    require(c && llama_n_ctx(c) == cp.n_ctx && llama_n_ctx_seq(c) == 256 &&
            llama_n_seq_max(c) == cp.n_seq_max && llama_n_batch(c) == cp.n_batch &&
            llama_n_ubatch(c) == cp.n_ubatch && llama_n_threads(c) == threads &&
            llama_n_threads_batch(c) == threads, "Unexpected context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(c), llama_batch_ext_free);
    require(bool(batch), "Missing batch");
    std::unique_ptr<FILE, decltype(&fclose)> output(std::fopen(argv[6], "wx"), fclose);
    require(bool(output), "Use a new private score file");
    auto * out = output.get();
    require(std::fprintf(out, "item\tchoice\tprefix\ttargets\tnll\n") > 0, "Output error");
    int seen = 0, scored = 0, batches = 0;
    for (const auto & [n, rows] : groups) {
        const int cap = std::min(lanes, batch_size / n);
        for (int first = 0; first < int(rows.size()); first += cap) {
            const int count = std::min(cap, int(rows.size()) - first);
            llama_memory_clear(llama_get_memory(c), true);
            llama_batch_ext_clear(batch.get());
            for (int seq = 0; seq < count; ++seq) {
                const auto & item = *rows[first + seq];
                for (llama_pos pos = 0; pos < n; ++pos) {
                    const int idx = llama_batch_ext_add_token(batch.get(), seq, item.full[pos]);
                    require(idx == seq*n + pos && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                            llama_batch_ext_set_output_logits(batch.get(), idx, pos + 1 >= item.start),
                            "Batch construction failed");
                }
            }
            require(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Decode failed");
            ++batches;
            seen += count * n;
            for (int seq = 0; seq < count; ++seq) {
                const auto & item = *rows[first + seq];
                double sum = 0;
                for (int pos = item.start; pos <= n; ++pos) {
                    sum += loss(llama_get_logits_ith(c, seq*n + pos - 1), width, item.full[pos]);
                    ++scored;
                }
                require(std::fprintf(out,"%d\t%d\t%d\t%d\t%.17g\n",
                        item.row, item.side, item.start, n - item.start + 1, sum) > 0, "Write error");
            }
            require(std::fflush(out) == 0, "Flush error");
        }
    }
    require(seen == decode && scored == targets && std::fclose(output.release()) == 0, "Incomplete output");
    std::printf("done batches=%d decoded=%d scored=%d\n", batches, seen, scored);
}
} // namespace

int main(int argc, char ** argv) try {
    umask(0077);
    require(argc == 7, "usage: wino-score MODEL INPUT.tsv CACHE THREADS SEQUENCES (SCORES.tsv | --inspect)");
    const char * path = std::getenv("GGML_BACKEND_PATH");
    require(path && *path && ggml_backend_load(path), "Set GGML_BACKEND_PATH to the pinned CPU backend");
    llama_backend_init();
    score(argv);
    llama_backend_free();
    return 0;
} catch (const std::exception & exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}
