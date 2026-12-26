// Build against the pinned llama.cpp revision in build-planner.sh.
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"
#include "mtp/directory.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#ifndef __EMSCRIPTEN__
#include <charconv>
#endif

// The official GGUF reader calls this in file order. Keep only the prefix
// through the tensor directory. A short HTTP response must fail closed.
struct Prefix {
    static constexpr size_t limit = 32 * 1024 * 1024;
    std::vector<unsigned char> data;
    static size_t read(void * user, void * out, uint64_t offset, size_t count) {
        auto & bytes = static_cast<Prefix *>(user)->data;
        if (offset != bytes.size() || count > limit - bytes.size()) return 0;
        bytes.resize(offset + count);
        size_t n = std::fread(bytes.data() + offset, 1, count, stdin);
        std::memcpy(out, bytes.data() + offset, n);
        return n;
    }
};

static int header(uint64_t file_bytes) {
    Prefix prefix;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_callback(Prefix::read, &prefix, 65536,
            std::min<uint64_t>(Prefix::limit, file_bytes), {true, nullptr}), gguf_free);
    if (!gguf) return 2;
    const auto offset = gguf_get_data_offset(gguf.get());
    const auto n = gguf_get_n_tensors(gguf.get());
    if (offset < prefix.data.size() || offset > Prefix::limit || offset > file_bytes) return 3;
    // The parser seeks over alignment padding. Reconstruct it with zeros.
    prefix.data.resize(offset, 0);
    // Some releases store the vocabulary and model metadata in a separate
    // first shard. They have no tensor section and no alignment requirement.
    if (n == 0) {
        if (file_bytes - offset >= gguf_get_alignment(gguf.get())) return 3;
        return std::fwrite(prefix.data.data(), 1, offset, stdout) == offset ? 0 : 5;
    }
    const auto last = gguf_get_tensor_offset(gguf.get(), n-1);
    const auto size = gguf_get_tensor_size(gguf.get(), n-1);
    if (last > file_bytes - offset || size > file_bytes - offset - last ||
        file_bytes - offset - last - size >= gguf_get_alignment(gguf.get())) return 4;
    return std::fwrite(prefix.data.data(), 1, offset, stdout) == offset ? 0 : 5;
}

static int plan(const char * path, int load_ctx = 0, const std::string & load_cache = "",
                uint32_t ubatch = 128, bool mixed = false,
                const std::vector<int> & lengths = {}, bool chat = false, const char * table = nullptr) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.no_alloc = load_ctx == 0;
    if (mp.no_alloc) mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    // Match common_model_load for a numbered backbone and an external --ple file.
    const char * paths[] = {path, table};
    llama_model * model = table ? llama_model_load_from_splits(paths, 2, mp)
                                : llama_model_load_from_file(path, mp);
    if (!model) return 6;
    char arch[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 1) return 7;
    const auto limit = llama_model_n_ctx_train(model);
    std::cout << arch << ' ' << limit << ' ' << llama_model_n_params(model) << ' '
              << llama_model_n_layer(model) << ' ' << llama_model_lazy_size(model) << '\n';
    // Keep the original three rows by default. Some architectures share
    // storage between K and V and reject asymmetric types at context creation.
    constexpr ggml_type formats[] = {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0};
    std::vector<std::pair<ggml_type, ggml_type>> pairs;
    for (auto k : formats) pairs.emplace_back(k, k);
    if (mixed || load_cache.find(':') != std::string::npos) {
        for (auto k : formats) {
            for (auto v : formats) {
                if (k != v) pairs.emplace_back(k, v);
            }
        }
    }
    // The Nanbeige 4.3 GGUF card lists two more trained cache targets.
    // Keep the fixed benchmark grid and the three-format catalog unchanged.
    if ((mixed && lengths.empty() && std::string(arch) == "nanbeige") ||
        load_cache == "q5_1" || load_cache == "q8_0:q5_1") {
        pairs.emplace_back(GGML_TYPE_Q5_1, GGML_TYPE_Q5_1);
        pairs.emplace_back(GGML_TYPE_Q8_0, GGML_TYPE_Q5_1);
    }
#ifndef __EMSCRIPTEN__
    const std::vector<int> defaults{2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144};
    bool reported = false;
#endif
    for (const auto & [k, v] : pairs) {
        std::string label = ggml_type_name(k);
        if (k != v) label += std::string(":") + ggml_type_name(v);
#ifdef __EMSCRIPTEN__
        for (int n = 2048; n <= 262144 && n <= limit; n *= 2) {
#else
        // Explicit sizes are native-only. The browser inspector retains its
        // small, fixed workload when it opens an arbitrary local header.
        for (int n : lengths.empty() ? defaults : lengths) {
            if (n > limit) break;
#endif
            if (load_ctx && (n != load_ctx || load_cache != label)) continue;
            auto cp = llama_context_default_params();
            cp.n_ctx = n;
            cp.n_seq_max = 1;
            cp.n_batch = std::max(512u, ubatch);
#ifndef __EMSCRIPTEN__
            // Text-only llama-cli, one slot and no speculative draft.
            if (chat) cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
#endif
            cp.n_ubatch = ubatch;
            cp.n_threads = cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.swa_full = false;
            cp.type_k = k;
            cp.type_v = v;
            llama_context * ctx = llama_init_from_model(model, cp);
            if (!ctx) continue;
            llama_memory_breakdown_data total{};
            size_t repack = 0;
            for (const auto & [buffer, bytes] : llama_get_memory_breakdown(ctx)) {
                total.model += bytes.model;
                if (std::string(ggml_backend_buft_name(buffer)) == "CPU_REPACK") repack += bytes.model;
                total.context += bytes.context;
                total.compute += bytes.compute;
            }
            if (llama_n_ctx(ctx) == uint32_t(n) && total.model && total.compute &&
                    (ubatch == 128 || llama_n_ubatch(ctx) == ubatch)) {
                std::cout << label << ' ' << n << ' ' << total.model << ' '
                          << total.context << ' ' << total.compute << ' ' << repack << '\n';
#ifndef __EMSCRIPTEN__
                reported = true;
#endif
            }
            llama_free(ctx);
        }
    }
    llama_model_free(model);
    llama_backend_free();
#ifndef __EMSCRIPTEN__
    if (load_ctx && !reported) return 8;
#endif
    return 0;
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    if (argc == 3 && std::string(argv[1]) == "--header") return header(std::stoull(argv[2]));
#ifdef __EMSCRIPTEN__
    if (argc == 5 && std::string(argv[1]) == "--load") return plan(argv[2], std::stoi(argv[3]), argv[4]);
#endif
    if (argc >= 3 && argc <= 34 && (std::string(argv[1]) == "--inspect" ||
                                   std::string(argv[1]) == "--inspect-kv")) {
        nextn::Directory report;
        if (nextn::inspect(argc-2, argv+2, report)) {
            report.print(std::cout);
            std::cout.flush();
            if (std::string(report.status()) == "draft") return 9;
        }
        return plan(argv[2], 0, "", 128, std::string(argv[1]) == "--inspect-kv");
    }
#ifndef __EMSCRIPTEN__
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc == 4 && mode == "--ple") return plan(argv[2], 0, "", 128, false, {}, false, argv[3]);
    const bool load = mode == "--load" || mode == "--chat-load";
    const bool chat = mode == "--chat-load" || mode == "--chat-contexts" || mode == "--chat-contexts-kv";
    const bool mixed = mode == "--contexts-kv" || mode == "--chat-contexts-kv";
    if ((argc == 5 && load) || (argc == 4 && (mixed || mode == "--contexts" || mode == "--chat-contexts"))) {
        std::vector<int> sizes;
        const char * begin = argv[load ? 3 : 2];
        const char * end = begin + std::strlen(begin);
        for (;;) {
            int n = 0;
            const auto part = std::from_chars(begin, end, n);
            if (part.ec != std::errc{} || n < 2048 || n > 262144 || n % 256 ||
                    (!sizes.empty() && sizes.back() >= n)) return 2;
            sizes.push_back(n);
            if (part.ptr == end) break;
            if (load || *part.ptr != ',') return 2;
            begin = part.ptr + 1;
        }
        if (load) return plan(argv[2], sizes.front(), argv[4], 128, false, sizes, chat);
        return plan(argv[3], 0, "", 128, mixed, sizes, chat);
    }
    if (argc == 4 && std::string(argv[1]) == "--ubatch") {
        std::string value(argv[2]);
        if (value != "512" && value != "1024" && value != "2048") return 2;
        return plan(argv[3], 0, "", std::stoi(value));
    }
#endif
    if (argc == 2) return plan(argv[1]);
    std::cerr << "usage: planner FILE.gguf | planner (--inspect|--inspect-kv) FIRST.gguf [PART.gguf ...] | "
#ifndef __EMSCRIPTEN__
                 "planner --ple FIRST.gguf TABLE.gguf | planner --ubatch SIZE FILE.gguf | "
                 "planner --[chat-]contexts[-kv] N[,N...] FILE.gguf | "
                 "planner --chat-load FILE.gguf CONTEXT CACHE | "
#endif
                 "planner --load FILE.gguf CONTEXT CACHE | planner --header FILE_BYTES < prefix > header\n";
    return 1;
}
