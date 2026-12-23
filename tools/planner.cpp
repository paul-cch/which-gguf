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
#include <vector>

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
                uint32_t ubatch = 128) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.no_alloc = load_ctx == 0;
    if (mp.no_alloc) mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) return 6;
    char arch[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 1) return 7;
    const auto limit = llama_model_n_ctx_train(model);
    std::cout << arch << ' ' << limit << ' ' << llama_model_n_params(model) << ' '
              << llama_model_n_layer(model) << ' ' << llama_model_lazy_size(model) << '\n';
    for (auto cache : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int n = 2048; n <= 262144 && n <= limit; n *= 2) {
            if (load_ctx && (n != load_ctx || load_cache != ggml_type_name(cache))) continue;
            auto cp = llama_context_default_params();
            cp.n_ctx = n;
            cp.n_seq_max = 1;
            cp.n_batch = std::max(512u, ubatch);
            cp.n_ubatch = ubatch;
            cp.n_threads = cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.swa_full = false;
            cp.type_k = cp.type_v = cache;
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
                std::cout << ggml_type_name(cache) << ' ' << n << ' ' << total.model << ' '
                          << total.context << ' ' << total.compute << ' ' << repack << '\n';
            }
            llama_free(ctx);
        }
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    if (argc == 3 && std::string(argv[1]) == "--header") return header(std::stoull(argv[2]));
    if (argc == 5 && std::string(argv[1]) == "--load") return plan(argv[2], std::stoi(argv[3]), argv[4]);
    if (argc >= 3 && argc <= 34 && std::string(argv[1]) == "--inspect") {
        nextn::Directory report;
        if (nextn::inspect(argc-2, argv+2, report)) {
            report.print(std::cout);
            std::cout.flush();
            if (std::string(report.status()) == "draft") return 9;
        }
        return plan(argv[2]);
    }
#ifndef __EMSCRIPTEN__
    if (argc == 4 && std::string(argv[1]) == "--ubatch") {
        std::string value(argv[2]);
        if (value != "512" && value != "1024" && value != "2048") return 2;
        return plan(argv[3], 0, "", std::stoi(value));
    }
#endif
    if (argc == 2) return plan(argv[1]);
    std::cerr << "usage: planner FILE.gguf | planner --inspect FIRST.gguf [PART.gguf ...] | "
#ifndef __EMSCRIPTEN__
                 "planner --ubatch SIZE FILE.gguf | "
#endif
                 "planner --load FILE.gguf CONTEXT CACHE | planner --header FILE_BYTES < prefix > header\n";
    return 1;
}
