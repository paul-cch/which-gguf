// Read the buffer plan for a single Vulkan device. Requires llama.cpp b13638.
#include "ggml-backend.h"
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

static int number(const std::string & s, int low, int high) {
    int value;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < low || value > high) {
        throw std::invalid_argument("Check the range");
    }
    return value;
}

static void measure(const char * path, const char * table, const std::string & placement,
                    int first, int last, const std::string & cache, bool kv_offload) {
    auto dev = ggml_backend_dev_by_name("Vulkan0");
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu) throw std::runtime_error("Need Vulkan0 and CPU");
    ggml_backend_dev_t devices[] = {dev, nullptr};
    // Same expression as --cpu-moe in common/common.h (LLM_FFN_EXPS_REGEX).
    llama_model_tensor_buft_override overrides[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_dev_buffer_type(cpu)},
        {nullptr, nullptr}
    };
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts = false;
    mp.n_gpu_layers = (placement == "all" || placement == "experts") ? -2 : number(placement, 0, 512);
    if (placement == "experts") mp.tensor_buft_overrides = overrides;
    mp.devices = devices;
    const char * paths[] = {path, table};
    Model model(table ? llama_model_load_from_splits(paths, 2, mp) : llama_model_load_from_file(path, mp),
                llama_model_free);
    if (!model || llama_model_n_devices(model.get()) != 1 || llama_model_get_device(model.get(), 0) != dev) {
        throw std::runtime_error("Expected one Vulkan device");
    }
    const int limit = llama_model_n_ctx_train(model.get());
    const int experts = llama_model_n_expert(model.get());
    const int layers = llama_model_n_layer(model.get());
    const int next = llama_model_n_layer_nextn(model.get());
    if (placement == "experts" && experts < 2) throw std::invalid_argument("No experts");
    std::cout << "model " << placement << ' ' << layers << ' ' << next << ' ' << limit << ' ' << experts << ' '
              << llama_model_lazy_size(model.get()) << std::endl;
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        if (cache != "any" && cache != ggml_type_name(type)) continue;
        for (int n = first; n <= std::min(last, limit); n *= 2) {
            auto cp = llama_context_default_params();
            cp.n_ctx = n;
            cp.n_seq_max = 1;
            cp.n_batch = 512;
            cp.n_ubatch = 128;
            cp.n_threads = cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.swa_full = false;
            cp.offload_kqv = kv_offload;
            cp.type_k = cp.type_v = type;
            cp.moe_cache_size = 0;
            Context context(llama_init_from_model(model.get(), cp), llama_free);
            if (!context || llama_n_ctx(context.get()) != uint32_t(n)) {
                std::cout << "skip " << ggml_type_name(type) << ' ' << n << std::endl;
                continue;
            }
            llama_memory_breakdown_data host{}, device{};
            for (const auto & [buf, count] : llama_get_memory_breakdown(context.get())) {
                auto where = ggml_backend_buft_get_device(buf);
                const bool local = ggml_backend_buft_is_host(buf) || where == cpu;
                if (!local && where != dev) throw std::runtime_error("Unknown buffer location");
                auto & dest = local ? host : device;
                dest.model += count.model;
                dest.context += count.context;
                dest.compute += count.compute;
            }
            if (!host.model || (mp.n_gpu_layers != 0 && !device.model) || !device.compute) {
                std::cout << "skip " << ggml_type_name(type) << ' ' << n << std::endl;
                continue;
            }
            std::cout << "plan " << ggml_type_name(type) << ' ' << n << ' '
                      << device.model << ' ' << device.context << ' ' << device.compute << ' '
                      << host.model << ' ' << host.context << ' ' << host.compute << std::endl;
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 8 || argc > 522) {
        std::cerr << "usage: split LIBDIR MODEL TABLE_OR_DASH MIN_CTX MAX_CTX CACHE [--no-kv-offload] NGL [NGL ...]\n";
        return 2;
    }
    try {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
        }, nullptr);
        ggml_backend_load_all_from_path(argv[1]);
        llama_backend_init();
        const int first = number(argv[4], 2048, 262144);
        const int last = number(argv[5], first, 262144);
        const std::string cache = argv[6];
        if ((first & (first - 1)) || (last & (last - 1)) ||
            (cache != "any" && cache != "f16" && cache != "q8_0" && cache != "q4_0")) {
            throw std::invalid_argument("Check contexts and cache type");
        }
        const char * table = std::string(argv[3]) == "-" ? nullptr : argv[3];
        const bool kv_offload = std::string(argv[7]) != "--no-kv-offload";
        const int start = kv_offload ? 7 : 8;
        if (start >= argc) throw std::invalid_argument("Provide a layer count");
        for (int i = start; i < argc; ++i) {
            measure(argv[2], table, argv[i], first, last, cache, kv_offload);
        }
        llama_backend_free();
    } catch (const std::exception & err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
    return 0;
}
