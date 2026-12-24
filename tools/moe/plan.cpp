// Plan a single Vulkan device with host experts in llama.cpp b13638.
// Metadata only. The model and the MoE cache never allocate weight buffers.
#include "ggml-backend.h"
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

// Group budgets can be too small to hold enough slots. Keep that warning
// with its plan. A nonzero request does not guarantee every group is cached.
static std::atomic<bool> partial{false};
static std::atomic<bool> disabled{false};

static int number(const char * value, int low, int high) {
    char * end = nullptr;
    long n = std::strtol(value, &end, 10);
    if (*value == 0 || *end != 0 || n < low || n > high) throw std::invalid_argument("Check the range");
    return static_cast<int>(n);
}

static void plan(const char * path, ggml_type kv, const std::vector<int> & sizes, int first, int last) {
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
    mp.n_gpu_layers = -1;
    mp.use_extra_bufts = false;
    mp.tensor_buft_overrides = overrides;
    mp.devices = devices;
    Model model(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model || llama_model_n_devices(model.get()) != 1 || llama_model_get_device(model.get(),0) != dev) {
        throw std::runtime_error("Cannot plan with a single Vulkan device");
    }
    const int limit = llama_model_n_ctx_train(model.get());
    const int experts = llama_model_n_expert(model.get());
    if (experts < 2) throw std::runtime_error("Expected a mixture of experts");
    std::cout << "model " << llama_model_n_layer(model.get()) << ' ' << limit << ' ' << experts << ' '
              << llama_model_lazy_size(model.get()) << std::endl;
    for (int n = first; n <= std::min(last,limit); n *= 2) {
        for (const int mib : sizes) {
            auto cp = llama_context_default_params();
            cp.n_ctx = n;
            cp.n_seq_max = 1;
            cp.n_batch = 512;
            cp.n_ubatch = 128;
            cp.n_threads = cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.swa_full = false;
            cp.type_k = cp.type_v = kv;
            cp.moe_cache_size = size_t(mib) * 1024 * 1024;
            cp.moe_cache_cpu_share = 0.0f;
            partial = false;
            disabled = false;
            Context context(llama_init_from_model(model.get(),cp), llama_free);
            if (!context || llama_n_ctx(context.get()) != uint32_t(n)) {
                std::cout << "skip " << n << ' ' << mib << std::endl;
                continue;
            }
            llama_memory_breakdown_data host{}, device{};
            for (const auto & [buf, count] : llama_get_memory_breakdown(context.get())) {
                auto where = ggml_backend_buft_get_device(buf);
                const bool local = ggml_backend_buft_is_host(buf) || where == cpu;
                if (!local && where != dev) throw std::runtime_error("Unidentified buffer");
                auto & dest = local ? host : device;
                dest.model += count.model;
                dest.context += count.context;
                dest.compute += count.compute;
            }
            if (!device.model || !host.model || !device.compute) throw std::runtime_error("Expected a split plan");
            std::cout << "plan " << n << ' ' << mib << ' ' << device.model << ' ' << device.context << ' '
                      << device.compute << ' ' << host.model << ' ' << host.context << ' ' << host.compute
                      << ' ' << llama_get_moe_cache_borrow_size(context.get(),dev) << ' ' << int(partial.load()) << ' '
                      << int(disabled.load()) << std::endl;
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 7 || argc > 40) {
        std::cerr << "usage: moe-plan LIBDIR MODEL KV FIRST_CTX LAST_CTX CACHE_MIB [CACHE_MIB ...]\n";
        return 2;
    }
    try {
        const int first = number(argv[4], 2048, 262144);
        const int last = number(argv[5], first, 262144);
        ggml_type kv = GGML_TYPE_COUNT;
        for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            if (std::strcmp(argv[3],ggml_type_name(type)) == 0) kv = type;
        }
        if (kv == GGML_TYPE_COUNT) throw std::invalid_argument("Check KV type");
        std::vector<int> sizes;
        for (int i = 6; i < argc; ++i) sizes.push_back(number(argv[i],0,131072));
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_WARN) {
                if (std::strstr(text, "MoE cache budget is too small")) partial = true;
                if (std::strstr(text, "MoE cache is disabled")) disabled = true;
            }
            if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text,stderr);
        },nullptr);
        ggml_backend_load_all_from_path(argv[1]);
        llama_backend_init();
        plan(argv[2],kv,sizes,first,last);
        llama_backend_free();
    } catch (const std::exception & err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
    return 0;
}
