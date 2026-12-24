// Plan Qwen4 35B expert placement on one software Vulkan device with llama.cpp b13638.
// Only model headers are read. The model and context are created without allocating weights or KV.
#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "llama.h"

#include <array>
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

static void measure(const char * path, int n) {
    auto dev = ggml_backend_dev_by_name("Vulkan0");
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu) throw std::runtime_error("Need Vulkan0 and CPU");
    ggml_backend_dev_t devices[] = {dev, nullptr};

    // llm_add_n_cpu_ffn_overrides in common/common.h. Keep the pattern storage alive.
    std::array<std::string, 40> patterns;
    std::array<llama_model_tensor_buft_override, 41> rules{};
    for (int i = 0; i < n; ++i) {
        patterns[i] = "blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";
        rules[i] = {patterns[i].c_str(), ggml_backend_dev_buffer_type(cpu)};
    }
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = -2; // -ngl all
    mp.use_extra_bufts = false;
    mp.tensor_buft_overrides = rules.data();
    mp.devices = devices;
    Model model(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model || llama_model_n_devices(model.get()) != 1 || llama_model_get_device(model.get(), 0) != dev) {
        throw std::runtime_error("Need a model on one Vulkan device");
    }
    if (llama_model_n_layer(model.get()) != 40 || llama_model_n_expert(model.get()) != 256 ||
        llama_model_n_ctx_train(model.get()) != 1048576) {
        throw std::runtime_error("Check the architecture, experts and maximum context");
    }
    // llama.cpp assigns a zero-length buffer to each weight in no_alloc mode.
    // Read each routed tensor's actual planned device before making a context.
    for (int i = 0; i <= 40; ++i) {
        for (const char * part : {"gate", "up", "down"}) {
            std::string name = "blk." + std::to_string(i) + ".ffn_" + part + "_exps.weight";
            const auto * t = model->get_tensor(name.c_str());
            if (i == 40) {
                if (t) throw std::runtime_error("Unexpected prediction layer in the main graph");
                continue;
            }
            if (!t || !t->buffer || ggml_backend_buffer_get_size(t->buffer) != 0) {
                throw std::runtime_error("Expected a no-allocation expert tensor");
            }
            auto buf = ggml_backend_buffer_get_type(t->buffer);
            auto where = ggml_backend_buft_get_device(buf);
            const bool local = ggml_backend_buft_is_host(buf) || where == cpu;
            if (!local && where != dev) throw std::runtime_error("Unexpected expert device");
            if (i < n && !local) throw std::runtime_error("CPU override did not take effect");
            std::cout << "weight " << n << ' ' << i << ' ' << part << ' ' << ggml_type_name(t->type)
                      << ' ' << ggml_nbytes(t) << ' ' << (local ? "host" : "device") << '\n';
        }
    }
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (uint32_t tokens = 2048; tokens <= 131072; tokens *= 2) {
            auto cp = llama_context_default_params();
            cp.n_ctx = tokens;
            cp.n_seq_max = 1;
            cp.n_batch = 512;
            cp.n_ubatch = 128;
            cp.n_threads = cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.swa_full = false;
            cp.type_k = cp.type_v = type;
            cp.moe_cache_size = 0;
            Context context(llama_init_from_model(model.get(), cp), llama_free);
            if (!context || llama_n_ctx(context.get()) != tokens) throw std::runtime_error("Window unavailable");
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
            if (!device.model || !device.compute || !host.model) throw std::runtime_error("Missing allocations");
            std::cout << n << ' ' << ggml_type_name(type) << ' ' << tokens << ' '
                      << device.model << ' ' << device.context << ' ' << device.compute << ' '
                      << host.model << ' ' << host.context << ' ' << host.compute << ' '
                      << llama_model_lazy_size(model.get()) << std::endl;
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 44) {
        std::cerr << "usage: layers LIBDIR MODEL N_CPU_MOE [N_CPU_MOE ...]\n";
        return 2;
    }
    try {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
        }, nullptr);
        ggml_backend_load_all_from_path(argv[1]);
        llama_backend_init();
        for (int i = 3; i < argc; ++i) {
            char * end = nullptr;
            const auto n = std::strtol(argv[i], &end, 10);
            if (*argv[i] == 0 || *end != 0 || n < 0 || n > 40) throw std::invalid_argument("Use 0 through 40");
            measure(argv[2], static_cast<int>(n));
        }
        llama_backend_free();
    } catch (const std::exception & err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
    return 0;
}
