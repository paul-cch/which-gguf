// Read allocation sizes for one Nanbeige 4.3 3B file with llama.cpp b13638.
// Build against matching llama.cpp headers and shared libraries. See README.md.
#include "fit.h"
#include "ggml-backend.h"

#include <charconv>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

static int layers(const std::string & input) {
    int n = 0;
    const auto end = input.data() + input.size();
    const auto res = std::from_chars(input.data(), end, n);
    if (res.ec != std::errc{} || res.ptr != end || n < 0 || n > 45) {
        throw std::invalid_argument("Expected a layer count from 0 to 45");
    }
    return n;
}

static void plan(llama_model * model, ggml_backend_dev_t dev, int ngl, int n,
                 ggml_type k, ggml_type v, bool offload) {
    auto cp = llama_context_default_params();
    cp.n_ctx = n;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.type_k = k;
    cp.type_v = v;
    cp.offload_kqv = offload;
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    Context ctx(llama_init_from_model(model, cp), llama_free);
    if (!ctx || llama_n_ctx(ctx.get()) != uint32_t(n) || llama_n_seq_max(ctx.get()) != 1 ||
        llama_n_batch(ctx.get()) != 512 || llama_n_ubatch(ctx.get()) != 128) {
        throw std::runtime_error("Invalid context configuration");
    }

    auto rows = common_memory_breakdown_rows(ctx.get());
    using R = common_memory_breakdown_row;
    if (rows.size() != (dev ? 2u : 1u) || rows.back().kind != R::HOST ||
        (dev && (rows[0].kind != R::DEVICE || rows[0].name != ggml_backend_dev_name(dev)))) {
        throw std::runtime_error("Unexpected breakdown. Check the backend and repacking.");
    }
    std::cout << ngl << ',' << n << ',' << ggml_type_name(k) << ',' << ggml_type_name(v) << ','
              << (offload ? "default" : "host");
    if (!dev) std::cout << ",0,0,0";
    for (const auto & r : rows) std::cout << ',' << r.model << ',' << r.context << ',' << r.compute;
    std::cout << '\n';
}

static void measure(const char * path, const std::string & device, const std::string & weights,
                    int first, int last) {
    auto dev = device == "none" ? nullptr : ggml_backend_dev_by_name(device.c_str());
    if (device != "none" && !dev) throw std::invalid_argument("Unknown device");
    if (!dev && (first || last)) throw std::invalid_argument("Use 0 for CPU only");
    if (first > last) throw std::invalid_argument("Reversed range");
    if (weights != "Q4_K_M" && weights != "Q6_K" && weights != "Q8_0" && weights != "BF16") {
        throw std::invalid_argument("Unknown weight format");
    }
    ggml_backend_dev_t devices[] = {dev, nullptr};
    for (int ngl = first; ngl <= last; ++ngl) {
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = ngl;
        mp.no_alloc = true;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.use_extra_bufts = false;
        Model model(llama_model_load_from_file(path, mp), llama_model_free);
        if (!model || llama_model_n_layer(model.get()) != 44 ||
            llama_model_n_ctx_train(model.get()) != 524288) {
            throw std::runtime_error("Check the model and devices");
        }
        for (int n : {4096, 8192, 16384, 24576, 32768, 65536, 131072, 262144, 524288}) {
            if (dev && n > 32768) break;
            for (bool offload : {true, false}) {
                if (!dev && !offload) continue;
                plan(model.get(), dev, ngl, n, GGML_TYPE_F16, GGML_TYPE_F16, offload);
                plan(model.get(), dev, ngl, n, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, offload);
                if (weights == "Q4_K_M" || weights == "Q6_K") {
                    auto k = weights == "Q4_K_M" ? GGML_TYPE_Q5_1 : GGML_TYPE_Q8_0;
                    plan(model.get(), dev, ngl, n, k, GGML_TYPE_Q5_1, offload);
                }
            }
        }
        std::cout << std::flush;
    }
}

int main(int argc, char ** argv) {
    if (argc != 7) {
        std::cerr << "usage: plan LIBDIR FILE DEVICE WEIGHTS FIRST_NGL LAST_NGL\n";
        return 2;
    }
    try {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
        }, nullptr);
        ggml_backend_load_all_from_path(argv[1]);
        llama_backend_init();
        measure(argv[2], argv[3], argv[4], layers(argv[5]), layers(argv[6]));
        llama_backend_free();
    } catch (const std::exception & err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
    return 0;
}
