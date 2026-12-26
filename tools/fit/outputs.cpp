// Compare llama-fit-params and one ordinary llama-server slot on b13638.
// Only the two output limits change between rows. With --load the program
// reads the weights. By default it checks the layout without allocating them.
#include "fit.h"
#include "ggml-backend.h"

#include <charconv>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static int number(const std::string & text, int min, int max) {
    const auto * end = text.data() + text.size();
    int n = 0;
    const auto r = std::from_chars(text.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < min || n > max) {
        throw std::invalid_argument("Invalid context length or GPU layer count");
    }
    return n;
}

static ggml_type cache(const std::string & value) {
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0}) {
        if (value == ggml_type_name(type)) {
            return type;
        }
    }
    throw std::invalid_argument("Expected f16, q8_0, q5_1 or q4_0");
}

static void compare(const char * file, const std::string & device, int layers,
                    uint32_t length, ggml_type k, ggml_type v, bool repack, bool load) {
    auto dev = device == "none" ? nullptr : ggml_backend_dev_by_name(device.c_str());
    if ((!dev && device != "none") || (!dev && layers)) {
        throw std::invalid_argument("Unknown device or nonzero layer request on CPU");
    }
    ggml_backend_dev_t devices[] = {dev, nullptr};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.no_alloc = !load;
    mp.n_gpu_layers = layers;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts = repack;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(file, mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("Unable to read the model layout");
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = length;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.type_k = k;
    cp.type_v = v;
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    std::cout << "max_outputs,max_per_seq,buffer,model_bytes,context_bytes,compute_bytes\n";
    for (const auto limit : {0u, 1u}) {
        cp.n_outputs_max = cp.n_outputs_max_per_seq = limit;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx || llama_n_ctx(ctx.get()) != length || llama_n_batch(ctx.get()) != 512 ||
            llama_n_ubatch(ctx.get()) != 128 || llama_n_seq_max(ctx.get()) != 1) {
            throw std::runtime_error("Unexpected context parameters");
        }
        for (const auto & r : common_memory_breakdown_rows(ctx.get())) {
            std::cout << limit << ',' << limit << ',' << r.name << ',' << r.model << ','
                      << r.context << ',' << r.compute << '\n';
        }
    }
}

int main(int argc, char ** argv) {
    if (argc != 9 && !(argc == 10 && std::string(argv[9]) == "--load")) {
        std::cerr << "usage: outputs LIBDIR FILE DEVICE NGL CTX K V REPACK_0_OR_1 [--load]\n";
        return 2;
    }
    try {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                std::fputs(text, stderr);
            }
        }, nullptr);
        ggml_backend_load_all_from_path(argv[1]);
        llama_backend_init();
        const int ngl = std::string(argv[4]) == "all" ? -2 : number(argv[4], 0, 999);
        compare(argv[2], argv[3], ngl, number(argv[5], 512, 1048576),
                cache(argv[6]), cache(argv[7]), number(argv[8], 0, 1) != 0, argc == 10);
        llama_backend_free();
    } catch (const std::exception & err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
    return 0;
}
