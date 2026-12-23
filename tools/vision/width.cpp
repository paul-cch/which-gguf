// Compare the loader's actual input and output widths, including stacked vision features.
// mtmd-model.h is internal to the specific llama.cpp revision pinned by this project.
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-model.h"

#include <iostream>
#include <memory>
#include <string>

int main(int argc, char ** argv) try {
    if (argc != 3) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) return 3;
    int width = 0;
    if (std::string(argv[1]) == "text") {
        auto params = llama_model_default_params();
        params.no_alloc = true;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> text(
            llama_model_load_from_file(argv[2], params), llama_model_free);
        if (!text) return 4;
        width = llama_model_n_embd_inp(text.get());
    } else if (std::string(argv[1]) == "vision") {
        mtmd_model_params params;
        params.no_alloc = true;
        auto models = mtmd_model_load(argv[2], params, ggml_backend_dev_buffer_type(cpu));
        if (!models.v) return 5;
        width = models.v->n_mmproj_embd();
    } else return 2;
    if (width <= 0) return 6;
    std::cout << width << "\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 7;
}
