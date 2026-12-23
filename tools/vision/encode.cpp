// Measure image features with the pinned llama.cpp vision encoder. Never decode text.
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void encode(mtmd_context * ctx, const char * input, const char * output, int width) {
    // Each input is two little-endian uint32 dimensions and row-major RGB bytes.
    std::ifstream in(input, std::ios::binary);
    uint32_t size[2] = {};
    in.read(reinterpret_cast<char *>(size), sizeof(size));
    if (!in || !size[0] || !size[1] || size[0] > 2048 || size[1] > 2048) {
        throw std::runtime_error("invalid input dimensions");
    }
    std::vector<uint8_t> rgb(3 * size[0] * size[1]);
    in.read(reinterpret_cast<char *>(rgb.data()), rgb.size());
    if (!in || in.peek() != EOF) throw std::runtime_error("invalid RGB file length");
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
        mtmd_bitmap_init(size[0], size[1], rgb.data()), mtmd_bitmap_free);
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    if (!bitmap || !chunks) throw std::runtime_error("image initialization failed");
    const mtmd_input_part part{nullptr, bitmap.get()};
    const mtmd_input_part * parts[] = {&part};
    if (mtmd_tokenize_from_parts(ctx, chunks.get(), parts, 1, false)) {
        throw std::runtime_error("image preprocessing failed");
    }
    std::ofstream out(output, std::ios::binary);
    size_t tokens = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        auto chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (mtmd_encode_chunk(ctx, chunk)) throw std::runtime_error("encoding failed");
        const auto count = mtmd_input_chunk_get_n_tokens(chunk);
        const float * values = mtmd_get_output_embd(ctx);
        if (!values || !count || !std::all_of(values, values + count * width,
                                                  [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("invalid image embeddings");
        }
        out.write(reinterpret_cast<const char *>(values), count * width * sizeof(float));
        tokens += count;
    }
    out.close();
    if (!tokens || !out) throw std::runtime_error("empty or incomplete result");
    std::cout << size[0] << " " << size[1] << " " << tokens << " " << width << std::endl;
}

int main(int argc, char ** argv) try {
    if (argc < 5 || argc % 2 != 1) {
        std::cerr << "usage: encode TEXT.gguf MMPROJ.gguf INPUT.rgb OUTPUT.bin [INPUT.rgb OUTPUT.bin ...]\n";
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        throw std::runtime_error("CPU backend missing");
    }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> text(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!text) throw std::runtime_error("text model header rejected");
    const int width = llama_model_n_embd_inp(text.get());
    if (width <= 0) throw std::runtime_error("missing embedding width");
    auto params = mtmd_context_params_default();
    params.use_gpu = false;
    params.n_threads = 2;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.warmup = false;
    mtmd::context_ptr ctx(mtmd_init_from_file(argv[2], text.get(), params));
    if (!ctx || !mtmd_support_vision(ctx.get())) throw std::runtime_error("projector rejected");
    for (int i = 3; i < argc; i += 2) encode(ctx.get(), argv[i], argv[i + 1], width);
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
