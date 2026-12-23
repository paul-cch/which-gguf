// Calibrate a Mistral 5 Nano Preview vision projector or export its image features.
// Collect the mean squared input to each matrix on the CPU, before quantization.
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool valid, const char * message) {
    if (!valid) throw std::runtime_error(message);
}

struct Inputs {
    uint64_t rows = 0;
    std::vector<double> squares;
};

using Moments = std::map<std::string, Inputs>;

static bool collect(ggml_tensor * t, bool ask, void * data) {
    if (t->op != GGML_OP_MUL_MAT) return false;
    const auto * matrix = t->src[0];
    const auto * x = t->src[1];
    const std::string name = matrix->name;
    if (name.rfind("v.blk.", 0) != 0 && name != "mm.1.weight" && name != "mm.2.weight") return false;
    if (ask) return true;
    check(ggml_backend_buffer_is_host(x->buffer) && x->type == GGML_TYPE_F32 &&
              x->nb[0] == sizeof(float) && x->ne[0] == matrix->ne[0],
          "expected CPU float32 activations");
    auto & stats = (*static_cast<Moments *>(data))[name];
    const size_t width = x->ne[0];
    if (stats.rows == 0) stats.squares.resize(width);
    check(stats.squares.size() == width, "inconsistent input width");
    const auto * start = static_cast<const char *>(x->data);
    for (int64_t b = 0; b < x->ne[3]; ++b) {
        for (int64_t a = 0; a < x->ne[2]; ++a) {
            for (int64_t row = 0; row < x->ne[1]; ++row) {
                const auto * v = reinterpret_cast<const float *>(
                    start + row * x->nb[1] + a * x->nb[2] + b * x->nb[3]);
                for (size_t j = 0; j < width; ++j) stats.squares[j] += double(v[j]) * v[j];
                ++stats.rows;
            }
        }
    }
    return true;
}

// Pixtral inserts one constant row separator between lines of image features.
// Exclude those separators from both calibration and similarity statistics.
static size_t encode(mtmd_context * ctx, const char * file, Moments & moments,
                     const std::filesystem::path & output, bool features) {
    // Same RGB format as tools/vision/encode.cpp.
    std::ifstream in(file, std::ios::binary);
    uint32_t size[2] = {};
    in.read(reinterpret_cast<char *>(size), sizeof(size));
    check(in && size[0] && size[1] && size[0] <= 2048 && size[1] <= 2048, "invalid dimensions");
    std::vector<uint8_t> rgb(3 * size[0] * size[1]);
    in.read(reinterpret_cast<char *>(rgb.data()), rgb.size());
    check(in && in.peek() == EOF, "invalid RGB payload");
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
        mtmd_bitmap_init(size[0], size[1], rgb.data()), mtmd_bitmap_free);
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    check(bitmap && chunks, "bitmap initialization failed");
    const mtmd_input_part part{nullptr, bitmap.get()};
    const mtmd_input_part * parts[]{&part};
    check(!mtmd_tokenize_from_parts(ctx, chunks.get(), parts, 1, false), "preprocessing failed");
    size_t patches = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        check(!patches, "expected one image chunk");
        const auto start = moments["mm.2.weight"].rows;
        check(!mtmd_encode_chunk(ctx, chunk), "encoding failed");
        const auto count = mtmd_input_chunk_get_n_tokens(chunk);
        const auto * values = mtmd_get_output_embd(ctx);
        check(values && count && std::all_of(values, values + count * 3072,
              [](float x) { return std::isfinite(x); }), "bad output");
        patches = moments.at("mm.2.weight").rows - start;
        check(patches && patches <= count, "invalid image token count");
        const size_t h = count - patches + 1;
        const size_t w = patches / h;
        check(w > 0 && w * h == patches && count == (w + 1) * h - 1, "bad image grid");
        std::cout << std::filesystem::path(file).filename().string() << " " << w << " " << h
                  << " " << patches << " " << count << std::endl;
        const auto * sep = values + w * 3072;
        for (size_t y = 0; y + 1 < h; ++y) {
            const auto * line = values + ((w + 1) * y + w) * 3072;
            check(std::equal(line, line + 3072, sep), "inconsistent row separator");
        }
        if (features) {
            const auto dest = output / (std::filesystem::path(file).stem().string() + ".bin");
            check(!std::filesystem::exists(dest), "existing feature file");
            std::ofstream out(dest, std::ios::binary);
            for (size_t y = 0; y < h; ++y) {
                const auto * row = values + y * (w + 1) * 3072;
                out.write(reinterpret_cast<const char *>(row), w * 3072 * sizeof(float));
            }
            out.close();
            check(bool(out), "feature write failed");
        }
    }
    check(patches > 0, "missing patches");
    return patches;
}

int main(int argc, char ** argv) try {
    if (argc < 7) {
        std::cerr << "usage: activations TEXT.gguf MMPROJ.gguf LIMIT moments|features OUTPUT IMAGE.rgb [...]\n";
        return 2;
    }
    const bool features = std::string(argv[4]) == "features";
    check(features || std::string(argv[4]) == "moments", "unknown mode");
    const std::filesystem::path dest(argv[5]);
    check(!std::filesystem::exists(dest), "destination exists");
    if (features) check(std::filesystem::create_directory(dest), "cannot create feature directory");
    const int limit = std::stoi(argv[3]);
    check(limit >= 64 && limit <= 1024, "expected 64 to 1024 image tokens");
    ggml_backend_load_all();
    llama_backend_init();
    check(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend missing");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> text(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    check(text && llama_model_n_embd_inp(text.get()) == 3072, "unexpected text model");
    Moments moments;
    auto params = mtmd_context_params_default();
    params.use_gpu = false;
    params.n_threads = 2;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.warmup = false;
    params.image_max_tokens = limit;
    params.cb_eval = collect;
    params.cb_eval_user_data = &moments;
    mtmd::context_ptr ctx(mtmd_init_from_file(argv[2], text.get(), params));
    check(ctx && mtmd_support_vision(ctx.get()), "vision projector rejected");
    size_t patches = 0;
    for (int i = 6; i < argc; ++i) {
        patches += encode(ctx.get(), argv[i], moments, dest, features);
    }
    check(moments.size() == 212, "incomplete matrix coverage");
    for (const auto & [name, s] : moments) {
        const auto rows = name.rfind("mm.", 0) == 0 ? patches : 4 * patches;
        check(s.rows == rows, "unexpected activation count");
    }
    if (features) return 0;
    std::ofstream out(dest);
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (const auto & [name, s] : moments) {
        out << name << '\t' << s.rows << '\t' << s.squares.size();
        for (double sum : s.squares) {
            float mean = static_cast<float>(sum / s.rows);
            check(std::isfinite(mean) && mean >= 0, "non-finite activation");
            out << '\t' << mean;
        }
        out << '\n';
    }
    out.close();
    check(bool(out), "write failed");
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
