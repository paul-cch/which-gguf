// Control for the whole-MiB number in b13638's "same as" log line.
// Run from round.py with a sizing template. Never allocate model weights.
#include "arg.h"
#include "common.h"
#include "fit.h"
#include "llama.h"

#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;

static size_t number(const string & s, size_t max) {
    size_t value;
    auto stop = s.data() + s.size();
    auto result = std::from_chars(s.data(), stop, value);
    if (result.ec != std::errc() || result.ptr != stop || value > max) {
        throw std::runtime_error("invalid argument");
    }
    return value;
}

static void record(common_params & params, size_t bytes) {
    params.moe_cache_size = bytes;
    const auto model = common_model_params_to_llama(params);
    const auto ctx = common_context_params_to_llama(params);
    const auto rows = common_fit_measure(params.model.get_paths(), &model, &ctx, nullptr, nullptr, GGML_LOG_LEVEL_ERROR);
    for (const auto & r : rows) {
        std::printf("%zu %zu %zu %zu\n", bytes, r.model, r.context, r.compute);
    }
}

int main(int argc, char ** argv) {
    try {
        if (argc != 5) {
            return 2;
        }
        const string model = argv[1], batch = argv[2], ubatch = argv[3];
        const size_t size = number(argv[4], 1ull << 40);
        if (!size || !number(ubatch, number(batch, 8192)) || model.find("sizing") != 0 ||
            model.find_first_not_of("sizing-0123456789of.u") != string::npos) {
            return 2;
        }
        ggml_backend_load_all_from_path(".");
        common_init();
        common_params params;
        std::vector<string> args = {
            "round", "-m", model, "--offline", "-dev", "Vulkan0", "-ngl", "all", "--fit", "off",
            "-np", "1", "--no-repack", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "8192",
            "-t", "2", "-tb", "2", "--cpu-moe", "-b", batch, "-ub", ubatch
        };
        std::vector<char *> raw;
        for (auto & arg : args) {
            raw.push_back(arg.data());
        }
        raw.push_back(nullptr);
        if (!common_params_parse(int(args.size()), raw.data(), params, LLAMA_EXAMPLE_SERVER) ||
            !params.offline || params.fit_params || params.moe_cache_fit || params.model.path != model) {
            return 3;
        }
        llama_backend_init();
        llama_numa_init(params.numa);
        constexpr size_t mib = 1024 * 1024;
        record(params, size);
        record(params, size / mib * mib);
        llama_backend_free();
        return 0;
    } catch (const std::exception &) {
        return 4;
    }
}
