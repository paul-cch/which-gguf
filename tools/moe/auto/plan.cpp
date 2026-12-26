// Plan a single llama-server slot with b13638. The launcher supplies only a
// checked sizing template and a directory of verified release libraries.
#include "arg.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"

#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;

static bool number(const string & s, int low, int high) {
    int value;
    auto stop = s.data() + s.size();
    auto result = std::from_chars(s.data(), stop, value);
    return result.ec == std::errc() && result.ptr == stop && low <= value && value <= high;
}

static bool cache_type(const string & s) {
    return s == "f16" || s == "q8_0" || s == "q4_0";
}

static bool device_name(const string & s) {
    for (const string prefix : {"Vulkan", "CUDA"}) {
        if (s.find(prefix) == 0 && number(s.substr(prefix.size()), 0, 99)) {
            return true;
        }
    }
    return false;
}

// Use a separate, small record format so JSONL logs from intermediate trials
// cannot be confused with the selected plan. Omit file paths and card names.
static void measure(common_params & p, const char * phase, const string & device) {
    const auto model = common_model_params_to_llama(p);
    const auto ctx = common_context_params_to_llama(p);
    uint32_t trained = 0, used = 0;
    const auto rows = common_fit_measure(p.model.get_paths(), &model, &ctx, &trained, &used, GGML_LOG_LEVEL_ERROR);
    const bool cpu = !p.tensor_buft_overrides.empty() && p.tensor_buft_overrides.front().pattern;
    common_log_flush(common_log_main());
    std::printf("plan\t%s\t%u\t%u\t%d\t%d\t%zu\t%s\t%d\n", phase, trained, used, p.n_batch,
                p.n_ubatch, p.moe_cache_size, llama_load_mode_name(p.load_mode), int(cpu));
    int devices = 0;
    for (const auto & row : rows) {
        const char * kind = "buffer";
        if (row.kind == common_memory_breakdown_row::DEVICE) {
            if (row.name != device) {
                throw std::runtime_error("unexpected device");
            }
            kind = "device";
            ++devices;
        } else if (row.kind == common_memory_breakdown_row::HOST) {
            kind = "host";
        }
        std::printf("row\t%s\t%zu\t%zu\t%zu\t%lld\t%lld\n", kind, row.model, row.context, row.compute,
                    (long long) row.total, (long long) row.free);
    }
    if (devices != 1) {
        throw std::runtime_error("expected one device");
    }
    std::fflush(stdout);
}

static int plan(int argc, char ** argv) {
    if (argc != 9 && argc != 10) {
        return 2;
    }
    const string model = argv[1], device = argv[2], context = argv[3], k = argv[4], v = argv[5];
    const string margin = argv[6], threads = argv[7], cpu = argv[8];
    if (model.find("sizing") != 0 || model.find_first_not_of("sizing-0123456789of.u") != string::npos ||
        !device_name(device) || !number(context, 512, 1048576) || !cache_type(k) || !cache_type(v) ||
        !number(margin, 0, 1048576) || !number(threads, 1, 512) || (cpu != "0" && cpu != "1")) {
        return 2;
    }

    std::vector<string> args = {
        "expert-plan", "--offline", "--log-jsonl", "--fit", "off", "--no-repack", "-fa", "on",
        "-m", model, "-dev", device, "-c", context, "-ctk", k, "-ctv", v, "-np", "1",
        "-ngl", "all", "--fit-target", margin, "-t", threads, "-tb", threads, "--moe-cache-fit"
    };
    if (argc == 10) {
        const string ub = argv[9];
        if (ub != "128" && ub != "256" && ub != "512") {
            return 2;
        }
        args.emplace_back("-ub");
        args.push_back(ub);
    }
    if (cpu == "1") {
        args.emplace_back("--cpu-moe");
    }
    std::vector<char *> raw;
    for (auto & arg : args) {
        raw.push_back(arg.data());
    }
    raw.push_back(nullptr);

    ggml_backend_load_all_from_path(".");
    common_init();
    const auto dev = ggml_backend_dev_by_name(device.c_str());
    if (!dev) {
        return 3;
    }
    common_params p;
    if (!common_params_parse(int(args.size()), raw.data(), p, LLAMA_EXAMPLE_SERVER) ||
        p.n_parallel != 1 || p.fit_params || !p.offline || !p.moe_cache_fit || p.moe_cache_size != 0 ||
        p.model.path != model || p.devices.empty() || p.devices[0] != dev) {
        return 4;
    }

    llama_backend_init();
    llama_numa_init(p.numa);
    const string label = ggml_backend_dev_description(dev);
    const bool software = label.find("llvmpipe") != string::npos || label.find("lavapipe") != string::npos;
    std::printf("backend\t%d\t%d\n", int(software), int(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU));
    measure(p, "before", device);
    common_moe_cache_fit(p);
    measure(p, "after", device);
    common_log_flush(common_log_main());
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    try {
        return plan(argc, argv);
    } catch (const std::exception &) {
        std::fputs("Could not measure this model and context on the selected backend.\n", stderr);
        return 5;
    }
}
