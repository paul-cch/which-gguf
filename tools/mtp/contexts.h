// CPU-only, one server slot. Match llama.cpp b13638 context parameters.
#pragma once

#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace sizing {
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

void require(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}

Model load(const char * path, bool active) {
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mtp = active;
    Model model(llama_model_load_from_file(path, mp), llama_model_free);
    require(bool(model), "failed to load model");
    return model;
}

Context make(llama_model * model, ggml_type kv, int n, int limit, llama_context * other = nullptr) {
    auto cp = llama_context_default_params();
    cp.n_ctx = n;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = kv;
    // llama-server uses a bounded sliding window unless --swa-full is set.
    // The b13638 C API defaults to a full-length cache for those layers.
    cp.swa_full = false;
    cp.n_rs_seq = other ? 0 : limit;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = other ? 1 : 1 + limit;
    if (other) {
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = other;
    }
    Context ctx(llama_init_from_model(model, cp), llama_free);
    require(ctx && llama_n_ctx(ctx.get()) == uint32_t(n) &&
            llama_n_ubatch(ctx.get()) == 128 && llama_n_batch(ctx.get()) == 512,
            "unexpected server context");
    return ctx;
}

struct Memory {
    uint64_t weights = 0;
    uint64_t state = 0;
    uint64_t compute = 0;
    explicit Memory(llama_context * ctx) {
        if (!ctx) return;
        for (const auto & [buffer, bytes] : llama_get_memory_breakdown(ctx)) {
            require(ggml_backend_buft_is_host(buffer), "not CPU-only");
            weights += bytes.model;
            state += bytes.context;
            compute += bytes.compute;
        }
        require(weights && compute && (state || llama_get_ctx_other(ctx)), "incomplete memory report");
    }
};

} // namespace sizing
