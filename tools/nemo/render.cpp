// Use the same library entry points as /v1/chat/completions in llama.cpp b13638.
// Load the vocabulary and template only. Accept one synthetic text request per line.
#include "server-common.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static void check(bool valid, const char * message) {
    if (!valid) throw std::runtime_error(message);
}

int main(int argc, char ** argv) try {
    check(argc == 2 || argc == 3, "usage: render MODEL.gguf [TEMPLATE.jinja]");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    check(bool(model), "vocabulary load failed");
    const auto * vocab = llama_model_get_vocab(model.get());
    check(vocab && llama_vocab_n_tokens(vocab) == 262144, "unexpected vocabulary");
    std::string source;
    if (argc == 3) {
        std::ifstream in(argv[2], std::ios::binary);
        check(bool(in), "cannot open override");
        source.assign(std::istreambuf_iterator<char>(in), {});
        check(!source.empty() && source.size() < 524288, "invalid override");
    }
    server_chat_params params{};
    params.use_jinja = true;
    params.prefill_assistant = true;
    params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    params.tmpls = common_chat_templates_init(model.get(), source);
    params.enable_thinking = common_chat_templates_support_enable_thinking(params.tmpls.get());
    const auto opt = mtmd_helper_init_opt_default();
    const auto * embedded = llama_model_chat_template(model.get(), nullptr);
    std::cerr << "template_bytes=" << (embedded ? std::string(embedded).size() : 0)
              << " enable_thinking=" << params.enable_thinking << '\n';
    std::string line;
    while (std::getline(std::cin, line)) {
        check(!line.empty() && line.size() <= 65536, "invalid request size");
        auto body = json::parse(line);
        // Synthetic, text-only cases. Forbid resources and media parts.
        for (const auto & msg : body.at("messages")) {
            if (msg.contains("content")) {
                check(msg.at("content").is_string() || msg.at("content").is_null(), "expected text");
            }
        }
        try {
            std::vector<raw_buffer> files;
            common_chat_session session;
            oaicompat_chat_params_parse(vocab, body, params, files, session);
            check(files.empty() && session.has_template(), "no chat template");
            const auto result = tokenize_chat_prompt(vocab, nullptr, session, files, true, opt);
            const auto & ids = result.get_tokens();
            check(!ids.empty(), "empty prompt");
            std::cout << "{\"tokens\":[";
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << ids[i];
            }
            std::cout << "],\"prompt\":" << json(session.prompt().str()).dump() << "}" << std::endl;
        } catch (const std::exception & e) {
            std::cout << "{\"error\":" << json(std::string(e.what())).dump() << "}" << std::endl;
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
