// Compare the text-only chat path in llama.cpp b13638 with and without
// NVIDIA's metadata override. This program never creates an inference context.
#include "server-common.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

int main(int argc, char ** argv) try {
    require(argc == 2 || argc == 4, "usage: tokenize FILE [--override-kv tokenizer.ggml.add_bos_token=bool:false]");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.vocab_only = true;
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    std::vector<llama_model_kv_override> overrides;
    if (argc == 4) {
        require(std::string(argv[2]) == "--override-kv" &&
                std::string(argv[3]) == "tokenizer.ggml.add_bos_token=bool:false", "unexpected override");
        require(string_parse_kv_override(argv[3], overrides), "unrecognized metadata value");
        overrides.emplace_back();
        overrides.back().key[0] = 0;
        params.kv_overrides = overrides.data();
    }
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    require(bool(model), "vocabulary load failed");
    const auto * vocab = llama_model_get_vocab(model.get());
    require(vocab && llama_vocab_n_tokens(vocab) == 131072, "unexpected vocabulary size");
    require(llama_vocab_bos(vocab) == 1, "unexpected BOS token ID");
    const auto * embedded = llama_model_chat_template(model.get(), nullptr);
    server_chat_params chat{};
    chat.use_jinja = true;
    chat.prefill_assistant = true;
    chat.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    chat.tmpls = common_chat_templates_init(model.get(), "");
    chat.enable_thinking = common_chat_templates_support_enable_thinking(chat.tmpls.get());
    std::cout << json{
        {"bos", llama_vocab_get_add_bos(vocab)},
        {"eos", llama_vocab_get_add_eos(vocab)},
        {"template_bytes", embedded ? std::string(embedded).size() : 0},
        {"thinking", chat.enable_thinking}
    }.dump() << '\n';

    const auto opts = mtmd_helper_init_opt_default();
    std::string line;
    while (std::getline(std::cin, line)) {
        require(!line.empty() && line.size() <= 65536, "bad fixture size");
        auto body = json::parse(line);
        for (const auto & msg : body.at("messages")) {
            require(msg.at("content").is_string(), "expected text");
        }
        try {
            std::vector<raw_buffer> files;
            common_chat_session session;
            oaicompat_chat_params_parse(vocab, body, chat, files, session);
            require(files.empty() && session.has_template(), "expected a text prompt");
            auto input = tokenize_chat_prompt(vocab, nullptr, session, files, true, opts);
            const auto & ids = input.get_tokens();
            require(!ids.empty(), "empty prompt");
            std::cout << json{{"tokens", ids}, {"prompt", session.prompt().str()}}.dump() << '\n';
        } catch (const std::exception &) {
            std::cout << "{\"rejected\":true}\n";
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
