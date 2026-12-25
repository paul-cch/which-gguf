// Test the Neutrino-2 template against the stock b13638 chat parser.
// No GGUF, vocabulary or inference. Powered by Neutrino, Fermion Research.
#include "chat.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>

namespace {

const std::string header = "<|message_model|>";
const std::string text = "<|content_text|>";
const std::string end = "<|end_message|>";

const common_peg_tokens markers = [] {
    common_peg_tokens result;
    for (const auto & item : std::map<llama_token, std::string>{
             {200001, header}, {200004, text}, {200008, "<|content_thinking|>"},
             {200010, end}, {200049, "<|content_invoke_tool_json|>"}}) {
        result.ids.emplace(item.second, item.first);
        result.tokens.emplace(item.first, common_peg_token{item.second, LLAMA_TOKEN_ATTR_CONTROL});
    }
    return result;
}();

// The parser distinguishes special tokens. Here every plain byte is synthetic.
common_chat_input pieces(const std::string & input) {
    common_chat_input output;
    for (size_t i = 0; i < input.size();) {
        auto n = input[i] == '<' ? input.find('>', i) : std::string::npos;
        if (n != std::string::npos) {
            const auto part = input.substr(i, n - i + 1);
            const auto token = markers.ids.find(part);
            if (token != markers.ids.end()) {
                output.append(part, token->second);
                i = n + 1;
                continue;
            }
        }
        output.append(input.substr(i++, 1), 0);
    }
    return output;
}

struct result {
    std::string prompt;
    std::string prefix;
    std::string visible;
};

result test(const common_chat_templates * templates, bool thinking, bool fix, bool stream) {
    common_chat_templates_inputs in;
    common_chat_msg question;
    question.role = "user";
    question.content = "What is 17 + 25? Reply with just the number.";
    in.messages.push_back(question);
    in.enable_thinking = thinking;
    in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    if (fix) {
        in.chat_template_kwargs["add_generation_prompt"] = "false";
    }
    common_chat_session_params opts;
    opts.tokenize = pieces;
    common_chat_session sess(templates, nullptr, in, opts);
    const auto start = thinking ? header + text : std::string{};
    if (stream) {
        sess.feed(pieces(start + "4"));
        sess.feed(pieces("2"));
        sess.finish(pieces(end));
    } else {
        sess.finish(pieces(start + "42" + end));
    }
    return {sess.prompt().str(), sess.generation_prompt(), sess.msg().content};
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "Usage: parser chat_template.jinja\n";
        return 2;
    }
    std::ifstream file(argv[1]);
    if (!file) {
        return 2;
    }
    const std::string jinja((std::istreambuf_iterator<char>(file)), {});
    auto tmpls = common_chat_templates_init(nullptr, jinja);
    common_chat_templates_set_specials(tmpls.get(), markers);
    std::cout << "Neutrino-2 by Fermion Research. Synthetic parser test only.\n"
              << "Powered by Neutrino, Fermion Research\n";
    for (bool stream : {false, true}) {
        for (bool thinking : {false, true}) {
            const auto before = test(tmpls.get(), thinking, false, stream);
            const auto after = test(tmpls.get(), thinking, true, stream);
            const bool same = before.prompt == after.prompt;
            const auto expected = thinking ? std::string{} : header + text;
            std::cout << (stream ? "stream" : "whole") << " thinking=" << thinking
                      << " same_prompt=" << same << " prefix_bytes=" << before.prefix.size()
                      << "/" << after.prefix.size() << " before=[" << before.visible
                      << "] after=[" << after.visible << "]\n";
            if (!same || after.prefix != expected || after.visible != "42" ||
                (thinking && before.visible != "42")) {
                return 1;
            }
        }
    }
    return 0;
}
