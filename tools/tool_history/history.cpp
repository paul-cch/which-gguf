// Feed a rendered tool call into the same llama.cpp chat parser, with text only.
// The browser supplies a checked template and a synthetic history, never weights.
#include "chat.h"
#include "log.h"

#include <iostream>
#include <stdexcept>
#include <string>

#ifdef __EMSCRIPTEN__
// The upstream logger starts a background thread. This worker is single-threaded.
int common_log_get_verbosity_thold() { return -1; }
common_log * common_log_main() { return nullptr; }
void common_log_add(common_log *, ggml_log_level, const char *, ...) {}
#endif

namespace {
constexpr size_t limit = 131072;
char input[limit];
std::string output;

common_json roundtrip(const common_json & request) {
    const auto source = request.at("template").get<std::string>();
    const auto tpl = common_chat_templates_init(nullptr, source);
    const auto & body = request.at("body");
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(body.at("messages"));
    in.tools = common_chat_tools_parse_oaicompat(body.at("tools"));
    in.use_jinja = true;
    in.enable_thinking = body.at("chat_template_kwargs").at("enable_thinking").get<bool>();
    in.add_generation_prompt = true;
    const auto result = common_chat_templates_apply(tpl.get(), in);
    const auto prompt = result.prompt.str();
    const std::string first = "<tool_call>", last = "</tool_call>";
    const auto start = prompt.rfind(first);
    const auto end = prompt.find(last, start);
    if (start == std::string::npos || end == std::string::npos || end - start > 32768) {
        throw std::runtime_error("Expected a complete tool call");
    }
    const auto text = prompt.substr(start, end + last.size() - start);
    common_json json = common_json::object();
    json["format"] = std::string(common_chat_format_name(result.format));
    json["rendered"] = text;
    json["prefix"] = result.generation_prompt;
    json["calls"] = common_json::array();
    const common_chat_parser_params parser(result);
    const auto parsed = common_chat_peg_parse(result.parser, common_chat_input(text), false, parser);
    for (const auto & call : parsed.tool_calls) {
        common_json item = common_json::object();
        item["name"] = call.name;
        item["arguments"] = call.arguments;
        json["calls"].push_back(std::move(item));
    }
    return json;
}
} // namespace

extern "C" char * history_input() { return input; }
extern "C" const char * history_output() { return output.c_str(); }
extern "C" int history_run(int size) try {
    output.clear();
    if (size <= 0 || static_cast<size_t>(size) >= limit) { return -1; }
    output = roundtrip(common_json::parse(std::string(input, size))).dump();
    return output.size() < limit ? static_cast<int>(output.size()) : -1;
} catch (...) {
    output.clear();
    return -2;
}

#ifndef __EMSCRIPTEN__
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty() || line.size() >= limit) { return 1; }
        line.copy(input, line.size());
        if (history_run(static_cast<int>(line.size())) < 0) { return 2; }
        std::cout << output << "\n";
    }
    return 0;
}
#endif
