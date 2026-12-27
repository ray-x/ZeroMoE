#include "server/chat_template.hpp"

#include <algorithm>

namespace zeromoe::server {
namespace {
// Python json.dumps(ensure_ascii=False): ", " and ": " separators, which is how the HF template's tojson prints.
std::string py_json(const Json &j) {
    if (j.is_object()) {
        std::string s = "{";
        bool first = true;
        for (const auto &[k, v] : j.items()) {
            if (!first) s += ", ";
            first = false;
            s += Json(k).dump() + ": " + py_json(v);
        }
        return s + "}";
    }
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) s += (i ? ", " : "") + py_json(j[i]);
        return s + "]";
    }
    return j.dump(-1, ' ', false);
}
std::string trim(const std::string &s) {
    const char *ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    return a == std::string::npos ? std::string() : s.substr(a, s.find_last_not_of(ws) - a + 1);
}

// The Qwen4 chat template (the GGUF's tokenizer.chat_template), rendered by hand. Checked against the Jinja
// template on the same input in server/tests.cpp. Tool schemas keep nlohmann's sorted key order below the top
// level, where Jinja keeps the client's order.
std::vector<Segment> render_qwen4(const Request &request, bool thinking, const std::string &default_system,
                                  const std::string &effort_setting) {
    std::vector<Segment> out;
    auto text = [&](std::string s) { out.push_back({Marker::Text, std::move(s)}); };
    auto mark = [&](Marker m) { out.push_back({m, {}}); };
    // The template accepts xhigh, high, low and off.
    std::string effort = "off";
    if (thinking)
        effort = effort_setting == "max" || effort_setting == "xhigh" ? "xhigh"
               : effort_setting == "low" || effort_setting == "minimal" ? "low" : "high";
    std::string system = "system\nReasoning effort is set to " + effort + ".";
    if (!request.tools.empty()) {
        system += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                  "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto &tool : request.tools) {
            std::string fn = "{\"name\": " + Json(tool.name).dump(-1, ' ', false);
            if (!tool.description.empty()) fn += ", \"description\": " + Json(tool.description).dump(-1, ' ', false);
            fn += ", \"parameters\": " + py_json(tool.schema) + "}";
            system += "{\"type\": \"function\", \"function\": " + fn + "}\n";
        }
        system += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                  "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                  "</parameter>\n</function>\n</tool_call>";
    }
    mark(Marker::ImStart);
    text(system);
    mark(Marker::ImEnd);
    text("\n");
    std::vector<Message> messages = request.messages;
    if (!default_system.empty()) messages.insert(messages.begin(), {"system", {{BlockType::Text, default_system}}});
    auto turn = [&](const std::string &role, const std::string &content, bool tool) {
        mark(Marker::ImStart);
        text(role + "\n" + content + (tool ? "\n" : ""));
        mark(Marker::ImEnd);
        text("\n");
    };
    for (const auto &m : messages) {
        if (m.role == "assistant") {
            std::string reasoning, content, calls;
            for (const auto &b : m.blocks) {
                if (b.type == BlockType::Thinking) reasoning += b.text;
                else if (b.type == BlockType::Text) content += b.text;
                else if (b.type == BlockType::ToolUse) {
                    calls += "<tool_call>\n<function=" + b.name + ">\n";
                    for (const auto &k : argument_keys(b)) {
                        const Json &v = b.arguments[k];
                        calls += "<parameter=" + k + ">\n" + (v.is_string() ? v.get<std::string>() : py_json(v)) +
                                 "\n</parameter>\n";
                    }
                    calls += "</function>\n</tool_call>";
                }
            }
            mark(Marker::ImStart);
            text("assistant\n");
            mark(Marker::ThinkStart);
            text(trim(reasoning));
            mark(Marker::ThinkEnd);
            text(trim(content) + calls);
            mark(Marker::ImEnd);
            text("\n");
            continue;
        }
        // Every tool result is a turn of its own; the text around them stays in the message's role.
        std::string pending;
        bool any_result = false;
        for (const auto &b : m.blocks) {
            if (b.type == BlockType::ToolResult) {
                if (!pending.empty()) turn(m.role, pending, false);
                pending.clear();
                turn("tool", b.text, true);
                any_result = true;
            } else if (b.type == BlockType::Text) pending += b.text;
        }
        if (!pending.empty() || !any_result) turn(m.role, pending, false);
    }
    mark(Marker::ImStart);
    text("assistant\n");
    mark(Marker::ThinkStart);
    if (effort == "off") mark(Marker::ThinkEnd);
    return out;
}

// Ling 3.1's own template ("Bailing V3"), without tools. messages.front() is the system message.
std::vector<Segment> render_bailing(const std::vector<Message> &messages, bool thinking) {
  std::vector<Segment> out;
  auto text = [&](std::string s) {
    if (!s.empty()) out.push_back({Marker::Text, std::move(s)});
  };
  auto mark = [&](Marker m) { out.push_back({m, {}}); };
  auto role = [&](const char *name) {
    mark(Marker::RoleOpen);
    text(name);
    mark(Marker::RoleClose);
  };
  auto strip = [](std::string s, bool both) {
    s.erase(0, std::min(s.find_first_not_of('\n'), s.size()));
    if (both) s.erase(s.find_last_not_of('\n') + 1);
    return s;
  };
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto &m = messages[i];
    std::string content, reasoning;
    for (const auto &b : m.blocks) {
      if (b.type == BlockType::Text)
        content += b.text;
      else if (b.type == BlockType::Thinking)
        reasoning += b.text;
      else
        throw ApiError(400, b.type == BlockType::ToolUse ? "unsupported tool history"
                                                         : "unsupported tool result");
    }
    if (m.role == "assistant") {
      role("ASSISTANT");
      text("\n");
      mark(Marker::ThinkStart);
      text(strip(reasoning, true));
      mark(Marker::ThinkEnd);
      text(reasoning.empty() ? content : strip(content, false));
    } else {
      role(m.role == "system" ? "SYSTEM" : "HUMAN");
      if (i == 0 && content.find("detailed thinking on") == std::string::npos &&
          content.find("detailed thinking off") == std::string::npos)
        content += (content.empty() ? "" : "\n") +
                   std::string(thinking ? "detailed thinking on" : "detailed thinking off");
      text(content);
    }
    mark(Marker::RoleEnd);
  }
  role("ASSISTANT");
  text("\n");
  mark(Marker::ThinkStart);
  if (!thinking) mark(Marker::ThinkEnd);
  return out;
}
}

std::vector<Segment> render_chat(const Request &request, TemplateKind kind, bool thinking,
                                 const std::string &default_system, const std::string &effort) {
    if (kind == TemplateKind::Qwen4) return render_qwen4(request, thinking, default_system, effort);
    std::vector<Segment> out;
    auto text = [&](std::string s) { out.push_back({Marker::Text, std::move(s)}); };
    auto mark = [&](Marker m) { out.push_back({m, {}}); };
    std::vector<Message> messages = request.messages;
    if (!default_system.empty()) {
        if (!messages.empty() && messages.front().role == "system")
            messages.front().blocks.insert(messages.front().blocks.begin(), {BlockType::Text, default_system + "\n\n"});
        else messages.insert(messages.begin(), {"system", {{BlockType::Text, default_system}}});
    }
    if (!request.tools.empty() && kind != TemplateKind::Qwen)
        throw ApiError(400, "tool rendering is only supported for Qwen ChatML");
    if (kind == TemplateKind::Bailing) {
      if (messages.empty() || messages.front().role != "system")
        messages.insert(messages.begin(), {"system", {}});
      return render_bailing(messages, thinking);
    }
    if (kind == TemplateKind::Qwen) {
        std::string instructions;
        if (thinking)
            instructions = "Reasoning effort is set to xhigh. Please think carefully through "
                           "the task, validate key assumptions, consider plausible alternatives, "
                           "and prioritize correctness, consistency, and clarity in the final answer.";
        if (!request.tools.empty()) {
            if (!instructions.empty()) instructions += "\n\n";
            instructions += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
            for (const auto &tool : request.tools)
                instructions += "\n" + Json({{"type", "function"}, {"function",
                    {{"name", tool.name}, {"description", tool.description}, {"parameters", tool.schema}}}}).dump();
            instructions += "\n</tools>\n\nFor each function call, return a json object with function name "
                            "and arguments within <tool_call></tool_call> XML tags:\n"
                            "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
        }
        if (!instructions.empty()) {
            if (!messages.empty() && messages.front().role == "system")
                messages.front().blocks.insert(messages.front().blocks.begin(), {BlockType::Text, instructions + "\n\n"});
            else messages.insert(messages.begin(), {"system", {{BlockType::Text, instructions}}});
        }
    }
    if (kind == TemplateKind::Glm || kind == TemplateKind::GlmFlash) {
        mark(Marker::Gmask);
        mark(Marker::Sop);
        if (kind == TemplateKind::GlmFlash && thinking)
            text("<|system|>Reasoning Effort: " + std::string(effort == "low" ? "Low" : effort == "high" ? "High" : "Max"));
    }
    if (kind == TemplateKind::DeepSeek) mark(Marker::Bos);
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto &m = messages[i];
        bool tool_result = !m.blocks.empty() && m.blocks.front().type == BlockType::ToolResult;
        bool previous_tool = i > 0 && !messages[i - 1].blocks.empty() &&
                             messages[i - 1].blocks.front().type == BlockType::ToolResult;
        bool next_tool = i + 1 < messages.size() && !messages[i + 1].blocks.empty() &&
                         messages[i + 1].blocks.front().type == BlockType::ToolResult;
        if (kind == TemplateKind::Qwen || kind == TemplateKind::MiMo) {
            if (!(tool_result && previous_tool)) {
                mark(Marker::ImStart);
                text((tool_result ? "user" : m.role) + "\n");
            }
        } else if (kind == TemplateKind::Glm || kind == TemplateKind::GlmFlash) {
            if (m.role == "system") text("<|system|>");
            else mark(m.role == "user" ? Marker::User : Marker::Assistant);
            if (kind == TemplateKind::Glm) text("\n");
        } else if (m.role != "system") {
            mark(m.role == "user" ? Marker::User : Marker::Assistant);
        }
        for (const auto &b : m.blocks) {
            if (b.type == BlockType::Text) text(b.text);
            else if (b.type == BlockType::Thinking) {
                // Prior reasoning is not part of Qwen's next-turn assistant content.
                if (kind != TemplateKind::Qwen) text("<think>" + b.text + "</think>");
            } else if (b.type == BlockType::ToolUse) {
                if (kind != TemplateKind::Qwen) throw ApiError(400, "unsupported tool history");
                text("\n<tool_call>\n" + Json({{"name", b.name}, {"arguments", b.arguments}}).dump() + "\n</tool_call>");
            } else {
                if (kind != TemplateKind::Qwen) throw ApiError(400, "unsupported tool result");
                text("\n<tool_response>\n" + b.text + "\n</tool_response>");
            }
        }
        if (kind == TemplateKind::Qwen || kind == TemplateKind::MiMo) {
            if (!(tool_result && next_tool)) {
                mark(Marker::ImEnd);
                if (kind == TemplateKind::Qwen) text("\n");
            }
        } else if (kind == TemplateKind::DeepSeek && m.role == "assistant")
          mark(Marker::Eos);
    }
    if (kind == TemplateKind::Qwen || kind == TemplateKind::MiMo) {
        mark(Marker::ImStart);
        text("assistant\n");
        if (kind == TemplateKind::Qwen) {
            mark(Marker::ThinkStart);
            text(thinking ? "\n" : "\n\n");
            if (!thinking) { mark(Marker::ThinkEnd); text("\n\n"); }
        } else if (!thinking) {
          mark(Marker::ThinkStart);
          mark(Marker::ThinkEnd);
        }
    } else {
        mark(Marker::Assistant);
        if (kind == TemplateKind::Glm) text("\n");
        else if (kind == TemplateKind::GlmFlash) {
            mark(Marker::ThinkStart);
            if (!thinking) mark(Marker::ThinkEnd);
        } else mark(Marker::ThinkEnd);
    }
    return out;
}
}
