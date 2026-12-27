#pragma once
#include "server/types.hpp"

namespace zeromoe::server {
// Qwen4: the Qwen4 ChatML template (XML tool calls, <think> in every assistant turn); Qwen: the older JSON-tool ChatML.
enum class TemplateKind { Qwen, MiMo, Glm, GlmFlash, DeepSeek, Bailing, Qwen4 };
enum class Marker {
  Text,
  Bos,
  ImStart,
  ImEnd,
  Gmask,
  Sop,
  User,
  Assistant,
  RoleOpen,
  RoleClose,
  RoleEnd,
  Eos,
  ThinkStart,
  ThinkEnd
};
struct Segment {
    Marker marker;
    std::string text;
};
std::vector<Segment> render_chat(const Request &, TemplateKind, bool thinking,
                                 const std::string &default_system, const std::string &effort);
}
