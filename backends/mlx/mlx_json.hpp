// Minimal JSON parser shared by the MLX configuration and tokenizer loaders.
//
// The CUDA/CPU safetensors adapter carries an equivalent private parser.  The
// MLX backend is macOS-only and does not link the CUDA translation units, so
// this header keeps the backend self-contained while preserving the same
// permissive number/string handling used by the existing safetensors code.
#pragma once

#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace zeromoe::mlx::json {

enum class Type { Null, Number, String, Array, Object };

struct Value {
  Type type = Type::Null;
  std::string string_value;
  double number_value = 0.0;
  std::vector<Value> array_value;
  std::unordered_map<std::string, Value> object_value;

  bool is_null() const { return type == Type::Null; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const Value *find(const std::string &key) const {
    if (type != Type::Object)
      return nullptr;
    auto it = object_value.find(key);
    return it == object_value.end() ? nullptr : &it->second;
  }
};

inline std::string trim(const std::string &s) {
  const char *ws = " \t\r\n";
  const size_t first = s.find_first_not_of(ws);
  if (first == std::string::npos)
    return {};
  const size_t last = s.find_last_not_of(ws);
  return s.substr(first, last - first + 1);
}

inline std::string unescape_json_string(const std::string &in) {
  std::string out;
  out.reserve(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i] != '\\' || i + 1 >= in.size()) {
      out.push_back(in[i]);
      continue;
    }
    const char c = in[++i];
    switch (c) {
    case '"': out.push_back('"'); break;
    case '\\': out.push_back('\\'); break;
    case '/': out.push_back('/'); break;
    case 'b': out.push_back('\b'); break;
    case 'f': out.push_back('\f'); break;
    case 'n': out.push_back('\n'); break;
    case 'r': out.push_back('\r'); break;
    case 't': out.push_back('\t'); break;
    case 'u': {
      if (i + 4 >= in.size()) {
        out.push_back('u');
        break;
      }
      unsigned code = 0;
      bool ok = true;
      for (int k = 1; k <= 4; ++k) {
        const char h = in[i + k];
        code <<= 4;
        if (h >= '0' && h <= '9') code |= unsigned(h - '0');
        else if (h >= 'a' && h <= 'f') code |= unsigned(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') code |= unsigned(h - 'A' + 10);
        else { ok = false; break; }
      }
      if (!ok) {
        out.push_back('u');
        break;
      }
      i += 4;
      if (code <= 0x7F) {
        out.push_back(static_cast<char>(code));
      } else if (code <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((code >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
      } else {
        out.push_back(static_cast<char>(0xE0 | ((code >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
      }
      break;
    }
    default: out.push_back(c); break;
    }
  }
  return out;
}

class Parser {
public:
  explicit Parser(const std::string &input) : input_(input), pos_(0) {}

  Value parse() {
    Value v = parse_value();
    skip_ws();
    if (pos_ != input_.size())
      throw std::runtime_error("Unexpected trailing JSON data");
    return v;
  }

private:
  char peek() const { return pos_ < input_.size() ? input_[pos_] : '\0'; }

  void skip_ws() {
    while (pos_ < input_.size() &&
           std::isspace(static_cast<unsigned char>(input_[pos_])))
      ++pos_;
  }

  bool consume(char expected) {
    skip_ws();
    if (peek() != expected)
      return false;
    ++pos_;
    return true;
  }

  std::string parse_string() {
    if (!consume('"'))
      throw std::runtime_error("Expected string");
    std::string out;
    while (pos_ < input_.size()) {
      const char c = input_[pos_++];
      if (c == '"')
        return unescape_json_string(out);
      if (c == '\\') {
        if (pos_ >= input_.size())
          throw std::runtime_error("Unterminated escape");
        out.push_back('\\');
        out.push_back(input_[pos_++]);
      } else if (static_cast<unsigned char>(c) < 0x20) {
        throw std::runtime_error("Unescaped control character in string");
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated string");
  }

  Value parse_number() {
    const size_t start = pos_;
    if (peek() == '-')
      ++pos_;
    while (pos_ < input_.size() &&
           std::isdigit(static_cast<unsigned char>(input_[pos_])))
      ++pos_;
    if (peek() == '.') {
      ++pos_;
      while (pos_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[pos_])))
        ++pos_;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++pos_;
      if (peek() == '+' || peek() == '-')
        ++pos_;
      while (pos_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[pos_])))
        ++pos_;
    }
    Value v;
    v.type = Type::Number;
    v.number_value = std::stod(input_.substr(start, pos_ - start));
    return v;
  }

  Value parse_array() {
    Value v;
    v.type = Type::Array;
    if (!consume('['))
      throw std::runtime_error("Expected [");
    skip_ws();
    if (consume(']'))
      return v;
    while (true) {
      v.array_value.push_back(parse_value());
      skip_ws();
      if (consume(','))
        continue;
      if (consume(']'))
        break;
      throw std::runtime_error("Expected , or ] in array");
    }
    return v;
  }

  Value parse_object() {
    Value v;
    v.type = Type::Object;
    if (!consume('{'))
      throw std::runtime_error("Expected {");
    skip_ws();
    if (consume('}'))
      return v;
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      if (!consume(':'))
        throw std::runtime_error("Expected : after object key");
      v.object_value.emplace(std::move(key), parse_value());
      skip_ws();
      if (consume(','))
        continue;
      if (consume('}'))
        break;
      throw std::runtime_error("Expected , or } in object");
    }
    return v;
  }

  Value parse_value() {
    skip_ws();
    const char c = peek();
    if (c == '{')
      return parse_object();
    if (c == '[')
      return parse_array();
    if (c == '"') {
      Value v;
      v.type = Type::String;
      v.string_value = parse_string();
      return v;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c)))
      return parse_number();
    if (input_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      Value v;
      v.type = Type::String;
      v.string_value = "true";
      return v;
    }
    if (input_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      Value v;
      v.type = Type::String;
      v.string_value = "false";
      return v;
    }
    if (input_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return {};
    }
    throw std::runtime_error("Unsupported JSON value");
  }

  const std::string &input_;
  size_t pos_;
};

inline uint64_t uint64_or(const Value *v, uint64_t fallback) {
  if (!v)
    return fallback;
  if (v->type == Type::Number)
    return static_cast<uint64_t>(v->number_value);
  if (v->type == Type::String) {
    try {
      return std::stoull(v->string_value);
    } catch (...) {
      return fallback;
    }
  }
  return fallback;
}

inline int int_or(const Value *v, int fallback) {
  if (!v)
    return fallback;
  if (v->type == Type::Number)
    return static_cast<int>(v->number_value);
  if (v->type == Type::String) {
    try {
      return std::stoi(v->string_value);
    } catch (...) {
      return fallback;
    }
  }
  return fallback;
}

inline float float_or(const Value *v, float fallback) {
  if (!v)
    return fallback;
  if (v->type == Type::Number)
    return static_cast<float>(v->number_value);
  if (v->type == Type::String) {
    try {
      return std::stof(v->string_value);
    } catch (...) {
      return fallback;
    }
  }
  return fallback;
}

inline bool bool_or(const Value *v, bool fallback) {
  if (!v)
    return fallback;
  if (v->type == Type::String) {
    if (v->string_value == "true")
      return true;
    if (v->string_value == "false")
      return false;
  }
  if (v->type == Type::Number)
    return v->number_value != 0.0;
  return fallback;
}

inline std::vector<int64_t> int_array(const Value *v) {
  std::vector<int64_t> out;
  if (!v || v->type != Type::Array)
    return out;
  for (const auto &e : v->array_value) {
    if (e.type == Type::Number)
      out.push_back(static_cast<int64_t>(e.number_value));
    else if (e.type == Type::String) {
      try {
        out.push_back(std::stoll(e.string_value));
      } catch (...) {
      }
    }
  }
  return out;
}

} // namespace zeromoe::mlx::json
