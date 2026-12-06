#pragma once
#include "server/types.hpp"

namespace zeromoe::server {
// Keeps partial tags, UTF-8 code points, and tool JSON off the wire.
class OutputParser {
public:
    using Emit = std::function<void(const Block &)>;
    // xml_tools: the model writes <function=NAME><parameter=KEY>VALUE</parameter></function> (Qwen4) rather than JSON.
    OutputParser(bool thinking, const std::vector<Tool> &tools, Emit emit, bool xml_tools = false)
        : thinking_(thinking), xml_tools_(xml_tools), tools_(tools), emit_(std::move(emit)) {}
    void feed(const std::string &);
    void finish();
    bool has_tools() const { return has_tools_; }
private:
    void drain(bool final);
    void content(std::string);
    Block xml_call(const std::string &body) const;
    bool thinking_;
    bool xml_tools_ = false;
    bool in_tool_ = false;
    bool has_tools_ = false;
    std::vector<Tool> tools_;
    Emit emit_;
    std::string buffer_;
};
}
