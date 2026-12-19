// ATEM parameter markup for XGrammar's XML tool-call converter (JSONFormat::kAtemXML).
#include "json_schema_converter.h"
#include "text/grammar.h"

#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

ninfer::text::GrammarCompiler make_compiler() {
    std::vector<std::string> tokens;
    for (int i = 0; i < 256; ++i) tokens.emplace_back(1, static_cast<char>(i));
    tokens.emplace_back();
    return {std::move(tokens), {256}, 32 * 1024 * 1024};
}

bool accepts(ninfer::text::GrammarCompiler& compiler, const std::string& schema,
             std::string_view value) {
    auto matcher = compiler.compile_model(
        "atem-test:" + schema,
        [&] {
            auto grammar = xgrammar::JSONSchemaToGrammar(
                schema, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
                std::nullopt, false, xgrammar::JSONFormat::kAtemXML, {});
            return grammar;
        },
        {}, {});
    std::vector<std::uint32_t> words(matcher->mask_words());
    for (unsigned char c : value) {
        if (matcher->masks({}, words) || !(words[c / 32] & (1u << (c % 32)))) return false;
        matcher->accept(c);
        matcher->confirm();
    }
    return matcher->masks({}, words) == 0 && (words[256 / 32] & 1u);
}

std::string parameter(std::string_view name, std::string_view value) {
    return "<atem:parameter name=\"" + std::string(name) + "\">" + std::string(value) +
           "</atem:parameter>\n";
}
} // namespace

int main() {
    try {
        auto compiler = make_compiler();
        const std::string schema =
            R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},)"
            R"("tags":{"type":"array","items":{"type":"string"}}},"required":["city","days"],)"
            R"("additionalProperties":false})";
        require(xgrammar::JSONFormatFromString("atem_xml") == xgrammar::JSONFormat::kAtemXML,
                "atem_xml name is not registered");
        require(accepts(compiler, schema, parameter("city", "Taipei") + parameter("days", "3")),
                "plain parameters rejected");
        require(accepts(compiler, schema,
                        parameter("city", "a < b && \"c\" </atem:param>") + parameter("days", "3")),
                "raw string with markup characters rejected");
        require(accepts(compiler, schema,
                        parameter("city", "x") + parameter("days", "-12") +
                            parameter("tags", "[\"a\", \"b\"]")),
                "JSON array parameter rejected");
        require(!accepts(compiler, schema, parameter("city", "x") + parameter("days", "three")),
                "non-integer accepted for an integer parameter");
        require(!accepts(compiler, schema, "<atem:parameter name=\"city\">x</atem:parameter>"),
                "parameter without trailing newline accepted");
        require(!accepts(compiler, schema, parameter("nope", "x") + parameter("days", "1")),
                "undeclared key accepted with additionalProperties false");

        // Attribute names use the renderer's escaping for & " ' < >.
        const std::string odd = R"({"type":"object","properties":{"a\"b":{"type":"string"},)"
                                R"("c&d'e<f>":{"type":"string"}},"required":["a\"b","c&d'e<f>"],)"
                                R"("additionalProperties":false})";
        require(accepts(compiler, odd,
                        parameter("a&quot;b", "1") + parameter("c&amp;d&#39;e&lt;f&gt;", "2")),
                "escaped attribute names rejected");
        require(!accepts(compiler, odd, parameter("a\"b", "1") + parameter("c&d'e<f>", "2")),
                "unescaped attribute names accepted");

        // Free-form keys are attribute values and cannot contain a quote or a tag delimiter.
        const std::string open =
            R"({"type":"object","additionalProperties":{"type":"string"}})";
        require(accepts(compiler, open, parameter("any key", "v") + parameter("k2", "w")),
                "free-form key rejected");
        require(!accepts(compiler, open, parameter("bad\"key", "v")),
                "free-form key with quote accepted");
        std::cout << "atem xml format passed\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
