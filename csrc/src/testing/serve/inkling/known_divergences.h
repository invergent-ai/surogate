#pragma once

// Where the native Inkling-2 parser deliberately differs from vLLM's reading, which the parser vectors record as vLLM
// returned it (the vectors are not edited). The tests compare against vLLM's reading with these corrections applied.

#include <cstdio>
#include <string>
#include <string_view>

namespace sinfer::test::inkling {

/// vLLM's expected arguments of `call` in vector `case_name`, corrected for the native parser's deliberate
/// differences:
///   1. A JSON null stays null whatever type the tool schema declares. vLLM's _coerce_value turns it into the string
///      "null" for a schema whose types include string but not null / object / array (vector p-coerce-3: "s": null
///      with "s": {"type": "string"}).
[[nodiscard]] inline std::string expected_arguments(std::string_view case_name, std::size_t call, std::string args) {
    if (case_name == "p-coerce-3" && call == 0) {
        const std::string vllm = "\"s\": \"null\"", native = "\"s\": null";
        const auto at = args.find(vllm);
        if (at == std::string::npos) {
            std::fprintf(stderr, "known_divergences: p-coerce-3 no longer holds vLLM's %s; update this mapping\n",
                         vllm.c_str());
        } else {
            args.replace(at, vllm.size(), native);
        }
    }
    return args;
}

} // namespace sinfer::test::inkling
