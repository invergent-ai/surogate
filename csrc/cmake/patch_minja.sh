#!/usr/bin/env bash
# Jinja features real chat templates use that minja does not implement. Each patch is guarded on
# its own, so applying one does not skip the other, and re-running is a no-op: FetchContent
# re-runs this step whenever it re-populates the source.
set -eu
header="include/minja/minja.hpp"
[ -f "$header" ] || { echo "patch_minja: $header not found in $(pwd)" >&2; exit 1; }

# 1. Jinja2's `undefined` test. minja has `defined` but not its negation, and the Qwen3.5/3.6/3.8
#    templates open with `{%- if enable_thinking is undefined or ... %}`. minja already evaluates
#    `defined` as "not null", so this is the one missing line.
if ! grep -q 'name == "undefined"' "$header"; then
  sed -i '/if (name == "defined") return !l.is_null();/a\              if (name == "undefined") return l.is_null();' "$header"
  grep -q 'name == "undefined"' "$header" || {
    echo "patch_minja: the 'defined' anchor was not found" >&2; exit 1; }
fi

# 2. An integer attribute. Jinja2 reads `m.content.0.type` as `m.content[0].type`, and GLM-5.3's
#    template writes it that way. minja's `.` branch parses an identifier and nothing else, so
#    the integer case goes ahead of it -- where Jinja's own grammar puts it.
if ! grep -q 'attribute_index_tok' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
old = """        } else if (!consumeToken(".").empty()) {
            auto identifier = parseIdentifier();
            if (!identifier) throw std::runtime_error("Expected identifier in subscript");
"""
new = """        } else if (!consumeToken(".").empty()) {
            static std::regex attribute_index_tok(R"(\\d+)");
            auto attribute_index = consumeToken(attribute_index_tok, SpaceHandling::Keep);
            if (!attribute_index.empty()) {
              auto key = std::make_shared<LiteralExpr>(get_location(),
                                                       Value(static_cast<int64_t>(std::stoll(attribute_index))));
              value = std::make_shared<SubscriptExpr>(get_location(), std::move(value),
                                                      std::move(key));
              consumeSpaces();
              continue;
            }
            auto identifier = parseIdentifier();
            if (!identifier) throw std::runtime_error("Expected identifier in subscript");
"""
assert text.count(old) == 1, "patch_minja: the numeric-attribute anchor was not found"
open(path, "w").write(text.replace(old, new))
PY
  grep -q 'attribute_index_tok' "$header" || {
    echo "patch_minja: the numeric attribute patch did not apply" >&2; exit 1; }
fi

# 3. Adjacent string literals. Jinja2 concatenates `"a" "b"` the way Python does, and Gemma 4's
#    E-series template writes a long `raise_exception(...)` message that way -- three literals on
#    three lines inside one call. minja's constant parser takes the first and then finds a string
#    where it expects `,` or `)`, so the whole template fails to *parse*, at load, even for a
#    request that never renders it.
if ! grep -q 'adjacent string literal' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
old = """      if (*it == '"' || *it == '\\'') {
        auto str = parseString();
        if (str) return std::make_shared<Value>(*str);
      }
"""
new = """      if (*it == '"' || *it == '\\'') {
        auto str = parseString();
        if (str) {
          // Jinja2 concatenates an adjacent string literal, as Python does. Consume the run.
          for (;;) {
            auto mark = it;
            consumeSpaces();
            if (it == end || (*it != '"' && *it != '\\'')) { it = mark; break; }
            auto next = parseString();
            if (!next) { it = mark; break; }
            *str += *next;
          }
          return std::make_shared<Value>(*str);
        }
      }
"""
assert text.count(old) == 1, "patch_minja: the string-literal anchor was not found"
open(path, "w").write(text.replace(old, new))
PY
  grep -q 'adjacent string literal' "$header" || {
    echo "patch_minja: the adjacent string literal patch did not apply" >&2; exit 1; }
fi

# 4. Integer string subscripts. GLM checks `m.content[0].output is defined` to distinguish
#    text tool results from structured output lists. Returning null for string[0] makes
#    the following attribute lookup throw. Jinja returns one Unicode character, whose
#    missing `output` attribute correctly fails the `defined` test.
if ! grep -q 'Jinja string subscripts index Unicode characters' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
old = """  Value get(const Value& key) {
    if (array_) {
"""
new = """  Value get(const Value& key) {
    if (is_string() && key.is_number_integer()) {
      // Jinja string subscripts index Unicode characters, including negative indices.
      // Stop at the requested character: GLM probes [0] even on long tool results.
      const auto& text = primitive_.get_ref<const std::string&>();
      auto index = key.get<int64_t>();
      auto continuation = [&](size_t pos) {
        return (static_cast<unsigned char>(text[pos]) & 0xc0) == 0x80;
      };
      size_t pos = index >= 0 ? 0 : text.size();
      while (index > 0 && pos < text.size()) {
        ++pos;
        while (pos < text.size() && continuation(pos)) ++pos;
        --index;
      }
      while (index < 0 && pos > 0) {
        --pos;
        while (pos > 0 && continuation(pos)) --pos;
        ++index;
      }
      if (index != 0 || pos >= text.size()) return Value();
      size_t end = pos + 1;
      while (end < text.size() && continuation(end)) ++end;
      return Value(text.substr(pos, end - pos));
    } else if (array_) {
"""
assert text.count(old) == 1, "patch_minja: the string-subscript anchor was not found"
open(path, "w").write(text.replace(old, new))
PY
fi

# 5. Python's whitespace for `trim` and argument-less `strip()`. Jinja's `trim` filter and the
#    `.strip()` / `.lstrip()` / `.rstrip()` methods are Python's str.strip(), which removes every
#    character str.isspace() accepts -- \v, \f, \x1c-\x1f, U+0085, U+00A0, U+1680, U+2000-U+200A,
#    U+2028, U+2029, U+202F, U+205F and U+3000 besides " \t\n\r". minja removed only those four, so
#    a message that starts or ends with, say, an ideographic space or a no-break space rendered
#    differently from transformers (and vLLM). Strips with explicit characters are unchanged.
if ! grep -q 'python_space_at' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
old = """static std::string strip(const std::string & s, const std::string & chars = "", bool left = true, bool right = true) {
  auto charset = chars.empty() ? " \\t\\n\\r" : chars;
"""
new = """// Byte length of the Python whitespace character (str.isspace) that starts at `pos`, else 0.
static size_t python_space_at(const std::string & s, size_t pos) {
  const auto at = [&](size_t i) { return i < s.size() ? static_cast<unsigned char>(s[i]) : 0u; };
  const unsigned b = at(pos);
  if (b == ' ' || (b >= 0x09 && b <= 0x0d) || (b >= 0x1c && b <= 0x1f)) return 1;
  if (b == 0xc2 && (at(pos + 1) == 0x85 || at(pos + 1) == 0xa0)) return 2;
  if (b == 0xe1 && at(pos + 1) == 0x9a && at(pos + 2) == 0x80) return 3;
  if (b == 0xe2 && at(pos + 1) == 0x80 && ((at(pos + 2) >= 0x80 && at(pos + 2) <= 0x8a) ||
                                           at(pos + 2) == 0xa8 || at(pos + 2) == 0xa9 || at(pos + 2) == 0xaf)) return 3;
  if (b == 0xe2 && at(pos + 1) == 0x81 && at(pos + 2) == 0x9f) return 3;
  if (b == 0xe3 && at(pos + 1) == 0x80 && at(pos + 2) == 0x80) return 3;
  return 0;
}

static std::string strip(const std::string & s, const std::string & chars = "", bool left = true, bool right = true) {
  if (chars.empty()) {
    size_t start = 0, end = s.size();
    while (left && start < end) {
      const size_t n = python_space_at(s, start);
      if (n == 0) break;
      start += n;
    }
    while (right && end > start) {
      size_t n = 0;
      for (size_t width = 1; width <= 3 && width <= end - start && n == 0; ++width) {
        if (python_space_at(s, end - width) == width) n = width;
      }
      if (n == 0) break;
      end -= n;
    }
    return s.substr(start, end - start);
  }
  auto charset = chars;
"""
assert text.count(old) == 1, "patch_minja: the strip anchor was not found"
open(path, "w").write(text.replace(old, new))
PY
  grep -q 'python_space_at' "$header" || {
    echo "patch_minja: the Python whitespace patch did not apply" >&2; exit 1; }
fi

# 6. Python's float repr. A template prints a float the way Python does: `tojson` through
#    json.dumps and `{{ x }}` / `| string` through str(), both repr() -- the shortest digits that
#    round-trip, correctly rounded, in fixed notation from 1e-4 up to 1e16 and with an exponent
#    outside it. nlohmann's grisu2 digits are sometimes not the correctly rounded ones and it
#    switches to an exponent a decade early (1e15 is "1e+15" there, "1000000000000000.0" in
#    Python); minja's str() used std::to_string ("1.000000").
if ! grep -q 'python_float_repr' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = """  /* Python-style string repr */
  static void dump_string("""
helper = """  /* Python's repr() of a float. */
  static std::string python_float_repr(double value) {
    if (!std::isfinite(value)) return json(value).dump();
    char buffer[64];
    const auto written = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::scientific);
    const std::string scientific(buffer, written.ptr);
    const bool negative = scientific[0] == '-';
    const size_t exponent_at = scientific.find('e');
    std::string digits;
    for (size_t k = negative ? 1 : 0; k < exponent_at; ++k) {
      if (scientific[k] != '.') digits += scientific[k];
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int exponent = std::stoi(scientific.substr(exponent_at + 1));
    std::string out = negative ? "-" : "";
    if (exponent >= 16 || exponent < -4) {
      out += digits.substr(0, 1);
      if (digits.size() > 1) out += "." + digits.substr(1);
      char tail[16];
      std::snprintf(tail, sizeof tail, "e%c%02d", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
      return out + tail;
    }
    if (exponent < 0) return out + "0." + std::string(static_cast<size_t>(-exponent - 1), '0') + digits;
    const size_t whole = static_cast<size_t>(exponent) + 1;
    std::string integer = digits.substr(0, std::min(whole, digits.size()));
    integer.resize(whole, '0');
    return out + integer + "." + (digits.size() > whole ? digits.substr(whole) : "0");
  }

"""
assert text.count(anchor) == 1, "patch_minja: the float-repr anchor was not found"
text = text.replace(anchor, helper + anchor)
old_dump = """    } else {
      out << primitive_.dump();
    }
  }
"""
new_dump = """    } else if (primitive_.is_number_float()) {
      out << python_float_repr(primitive_.get<double>());
    } else {
      out << primitive_.dump();
    }
  }
"""
assert text.count(old_dump) == 1, "patch_minja: the dump anchor was not found"
text = text.replace(old_dump, new_dump)
old_str = """    if (is_number_float()) return std::to_string(get<double>());
"""
new_str = """    if (is_number_float()) return python_float_repr(get<double>());
"""
assert text.count(old_str) == 1, "patch_minja: the to_str anchor was not found"
text = text.replace(old_str, new_str)
include_anchor = "#include <algorithm>\n"
assert include_anchor in text, "patch_minja: the include anchor was not found"
text = text.replace(include_anchor, include_anchor + "#include <charconv>\n#include <cmath>\n", 1)
open(path, "w").write(text)
PY
  grep -q 'python_float_repr' "$header" || {
    echo "patch_minja: the float repr patch did not apply" >&2; exit 1; }
fi

# 4. Jinja2's `sort` filter. Qwen4's chat template orders a run of tool results by their call
#    position with `| sort(attribute='position')`; minja has `dictsort` but no `sort`, so the
#    render failed ("Value is not callable: null"). Jinja2 semantics: a stable ascending sort of
#    the items, keyed on an attribute when one is named, strings compared case-insensitively
#    unless case_sensitive, reversed when reverse.
if ! grep -q 'globals.set("sort"' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = '  globals.set("join", simple_function("join", { "items", "d" }'
assert text.count(anchor) == 1, "patch_minja: the join anchor was not found"
sort_filter = r'''  globals.set("sort", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    if (args.args.size() != 1) throw std::runtime_error("sort expects one positional argument");
    auto & items = args.args[0];
    if (!items.is_array()) throw std::runtime_error("sort expects a list");
    bool reverse = false, case_sensitive = false;
    Value attribute;
    for (auto & [name, value] : args.kwargs) {
      if (name == "reverse") reverse = value.to_bool();
      else if (name == "case_sensitive") case_sensitive = value.to_bool();
      else if (name == "attribute") attribute = value;
      else throw std::runtime_error("sort: unknown argument " + name);
    }
    std::vector<Value> values;
    for (size_t i = 0, n = items.size(); i < n; ++i) values.push_back(items.at(i));
    auto key = [&](Value item) -> Value {
      Value k = attribute.is_null() ? item : item.get(attribute);
      if (!case_sensitive && k.is_string()) {
        auto s = k.get<std::string>();
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
        return Value(s);
      }
      return k;
    };
    std::stable_sort(values.begin(), values.end(), [&](const Value & a, const Value & b) {
      return reverse ? key(b) < key(a) : key(a) < key(b);
    });
    auto res = Value::array();
    for (auto & v : values) res.push_back(v);
    return res;
  }));
'''
text = text.replace(anchor, sort_filter + anchor, 1)
open(path, "w").write(text)
PY
  grep -q 'globals.set("sort"' "$header" || {
    echo "patch_minja: the sort filter patch did not apply" >&2; exit 1; }
fi

# 9. Jinja2's `sameas` test, which takes an argument: `x is sameas false` is Python's `x is False`. Muse-Glimmer
#    1.5's template tells a tool's `defer_loading: false` from an absent one that way. minja reads one bare name
#    after `is`, so `sameas false` stops the parse. The test becomes a call of a hidden global that holds for the
#    same kind of primitive with the same value -- what identity means for the singletons templates compare with
#    (true, false, none) -- and for the very same list, mapping or callable.
if ! grep -q '__minja_sameas' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
old = """              auto identifier = parseIdentifier();
              if (!identifier) throw std::runtime_error("Expected identifier after 'is' keyword");
"""
new = """              auto identifier = parseIdentifier();
              if (!identifier) throw std::runtime_error("Expected identifier after 'is' keyword");
              if (identifier->get_name() == "sameas") {
                auto other = parseStringConcat();
                if (!other) throw std::runtime_error("Expected an argument after 'sameas'");
                ArgumentsExpression sameas_args;
                sameas_args.args.push_back(std::move(left));
                sameas_args.args.push_back(std::move(other));
                std::shared_ptr<Expression> call = std::make_shared<CallExpr>(
                    location, std::make_shared<VariableExpr>(location, "__minja_sameas"), std::move(sameas_args));
                if (negated) {
                  call = std::make_shared<UnaryOpExpr>(location, std::move(call), UnaryOpExpr::Op::LogicalNot);
                }
                return call;
              }
"""
assert text.count(old) == 1, "patch_minja: the 'is' anchor was not found"
text = text.replace(old, new)
anchor = '  globals.set("raise_exception",'
assert text.count(anchor) == 1, "patch_minja: the globals anchor was not found"
sameas = '''  globals.set("__minja_sameas", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    if (args.args.size() != 2 || !args.kwargs.empty()) throw std::runtime_error("sameas expects one argument");
    const auto & a = args.args[0];
    const auto & b = args.args[1];
    if (a.is_null() || b.is_null()) return Value(a.is_null() && b.is_null());
    if (a.is_boolean() || b.is_boolean()) return Value(a.is_boolean() && b.is_boolean() && a.to_bool() == b.to_bool());
    if (a.is_primitive() && b.is_primitive()) {
      return Value(a.is_string() == b.is_string() && a.is_number_integer() == b.is_number_integer() && a == b);
    }
    return Value(a.is_array() == b.is_array() && a.is_object() == b.is_object() && a.is_callable() == b.is_callable() &&
                 a == b);
  }));
'''
open(path, "w").write(text.replace(anchor, sameas + anchor, 1))
PY
  grep -q '__minja_sameas' "$header" || { echo "patch_minja: the sameas patch did not apply" >&2; exit 1; }
fi

# 10. `unique`'s keywords. Jinja2's `unique(case_sensitive=false, attribute=none)` folds case by default; minja's
#     takes the list alone, so Muse-Glimmer 1.5's `names | unique(case_sensitive=true)` fails to render.
if ! grep -q 'unique: unknown argument' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
start = text.index('  globals.set("unique", simple_function("unique", { "items" },')
end = text.index('  }));\n', start) + len('  }));\n')
unique = '''  globals.set("unique", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    if (args.args.size() != 1) throw std::runtime_error("unique expects one positional argument");
    auto & items = args.args[0];
    if (!items.is_array()) throw std::runtime_error("object is not iterable");
    bool case_sensitive = false;
    Value attribute;
    for (auto & [name, value] : args.kwargs) {
      if (name == "case_sensitive") case_sensitive = value.to_bool();
      else if (name == "attribute") attribute = value;
      else throw std::runtime_error("unique: unknown argument " + name);
    }
    std::unordered_set<Value> seen;
    auto result = Value::array();
    for (size_t i = 0, n = items.size(); i < n; i++) {
      Value key = attribute.is_null() ? items.at(i) : items.at(i).get(attribute);
      if (!case_sensitive && key.is_string()) {
        auto s = key.get<std::string>();
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
        key = Value(s);
      }
      if (seen.insert(key).second) result.push_back(items.at(i));
    }
    return result;
  }));
'''
open(path, "w").write(text[:start] + unique + text[end:])
PY
  grep -q 'unique: unknown argument' "$header" || { echo "patch_minja: the unique patch did not apply" >&2; exit 1; }
fi

# 11. Jinja2's `replace` filter. minja has the `str.replace()` method but no filter of that name, so
#     `value | replace('<|', '< |')` -- Muse-Glimmer 1.5's escaping of user text -- calls null. The filter is
#     Python's `str(value).replace(old, new, count)`: every occurrence left to right, without rescanning a
#     replacement, at most `count` times when given. An empty `old` (Python inserts between characters) is refused.
if ! grep -q 'globals.set("replace"' "$header"; then
  python3 - "$header" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = '  globals.set("string", simple_function("string",'
assert text.count(anchor) == 1, "patch_minja: the string-filter anchor was not found"
replace = '''  globals.set("replace", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    if (args.args.size() < 3 || args.args.size() > 4) throw std::runtime_error("replace expects old and new strings");
    Value count_value = args.args.size() == 4 ? args.args[3] : Value();
    for (auto & [name, value] : args.kwargs) {
      if (name == "count" && args.args.size() == 3) count_value = value;
      else throw std::runtime_error("replace: unknown argument " + name);
    }
    auto str = args.args[0].to_str();
    const auto before = args.args[1].to_str();
    const auto after = args.args[2].to_str();
    if (before.empty()) throw std::runtime_error("replace: an empty search string is not supported");
    int64_t count = count_value.is_null() ? -1 : count_value.get<int64_t>();
    std::string out;
    size_t pos = 0;
    for (size_t hit; count != 0 && (hit = str.find(before, pos)) != std::string::npos; --count) {
      out.append(str, pos, hit - pos).append(after);
      pos = hit + before.size();
    }
    return Value(out.append(str, pos, std::string::npos));
  }));
'''
open(path, "w").write(text.replace(anchor, replace + anchor, 1))
PY
  grep -q 'globals.set("replace"' "$header" || { echo "patch_minja: the replace filter patch did not apply" >&2; exit 1; }
fi
