// Mistral (tekken v15, Pixtral) image requests against vLLM / mistral_common: the [IMG] grid, the tower's input and
// the prompt (family/impl/frontend/pixtral_vision.h, mistral_render.h).
//
// Vectors in this directory, from gen_mistral_vision.py (vLLM's venv: mistral_common 2.0.0rc1, opencv 5.1.0):
//   vision_sizes.json     ImageEncoder._image_to_num_tokens
//   vision_payloads.json  procedural images (the formula is reproduced here) and vision_images/* through vLLM's server
//                         decode (ImageMediaIO): decoded RGB, float32 and bf16 payload hashes in merge order
//   vision_renders.json   chats with images -> mistral_common's ids or refusal, vLLM's placeholder scan
// Every check is bit for bit; a decoded image that differs from Pillow's (the JPEG decoder) is reported on its own line
// and its payload is then not compared. The renders need MISTRAL_TOKENIZER (the artifact's frontend/tokenizer.json)
// and are skipped without it. MISTRAL_VISION_CHATS (optional): a directory with chats_a16.json + img/ (prompt ids a
// running vLLM engine saw for real images, captured beside the engine parity runs) to render as well.
// CPU only, not linked to libsinfer.so. MISTRAL_VISION_VECTORS overrides this directory.

#include "family/impl/frontend/digest.h"
#include "family/impl/frontend/inkling_vision.h"
#include "family/impl/frontend/mistral_render.h"
#include "family/impl/frontend/pixtral_vision.h"
#include "family/impl/frontend/tokenizer.h"
#include "media/decode/decode.h"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace fi = sinfer::family::frontend_internal;
namespace ms = sinfer::family::frontend_internal::mistral;
namespace px = sinfer::family::frontend_internal::pixtral;
using fi::inkling::PyValue;

#ifndef MISTRAL_VISION_VECTORS_DIR
#define MISTRAL_VISION_VECTORS_DIR "."
#endif

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

int as_int(const PyValue& v) { return std::atoi(v.text.c_str()); }

std::string hex(std::span<const std::uint8_t> bytes) { return fi::sha256_hex(fi::sha256(bytes)); }

template <class T>
std::string hex_of(const std::vector<T>& values) {
    return hex({reinterpret_cast<const std::uint8_t*>(values.data()), values.size() * sizeof(T)});
}

// gen_mistral_vision.py pixels() / gradient().
std::vector<std::uint8_t> procedural(const std::string& kind, int width, int height, std::uint32_t seed) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(width) * height * 3);
    std::size_t at = 0;
    for (std::uint32_t y = 0; y < static_cast<std::uint32_t>(height); ++y) {
        for (std::uint32_t x = 0; x < static_cast<std::uint32_t>(width); ++x) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                if (kind == "gradient") {
                    out[at++] = static_cast<std::uint8_t>((3 * x + 2 * y + 85 * c) & 255U);
                    continue;
                }
                std::uint32_t v = (x * 73856093U) ^ (y * 19349663U) ^ (c * 83492791U) ^ seed;
                v *= 2654435761U;
                v ^= v >> 15U;
                out[at++] = static_cast<std::uint8_t>((v >> 24U) & 255U);
            }
        }
    }
    return out;
}

// The float32 values the payload rounds, in merge order (the vectors' f32_sha256).
std::vector<float> merged_f32(std::span<const std::uint8_t> rgb, int width, int height, px::TokenGrid grid) {
    const int w = grid.width_tokens * px::kTokenPixels, h = grid.height_tokens * px::kTokenPixels;
    const std::vector<float> resized = px::resize_area(rgb, width, height, w, h);
    std::vector<float> out;
    out.reserve(static_cast<std::size_t>(grid.patches()) * px::kPatchFeatures);
    for (int ty = 0; ty < grid.height_tokens; ++ty) {
        for (int tx = 0; tx < grid.width_tokens; ++tx) {
            for (int block = 0; block < 4; ++block) {
                const int y0 = (ty * 2 + block / 2) * 14, x0 = (tx * 2 + block % 2) * 14;
                for (int c = 0; c < 3; ++c) {
                    for (int py = 0; py < 14; ++py) {
                        for (int pxl = 0; pxl < 14; ++pxl) {
                            const float v = resized[(static_cast<std::size_t>(y0 + py) * w + x0 + pxl) * 3 + c];
                            out.push_back(px::normalized(v, c));
                        }
                    }
                }
            }
        }
    }
    return out;
}

// --- synthetic (always) ----------------------------------------------------------------------------------------------

ms::SpecialTokens synthetic_special() {
    const std::map<std::string, int, std::less<>> ids = {
        {"<s>", 1}, {"</s>", 2}, {"[INST]", 3}, {"[/INST]", 4}, {"[AVAILABLE_TOOLS]", 5}, {"[/AVAILABLE_TOOLS]", 6},
        {"[TOOL_RESULTS]", 7}, {"[/TOOL_RESULTS]", 8}, {"[TOOL_CALLS]", 9}, {"[IMG]", 10}, {"[IMG_BREAK]", 12},
        {"[IMG_END]", 13}, {"[SYSTEM_PROMPT]", 17}, {"[/SYSTEM_PROMPT]", 18}, {"[ARGS]", 32}, {"[CALL_ID]", 33},
        {"[THINK]", 34}, {"[/THINK]", 35}, {"[MODEL_SETTINGS]", 36}, {"[/MODEL_SETTINGS]", 37}};
    return ms::SpecialTokens::resolve([&](std::string_view s) -> std::optional<int> {
        const auto it = ids.find(s);
        return it == ids.end() ? std::nullopt : std::optional<int>(it->second);
    });
}

std::vector<int> byte_ids(std::string_view text) {
    std::vector<int> out;
    for (const unsigned char c : text) { out.push_back(1000 + c); }
    return out;
}

std::string spell(const std::vector<int>& ids) {
    std::string out;
    for (const int id : ids) {
        if (id >= 1000) { out += static_cast<char>(id - 1000); }
        else if (id == 10) { out += "I"; }
        else if (id == 12) { out += "|"; }
        else if (id == 13) { out += "$"; }
        else if (id == 3) { out += "[INST]"; }
        else if (id == 4) { out += "[/INST]"; }
        else if (id == 7) { out += "[TR]"; }
        else if (id == 8) { out += "[/TR]"; }
        else { out += "<" + std::to_string(id) + ">"; }
    }
    return out;
}

void synthetic_checks() {
    const ms::SpecialTokens special = synthetic_special();
    check(special.has_image_tokens(), "image tokens resolved");
    check(spell(ms::image_tokens({3, 2}, special)) == "III|III$", "image tokens 3 x 2");
    check(spell(ms::image_tokens({1, 1}, special)) == "I$", "image tokens 1 x 1");
    const auto render = [&](const char* messages, std::vector<ms::ImageGrid> grids, std::vector<std::size_t>* order = nullptr) {
        const PyValue m = fi::inkling::py_json_loads(messages);
        ms::EncodeOptions options;
        options.reasoning_effort = "low";
        const std::string text = spell(ms::render_chat(m, nullptr, options, byte_ids, special, grids, order));
        const std::size_t inst = text.find("[INST]");
        return inst == std::string::npos ? text : text.substr(inst);
    };
    const char* img = R"({"type":"image_url","image_url":{"url":"x"}})";
    const auto user = [&](const std::string& parts) { return "[{\"role\":\"user\",\"content\":[" + parts + "]}]"; };
    check(render(user(std::string(R"({"type":"text","text":"a"},)") + img).c_str(), {{2, 1}}) == "[INST]II$a[/INST]",
          "text then one image: the image first");
    check(render(user(std::string(R"({"type":"text","text":"a"},{"type":"text","text":"b"},)") + img).c_str(), {{1, 2}}) ==
              "[INST]I|I$ab[/INST]",
          "texts then one image: the image first, texts joined");
    std::vector<std::size_t> order;
    check(render(user(std::string(R"({"type":"text","text":"a"},)") + img + "," + img).c_str(), {{1, 1}, {2, 1}}, &order) ==
              "[INST]aI$II$[/INST]",
          "text then two images: kept in place");
    check(order == std::vector<std::size_t>{0, 1}, "image order");
    bool refused = false;
    try {
        (void)render(user(img).c_str(), {});
    } catch (const ms::RequestError&) { refused = true; }
    check(refused, "an image part without a prepared image is refused");
    refused = false;
    try {
        (void)render(R"([{"role":"system","content":[{"type":"image_url","image_url":{"url":"x"}}]},{"role":"user","content":"q"}])",
                     {{1, 1}});
    } catch (const ms::RequestError& e) { refused = std::string(e.what()) == "ImageURLChunk cannot be used in system message."; }
    check(refused, "a system image is refused in mistral_common's words");

    // The placeholder scan matches token sequences, not whole images: a smaller grid can match the end of a larger
    // image, and image k is looked for only after image k - 1's match.
    const std::vector<int> a = ms::image_tokens({2, 2}, special), b = ms::image_tokens({3, 1}, special);
    std::vector<int> prompt = {1, 3};
    prompt.insert(prompt.end(), a.begin(), a.end());
    prompt.push_back(1100);
    prompt.insert(prompt.end(), b.begin(), b.end());
    prompt.push_back(4);
    const std::vector<ms::ImageGrid> grids = {{2, 2}, {3, 1}};
    check(ms::find_image_placeholders(prompt, grids, special) == std::vector<std::size_t>{2, 9}, "scan: both found");
    check(ms::find_image_placeholders(prompt, std::vector<ms::ImageGrid>{{2, 1}}, special) == std::vector<std::size_t>{5},
          "scan: a 2 x 1 grid matches the last row of the 2 x 2 image");
    refused = false;
    try {
        (void)ms::find_image_placeholders(prompt, std::vector<ms::ImageGrid>{{3, 1}, {2, 2}}, special);
    } catch (const ms::RequestError& e) {
        refused = std::string(e.what()).starts_with("Expected there to be 2 prompt placeholders corresponding to 2 image "
                                                     "items, but instead found 1 prompt placeholders!");
    }
    check(refused, "scan: out of order grids refused in vLLM's words");
    std::printf("synthetic checks: %s\n", failures == 0 ? "PASS" : "FAIL");
}

// --- vectors ----------------------------------------------------------------------------------------------------------

void sizes(const fs::path& dir) {
    const PyValue rows = fi::inkling::py_json_loads(read_file(dir / "vision_sizes.json"));
    int exact = 0;
    for (const PyValue& row : rows.items) {
        const int w = as_int(row.items[0]), h = as_int(row.items[1]);
        const px::TokenGrid grid = px::image_to_num_tokens(w, h);
        const bool ok = grid.width_tokens == as_int(row.items[2]) && grid.height_tokens == as_int(row.items[3]);
        check(ok, "grid of " + std::to_string(w) + "x" + std::to_string(h) + ": " + std::to_string(grid.width_tokens) +
                      "x" + std::to_string(grid.height_tokens));
        exact += ok;
    }
    std::printf("token grids: %d / %zu exact\n", exact, rows.items.size());
}

void payloads(const fs::path& dir) {
    const PyValue cases = fi::inkling::py_json_loads(read_file(dir / "vision_payloads.json"));
    int exact = 0, compared = 0, decode_exact = 0, decoded = 0;
    std::size_t values = 0;
    for (std::size_t i = 0; i < cases.keys.size(); ++i) {
        const std::string& name = cases.keys[i];
        const PyValue& c        = cases.items[i];
        std::vector<std::uint8_t> rgb;
        int width = 0, height = 0;
        const PyValue* file = c.find("file");
        if (file == nullptr) {
            const PyValue& size = *c.find("size");
            width  = as_int(size.items[0]);
            height = as_int(size.items[1]);
            rgb    = procedural(c.find("pixels")->text, width, height, static_cast<std::uint32_t>(as_int(*c.find("seed"))));
            check(hex(rgb) == c.find("rgb_sha256")->text, name + ": procedural pixels match the generator's");
        } else {
            const std::string bytes = read_file(dir / "vision_images" / file->text);
            const fi::inkling::DecodedImage image = fi::inkling::decode_image(
                {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()}, sinfer::media::decode::Policy{},
                fi::inkling::DecodePath::Served);
            width  = image.width;
            height = image.height;
            rgb    = image.rgb;
            const PyValue& want = *c.find("decoded");
            ++decoded;
            const bool same = width == as_int(want.items[0]) && height == as_int(want.items[1]) &&
                              hex(rgb) == c.find("rgb_sha256")->text;
            if (!same) {
                // The decoder, not the preprocessing: reported, and the payload is not compared.
                std::printf("DECODE DIFFERS %s (%dx%d, pil_exact %d): the payload is not compared\n", name.c_str(), width,
                            height, static_cast<int>(image.pil_exact));
                continue;
            }
            ++decode_exact;
        }
        const px::TokenGrid grid = px::image_to_num_tokens(width, height);
        const PyValue& want_grid = *c.find("grid");
        if (grid.width_tokens != as_int(want_grid.items[0]) || grid.height_tokens != as_int(want_grid.items[1])) {
            check(false, name + ": grid");
            continue;
        }
        std::vector<std::uint16_t> payload(static_cast<std::size_t>(grid.patches()) * px::kPatchFeatures);
        px::write_patches_merge(rgb, width, height, grid, payload);
        values += payload.size();
        ++compared;
        const bool f32 = hex_of(merged_f32(rgb, width, height, grid)) == c.find("f32_sha256")->text;
        const bool bf16 = hex_of(payload) == c.find("bf16_sha256")->text;
        bool head = true;
        const PyValue& want_head = *c.find("bf16_head");
        for (std::size_t k = 0; k < want_head.items.size(); ++k) {
            head = head && payload[k] == static_cast<std::uint16_t>(as_int(want_head.items[k]));
        }
        check(f32, name + ": float32 values (resize + normalize) bit-exact");
        check(bf16 && head, name + ": bf16 payload bit-exact");
        exact += f32 && bf16 && head;
    }
    std::printf("payloads: %d / %d bit-exact (%zu bf16 values); decodes: %d / %d identical to Pillow's\n", exact, compared,
                values, decode_exact, decoded);
}

std::vector<ms::ImageGrid> grids_of(const PyValue* sizes) {
    std::vector<ms::ImageGrid> out;
    if (sizes == nullptr) { return out; }
    for (const PyValue& size : sizes->items) {
        const px::TokenGrid grid = px::image_to_num_tokens(as_int(size.items[0]), as_int(size.items[1]));
        out.push_back({grid.width_tokens, grid.height_tokens});
    }
    return out;
}

std::vector<int> int_list(const PyValue& list) {
    std::vector<int> out;
    for (const PyValue& v : list.items) { out.push_back(as_int(v)); }
    return out;
}

void compare(const std::string& name, const std::vector<int>& want, const std::vector<int>& got) {
    if (want == got) { return; }
    std::size_t at = 0;
    while (at < want.size() && at < got.size() && want[at] == got[at]) { ++at; }
    std::printf("DIFF %s at %zu of %zu / %zu\n", name.c_str(), at, got.size(), want.size());
    ++failures;
}

void renders(const fs::path& dir, const fi::Tokenizer& tokenizer, const ms::SpecialTokens& special) {
    const ms::TextEncoder encode = [&](std::string_view text) {
        return tokenizer.encode(text, fi::EncodeOptions{.parse_added_tokens = false, .add_bos = false});
    };
    const PyValue cases = fi::inkling::py_json_loads(read_file(dir / "vision_renders.json"));
    int ok = 0;
    for (std::size_t i = 0; i < cases.keys.size(); ++i) {
        const std::string& name = cases.keys[i];
        const PyValue& c        = cases.items[i];
        const std::vector<ms::ImageGrid> grids = grids_of(c.find("images"));
        const PyValue* served_sizes = c.find("served");
        const std::vector<ms::ImageGrid> served = served_sizes != nullptr ? grids_of(served_sizes) : grids;
        ms::EncodeOptions options;
        options.reasoning_effort = "low";
        const PyValue* tools = c.find("tools");
        std::vector<int> got;
        std::vector<std::size_t> order;
        std::string error;
        try {
            got = ms::render_chat(*c.find("messages"), tools != nullptr && !tools->is_null() ? tools : nullptr, options,
                                  encode, special, grids, &order);
        } catch (const std::exception& e) { error = e.what(); }
        const PyValue* ids = c.find("ids");
        const int before   = failures;
        if (ids == nullptr || ids->is_null()) {
            const std::string& want = c.find("error")->text;
            check(!error.empty() && want.find(error) != std::string::npos,
                  name + ": refused as mistral_common (" + (error.empty() ? std::string("rendered") : error) + ")");
        } else if (!error.empty()) {
            check(false, name + ": refused: " + error);
        } else {
            compare(name, int_list(*ids), got);
            check(order.size() == grids.size(), name + ": every image written once");
            // vLLM's processor: each image found by its own grid, or the request refused.
            std::string scan_error;
            std::vector<std::size_t> starts;
            try {
                starts = ms::find_image_placeholders(got, served, special);
            } catch (const ms::RequestError& e) { scan_error = e.what(); }
            if (const PyValue* vllm_error = c.find("vllm_error"); vllm_error != nullptr) {
                check(scan_error == vllm_error->text, name + ": vLLM's placeholder refusal (" + scan_error + ")");
            } else {
                std::vector<std::size_t> want;
                for (const PyValue& v : c.find("placeholders")->items) { want.push_back(static_cast<std::size_t>(as_int(v))); }
                check(scan_error.empty() && starts == want, name + ": placeholders where vLLM finds them");
            }
        }
        ok += failures == before;
    }
    std::printf("renders: %d / %zu as vLLM\n", ok, cases.keys.size());
}

// The engine parity capture: real images through a running vLLM engine.
void engine_chats(const fs::path& dir, const fi::Tokenizer& tokenizer, const ms::SpecialTokens& special) {
    const ms::TextEncoder encode = [&](std::string_view text) {
        return tokenizer.encode(text, fi::EncodeOptions{.parse_added_tokens = false, .add_bos = false});
    };
    const PyValue chats = fi::inkling::py_json_loads(read_file(dir / "chats_a16.json"));
    int ok = 0;
    for (std::size_t i = 0; i < chats.keys.size(); ++i) {
        const PyValue& chat = chats.items[i];
        std::vector<ms::ImageGrid> grids, served;
        for (const PyValue& message : chat.find("messages")->items) {
            const PyValue* content = message.find("content");
            if (content == nullptr || !content->is_array()) { continue; }
            for (const PyValue& part : content->items) {
                const PyValue* url = part.find("image_url");
                if (url == nullptr) { continue; }
                const std::string bytes = read_file(dir / "img" / url->find("url")->text.substr(1));
                const std::span<const std::uint8_t> view{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
                const sinfer::media::decode::PilHeader stored =
                    sinfer::media::decode::probe_image_pil(view, {.append_jpeg_eoi = false, .exif_transpose = false});
                const fi::inkling::ImageProbe probe = fi::inkling::probe_image(view, fi::inkling::DecodePath::Served);
                const px::TokenGrid g = px::image_to_num_tokens(stored.width, stored.height);
                const px::TokenGrid s = px::image_to_num_tokens(probe.width, probe.height);
                grids.push_back({g.width_tokens, g.height_tokens});
                served.push_back({s.width_tokens, s.height_tokens});
            }
        }
        ms::EncodeOptions options;
        options.reasoning_effort = "low";
        try {
            const std::vector<int> got = ms::render_chat(*chat.find("messages"), nullptr, options, encode, special, grids);
            (void)ms::find_image_placeholders(got, served, special);
            const int before = failures;
            compare("engine chat " + chats.keys[i], int_list(*chat.find("prompt_ids")), got);
            ok += failures == before;
        } catch (const std::exception& e) { check(false, "engine chat " + chats.keys[i] + ": " + e.what()); }
    }
    std::printf("engine chats: %d / %zu prompts as vLLM's engine saw them\n", ok, chats.keys.size());
}

} // namespace

int main() {
    synthetic_checks();
    const char* vectors_env = std::getenv("MISTRAL_VISION_VECTORS");
    const fs::path dir      = vectors_env != nullptr ? fs::path(vectors_env) : fs::path(MISTRAL_VISION_VECTORS_DIR);
    if (!fs::exists(dir / "vision_payloads.json")) {
        std::cout << "SKIP: no vectors in " << dir << "\n";
        return 77;
    }
    sizes(dir);
    payloads(dir);
    const char* tokenizer_path = std::getenv("MISTRAL_TOKENIZER");
    if (tokenizer_path == nullptr) {
        std::cout << "renders skipped: set MISTRAL_TOKENIZER\n";
    } else {
        const std::string tokenizer_json = read_file(tokenizer_path);
        const std::string tokenizer_config =
            R"({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "add_bos_token": true})";
        const fi::Tokenizer tokenizer(fi::TokenizerResources{tokenizer_json, tokenizer_config, R"({"eos_token_id": 2})", {}, false});
        const ms::SpecialTokens special =
            ms::SpecialTokens::resolve([&](std::string_view spelling) { return tokenizer.token_id(spelling); });
        check(special.img == 10 && special.img_break == 12 && special.img_end == 13, "the vocabulary's image tokens");
        renders(dir, tokenizer, special);
        if (const char* chats = std::getenv("MISTRAL_VISION_CHATS"); chats != nullptr) {
            engine_chats(chats, tokenizer, special);
        }
    }
    std::cout << (failures == 0 ? "ALL PASS" : "FAILURES: " + std::to_string(failures)) << "\n";
    return failures == 0 ? 0 : 1;
}
