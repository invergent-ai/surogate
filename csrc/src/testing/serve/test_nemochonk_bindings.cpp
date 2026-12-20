// NemoChonk-Nano weight bindings across pipeline stages, host only.
//
// Always: the placement rule of `load::stage_bind_options` (which blocks and globals each stage keeps) for whole-model,
// 2-, 3- and 4-stage engines, with and without MTP and under a truncated served depth, and its refusals.
// With NEMOCHONK_ARTIFACT (a converted `nemochonk` artifact): the 1-card plan places every object as before (with MTP),
// and leaves the MTP head off the device without it; the stage plans of 2-, 3- and 4-way splits each finish
// (every object consumed and placed once), put every block's objects on exactly the stage that runs it, the
// embedding on the first stage and (under MTP) the last, and the head and MTP head on the last stage only; together
// they hold the 1-card plan plus one more copy of the embedding. A depth-truncated plan holds no block past the depth.
// The package's own plan (Package::plan_load) refuses --vision on a stage and every host-memory offload flag, and
// plans a stage exactly as the bindings do.
// No device is touched: placements are planned, never materialised.

#include "api/types.h"
#include "artifact/binder.h"
#include "artifact/reader.h"
#include "targets/nemochonk/impl/load/bindings.h"

#include <api/targets/nemochonk/package.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace load = sinfer::targets::nemochonk::load;
using sinfer::artifact::Binder;
using sinfer::artifact::MaterializationPlan;
using sinfer::artifact::Reader;
using sinfer::artifact::TensorDescriptor;

constexpr int kBlocks = 40;

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error("FAIL: " + what); }
}

template <class F>
void require_throws(F&& f, const std::string& what) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("FAIL: no refusal: " + what);
}

std::string range(int first, int last) { return "[" + std::to_string(first) + ", " + std::to_string(last) + ")"; }

void test_rule() {
    // The whole model: everything, the MTP head only under --spec mtp.
    for (const bool mtp : {false, true}) {
        const load::BindOptions o = load::stage_bind_options(0, 0, mtp);
        require(o.first_block == 0 && o.last_block == kBlocks && o.embedding && o.head && o.mtp == mtp,
                "whole model, mtp " + std::to_string(mtp));
    }
    // Splits: every block on exactly one stage; the embedding on the first stage and, under MTP, the last; the head
    // and the MTP head on the last stage only.
    const std::vector<std::vector<int>> splits = {{0, 20, 40}, {0, 1, 40}, {0, 39, 40}, {0, 13, 27, 40},
                                                  {0, 10, 20, 30, 40}};
    for (const auto& bounds : splits) {
        for (const bool mtp : {false, true}) {
            std::vector<int> owner(kBlocks, -1);
            const auto stages = static_cast<int>(bounds.size()) - 1;
            for (int s = 0; s < stages; ++s) {
                const load::BindOptions o = load::stage_bind_options(bounds[s], bounds[s + 1], mtp);
                const bool last = s == stages - 1;
                const std::string at = "stage " + range(bounds[s], bounds[s + 1]) + " mtp " + std::to_string(mtp);
                require(o.first_block == bounds[s] && o.last_block == bounds[s + 1] && o.stage_last == bounds[s + 1],
                        at + ": its own blocks");
                require(o.head == last && o.mtp == (last && mtp), at + ": head / MTP head on the last stage only");
                require(o.embedding == (s == 0 || (last && mtp)), at + ": embedding on the first (and the MTP) stage");
                for (int b = o.first_block; b < o.last_block; ++b) {
                    require(owner[b] < 0, at + ": block " + std::to_string(b) + " on one stage");
                    owner[b] = s;
                }
            }
            for (int b = 0; b < kBlocks; ++b) { require(owner[b] >= 0, "block " + std::to_string(b) + " placed"); }
        }
    }
    // A truncated served depth (parity work): blocks at or past it are on no stage; the head stays on the last.
    require(load::stage_bind_options(0, 0, false, 12).last_block == 12, "depth 12, one card");
    require(load::stage_bind_options(0, 8, true, 12).last_block == 8, "depth 12, stage [0, 8)");
    const load::BindOptions tail = load::stage_bind_options(8, 40, true, 12);
    require(tail.first_block == 8 && tail.last_block == 12 && tail.stage_last == 40 && tail.head && tail.mtp,
            "depth 12, stage [8, 40)");
    const load::BindOptions past = load::stage_bind_options(20, 40, false, 12);
    require(past.first_block == 20 && past.last_block == 20 && past.head, "depth 12, a stage past the depth");
    // Refusals.
    require_throws([] { (void)load::stage_bind_options(-1, 10, false); }, "negative first");
    require_throws([] { (void)load::stage_bind_options(10, 10, false); }, "empty stage");
    require_throws([] { (void)load::stage_bind_options(0, 41, false); }, "past the blocks");
    require_throws([] { (void)load::stage_bind_options(0, 0, false, 0); }, "depth 0");
    require_throws([] { (void)load::stage_bind_options(0, 0, false, 41); }, "depth 41");
    std::cout << "stage rule: " << splits.size() << " splits x {MTP off, on}, depth truncation and refusals pass\n";
}

bool starts(const std::string& name, const std::string& prefix) { return name.rfind(prefix, 0) == 0; }

/// -1 for an object outside the blocks, else its block ("text/blocks/<b>/...").
int block_of(const std::string& name) {
    if (!starts(name, "text/blocks/")) { return -1; }
    return std::stoi(name.substr(12, name.find('/', 12) - 12));
}

struct Placed {
    std::set<std::string> device;
    std::uint64_t bytes = 0;
};

Placed place(const Reader& reader, const load::BindOptions& options) {
    Binder binder(reader);
    const load::BindingPlan plan = load::bind_artifact(binder, options);
    // The Pixtral tower is bound by the package (family::bind_pixtral_vision), not these bindings.
    if (!reader.vision_geometry().empty()) { binder.discard_unconsumed(); }
    const MaterializationPlan placed = binder.finish();
    Placed out;
    for (const auto& object : placed.device_objects) {
        out.device.insert(std::string(sinfer::artifact::object_name(reader.objects()[object.object.index])));
        out.bytes += object.bytes;
    }
    require(plan.mtp.has_value() == (options.mtp && reader.find("mtp/fc") != nullptr), "MTP plan follows the option");
    for (int b = 0; b < kBlocks; ++b) {
        const bool resident = b >= options.first_block && b < options.last_block;
        require(plan.blocks[static_cast<std::size_t>(b)].resident == resident,
                "block " + std::to_string(b) + " residency");
    }
    return out;
}

std::uint64_t stored_bytes(const Reader& reader, const std::string& name) {
    const auto* tensor = std::get_if<TensorDescriptor>(reader.find(name));
    if (tensor == nullptr) { throw std::runtime_error("FAIL: no object " + name); }
    return tensor->bytes;
}

void test_artifact(const Reader& reader) {
    const bool has_mtp = reader.find("mtp/fc") != nullptr;
    const Placed card  = place(reader, load::stage_bind_options(0, 0, true));
    std::size_t tensors    = 0;
    std::uint64_t expected = 0, mtp_bytes = 0;
    for (const auto& object : reader.objects()) {
        const auto* t = std::get_if<TensorDescriptor>(&object);
        if (t == nullptr || starts(t->name, "vision/")) { continue; } // the tower is placed by its own binder
        if (t->name.ends_with("/input_scale_divisor")) { continue; } // read at bind time, never placed
        require(card.device.count(t->name) == 1, "1-card MTP plan places " + t->name);
        expected += t->bytes;
        if (starts(t->name, "mtp/")) { mtp_bytes += t->bytes; }
        ++tensors;
    }
    require(card.device.size() == tensors && card.bytes == expected, "1-card MTP plan = every text tensor");
    const Placed plain = place(reader, load::stage_bind_options(0, 0, false));
    require(plain.bytes == card.bytes - mtp_bytes, "1-card plan without MTP leaves the MTP head off the device");
    std::cout << "1 card: " << card.bytes << " device bytes with MTP (" << tensors << " tensors, MTP head "
              << (has_mtp ? "carried" : "absent") << "), " << plain.bytes << " without\n";

    const std::uint64_t embedding = stored_bytes(reader, "text/embedding");
    const std::vector<std::vector<int>> splits = {{0, 20, 40}, {0, 13, 27, 40}, {0, 10, 20, 30, 40}};
    for (const auto& bounds : splits) {
        const auto stages = static_cast<int>(bounds.size()) - 1;
        std::vector<Placed> stage;
        std::uint64_t total = 0;
        for (int s = 0; s < stages; ++s) {
            stage.push_back(place(reader, load::stage_bind_options(bounds[s], bounds[s + 1], true)));
            total += stage.back().bytes;
        }
        for (const std::string& name : card.device) {
            const int block = block_of(name);
            for (int s = 0; s < stages; ++s) {
                const bool last = s == stages - 1;
                bool want       = false;
                if (block >= 0) {
                    want = block >= bounds[s] && block < bounds[s + 1];
                } else if (name == "text/embedding") {
                    want = s == 0 || last; // the MTP stage embeds its drafts
                } else if (name == "text/output_head" || name == "text/final_norm" || name == "text/readout" ||
                           starts(name, "mtp/")) {
                    want = last;
                } else if (starts(name, "text/draft_head")) {
                    want = true; // the shortlist head: every stage (the family's proposal view is per stage)
                } else {
                    require(false, "unclassified object " + name);
                }
                require((stage[static_cast<std::size_t>(s)].device.count(name) == 1) == want,
                        "stage " + range(bounds[s], bounds[s + 1]) + " placement of " + name);
            }
        }
        std::uint64_t duplicated = embedding;
        if (reader.find("text/draft_head") != nullptr) {
            for (const std::string& name : card.device) {
                if (starts(name, "text/draft_head")) { duplicated += (stages - 1) * stored_bytes(reader, name); }
            }
        }
        require(total == card.bytes + duplicated, "stage bytes = 1 card + the duplicated globals");
        std::cout << stages << " stages:";
        for (int s = 0; s < stages; ++s) {
            std::printf(" %s %.2f GiB", range(bounds[s], bounds[s + 1]).c_str(),
                        static_cast<double>(stage[static_cast<std::size_t>(s)].bytes) / (1024.0 * 1024.0 * 1024.0));
        }
        std::cout << "\n";
    }

    // Depth 12 on one card: no block from 12 on.
    const Placed shallow = place(reader, load::stage_bind_options(0, 0, true, 12));
    for (const std::string& name : shallow.device) {
        require(block_of(name) < 12, "depth 12 places no block past it: " + name);
    }
    std::printf("depth 12: %.2f GiB on one card\n", static_cast<double>(shallow.bytes) / (1024.0 * 1024.0 * 1024.0));
}

void test_package(const Reader& reader) {
    using Package = sinfer::targets::nemochonk::Package;
    const auto profile = Package::resolve_weights(reader.identity());
    const auto stage   = [](int first, int last) {
        sinfer::EngineOptions o;
        o.pipeline_stage_first = first;
        o.pipeline_stage_last  = last;
        o.speculative.backend  = sinfer::SpeculativeBackend::Mtp;
        return o;
    };
    const auto plan_bytes = [&](const sinfer::EngineOptions& o) {
        Binder binder(reader);
        return Package::plan_load(binder, o, profile).materialization().device_capacity_bytes;
    };
    const auto refused = [&](sinfer::EngineOptions o, const std::string& what) {
        require_throws([&] { (void)plan_bytes(o); }, what);
    };
    const auto with = [&](int first, int last, auto&& change) {
        sinfer::EngineOptions o = stage(first, last);
        change(o);
        return o;
    };
    refused(with(0, 20, [](auto& o) { o.enable_vision = true; }), "--vision on a pipeline stage");
    refused(with(20, 40, [](auto& o) { o.host_moe_layers = 1; }), "--host-moe-layers");
    refused(with(0, 0, [](auto& o) { o.host_moe_layers = sinfer::EngineOptions::kHostMoeLayersAuto; }),
            "--host-moe-layers auto");
    refused(with(0, 0, [](auto& o) { o.gpu_layers = 10; }), "--gpu-layers");
    refused(with(0, 0, [](auto& o) { o.offload_embeddings = true; }), "--offload-embeddings");
    refused(with(0, 0, [](auto& o) { o.offload_output_head = true; }), "--offload-output-head");
    refused(with(0, 0, [](auto& o) { o.offload_vision = true; }), "--offload-vision");
    // A stage the package plans holds what the bindings place for it (plus the objects' alignment).
    for (const auto& [first, last] : {std::pair{0, 20}, std::pair{20, 40}, std::pair{13, 27}}) {
        const std::uint64_t planned = plan_bytes(stage(first, last));
        const std::uint64_t placed  = place(reader, load::stage_bind_options(first, last, true)).bytes;
        require(planned >= placed && planned - placed < (16ULL << 20),
                "package plan of " + range(first, last) + " = the bindings' placement");
    }
    std::cout << "package: refusals and stage plans pass\n";
}

} // namespace

int main() {
    try {
        test_rule();
        const char* path = std::getenv("NEMOCHONK_ARTIFACT");
        if (path == nullptr || *path == '\0') {
            std::cout << "NEMOCHONK_ARTIFACT not set: artifact checks skipped\n";
            return 0;
        }
        const Reader reader(path);
        test_artifact(reader);
        test_package(reader);
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
