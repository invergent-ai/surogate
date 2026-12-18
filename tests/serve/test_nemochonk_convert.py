"""NemoChonk-Nano converter: block parsing, the vision geometry and the patch merger's column order (no checkpoint)."""

import pytest

torch = pytest.importorskip("torch")

from surogate.serve.artifact.geometry import validate_geometry  # noqa: E402
from surogate.serve.convert.nemochonk.convert import Entry, blocks_of, payload, vision_entries, vision_geometry  # noqa: E402

#: The release's hybrid_layer_pattern (params.json): 72 sublayers, 40 blocks.
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

#: The release's params.json, the members the vision converter reads.
PARAMS = {
    "dim": 3072,
    "norm_eps": 1e-05,
    "vision_encoder": {
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
        "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
        "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3,
        "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": True, "adapter_bias": False, "projector_gelu_tanh_approximate": True,
    },
}


def test_blocks_of_release_pattern():
    blocks = blocks_of(PATTERN)
    assert len(blocks) == 40
    assert sum(b.mixer == "mqa" for b in blocks) == 8 and sum(b.mixer == "gdp" for b in blocks) == 32
    # A dense FFN sits under its own sublayer index, an MoE FFN under its block's mixer index.
    assert (blocks[0].ffn, blocks[0].ffn_layer) == ("dense", 1)
    moe = next(b for b in blocks if b.ffn == "moe")
    assert moe.ffn_layer == moe.mixer_layer


def test_blocks_of_rejects_an_ffn_without_a_mixer():
    with pytest.raises(ValueError):
        blocks_of("-M")
    with pytest.raises(ValueError):
        blocks_of("M--")


def test_vision_geometry_of_the_release():
    g = vision_geometry(PARAMS)
    assert g == {
        "pixtral": 1, "layers": 30, "hidden": 2048, "intermediate": 6144, "heads": 16, "patch_dim": 588,
        "merge": 2, "position_embeddings": 110 * 110, "rotary_dim": 128, "rope_theta": 10000.0,
        "projector_hidden": 3072, "output_hidden": 3072, "max_image_tokens": 55 * 55, "norm_epsilon": 1e-5,
    }
    assert validate_geometry(g, vision=True)["pixtral"] == 1


@pytest.mark.parametrize("change", [
    {"mm_projector_id": ""}, {"spatial_merge_size": 1}, {"adapter_bias": True},
    {"add_pre_mm_projector_layer_norm": False}, {"projector_gelu_tanh_approximate": False},
    {"num_attention_heads": 32},
])
def test_vision_geometry_refuses_other_towers(change):
    params = {**PARAMS, "vision_encoder": {**PARAMS["vision_encoder"], **change}}
    with pytest.raises(ValueError):
        vision_geometry(params)


def test_vision_entries_cover_the_tower():
    names = {e.name for e in vision_entries(PARAMS)}
    assert {"vision/patch_embedding", "vision/pre_norm", "vision/merge_norm", "vision/merger",
            "vision/projector/in", "vision/projector/out"} <= names
    assert {f"vision/layers/29/{n}" for n in ("attention/query", "mlp/gate_up", "mlp/down", "ffn_norm")} <= names


class _OneTensor:
    def __init__(self, tensor):
        self.tensor = tensor

    def get(self, name):
        return self.tensor


def test_merger_columns_move_to_patch_major_order():
    # vLLM's merger reads column c * 4 + k (channel c of block patch k); the engine pools 4 consecutive patch columns,
    # so the artifact's column k * hidden + c must hold it.
    rows, hidden = 3, 5
    w = torch.arange(rows * hidden * 4, dtype=torch.float32).reshape(rows, hidden * 4).to(torch.bfloat16)
    entry = Entry("vision/merger", (rows, hidden * 4), "BF16", "contiguous-le-v1", "merger", ("m",))
    out = torch.frombuffer(bytearray(payload(_OneTensor(w), entry)), dtype=torch.bfloat16).reshape(rows, hidden * 4)
    for c in range(hidden):
        for k in range(4):
            assert torch.equal(out[:, k * hidden + c], w[:, c * 4 + k])
