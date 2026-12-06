"""MRoPE position planes reach the model through the SFT step and eval (one GPU, under a minute).

Qwen3.5 rotates with three position planes (time, height, width). Text keeps them equal; an
image's tokens share a time position and differ in height and width, so the image SFT path
(train_vision) builds [3, B, T] ids. The [planes, rows, T] overloads of `step` and `validate`
used to keep plane 0 only and repeat it into all three, so image tokens trained with no row or
column positions at all.

On a small random Qwen3.5 (three linear-attention layers and one full-attention layer):

* [3, 1, T] ids with equal planes give the same loss as the [1, T] ids, bit for bit: the text
  layout is unchanged.
* [3, 1, T] ids with distinct planes give transformers' loss for those planes, not the loss of
  plane 0 repeated.
* A plane count the model does not take is refused.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

pytestmark = [pytest.mark.gpu]

T = 256
LAYERS = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
CONFIG = dict(
    architectures=["Qwen3_5ForCausalLM"],
    model_type="qwen3_5_text",
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=len(LAYERS),
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=256,
    vocab_size=1024,
    max_position_embeddings=8192,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    linear_num_key_heads=2,
    linear_key_head_dim=128,
    linear_num_value_heads=4,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    layer_types=LAYERS,
    eos_token_id=1,
    pad_token_id=0,
    rope_parameters=dict(
        rope_type="default", rope_theta=1e4, partial_rotary_factor=0.25, mrope_section=[11, 11, 10],
        mrope_interleaved=True,
    ),
)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    if not hasattr(transformers, "Qwen3_5ForCausalLM"):
        pytest.skip("transformers without Qwen3.5")
    out = tmp_path_factory.mktemp("qwen35-mrope")
    torch.manual_seed(353)
    model = transformers.Qwen3_5ForCausalLM(transformers.Qwen3_5TextConfig(**CONFIG)).to(torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1 and not name.endswith(("A_log", "dt_bias")):
                p.copy_(0.1 * torch.randn_like(p, dtype=torch.float32).to(p.dtype))
            # Sharp full attention, so where a token sits moves the loss: random weights
            # otherwise attend almost uniformly and positions barely register.
            if name.endswith(("self_attn.q_norm.weight", "self_attn.k_norm.weight")):
                p.fill_(8.0)
    model.save_pretrained(out, safe_serialization=True)
    (out / "config.json").write_text(json.dumps({**json.loads((out / "config.json").read_text()), **CONFIG}))
    return str(out)


@pytest.fixture(scope="module")
def trainer(fixture):
    from surogate import _surogate as sg
    from surogate.dsl.ir_builder import build_dsl_ir_for_model
    from surogate.kernels.jit_compile import compile_jit_kernels
    from surogate.utils.hf import get_model_weights_path

    opts = sg.RuntimeOptions(
        recipe="bf16",
        use_cuda_graphs=False,
        offload_master=False,
        offload_grads=False,
        offload_optimizer=False,
        offload_residual=False,
        shard_gradients=True,
    )
    opts.dsl_ir_json = build_dsl_ir_for_model(fixture)
    manifests = compile_jit_kernels(opts.dsl_ir_json)
    if manifests:
        opts.jit_kernel_manifests = manifests
    tr = sg.SurogateTrainer(
        ngpu=1,
        config=sg.PretrainedConfig.from_pretrained(fixture, "bf16"),
        options=opts,
        batch_size=1,
        seq_len=T,
        grad_accum=1,
        memcpy_all_gather=True,
        memcpy_send_recv=True,
        lora_config=None,
        qlora_config=None,
    )
    tr.import_weights(get_model_weights_path(fixture))
    yield tr
    del tr


def batch():
    rng = np.random.default_rng(2026)
    x = rng.integers(3, 1000, size=(1, T)).astype(np.int32)
    y = np.roll(x, -1, axis=1)
    y[0, -1] = -100
    t = np.arange(T, dtype=np.int32)
    text = t[None, :]
    # An image-like layout: tokens 16..143 are a 4 x 32 grid at time 16, text resumes after it.
    planes = np.repeat(text[None], 3, axis=0).copy()
    grid = np.arange(128)
    planes[0, 0, 16:144] = 16
    planes[1, 0, 16:144] = 16 + grid // 32
    planes[2, 0, 16:144] = 16 + grid % 32
    planes[:, 0, 144:] = 48 + np.arange(T - 144)
    return x, y.astype(np.int32), text, planes


def hf_loss(fixture, x, y, positions):
    model = transformers.Qwen3_5ForCausalLM.from_pretrained(fixture, dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        out = model(
            input_ids=torch.from_numpy(x.astype(np.int64)).cuda(),
            position_ids=torch.from_numpy(positions.astype(np.int64)).cuda(),
            use_cache=False,
        )
        logits = out.logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.shape[-1]), torch.from_numpy(y.astype(np.int64)).cuda().view(-1), ignore_index=-100
        )
    return float(loss)


def test_equal_planes_match_one_plane(trainer):
    x, y, text, _ = batch()
    one = trainer.validate(x, y, text)
    three = trainer.validate(x, y, np.ascontiguousarray(np.repeat(text[None], 3, axis=0)))
    assert one == three


def test_distinct_planes_reach_the_model(trainer, fixture):
    x, y, _, planes = batch()
    flat = np.ascontiguousarray(np.repeat(planes[:1], 3, axis=0))
    engine = trainer.validate(x, y, planes)
    ref = hf_loss(fixture, x, y, planes)
    ref_flat = hf_loss(fixture, x, y, flat)
    gap = abs(ref - ref_flat)
    assert gap > 1e-3, f"fixture too weak to tell the planes apart: {ref} vs {ref_flat}"
    assert abs(engine - ref) < gap / 4, (engine, ref, ref_flat)
    # Equal planes are the text layout to the engine, whose document masking then reads the
    # repeated time position as document starts; that run is not comparable to transformers,
    # but it must differ from the per-axis one.
    assert trainer.validate(x, y, flat) != engine


def test_wrong_plane_count_is_refused(trainer):
    x, y, _, planes = batch()
    with pytest.raises(ValueError, match="planes"):
        trainer.validate(x, y, np.ascontiguousarray(planes[:2]))
