"""The gradients of a Mamba2 block's causal convolution that has a bias (Nemotron-H: ``use_conv_bias``, on by default),
against finite differences of the trainer's own loss.

The convolution's output goes through SiLU, whose slope the backward takes at the output it recomputes: without the
bias that is another output, so the gradient of everything before the activation is wrong, and the bias itself gets
none. The kernels are checked value by value in csrc/src/testing/kernels/test-conv-backward-fd.cu; this is the graph's
wiring on a tiny random model, an MLP block below two Mamba2 blocks:

* a step's gradient of the convolution's weight and bias, and of the MLP below it, along its own sign predicts how the
  loss changes when the checkpoint is moved that way, for one document per row and for packed documents;
* with LoRA on the MLP, the convolutions' weight and bias are frozen, and the adapter's gradient is still the one the
  full fine-tune's gradient of that weight gives;
* a checkpoint without the bias (``use_conv_bias: false``) trains as one whose bias is 0.

The same tiny model shows that ``sequence_chunks`` is refused where Mamba2 layers are: the state of their scan is not
carried from one chunk to the next.

    pytest tests/train/test_conv_bias_gradient_gpu.py -v
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu]

VOCAB, C, SEQ = 64, 64, 64
LAYERS = "-MM"
RANK = 4
HEADS, HEAD_DIM, STATE, GROUPS, KERNEL = 4, 32, 16, 2, 4
INNER = HEADS * HEAD_DIM
CONV_DIM = INNER + 2 * GROUPS * STATE
CONFIG = dict(
    architectures=["NemotronHForCausalLM"], model_type="nemotron_h", hidden_size=C,
    num_hidden_layers=len(LAYERS), hybrid_override_pattern=LAYERS, num_attention_heads=2, num_key_value_heads=1,
    head_dim=32, intermediate_size=64, vocab_size=VOCAB, max_position_embeddings=1024, layer_norm_epsilon=1e-5,
    mamba_num_heads=HEADS, mamba_head_dim=HEAD_DIM, ssm_state_size=STATE, n_groups=GROUPS, conv_kernel=KERNEL,
    chunk_size=32, expand=INNER // C, use_conv_bias=True, use_bias=False, mlp_bias=False, attention_bias=False,
    n_routed_experts=0, tie_word_embeddings=False, torch_dtype="bfloat16", eos_token_id=1,
)


def _weights(torch, bias: str = "far from 0") -> dict:
    g = torch.Generator().manual_seed(1210)

    def w(*shape, std):
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    t = {
        "backbone.embeddings.weight": w(VOCAB, C, std=1.0),
        "backbone.norm_f.weight": torch.ones(C, dtype=torch.bfloat16),
        "lm_head.weight": w(VOCAB, C, std=0.2),
    }
    for i, kind in enumerate(LAYERS):
        p = f"backbone.layers.{i}."
        t[p + "norm.weight"] = torch.ones(C, dtype=torch.bfloat16)
        if kind == "-":
            t[p + "mixer.up_proj.weight"] = w(CONFIG["intermediate_size"], C, std=0.12)
            t[p + "mixer.down_proj.weight"] = w(C, CONFIG["intermediate_size"], std=0.12)
            continue
        t[p + "mixer.in_proj.weight"] = w(INNER + CONV_DIM + HEADS, C, std=0.12)
        t[p + "mixer.conv1d.weight"] = w(CONV_DIM, 1, KERNEL, std=0.5)
        # Far from 0, so that the slope without the bias is another one.
        t[p + "mixer.conv1d.bias"] = w(CONV_DIM, std=1.5)
        if bias == "zero":
            t[p + "mixer.conv1d.bias"].zero_()
        elif bias == "none":
            del t[p + "mixer.conv1d.bias"]
        t[p + "mixer.A_log"] = torch.log(1 + 15 * torch.rand(HEADS, generator=g))
        t[p + "mixer.D"] = torch.ones(HEADS)
        dt = 0.001 + 0.099 * torch.rand(HEADS, generator=g)
        t[p + "mixer.dt_bias"] = dt + torch.log(-torch.expm1(-dt))
        t[p + "mixer.norm.weight"] = torch.ones(INNER, dtype=torch.bfloat16)
        t[p + "mixer.out_proj.weight"] = w(C, INNER, std=0.12)
    return t


@pytest.fixture
def make_trainer(tmp_path, monkeypatch):
    """Builds a trainer of the tiny model, full or with LoRA on the MLP, its checkpoint in the returned folder."""
    torch = pytest.importorskip("torch")
    sg = pytest.importorskip("surogate._surogate", reason="needs the built extension")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from safetensors.torch import save_file

    from surogate.dsl.ir_builder import build_dsl_ir_for_model

    monkeypatch.setenv("SUROGATE_MIN_STACK_MB", "128")
    weights = _weights(torch)

    def make(lora: bool = False, bias: str = "far from 0", chunks: int = 1):
        weights.clear()
        weights.update(_weights(torch, bias))
        (tmp_path / "config.json").write_text(json.dumps({**CONFIG, "use_conv_bias": bias != "none"}))
        opts = sg.RuntimeOptions(recipe="bf16", use_cuda_graphs=False, offload_residual=False, offload_master=False,
                                 offload_grads=False, offload_optimizer=False, shard_gradients=True,
                                 use_zero_copy=False)
        opts.dsl_ir_json = build_dsl_ir_for_model(str(tmp_path))
        opts.sequence_chunks = chunks
        config = sg.LoRAAdapterConfig(rank=RANK, alpha=2 * RANK, dropout=0, dtype="fp32",
                                      target_modules=["up_proj", "down_proj"]) if lora else None
        tr = sg.SurogateTrainer(ngpu=1, config=sg.PretrainedConfig.from_pretrained(str(tmp_path), "bf16"),
                                options=opts, batch_size=1, seq_len=SEQ // chunks, grad_accum=1, memcpy_all_gather=True,
                                memcpy_send_recv=True, lora_config=config, qlora_config=None)

        def load(name="", value=None):
            path = tmp_path / "model.safetensors"
            save_file({**weights, **({name: value} if name else {})}, str(path), metadata={"format": "pt"})
            tr.import_weights(str(path))

        load()
        return tr, load

    return torch, weights, tmp_path, make


def _rows(packed: bool):
    """Tokens, targets and, for packed documents, the positions that start again with each of them."""
    rng = np.random.default_rng(1210)
    x = rng.integers(2, VOCAB, size=(1, SEQ), dtype=np.int32)
    y = np.concatenate([x[:, 1:], np.full((1, 1), -100, np.int32)], axis=1).astype(np.int32)
    if not packed:
        return x, y
    cuts = [0, 21, 24, SEQ]
    for end in cuts[1:-1]:
        y[0, end - 1] = -100
    positions = np.concatenate([np.arange(b - a) for a, b in zip(cuts, cuts[1:], strict=False)])
    return x, y, positions[None].astype(np.int32)


def _gradients(torch, values: dict) -> dict:
    return {k: torch.from_dlpack(v).double().cpu().clone() for k, v in values.items()}


@pytest.mark.parametrize("packed", [False, True], ids=["one document", "packed"])
@pytest.mark.parametrize("param", ["conv_bias", "conv_weight", "down_weight"])
def test_the_gradient_below_the_activation_predicts_the_loss(make_trainer, param, packed):
    torch, weights, _root, make = make_trainer
    tr, load = make()
    rows = _rows(packed)
    supervised = int((rows[1] != -100).sum())
    tr.step(*rows)
    # The raw gradients are those of the sum of the tokens' losses; validate() gives the mean.
    raw = _gradients(torch, tr.get_gradients(0))
    tensor = {"conv_bias": "conv1d.bias", "conv_weight": "conv1d.weight", "down_weight": "down_proj.weight"}[param]

    for layer in [i for i, kind in enumerate(LAYERS) if kind == ("-" if param == "down_weight" else "M")]:
        (key,) = [k for k in raw if k.endswith(param) and f"[{layer}]" in k]
        name = f"backbone.layers.{layer}.mixer.{tensor}"
        grad, value = raw[key], weights[name].double()
        grad = grad.reshape(value.shape)
        assert float(grad.abs().sum()) > 0, f"{key}: no gradient"
        # A step along the gradient's sign that is to move the mean loss by about 0.1 each way, as bf16 stores it.
        step = min(0.1 * supervised / float(grad.abs().sum()), 0.25)
        moved = [(value + s * step * grad.sign()).to(torch.bfloat16) for s in (1, -1)]
        losses = []
        for m in moved:
            load(name, m)
            losses.append(float(tr.validate(*rows)))
        load()
        change = (losses[0] - losses[1]) * supervised
        predicted = float((grad * (moved[0].double() - moved[1].double())).sum())
        print(json.dumps({"param": key, "packed": packed, "step": step, "losses": losses, "change": change,
                          "predicted": predicted}))
        assert math.isfinite(change) and change == pytest.approx(predicted, rel=0.04), (key, losses)


@pytest.mark.parametrize("packed", [False, True], ids=["one document", "packed"])
def test_a_frozen_bias_is_in_the_gradients_handed_below(make_trainer, packed):
    from safetensors.torch import load_file

    torch, _, root, make = make_trainer
    rows = _rows(packed)
    tr, _load = make()
    tr.step(*rows)
    raw = _gradients(torch, tr.get_gradients(0))
    del tr

    tr, _load = make(lora=True)
    tr.export_adapter(str(root / "adapter"), str(root))
    adapter = load_file(str(root / "adapter" / "adapter_model.safetensors"))
    tr.step(*rows)
    grads = _gradients(torch, tr.get_lora_gradients(0))
    for module, param in (("up_proj", "up_weight"), ("down_proj", "down_weight")):
        (name,) = [k for k in adapter if f"{module}.lora_A" in k]
        (full,) = [v for k, v in raw.items() if k.endswith(param)]
        a = adapter[name].double()
        assert float(adapter[name.replace("lora_A", "lora_B")].abs().sum()) == 0  # so both run the same forward
        (got,) = [v for k, v in grads.items() if k.endswith(f"{module}.lora_B.weight")]
        want = 2 * full.reshape(-1, a.shape[1]) @ a.T  # alpha / rank = 2
        error = float((got.reshape(want.shape) - want).norm() / want.norm())
        print(json.dumps({"module": module, "packed": packed, "relative error": error}))
        assert float(want.norm()) > 0 and error < 0.05, (module, error)


@pytest.mark.parametrize("packed", [False, True], ids=["one document", "packed"])
def test_a_checkpoint_without_the_bias_trains_as_with_a_bias_of_0(make_trainer, packed):
    torch, _, _root, make = make_trainer
    rows = _rows(packed)
    losses, grads = {}, {}
    for bias in ("zero", "none"):
        tr, _load = make(bias=bias)
        losses[bias] = float(tr.validate(*rows))
        tr.step(*rows)
        grads[bias] = _gradients(torch, tr.get_gradients(0))
        del tr
    assert losses["none"] == losses["zero"]
    assert {k for k in grads["zero"] if k not in grads["none"]} == {k for k in grads["zero"] if k.endswith("conv_bias")} != set()
    for name, grad in grads["none"].items():
        error = float((grad - grads["zero"][name]).norm() / grad.norm())
        print(json.dumps({"param": name, "packed": packed, "relative error": error}))
        assert float(grad.norm()) > 0 and error < 1e-4, (name, error)  # sums on the card have no fixed order


def test_sequence_chunks_are_refused(make_trainer):
    *_, make = make_trainer
    with pytest.raises(ValueError, match="sequence_chunks: 2 is not supported for this model: its Mamba2 layers"):
        make(chunks=2)
