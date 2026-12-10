"""The gradients of a Mamba2 block's causal convolution that has a bias (Nemotron-H: ``use_conv_bias``, on by default),
against finite differences of the trainer's own loss.

The convolution's output goes through SiLU, whose slope the backward takes at the output it recomputes: without the
bias that is another output, so the gradient of everything before the activation is wrong, and the bias itself gets
none. The kernels are checked value by value in csrc/src/testing/kernels/test-conv-backward-fd.cu; this is the graph's
wiring on a tiny random model: a step's gradient of the convolution's weight and bias, along its own sign, predicts
how the loss changes when the checkpoint is moved that way.

    pytest tests/train/test_conv_bias_gradient_gpu.py -v
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu]

VOCAB, C, SEQ, LAYERS = 64, 64, 64, 2
HEADS, HEAD_DIM, STATE, GROUPS, KERNEL = 4, 32, 16, 2, 4
INNER = HEADS * HEAD_DIM
CONV_DIM = INNER + 2 * GROUPS * STATE
CONFIG = dict(
    architectures=["NemotronHForCausalLM"], model_type="nemotron_h", hidden_size=C, num_hidden_layers=LAYERS,
    hybrid_override_pattern="M" * LAYERS, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
    intermediate_size=64, vocab_size=VOCAB, max_position_embeddings=1024, layer_norm_epsilon=1e-5,
    mamba_num_heads=HEADS, mamba_head_dim=HEAD_DIM, ssm_state_size=STATE, n_groups=GROUPS, conv_kernel=KERNEL,
    chunk_size=32, expand=INNER // C, use_conv_bias=True, use_bias=False, mlp_bias=False, attention_bias=False,
    n_routed_experts=0, tie_word_embeddings=False, torch_dtype="bfloat16", eos_token_id=1,
)


def _weights(torch) -> dict:
    g = torch.Generator().manual_seed(1210)

    def w(*shape, std):
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    t = {
        "backbone.embeddings.weight": w(VOCAB, C, std=1.0),
        "backbone.norm_f.weight": torch.ones(C, dtype=torch.bfloat16),
        "lm_head.weight": w(VOCAB, C, std=0.2),
    }
    for i in range(LAYERS):
        p = f"backbone.layers.{i}."
        t[p + "norm.weight"] = torch.ones(C, dtype=torch.bfloat16)
        t[p + "mixer.in_proj.weight"] = w(INNER + CONV_DIM + HEADS, C, std=0.12)
        t[p + "mixer.conv1d.weight"] = w(CONV_DIM, 1, KERNEL, std=0.5)
        # Far from 0, so that the slope without the bias is another one.
        t[p + "mixer.conv1d.bias"] = w(CONV_DIM, std=1.5)
        t[p + "mixer.A_log"] = torch.log(1 + 15 * torch.rand(HEADS, generator=g))
        t[p + "mixer.D"] = torch.ones(HEADS)
        dt = 0.001 + 0.099 * torch.rand(HEADS, generator=g)
        t[p + "mixer.dt_bias"] = dt + torch.log(-torch.expm1(-dt))
        t[p + "mixer.norm.weight"] = torch.ones(INNER, dtype=torch.bfloat16)
        t[p + "mixer.out_proj.weight"] = w(C, INNER, std=0.12)
    return t


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    sg = pytest.importorskip("surogate._surogate", reason="needs the built extension")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from surogate.dsl.ir_builder import build_dsl_ir_for_model

    monkeypatch.setenv("SUROGATE_MIN_STACK_MB", "128")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    opts = sg.RuntimeOptions(recipe="bf16", use_cuda_graphs=False, offload_residual=False, offload_master=False,
                             offload_grads=False, offload_optimizer=False, shard_gradients=True, use_zero_copy=False)
    opts.dsl_ir_json = build_dsl_ir_for_model(str(tmp_path))
    tr = sg.SurogateTrainer(ngpu=1, config=sg.PretrainedConfig.from_pretrained(str(tmp_path), "bf16"), options=opts,
                            batch_size=1, seq_len=SEQ, grad_accum=1, memcpy_all_gather=True, memcpy_send_recv=True,
                            lora_config=None, qlora_config=None)
    yield torch, tr, tmp_path
    del tr


@pytest.mark.parametrize("param", ["conv_bias", "conv_weight"])
def test_the_convolutions_gradient_predicts_the_loss(trainer, param):
    from safetensors.torch import save_file

    torch, tr, root = trainer
    weights = _weights(torch)

    def load(name="", value=None):
        path = root / "model.safetensors"
        save_file({**weights, **({name: value} if name else {})}, str(path), metadata={"format": "pt"})
        tr.import_weights(str(path))

    rng = np.random.default_rng(1210)
    x = rng.integers(2, VOCAB, size=(1, SEQ), dtype=np.int32)
    y = np.concatenate([x[:, 1:], np.full((1, 1), -100, np.int32)], axis=1).astype(np.int32)
    load()
    tr.step(x, y)
    # The raw gradients are those of the sum of the tokens' losses; validate() gives the mean.
    raw = {k: torch.from_dlpack(v).double().cpu().clone() for k, v in tr.get_gradients(0).items()}

    for layer in range(LAYERS):
        (key,) = [k for k in raw if k.endswith(param) and f"[{layer}]" in k]
        name = f"backbone.layers.{layer}.mixer.conv1d." + ("bias" if param == "conv_bias" else "weight")
        grad, value = raw[key], weights[name].double()
        grad = grad.reshape(value.shape)
        assert float(grad.abs().sum()) > 0, f"{key}: no gradient"
        # A step along the gradient's sign that is to move the mean loss by about 0.1 each way, as bf16 stores it.
        step = min(0.1 * (SEQ - 1) / float(grad.abs().sum()), 0.25)
        moved = [(value + s * step * grad.sign()).to(torch.bfloat16) for s in (1, -1)]
        losses = []
        for m in moved:
            load(name, m)
            losses.append(float(tr.validate(x, y)))
        change = (losses[0] - losses[1]) * (SEQ - 1)
        predicted = float((grad * (moved[0].double() - moved[1].double())).sum())
        print(json.dumps({"param": key, "step": step, "losses": losses, "change": change, "predicted": predicted}))
        assert math.isfinite(change) and change == pytest.approx(predicted, rel=0.15), (key, losses)
