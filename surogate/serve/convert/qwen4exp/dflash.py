"""A DFlash checkpoint drafter for Qwen4 (``--dflash-model``), stored as the family's ``dflash/*`` objects.

The objects are the shared DFlash declaration's, exactly as for Inkling-2 (``inkling2/dflash.py``: norms, conv base
kernels and selector codebooks BF16, the projections W8). What is Qwen4's is where the drafter reads the target:
RadixArk/Qwen4-35B-A3B-Dflash2 names target layers ``[19, 23, 27, 31, 35]`` and was trained on the *block input of
the layer after each* -- that layer's hyper-connection mix of the four-stream residual, the tensor its mixer reads
(SGLang's Qwen4 DFLASH taps; vLLM captures it at ``layer + 1``). The engine computes it there
(``targets/qwen4exp`` ``Variant::dflash_feature``); the artifact keeps the checkpoint's ids.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from surogate.serve.convert.common import dflash as common
from surogate.serve.convert.inkling2.dflash import Object, Reader, payload, preflight
from surogate.serve.convert.inkling2.dflash import objects as _objects


def geometry(dflash_dir: str | Path, g) -> common.Geometry:
    config = json.loads((Path(dflash_dir) / "config.json").read_text())
    # RadixArk's config leaves `num_target_layers` null; the target's layer count is what it means.
    if config.get("num_target_layers") is None:
        config = {**config, "num_target_layers": g.layers}
    d = common.geometry_from_config(config, SimpleNamespace(hidden=g.hidden, vocab=g.vocab, layers=g.layers))
    draft = config["dflash_config"]
    if config.get("use_gemma_norm") or draft.get("final_logit_softcapping") is not None or \
            draft.get("output_multiplier", 1.0) != 1.0 or draft.get("attention_sink_bias") or \
            draft.get("attention_value_scale") is not None or draft.get("attention_mode", "gqa") != "gqa":
        raise ValueError("a Qwen4 DFlash drafter is served with plain RMSNorm, GQA attention and unscaled logits")
    if config.get("is_causal") is not True:
        raise ValueError("the qwen4exp target serves drafters that attend causally inside the block (is_causal)")
    if d.local_layers != d.layers:
        raise ValueError("a Qwen4 DFlash drafter is served with sliding-window layers only")
    if any(layer + 1 >= g.layers for layer in d.target_feature_layers):
        raise ValueError("a Qwen4 DFlash target layer needs a layer after it (its block input is the feature)")
    return d


def objects(d: common.Geometry, g) -> list[Object]:
    return _objects(d, SimpleNamespace(hidden=g.hidden, vocab_padded=g.vocab))


__all__ = ["Object", "Reader", "geometry", "objects", "payload", "preflight"]
