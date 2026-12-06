"""Image prompts in GRPO, without a GPU: what travels with a sample and what the trainer hands the engine."""

import base64
import io

import msgspec
import numpy as np
import pytest

from surogate.grpo.batch import prepare_batch
from surogate.grpo.transport.types import MicroBatch, TrainingBatch, TrainingSample
from surogate.grpo.utils.vlm import is_vlm_model, prompt_images

IMAGE = 9  # placeholder token id in these tests


def _png(colour=(255, 0, 0)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def _uri(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _sample(prompt, completion, images=None, advantage=1.0):
    return TrainingSample(
        prompt_ids=list(prompt), prompt_mask=[False] * len(prompt),
        completion_ids=list(completion), completion_mask=[True] * len(completion),
        completion_logprobs=[-0.5] * len(completion), completion_temperatures=[1.0] * len(completion),
        advantage=advantage, images=images,
    )


def test_qwen3_5_is_a_vision_model_and_text_models_are_not():
    assert is_vlm_model("Qwen/Qwen3.5-0.8B")
    assert is_vlm_model("Qwen/Qwen3-VL-4B-Instruct")
    assert not is_vlm_model("Qwen/Qwen3-8B")


def test_prompt_images_reads_inline_images_in_order():
    red, blue = _png((255, 0, 0)), _png((0, 0, 255))
    messages = [
        {"role": "system", "content": "count"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _uri(red)}},
            {"type": "text", "text": "and"},
            {"type": "image", "image": _uri(blue)},
        ]},
    ]
    assert prompt_images(messages) == [red, blue]
    assert prompt_images([{"role": "user", "content": "text only"}]) == []


def test_prompt_images_refuses_what_the_trainer_cannot_read_back():
    with pytest.raises(ValueError, match="inline"):
        prompt_images([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}])
    with pytest.raises(ValueError, match="video"):
        prompt_images([{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}])


def test_images_survive_the_transport_round_trip():
    png = _png()
    batch = TrainingBatch(examples=[_sample([1, IMAGE, IMAGE, 2], [3, 4], images=[png]), _sample([1, 2], [3])], step=7)
    decoded = msgspec.msgpack.Decoder(TrainingBatch).decode(msgspec.msgpack.Encoder().encode(batch))
    assert decoded.examples[0].images == [png]
    assert decoded.examples[1].images is None

    micro = MicroBatch(input_ids=[1, IMAGE], loss_mask=[False, True], advantages=[0.0, 1.0],
                       inference_logprobs=[0.0, -1.0], position_ids=[0, 1], temperatures=[1.0, 1.0], images=[png])
    back = msgspec.msgpack.Decoder(list[MicroBatch]).decode(msgspec.msgpack.Encoder().encode([micro]))
    assert back[0].images == [png]


def test_a_sample_from_a_producer_without_images_still_decodes():
    """The field is the struct's last, with a default: an encoding one field shorter reads as text only."""
    fields = msgspec.msgpack.decode(msgspec.msgpack.encode(_sample([1, 2], [3])))
    old = msgspec.msgpack.encode(fields[:-1])
    decoded = msgspec.msgpack.Decoder(TrainingSample).decode(old)
    assert decoded.images is None and decoded.prompt_ids == [1, 2]


def test_an_image_sample_gets_a_micro_batch_of_its_own():
    png = _png()
    samples = [_sample([1, 2], [3]), _sample([1, IMAGE, IMAGE], [4, 5], images=[png]), _sample([6], [7])]
    [micro_batches] = prepare_batch(samples, seq_len=64, num_train_workers=1, idxs=[0, 0, 0], num_loras=1)
    with_images = [mb for mb in micro_batches if mb.images]
    assert len(with_images) == 1
    assert with_images[0].images == [png]
    assert with_images[0].input_ids == [1, IMAGE, IMAGE, 4, 5]
    # The two text samples still pack together.
    text = [mb for mb in micro_batches if not mb.images]
    assert len(text) == 1 and sorted(text[0].input_ids) == [1, 2, 3, 6, 7]


def test_two_image_samples_are_not_packed_together():
    samples = [_sample([1, IMAGE], [2], images=[_png()]), _sample([3, IMAGE], [4], images=[_png((0, 255, 0))])]
    [micro_batches] = prepare_batch(samples, seq_len=64, num_train_workers=1, idxs=[0, 0], num_loras=1)
    assert len(micro_batches) == 2
    assert all(len(mb.images) == 1 for mb in micro_batches)


def _rope_fn(merge=2):
    from types import SimpleNamespace

    from surogate.train.mrope import rope_index_fn

    return rope_index_fn(SimpleNamespace(model_type="qwen3_5", vision_config=SimpleNamespace(spatial_merge_size=merge)))


def test_visual_row_places_features_and_mrope_positions():
    import torch

    from surogate.grpo.vision import visual_row

    # One 4x6-patch image, merge 2 -> a 2x3 grid of 6 placeholder tokens between two text tokens, then a completion.
    ids = np.array([5, 6] + [IMAGE] * 6 + [7, 8, 0, 0], dtype=np.int32)  # last two are padding
    sample_len = 10
    base = np.array(list(range(10)) + [0, 1], dtype=np.int32)  # padding restarts its positions
    features = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
    row = visual_row(ids, sample_len, [[1, 4, 6]], features, [features * 2],
                     image_token_id=IMAGE, merge=2, rope_fn=_rope_fn(), base_positions=base)

    assert row["visual_pos_masks"].tolist() == [[0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]]
    assert row["visual_embeds"].shape == (12, 4)
    assert np.array_equal(row["visual_embeds"][:6], features.numpy())
    assert not row["visual_embeds"][6:].any()
    assert np.array_equal(row["deepstack_visual_embeds"][0][:6], features.numpy() * 2)

    pos = row["position_ids"]
    assert pos.shape == (3, 1, 12) and pos.dtype == np.int32
    # Text before the image counts up on every axis.
    assert pos[:, 0, :2].tolist() == [[0, 1]] * 3
    # The image: one temporal position, rows on the height axis, columns on the width axis, all from 2.
    assert pos[0, 0, 2:8].tolist() == [2] * 6
    assert pos[1, 0, 2:8].tolist() == [2, 2, 2, 3, 3, 3]
    assert pos[2, 0, 2:8].tolist() == [2, 3, 4, 2, 3, 4]
    # Text after it resumes at start + max(h, w) = 5, not at 8.
    assert pos[:, 0, 8:10].tolist() == [[5, 6]] * 3
    # Padding keeps the one-plane positions on every axis.
    assert pos[:, 0, 10:].tolist() == [[0, 1]] * 3
    assert pos.flags["C_CONTIGUOUS"]


def test_visual_row_refuses_a_placeholder_count_the_image_does_not_produce():
    import torch

    from surogate.grpo.vision import visual_row

    ids = np.array([5] + [IMAGE] * 4 + [7], dtype=np.int32)
    with pytest.raises(ValueError, match="sized the image differently"):
        visual_row(ids, 6, [[1, 4, 6]], torch.zeros(6, 4), [], image_token_id=IMAGE, merge=2, rope_fn=_rope_fn(),
                   base_positions=np.arange(6, dtype=np.int32))


def test_tile_rows_repeats_every_input_per_gpu():
    from surogate.grpo.vision import tile_rows

    inputs = {"visual_pos_masks": np.ones((1, 3), np.int32), "visual_embeds": np.ones((3, 2), np.float32),
              "deepstack_visual_embeds": [np.ones((3, 2), np.float32)]}
    mask, embeds, stacks = tile_rows(inputs, 2)
    assert mask.shape == (2, 3) and embeds.shape == (6, 2) and stacks[0].shape == (6, 2)


def test_vision_flag_reaches_the_engine(monkeypatch):
    from surogate.core.config.grpo_inference_config import GRPOInferenceConfig
    from surogate.grpo.inference import surogate_engine
    from surogate.utils.dict import DictDefault

    monkeypatch.setattr(surogate_engine, "_cli", lambda: "/usr/bin/surogate")
    assert "--vision" in surogate_engine.build_argv(GRPOInferenceConfig(DictDefault({"model": "m", "vision": True})))
    assert "--vision" not in surogate_engine.build_argv(GRPOInferenceConfig(DictDefault({"model": "m"})))


def test_prompt_images_reads_model_objects_like_dicts():
    """verifiers hands messages over as pydantic models with dict-style access; they must read the same."""

    class Obj(dict):
        def __getattr__(self, name):
            return self[name]

    png = _png()
    messages = [Obj(role="user", content=[Obj(type="image_url", image_url=Obj(url=_uri(png)), text=None),
                                          Obj(type="text", text="how many?", image_url=None)])]
    assert prompt_images(messages) == [png]
