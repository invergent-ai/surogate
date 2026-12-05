"""Image prompts in GRPO: the visual inputs and MRoPE positions of one micro-batch row.

The rollout server expanded each prompt image into placeholder tokens (`image_token_id`) and scored the
completion with the image's features in those slots and MRoPE positions over the whole sequence. The trainer
must score it the same way, so for every micro-batch that carries images it encodes them again with the same
tower the SFT path uses (`surogate.train.vision.EngineVisionTower`), lays the features over the placeholders,
and hands the engine one position plane per rotary axis (`surogate.train.mrope`).

The one-plane `position_ids` stay as they are: they mark where samples start and end (`_find_sample_boundaries`),
which MRoPE positions do not -- an image's tokens share a temporal position, so the "advance by one" rule would
cut a sample at every image.
"""

from __future__ import annotations

import io

import numpy as np


def visual_row(
    input_ids: np.ndarray,
    sample_len: int,
    grid_thw,
    features,
    deepstack,
    *,
    image_token_id: int,
    merge: int,
    rope_fn,
    base_positions: np.ndarray,
) -> dict:
    """The engine inputs for one row whose first `sample_len` tokens are a sample with images.

    `input_ids` and `base_positions` are the padded row ([T]); `grid_thw` names each image's patch grid, in prompt
    order; `features` is the tower's output for them, one row per placeholder token; `deepstack` one such tensor per
    deepstack layer (empty without). Returns `visual_pos_masks` [1, T] int32, `visual_embeds` [T, hidden] float32
    (the placeholders' features first, in token order, as the engine reads them), `deepstack_visual_embeds`, and
    `position_ids` [3, 1, T] int32: MRoPE over the sample, the one-plane positions repeated over the padding.

    A placeholder count that differs from what the grids imply means the server resized the image differently
    from the processor: the features would land on the wrong tokens, so it is refused rather than trained on.
    """
    import torch

    T = int(input_ids.shape[0])
    ids = np.asarray(input_ids, dtype=np.int64)
    is_image = ids == image_token_id
    placeholders = int(is_image[:sample_len].sum())
    if int(is_image[sample_len:].sum()):
        raise ValueError("image placeholder tokens past the end of the sample")
    grid = torch.as_tensor(np.asarray(grid_thw), dtype=torch.long).reshape(-1, 3)
    expected = int((grid.prod(dim=-1) // (merge * merge)).sum())
    if placeholders != expected:
        raise ValueError(
            f"the prompt holds {placeholders} image placeholder tokens but its {grid.shape[0]} image(s) encode to "
            f"{expected}: the server and the processor sized the image differently")
    features = torch.as_tensor(features)
    if int(features.shape[0]) != expected:
        raise ValueError(f"the vision tower returned {int(features.shape[0])} embeddings for {expected} placeholders")

    mask = np.zeros((1, T), dtype=np.int32)
    mask[0, :sample_len] = is_image[:sample_len]
    hidden = int(features.shape[1])
    embeds = np.zeros((T, hidden), dtype=np.float32)
    embeds[:expected] = features.float().cpu().numpy()
    stacks = []
    for layer in deepstack:
        buf = np.zeros_like(embeds)
        buf[:expected] = torch.as_tensor(layer).float().cpu().numpy()
        stacks.append(buf)

    positions = np.broadcast_to(np.asarray(base_positions, dtype=np.int32).reshape(1, 1, T), (3, 1, T)).copy()
    sample = torch.as_tensor(ids[:sample_len]).reshape(1, -1)
    mrope = rope_fn(sample, mm_token_type_ids=torch.as_tensor(is_image[:sample_len], dtype=torch.int32).reshape(1, -1),
                    image_grid_thw=grid)
    positions[:, :, :sample_len] = mrope.numpy().astype(np.int32)
    return {
        "visual_pos_masks": mask,
        "visual_embeds": embeds,
        "deepstack_visual_embeds": stacks,
        "position_ids": positions,
    }


class GRPOVision:
    """The tower, processor and MRoPE function a GRPO trainer needs for image prompts."""

    def __init__(self, model_dir, *, gpus: int):
        from surogate.train.vision import load_vision_tower

        self.tower, processor, _, self.rope_fn = load_vision_tower(model_dir, gpus=gpus)
        self.image_processor = getattr(processor, "image_processor", None)
        if self.image_processor is None:
            raise ValueError(f"{model_dir} ships no image processor; it cannot train on image prompts")
        self._zero = None

    def row(self, input_ids: np.ndarray, sample_len: int, images: list[bytes], base_positions: np.ndarray) -> dict:
        from PIL import Image

        pictures = [Image.open(io.BytesIO(data)).convert("RGB") for data in images]
        encoded = self.image_processor(images=pictures, return_tensors="pt")
        features, deepstack = self.tower.features(encoded["pixel_values"], encoded["image_grid_thw"], modality="image")
        return visual_row(input_ids, sample_len, encoded["image_grid_thw"], features, deepstack,
                          image_token_id=self.tower.image_token_id, merge=self.tower.merge, rope_fn=self.rope_fn,
                          base_positions=base_positions)

    def empty(self, T: int) -> dict:
        """Visual inputs that inject nothing: a text row after an image row must not see the image's features."""
        if self._zero is None or self._zero["visual_pos_masks"].shape[1] != T:
            self._zero = {
                "visual_pos_masks": np.zeros((1, T), dtype=np.int32),
                "visual_embeds": np.zeros((T, self.tower.hidden_size), dtype=np.float32),
                "deepstack_visual_embeds": [],
            }
        return self._zero


def tile_rows(inputs: dict, ngpu: int) -> tuple:
    """`set_visual_inputs` arguments for `ngpu` GPUs that each run the same row, as the trainer tiles input_ids."""
    mask, embeds, stacks = inputs["visual_pos_masks"], inputs["visual_embeds"], inputs["deepstack_visual_embeds"]
    if ngpu > 1:
        mask = np.tile(mask, (ngpu, 1))
        embeds = np.tile(embeds, (ngpu, 1))
        stacks = [np.tile(s, (ngpu, 1)) for s in stacks]
    return np.ascontiguousarray(mask), np.ascontiguousarray(embeds), [np.ascontiguousarray(s) for s in stacks]
