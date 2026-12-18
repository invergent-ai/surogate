"""Golden vectors for the Mistral (tekken v15, Pixtral) frontend's images: sinfer_mistral_vision_test and
sinfer_mistral_vision_wiring_test. Run with the reference venv (vLLM + mistral_common + cv2), CPU only:

    CUDA_VISIBLE_DEVICES= python gen_mistral_vision.py MODEL_DIR      (MODEL_DIR holds tekken.json)

Writes, next to this script:
  vision_images/*.png|jpg   small encoded images (the decode cases), made here from fixed formulas
  vision_payloads.json      per case the image vLLM's server decodes (ImageMediaIO.load_bytes) or a procedural RGB image
                            (`pixels` below), the [IMG] grid and SHA-256 of: the decoded RGB (HWC uint8), the processed
                            float32 image and its bf16 (torch RNE) payload, both in MERGE order -- 2 x 2 blocks of 14 px
                            patches in raster order of blocks, (dy, dx) = (0,0), (0,1), (1,0), (1,1) inside a block, each
                            patch (channel, py, px) -- plus the first 16 bf16 values
  vision_sizes.json         ImageEncoder._image_to_num_tokens over sizes that exercise its rounding
  vision_wiring.json        chat-completions bodies over vision_images/* -> vLLM's prompt ids and placeholders, or
                            its refusal (sinfer_mistral_vision_wiring_test: parse, acquire, Frontend::prepare)
  vision_renders.json       chat requests with images (sizes only: the prompt depends on nothing else) -> the ids of
                            vLLM's MistralTokenizer.apply_chat_template (mistral_common) or its refusal; with the grid
                            vLLM's processor looks for (the EXIF-transposed size) where it differs, the outcome of vLLM's
                            placeholder scan (processing/processor.py find_mm_placeholders)

`pixels(width, height, seed)` -- the procedural images, reproduced by the C++ test:
  v = (x * 73856093) ^ (y * 19349663) ^ (c * 83492791) ^ seed   (uint32, wrapping)
  v = v * 2654435761; v ^= v >> 15; value = (v >> 24) & 255     (uint32, wrapping)
and `gradient(width, height)`: value = (3 * x + 2 * y + 85 * c) & 255.
"""
import base64
import hashlib
import io
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mistral_common.protocol.instruct.chunk import ImageChunk  # noqa: E402
from PIL import Image  # noqa: E402
from vllm.multimodal.media.base import MediaWithBytes  # noqa: E402
from vllm.multimodal.media.image import ImageMediaIO  # noqa: E402
from vllm.multimodal.processing.processor import (  # noqa: E402
    PromptUpdateDetails, ResolvedPromptUpdate, UpdateMode, find_mm_placeholders)
from vllm.tokenizers.mistral import MistralTokenizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(HERE, "vision_images")
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/nemochonk-nvfp4a16-e8e3ac6a")

tok = MistralTokenizer.from_pretrained(MODEL)
enc = tok.instruct.image_encoder
assert (enc.image_config.image_patch_size, enc.image_config.max_image_size, enc.image_config.spatial_merge_size) == \
    (14, 1540, 2), enc.image_config
IMG, BREAK, END = enc.special_ids.img, enc.special_ids.img_break, enc.special_ids.img_end


def pixels(width, height, seed):
    x = np.arange(width, dtype=np.uint32)[None, :, None]
    y = np.arange(height, dtype=np.uint32)[:, None, None]
    c = np.arange(3, dtype=np.uint32)[None, None, :]
    v = (x * np.uint32(73856093)) ^ (y * np.uint32(19349663)) ^ (c * np.uint32(83492791)) ^ np.uint32(seed)
    v = v * np.uint32(2654435761)
    v ^= v >> np.uint32(15)
    return ((v >> np.uint32(24)) & np.uint32(255)).astype(np.uint8)


def gradient(width, height):
    x = np.arange(width, dtype=np.int64)[None, :, None]
    y = np.arange(height, dtype=np.int64)[:, None, None]
    c = np.arange(3, dtype=np.int64)[None, None, :]
    return ((3 * x + 2 * y + 85 * c) & 255).astype(np.uint8)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def merge_order(chw):
    c, h, w = chw.shape
    ht, wt = h // 28, w // 28
    return np.ascontiguousarray(chw.reshape(c, ht, 2, 14, wt, 2, 14).transpose(1, 4, 2, 5, 0, 3, 6))


def payload_record(rgb_image):
    """What vLLM's MistralCommonImageProcessor computes for a decoded (RGB) PIL image."""
    assert rgb_image.mode == "RGB"
    encoding = enc(ImageChunk(image=rgb_image))
    chw = encoding.image
    assert chw.dtype == np.float32
    merged = merge_order(chw)
    bf16 = torch.from_numpy(merged.reshape(-1).copy()).to(torch.bfloat16).view(torch.int16).numpy().astype("<u2")
    w_tok, h_tok = enc._image_to_num_tokens(rgb_image)
    assert len(encoding.tokens) == (w_tok + 1) * h_tok
    return {
        "decoded": [rgb_image.size[0], rgb_image.size[1]],
        "grid": [w_tok, h_tok],
        "rgb_sha256": sha(np.asarray(rgb_image, dtype=np.uint8).tobytes()),
        "f32_sha256": sha(merged.astype("<f4").tobytes()),
        "bf16_sha256": sha(bf16.tobytes()),
        "bf16_head": [int(v) for v in bf16[:16]],
    }


# --- encoded images (decode cases) ---------------------------------------------------------------------------------
def exif_jpeg(rgb, orientation, quality=90):
    image = Image.fromarray(rgb)
    exif = Image.Exif()
    exif[0x0112] = orientation
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality, exif=exif.tobytes())
    return out.getvalue()


def encoded_images():
    files = {}
    smooth = gradient(160, 120).astype(np.int32) + (pixels(160, 120, 7).astype(np.int32) % 23) - 11
    photo = np.clip(smooth, 0, 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(photo).save(out, "JPEG", quality=90)
    files["photo_160x120.jpg"] = out.getvalue()

    rgba = np.concatenate([pixels(97, 61, 3), (pixels(97, 61, 4)[:, :, :1] // 64 * 85)], axis=2)  # alpha 0..255
    rgba[:10, :, 3] = 255
    rgba[10:20, :, 3] = 0
    out = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(out, "PNG")
    files["rgba_97x61.png"] = out.getvalue()

    out = io.BytesIO()
    Image.fromarray(pixels(64, 45, 5)[:, :, 0], "L").save(out, "PNG")
    files["gray_64x45.png"] = out.getvalue()

    la = np.stack([pixels(40, 30, 6)[:, :, 0], pixels(40, 30, 8)[:, :, 1]], axis=2)
    out = io.BytesIO()
    Image.fromarray(la, "LA").save(out, "PNG")
    files["la_40x30.png"] = out.getvalue()

    palette = Image.fromarray(pixels(50, 70, 9)[:, :, 0] % 16, "L").convert("P")
    palette.putpalette([v for i in range(16) for v in ((i * 53) % 256, (i * 101) % 256, (i * 37) % 256)])
    out = io.BytesIO()
    palette.save(out, "PNG", transparency=bytes([255] * 12 + [0, 128, 200, 255]))  # tRNS: 4 translucent entries
    files["palette_trns_50x70.png"] = out.getvalue()
    out = io.BytesIO()
    palette.save(out, "PNG")
    files["palette_50x70.png"] = out.getvalue()

    # EXIF orientation 6 (rotate 90 CW on display): 56 x 50 stored -> 50 x 56 served, the same 2 x 2 grid either way.
    files["exif6_56x50.jpg"] = exif_jpeg(gradient(56, 50), 6)
    # 90 x 40 stored -> 40 x 90 served: grids 4 x 2 and 2 x 4, so vLLM cannot find the image in mistral_common's prompt.
    files["exif6_90x40.jpg"] = exif_jpeg(gradient(90, 40), 6)
    return files


def served_image(data):
    loaded = ImageMediaIO().load_bytes(data)
    return loaded.media if isinstance(loaded, MediaWithBytes) else loaded


def stored_size(data):
    return list(Image.open(io.BytesIO(data)).size)  # what mistral_common opens: no EXIF transpose


def main():
    os.makedirs(IMAGES, exist_ok=True)
    files = encoded_images()
    for name, data in files.items():
        with open(os.path.join(IMAGES, name), "wb") as f:
            f.write(data)

    # --- payloads ---------------------------------------------------------------------------------------------------
    payloads = {}
    procedural = {
        "upscale_1000x750": ("pixels", 1000, 750, 11),        # both axes enlarged: INTER_AREA's bilinear variant
        "fractional_3000x2000": ("pixels", 3000, 2000, 12),   # decimation, fractional factor (resizeArea)
        "integer_3080x3080": ("pixels", 3080, 3080, 13),      # decimation by exactly 2 (resizeAreaFast)
        "mixed_1540x1027": ("pixels", 1540, 1027, 14),        # x kept, y enlarged
        "same_1540x1540": ("pixels", 1540, 1540, 15),         # already the target size: a copy
        "tiny_1x1": ("pixels", 1, 1, 16),
        "thin_5x300": ("pixels", 5, 300, 17),
        "extreme_3000x7": ("pixels", 3000, 7, 18),            # x reduced, y enlarged
        "extreme_7x3000": ("pixels", 7, 3000, 19),
        "wide_4000x1": ("pixels", 4000, 1, 20),
        "gradient_640x480": ("gradient", 640, 480, 0),
    }
    for name, (kind, w, h, seed) in procedural.items():
        rgb = pixels(w, h, seed) if kind == "pixels" else gradient(w, h)
        record = payload_record(Image.fromarray(rgb, "RGB"))
        record.update({"pixels": kind, "size": [w, h], "seed": seed})
        payloads[name] = record
        print("payload", name, record["grid"], flush=True)
    for name, data in files.items():
        if name == "exif6_90x40.jpg":
            continue
        record = payload_record(served_image(data))
        record.update({"file": name, "stored": stored_size(data)})
        payloads[name] = record
        print("payload", name, record["decoded"], record["grid"], flush=True)
    with open(os.path.join(HERE, "vision_payloads.json"), "w") as f:
        json.dump(payloads, f, indent=1)

    # --- token grids ------------------------------------------------------------------------------------------------
    sizes = [(1, 1), (28, 28), (29, 28), (56, 57), (1540, 1540), (1541, 1540), (1540, 1541), (3080, 3080), (3081, 3080),
             (4000, 1), (1, 4000), (30000, 2), (2, 30000), (3079, 1541), (1555, 777), (2310, 1155), (2311, 1155),
             (4621, 2310), (3000, 2000), (2000, 3000), (1000, 750), (6000, 4000), (4032, 3024), (3024, 4032),
             (1600, 900), (12345, 678), (1542, 771), (1542, 770), (3082, 1541), (3082, 1543)]
    rng = np.random.default_rng(0)
    sizes += [(int(a), int(b)) for a, b in rng.integers(1, 9000, (60, 2))]
    grids = []
    for w, h in sizes:
        wt, ht = enc._image_to_num_tokens(Image.new("RGB", (w, h)))
        grids.append([w, h, wt, ht])
    with open(os.path.join(HERE, "vision_sizes.json"), "w") as f:
        json.dump(grids, f)

    # --- renders ----------------------------------------------------------------------------------------------------
    def png(w, h, seed=1):
        out = io.BytesIO()
        Image.fromarray(pixels(w, h, seed), "RGB").save(out, "PNG")
        return out.getvalue()

    def url_of(data, mime):
        return f"data:{mime};base64," + base64.b64encode(data).decode()

    def image(spec):
        return {"type": "image_url", "image_url": {"url": spec}}

    def text(t):
        return {"type": "text", "text": t}

    def call(i, n, a="{}"):
        return {"id": i, "type": "function", "function": {"name": n, "arguments": a}}

    tools = [{"type": "function", "function": {"name": "look", "description": "Look at a picture",
                                               "parameters": {"type": "object", "properties": {"what": {"type": "string"}}}}}]
    cases = {
        "image_then_text": [{"role": "user", "content": [image("60x40"), text("What is this?")]}],
        "text_then_image": [{"role": "user", "content": [text("What is this?"), image("60x40")]}],
        "texts_then_image": [{"role": "user", "content": [text("One. "), text("Two."), image("90x30")]}],
        "image_only": [{"role": "user", "content": [image("30x70")]}],
        "two_images": [{"role": "user", "content": [image("60x40"), image("30x70"), text("Compare.")]}],
        "text_two_images": [{"role": "user", "content": [text("Compare:"), image("60x40"), image("30x70")]}],
        "interleaved": [{"role": "user", "content": [text("A:"), image("60x40"), text("B:"), image("30x70"),
                                                     text("Which is wider?")]}],
        "large_images": [{"role": "user", "content": [image("3000x2000"), text("and"), image("1000x750")]}],
        "extreme_aspect": [{"role": "user", "content": [image("4000x1"), image("7x3000"), text("Lines?")]}],
        "across_turns": [
            {"role": "system", "content": "You describe images."},
            {"role": "user", "content": [image("60x40"), text("First?")]},
            {"role": "assistant", "content": "A square.", "reasoning_content": "Looks square."},
            {"role": "user", "content": [text("And this one?"), image("30x70")]}],
        "consecutive_users": [
            {"role": "user", "content": [text("a"), image("60x40")]},
            {"role": "user", "content": [text("b"), image("30x70")]}],
        "consecutive_text_then_image": [
            {"role": "user", "content": "a"},
            {"role": "user", "content": [text("b"), image("30x70")]}],
        "consecutive_image_then_text": [
            {"role": "user", "content": [image("60x40")]},
            {"role": "user", "content": "x"}],
        "tool_result_image": [
            {"role": "user", "content": "Look at it."},
            {"role": "assistant", "content": None, "tool_calls": [call("abc123def", "look")]},
            {"role": "tool", "tool_call_id": "abc123def", "content": [text("Here:"), image("60x40")]}],
        "tool_results_reordered": [
            {"role": "user", "content": "Look at both."},
            {"role": "assistant", "content": None,
             "tool_calls": [call("call00001", "look", '{"what": "a"}'), call("call00002", "look", '{"what": "b"}')]},
            {"role": "tool", "tool_call_id": "call00002", "content": [image("30x70")]},
            {"role": "tool", "tool_call_id": "call00001", "content": [image("60x40")]},
            {"role": "user", "content": [text("Now this."), image("90x30")]}],
        "tool_results_reordered_same_size": [
            {"role": "user", "content": "Look at both."},
            {"role": "assistant", "content": None,
             "tool_calls": [call("call00001", "look"), call("call00002", "look")]},
            {"role": "tool", "tool_call_id": "call00002", "content": [text("second"), image("60x40")]},
            {"role": "tool", "tool_call_id": "call00001", "content": [text("first"), image("60x40")]}],
        "exif_same_grid": [{"role": "user", "content": [image("@exif6_56x50.jpg"), text("Rotated?")]}],
        "exif_other_grid": [{"role": "user", "content": [image("@exif6_90x40.jpg"), text("Rotated?")]}],
        "with_tools": [{"role": "user", "content": [image("60x40"), text("Use the tool.")]}],
        # refusals
        "system_image": [{"role": "system", "content": [image("60x40")]}, {"role": "user", "content": "x"}],
        "assistant_image": [{"role": "user", "content": "x"}, {"role": "assistant", "content": [image("60x40")]},
                            {"role": "user", "content": "y"}],
        "input_image_type": [{"role": "user", "content": [{"type": "input_image", "image_url": "60x40"}]}],
    }
    case_tools = {"with_tools": tools, "tool_result_image": tools, "tool_results_reordered": tools,
                  "tool_results_reordered_same_size": tools}
    renders = {}
    for name, messages in cases.items():
        stored, served, sent = [], [], []
        for message in messages:
            content = message["content"]
            parts = []
            for part in content if isinstance(content, list) else []:
                spec = part.get("image_url")
                if spec is None:
                    parts.append(part)
                    continue
                spec = spec["url"] if isinstance(spec, dict) else spec
                if spec.startswith("@"):
                    data = files[spec[1:]]
                    url = url_of(data, "image/jpeg")
                    stored.append(stored_size(data))
                    served.append(list(served_image(data).size))
                else:
                    w, h = (int(v) for v in spec.split("x"))
                    url = url_of(png(w, h), "image/png")
                    stored.append([w, h])
                    served.append([w, h])
                parts.append({**part, "image_url": {"url": url} if part["type"] == "image_url" else url})
            sent.append({**message, "content": parts} if isinstance(content, list) else message)
        record = {"messages": messages, "tools": case_tools.get(name), "images": stored}
        if served != stored:
            record["served"] = served
        try:
            ids = tok.apply_chat_template(sent, tools=case_tools.get(name), add_generation_prompt=True,
                                          reasoning_effort="low")
            record["ids"] = list(ids)
            # vLLM's processor: each image's tokens, from its own (served) size, found in the prompt.
            updates = []
            for k, (w, h) in enumerate(served):
                wt, ht = enc._image_to_num_tokens(Image.new("RGB", (w, h)))
                pattern = ([IMG] * wt + [BREAK]) * ht
                pattern[-1] = END
                updates.append([ResolvedPromptUpdate(modality="image", item_idx=k, mode=UpdateMode.REPLACE,
                                                     target=[], content=PromptUpdateDetails.select_token_id(pattern, IMG))])
            found = find_mm_placeholders(list(ids), {"image": updates}).get("image", []) if updates else []
            record["placeholders"] = [p.start_idx for p in found]
            if len(found) != len(served):
                record["vllm_error"] = (
                    f"Expected there to be {len(served)} prompt placeholders corresponding to {len(served)} image "
                    f"items, but instead found {len(found)} prompt placeholders! Make sure the implementation of "
                    "`_apply_hf_processor_main` and `_get_mm_fields_config` are consistent with each other.")
        except Exception as e:  # noqa: BLE001 -- the refusal is the vector
            record["ids"] = None
            record["error"] = f"{type(e).__name__}: {e}"
        renders[name] = record
        print("render", name, "ids" if record["ids"] else record["error"][:100], record.get("placeholders"),
              "VLLM-ERROR" if "vllm_error" in record else "", flush=True)
    with open(os.path.join(HERE, "vision_renders.json"), "w") as f:
        json.dump(renders, f, indent=1)

    # --- wiring: chat-completions bodies over vision_images/* (the serving path: parse, acquire, Frontend::prepare) ---
    def body(*messages):
        return {"model": "m", "messages": list(messages), "reasoning_effort": "low"}

    def user(*parts):
        return {"role": "user", "content": list(parts)}

    wiring_cases = {
        "two_images": body(user(image("@rgba_97x61.png"), text("Compare them."), image("@photo_160x120.jpg"))),
        "text_then_image": body(user(text("What is this?"), image("@gray_64x45.png"))),
        "text_parts_then_image": body(user(text("One. "), text("Two."), image("@gray_64x45.png"))),
        "multi_turn": body(user(image("@palette_trns_50x70.png"), text("First?")),
                           {"role": "assistant", "content": "Noise."},
                           user(text("And this?"), image("@la_40x30.png"))),
        "same_image_twice": body(user(image("@palette_50x70.png"), image("@palette_50x70.png"), text("Same?"))),
        "exif_same_grid": body(user(image("@exif6_56x50.jpg"), text("Rotated?"))),
        "exif_other_grid": body(user(image("@exif6_90x40.jpg"), text("Rotated?"))),
    }
    wiring = {}
    for name, request in wiring_cases.items():
        names, sent = [], []
        for message in request["messages"]:
            content = message["content"]
            if not isinstance(content, list):
                sent.append(message)
                continue
            parts = []
            for part in content:
                if part["type"] == "image_url":
                    file = part["image_url"]["url"][1:]
                    names.append(file)
                    mime = "image/jpeg" if file.endswith(".jpg") else "image/png"
                    part = {"type": "image_url", "image_url": {"url": url_of(files[file], mime)}}
                parts.append(part)
            sent.append({**message, "content": parts})
        record = {"body": request, "images": names}
        ids = list(tok.apply_chat_template(sent, add_generation_prompt=True, reasoning_effort="low"))
        updates = []
        for k, file in enumerate(names):
            wt, ht = enc._image_to_num_tokens(served_image(files[file]))
            pattern = ([IMG] * wt + [BREAK]) * ht
            pattern[-1] = END
            updates.append([ResolvedPromptUpdate(modality="image", item_idx=k, mode=UpdateMode.REPLACE, target=[],
                                                 content=PromptUpdateDetails.select_token_id(pattern, IMG))])
        found = find_mm_placeholders(ids, {"image": updates}).get("image", [])
        if len(found) == len(names):
            record["ids"] = ids
            record["placeholders"] = [p.start_idx for p in found]
        else:
            record["error"] = (
                f"Expected there to be {len(names)} prompt placeholders corresponding to {len(names)} image "
                f"items, but instead found {len(found)} prompt placeholders! Make sure the implementation of "
                "`_apply_hf_processor_main` and `_get_mm_fields_config` are consistent with each other.")
        wiring[name] = record
        print("wiring", name, record.get("placeholders"), record.get("error", "")[:60], flush=True)
    with open(os.path.join(HERE, "vision_wiring.json"), "w") as f:
        json.dump(wiring, f, indent=1)


if __name__ == "__main__":
    main()
