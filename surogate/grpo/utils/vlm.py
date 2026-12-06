"""Vision-Language Model (VLM) support utilities.

This module provides a single source of truth for supported VLM models, and reads the
images out of a rollout's prompt so they can travel to the trainer with its tokens.
"""

import base64
import fnmatch

# Whitelist of supported VLM model patterns (supports wildcards)
# Add new patterns here as they are tested and supported
SUPPORTED_VLM_PATTERNS = [
    "Qwen/Qwen3-VL*",
    # Qwen3.5 carries its vision tower in every checkpoint; the trainer and the server bind the same one.
    "Qwen/Qwen3.5*",
]


def is_vlm_model(model_name: str) -> bool:
    """Check if a model is a supported vision-language model.

    Args:
        model_name: The model name or path (e.g., "Qwen/Qwen3-VL-4B-Instruct")

    Returns:
        True if the model matches a supported VLM pattern
    """
    model_name_lower = model_name.lower()
    return any(fnmatch.fnmatch(model_name_lower, pattern.lower()) for pattern in SUPPORTED_VLM_PATTERNS)


def _image_bytes(source) -> bytes:
    """The encoded file behind one image part: a base64 data URI, or bytes already."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if source is not None and not isinstance(source, str) and hasattr(source, "get"):
        source = source.get("url")  # {"url": ...}, as a dict or as verifiers' ImageUrlSource
    if isinstance(source, str) and source.startswith("data:"):
        header, _, payload = source.partition(",")
        if not header.endswith(";base64"):
            raise ValueError("image data URIs must be base64-encoded")
        return base64.b64decode(payload)
    # A URL or a path is read by the server, and the trainer would have to read the same bytes again later,
    # possibly after they changed: only inline images are trained on.
    raise ValueError(f"GRPO trains only on inline (data URI) images, got {str(source)[:80]!r}")


def prompt_images(messages) -> list[bytes]:
    """Every image in a chat prompt, in the order the template lays them out, as encoded files.

    Accepts the OpenAI part shapes the engine serves: ``{"type": "image_url", "image_url": {"url": ...}}``
    and ``{"type": "image", "image": ...}``. Video parts are refused: the trainer has no video path yet.
    """
    # Messages and parts may be dicts or verifiers' pydantic models, which answer `.get` the same way.
    images: list[bytes] = []
    for message in messages or []:
        content = message.get("content") if hasattr(message, "get") else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not hasattr(part, "get"):
                continue
            kind = part.get("type")
            if kind == "image_url":
                images.append(_image_bytes(part.get("image_url")))
            elif kind == "image":
                images.append(_image_bytes(part.get("image")))
            elif kind in ("video", "video_url"):
                raise ValueError("GRPO does not train on video prompts yet")
    return images
