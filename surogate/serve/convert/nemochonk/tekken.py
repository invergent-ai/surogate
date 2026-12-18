"""Mistral tekken (tiktoken-style BPE) -> HF `tokenizer.json` for the engine's BPE.

tekken.json lists the special tokens first (ids 0 .. n_special - 1) and then the byte-level vocab by
merge rank; a vocab rank r is token id r + n_special, and only the first
`num_vocab_tokens - n_special` ranks are live. tiktoken's BPE merges, inside one pre-split word, the
adjacent pair whose concatenation has the lowest rank, and takes a word that is itself in the vocab
whole. The HF form of the same algorithm is the vocab, the merges ordered by the merged token's rank
(each token's splits into two vocab tokens, ordered by their ranks), and `ignore_merges: true`.

The pre-split regex goes in as an Isolated `Split`; the engine has a hand-written splitter for it
(csrc/src/tokenizer/unicode.cpp, "Mistral tekken v15").
"""

from __future__ import annotations

import base64
import json
from pathlib import Path


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_B2U = _bytes_to_unicode()


def _as_str(token: bytes) -> str:
    return "".join(_B2U[b] for b in token)


def tekken_to_tokenizer_json(tekken_path: str | Path) -> tuple[dict, dict]:
    """Returns (tokenizer.json, facts) where facts has bos/eos/pad ids and special names."""
    t = json.loads(Path(tekken_path).read_text())
    cfg = t["config"]
    n_special = int(cfg["default_num_special_tokens"])
    n_vocab = int(cfg["default_vocab_size"])
    specials = t["special_tokens"]
    if len(specials) != n_special or any(s["rank"] != i for i, s in enumerate(specials)):
        raise ValueError("tekken special tokens are not ranks 0..n_special-1")
    live = t["vocab"][: n_vocab - n_special]
    ranks: dict[bytes, int] = {}
    for item in live:
        tok = base64.b64decode(item["token_bytes"])
        if tok in ranks:
            raise ValueError(f"duplicate tekken token bytes at rank {item['rank']}")
        ranks[tok] = int(item["rank"])
    if sorted(ranks.values()) != list(range(len(live))):
        raise ValueError("tekken ranks are not dense")

    vocab: dict[str, int] = {}
    for s in specials:
        vocab[s["token_str"]] = int(s["rank"])
    merges: list[tuple[str, str, int]] = []
    for tok, r in ranks.items():
        key = _as_str(tok)
        if key in vocab:
            raise ValueError(f"tekken token {tok!r} collides with a special token name")
        vocab[key] = r + n_special
        if len(tok) == 1:
            continue
        local = []
        for i in range(1, len(tok)):
            left, right = tok[:i], tok[i:]
            if left in ranks and right in ranks:
                local.append((ranks[left], ranks[right], _as_str(left), _as_str(right)))
        local.sort()
        merges.extend((a, b, r) for _, _, a, b in local)
    merges.sort(key=lambda m: m[2])

    added = [
        {"id": int(s["rank"]), "content": s["token_str"], "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for s in specials
    ]
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": cfg["pattern"]}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
            "vocab": vocab,
            "merges": [[a, b] for a, b, _ in merges],
        },
    }
    names = [s["token_str"] for s in specials]
    facts = {
        "bos_token_id": names.index("<s>"), "eos_token_id": names.index("</s>"), "pad_token_id": names.index("<pad>"),
        "unk_token_id": names.index("<unk>"), "vocab_size": n_vocab, "n_special": n_special, "pattern": cfg["pattern"],
        "version": cfg.get("version"),
    }
    return tokenizer, facts
