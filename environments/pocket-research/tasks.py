"""HotpotQA questions and the document collection they share. HotpotQA: CC BY-SA 4.0 (hotpotqa/hotpot_qa).

Train questions come from the first train shard, held-out ones from the validation split (a disjoint set of
questions), both at HotpotQA's hard level and sampled with a fixed seed. The collection is every paragraph attached to
any of them, each question's two supporting ones among them, deduplicated by title.
"""
from __future__ import annotations

import random

REPO = "hotpotqa/hotpot_qa"
FILES = {"train": "distractor/train-00000-of-00002.parquet", "test": "distractor/validation-00000-of-00001.parquet"}


def _load(split: str):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    return pd.read_parquet(hf_hub_download(REPO, FILES[split], repo_type="dataset"))


def build(train_size: int = 2000, eval_size: int = 300, seed: int = 0) -> dict:
    out, docs = {}, {}
    for split, n in (("train", train_size), ("test", eval_size)):
        df = _load(split)
        df = df[df["level"] == "hard"]
        picked = random.Random(seed).sample(range(len(df)), min(n, len(df)))
        qs = []
        for i in picked:
            r = df.iloc[i]
            ctx = r["context"]
            for title, sents in zip(ctx["title"], ctx["sentences"]):
                docs.setdefault(str(title), "".join(str(s) for s in sents).strip())
            qs.append({"id": r["id"], "question": r["question"], "answer": r["answer"], "type": r["type"],
                       "level": r["level"], "support": sorted(set(map(str, r["supporting_facts"]["title"])))})
        out[split] = qs
    out["docs"] = docs
    return out


if __name__ == "__main__":
    from collections import Counter
    s = build()
    assert not {q["id"] for q in s["train"]} & {q["id"] for q in s["test"]}
    missing = [q["id"] for k in ("train", "test") for q in s[k] if not all(t in s["docs"] for t in q["support"])]
    assert not missing, missing[:5]
    assert all(len(q["support"]) >= 2 for q in s["test"])
    print(len(s["train"]), "train,", len(s["test"]), "test,", len(s["docs"]), "documents;",
          dict(Counter(q["type"] for q in s["test"])), "| e.g.", s["test"][0]["question"], "->", s["test"][0]["answer"])
