"""Laptop extractor: read a document's text and return the JSON object its schema asks for (LiquidAI/structured-extraction, Apache-2.0).

6,000 'train' and 500 'test' documents (emails, receipts, invoices, bookings, payslips, forms...) in 30 types and 16
languages, each with its own JSON Schema (6-13 top-level fields). The schema goes in the system prompt, the document is
the user message. Reward: the fraction of top-level fields whose normalised value equals the gold one (a missing key
scores 0, even where the gold is null); bad JSON is 0.
Reported, not rewarded: the reply is a JSON object with only schema keys. Training rows too long for 2,048 tokens are dropped.
"""
from __future__ import annotations

import json
import re

import pyarrow.parquet as pq
import verifiers as vf
from datasets import Dataset
from huggingface_hub import hf_hub_download

SYSTEM = ("Extract the data in the user's document into a JSON object that matches this JSON Schema:\n{schema}\n"
          "Copy strings as written, without labels or honorifics. Dates are YYYY-MM-DD, times HH:MM (24-hour), amounts JSON "
          "numbers, currencies ISO 4217 codes. Use null for anything the document does not give ([] for lists). "
          "Reply with only the JSON object.")
MODEL, MAX_TOKENS, MAX_ANSWER = "Qwen/Qwen3.5-0.8B", 2048, 512  # the run's context and answer budget


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    m = completion[-1] if completion else {}
    return (m.get("content") if isinstance(m, dict) else m.content) or ""


def parse(completion) -> dict | None:
    """The reply as a JSON object: bare, or as the whole of one ```json fence. Anything else is None."""
    text = _text(completion).split("</think>")[-1].strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    try:
        obj = json.loads(fence.group(1) if fence else text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def num(v) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"[-+]?\d[\d,]*(\.\d+)?", v.strip()):
        return float(v.strip().replace(",", ""))
    return None


def norm(s: str) -> str:
    return " ".join(s.split()).casefold()


def same(p, g) -> bool:
    """Gold-typed comparison: numbers as numbers ("1,250.00" == 1250), strings normalised, lists and objects recursively."""
    if isinstance(g, dict):  # a key the gold has must be in the reply: a missing key is not the same as null
        return isinstance(p, dict) and set(g) <= set(p) and all(same(p.get(k), g.get(k)) for k in {**g, **p})
    if isinstance(g, list):
        return isinstance(p, list) and len(p) == len(g) and all(map(same, p, g))
    if g is None or isinstance(g, bool):
        return p is g
    if isinstance(g, (int, float)):
        return num(p) == float(g)
    return isinstance(p, (str, int, float)) and not isinstance(p, bool) and norm(p if isinstance(p, str) else json.dumps(p)) == norm(g)


def exact(completion, answer, **kwargs) -> float:
    got, gold = parse(completion), json.loads(answer)  # gold stored as JSON text: see rows()
    return 0.0 if got is None else sum(k in got and same(got[k], v) for k, v in gold.items()) / len(gold)


def valid_json(completion, answer, **kwargs) -> float:  # a reported metric, weight 0
    got = parse(completion)
    return float(got is not None and set(got) <= set(json.loads(answer)))


def rows(split: str, limit: int) -> Dataset:
    # The raw parquet, not load_dataset; the gold stays a JSON string, since as a nested column datasets would merge
    # every schema's keys into one and pad each row with None.
    raw = pq.read_table(hf_hub_download("LiquidAI/structured-extraction", f"{split}.parquet", repo_type="dataset")).to_pylist()
    out = []
    for r in raw:
        system = SYSTEM.format(schema=json.dumps(json.loads(r["schema"]), ensure_ascii=False, separators=(",", ":")))
        out.append({"prompt": [{"role": "system", "content": system}, {"role": "user", "content": r["document"]}],
                    "answer": r["extraction"], "task": "doc-extract", "info": {"doc_type": r["doc_type"], "language": r["language"]}})
    if split == "train":  # a training prompt the context cannot hold is refused by the server and its group comes back
        # empty; enough of those in a row stop the run. Counted with the model's own chat template. The test split stays
        # whole (14 of its 500 documents do not fit and score 0, before and after alike).
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        out = [r for r in out if len(tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                                                 enable_thinking=False)).input_ids) + MAX_ANSWER <= MAX_TOKENS]
    return Dataset.from_list(out[:limit] if limit > 0 else out)


def load_environment(train_size: int = -1, eval_size: int = -1, **kwargs) -> vf.Environment:
    return vf.SingleTurnEnv(dataset=rows("train", train_size), eval_dataset=rows("test", eval_size),
                            rubric=vf.Rubric(funcs=[exact, valid_json], weights=[1.0, 0.0]), **kwargs)


if __name__ == "__main__":
    from verifiers.types import AssistantMessage as A
    gold = json.dumps({"vendor": "Acme  GmbH", "total": 1250.0, "paid": False, "items": [{"sku": "A1", "qty": 2}], "note": None})
    assert exact([A(content='{"vendor": "acme gmbh ", "total": "1,250.00", "paid": false, "items": [{"sku": "a1", "qty": 2}], "note": null}')], gold) == 1.0
    assert exact([A(content='```json\n{"vendor": "Acme GmbH", "total": 1250, "paid": false, "items": [{"sku": "A1", "qty": 2}], "note": null}\n```')], gold) == 1.0
    assert exact([A(content='{"vendor": "Acme GmbH", "total": 1205, "paid": false, "items": [{"sku": "A1", "qty": 2}], "note": null}')], gold) == 0.8
    assert exact([A(content="Here you go: {}")], gold) == 0.0 and valid_json([A(content="Here you go: {}")], gold) == 0.0
    assert exact([A(content='["Acme GmbH"]')], gold) == 0.0 and exact([A(content="")], gold) == 0.0
    assert valid_json([A(content='{"vendor": "Acme GmbH", "iban": "x"}')], gold) == 0.0  # a key the schema does not have
    # a reply that leaves out a key scores 0 on it, even when the gold is null there (an echoed schema used to collect those)
    assert exact([A(content='{"vendor": "Acme GmbH", "total": 1250, "paid": false, "items": [{"sku": "A1", "qty": 2}]}')], gold) == 0.8
    assert exact([A(content='{"type": "object", "properties": {}}')], gold) == 0.0
    env = load_environment()
    for row in env.eval_dataset:  # the gold, read back from the dataset, must be matchable by a perfect answer
        assert exact([A(content=row["answer"])], row["answer"]) == 1.0 and valid_json([A(content=row["answer"])], row["answer"]) == 1.0
        g = json.loads(row["answer"])
        k = next(iter(g))
        assert exact([A(content=json.dumps({**g, k: "__wrong__"}))], row["answer"]) < 1.0, row["answer"]
    print("doc_extract ok", len(env.dataset), len(env.eval_dataset))
