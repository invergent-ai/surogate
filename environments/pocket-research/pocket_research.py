"""Pocket deep-researcher: answer multi-hop questions from a private document collection, offline.

The model gets two tools, search (BM25 over the collection) and open_document, and up to 8 turns. Questions are
HotpotQA's (CC BY-SA 4.0): each needs facts from two documents, and the collection holds every paragraph attached to
any question in the set (22,184 with the default sizes), so the two it needs sit among everyone else's. Nothing
leaves the machine.

Reward: HotpotQA's own answer F1 (SQuAD normalisation) on the <answer>...</answer> text, or on the final reply when it
has no tag. F1 pays a short right answer fully and a padded one partly, so listing guesses lowers the score.
Reported, not rewarded: exact match, and found (the gold appears as whole words in a reply of at most 300 characters),
which measures finding the answer apart from stating it concisely.
"""
from __future__ import annotations

import json
import math
import re
import string
from collections import Counter, defaultdict

import verifiers as vf
from datasets import Dataset

try:
    from .tasks import build
except ImportError:  # loaded as a plain module by path
    from tasks import build

SYSTEM = ("You answer questions using a private document collection. Use search to find documents and open_document "
          "to read one. Most questions need facts from two documents. When you know the answer, reply with only "
          "<answer>the answer</answer>: a short phrase, a name, a number, or yes or no.")
FOUND_MAX = 300
SNIPPET = 160
DOC_MAX = 1500


# ── scoring (the HotpotQA / SQuAD answer normalisation)
def normalize(s: str) -> str:
    s = "".join(ch for ch in str(s).lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    if normalize(gold) in ("yes", "no", "noanswer") or normalize(pred) in ("yes", "no", "noanswer"):
        return float(normalize(pred) == normalize(gold))
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def final_text(completion) -> str:
    if not completion:
        return ""
    m = completion[-1]
    if (m.get("role") if isinstance(m, dict) else getattr(m, "role", "")) != "assistant":
        return ""  # ran out of turns on a tool call
    text = (m.get("content") if isinstance(m, dict) else getattr(m, "content", "")) or ""
    return text.split("</think>")[-1].strip()


def answer_of(completion) -> str:
    text = final_text(completion)
    found = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    return found[-1].strip() if found else text


def f1(completion, answer, **kwargs) -> float:
    return f1_score(answer_of(completion), answer)


def exact(completion, answer, **kwargs) -> float:  # reported, weight 0
    return float(normalize(answer_of(completion)) == normalize(answer))


def found(completion, answer, **kwargs) -> float:  # reported, weight 0: the answer is there, however it is phrased
    text = final_text(completion)
    g = normalize(answer)
    return float(bool(text) and len(text) <= FOUND_MAX and bool(g)
                 and re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", normalize(text)) is not None)


# ── the collection: BM25 over title + text, standard library only
TOKEN = re.compile(r"\w+")


class Collection:
    def __init__(self, docs: dict[str, str], k1: float = 1.2, b: float = 0.75):
        self.titles = list(docs)
        self.docs = docs
        self.k1, self.b = k1, b
        self.index: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for i, t in enumerate(self.titles):
            toks = TOKEN.findall(f"{t} {docs[t]}".lower())
            self.lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                self.index[term].append((i, tf))
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        self.lower = {t.lower(): t for t in self.titles}

    def search(self, query: str, k: int = 5) -> list[str]:
        scores: dict[int, float] = defaultdict(float)
        n = len(self.titles)
        for term in set(TOKEN.findall(query.lower())):
            posting = self.index.get(term)
            if not posting:
                continue
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        return [self.titles[i] for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


def make_tools(col: Collection):
    def search(query: str) -> str:
        """Search the document collection. Returns the 5 best matches, each as its title and opening words.

        Args:
            query: What to look for, in a few words.
        """
        hits = col.search(query)
        if not hits:
            return "No documents match."
        return "\n".join(f"- {t}: {col.docs[t][:SNIPPET]}" for t in hits)

    def open_document(title: str) -> str:
        """Read one document in full.

        Args:
            title: The document's title, exactly as search shows it.
        """
        t = col.lower.get(title.strip().lower())
        if t is None:
            return f"No document titled {title!r}. Use a title from the search results."
        return f"{t}\n{col.docs[t][:DOC_MAX]}"

    return [search, open_document]


def rows(qs: list[dict]) -> Dataset:
    return Dataset.from_list([{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["question"]}],
                               "answer": q["answer"], "task": "pocket-research",
                               "info": {"type": q["type"], "level": q["level"]}} for q in qs])


def load_environment(train_size: int = 2000, eval_size: int = 300, max_turns: int = 8, **kwargs) -> vf.Environment:
    sets = build(train_size, eval_size)
    tools = make_tools(Collection(sets["docs"]))
    return vf.ToolEnv(tools=tools, max_turns=max_turns, dataset=rows(sets["train"]), eval_dataset=rows(sets["test"]),
                      rubric=vf.Rubric(funcs=[f1, exact, found], weights=[1.0, 0.0, 0.0]), **kwargs)


if __name__ == "__main__":
    A = lambda text: [{"role": "assistant", "content": text}]
    assert f1(A("<answer>The Beatles</answer>"), "the beatles") == 1.0
    assert f1(A("<answer>Beatles, Rolling Stones, Kinks</answer>"), "The Beatles") < 0.5  # a list of guesses
    assert f1(A("<answer>yes</answer>"), "yes") == 1.0 and f1(A("<answer>yes or no</answer>"), "yes") == 0.0
    assert f1(A("It was released in 1969."), "1969") < 1.0  # an unformatted reply is paid partly
    assert f1([{"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}, {"role": "tool", "content": "x"}], "x") == 0.0
    assert f1(A("<think><answer>1969</answer></think>no idea"), "1969") == 0.0  # an answer inside reasoning is not one
    assert found(A("It was released in 1969."), "1969") == 1.0 and found(A("in 19690"), "1969") == 0.0
    assert exact(A("<answer> the  Beatles </answer>"), "Beatles") == 1.0
    col = Collection({"Abbey Road": "Abbey Road is an album by the Beatles, released in 1969.",
                      "Let It Be": "Let It Be is the final album by the Beatles, released in 1970.",
                      "Pet Sounds": "Pet Sounds is an album by the Beach Boys, released in 1966."})
    assert col.search("which year was abbey road released")[0] == "Abbey Road"
    search, open_document = make_tools(col)
    assert "Abbey Road" in search("abbey road") and open_document("abbey road").startswith("Abbey Road")
    assert open_document("Revolver").startswith("No document")
    env = load_environment()
    print("pocket_research ok:", len(env.dataset), "train,", len(env.eval_dataset), "test, tools",
          [t["name"] if isinstance(t, dict) else t.name for t in env.tool_defs])
