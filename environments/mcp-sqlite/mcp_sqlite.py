"""RL your agent on any MCP server: this example answers questions about a music store through a SQLite MCP server.

The model gets a question and the server's read tools (list_tables, describe_table, read_query) as native tool
calls. It has to find the right tables, query them, and give the answer. Reward: 1 if the answer equals the gold
one (numbers to the cent, text ignoring case and spacing), else 0. The prompt asks for <answer>...</answer>; when the
final reply has one, only its text counts. When it has none, the plain reply still counts, but only if it cannot be
hedging: a name must appear as whole words in a reply of at most 300 characters, with no other answer from the
question set in it besides names the question itself mentions, and a number must be the only number in the reply
besides those in the question. So the reward measures finding the answer, not the tag format, and listing guesses
earns nothing. Reported, not rewarded: how many tool calls it made, and whether it used the tag.

The server is any stdio MCP server: swap `server` for your own and `tasks` for your own questions. It must be
read-only (or safe to share), because every rollout talks to the same server process. Here the model is shown only the
read tools, and `read_query` runs SELECT statements only; the database file is also made read-only.

Database: Chinook (lerocha/chinook-database, MIT), downloaded on first use and checked against its SHA-256. Server:
mcp-server-sqlite, the archived reference server; its dependencies are pinned to its release date, since it does not
start against today's MCP SDK.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import verifiers as vf
from datasets import Dataset
from verifiers.envs.experimental.mcp_env import MCPEnv

try:
    from .tasks import build, ensure_db
except ImportError:  # loaded as a plain module by path
    from tasks import build, ensure_db

HERE = Path(__file__).parent
DB = str(HERE / "chinook.sqlite")
READ_TOOLS = ("list_tables", "describe_table", "read_query")
SERVER = ["uvx", "--exclude-newer", "2025-05-01", "mcp-server-sqlite", "--db-path"]
SYSTEM = ("You answer questions about a music store using its database tools. Look up what you need: list the tables, "
          "check their columns, then query. When you know the answer, reply with only <answer>the answer</answer>: a "
          "number as digits, a name exactly as stored.")


PLAIN_MAX = 300  # longest plain reply that can still count for a name
NAMES: set[str] = set()  # every name answer in the question set, normalised; filled by rows()
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def final_text(completion) -> str:
    """The final assistant message, without any reasoning block."""
    if not completion:
        return ""
    m = completion[-1]
    if (m.get("role") if isinstance(m, dict) else getattr(m, "role", "")) != "assistant":
        return ""  # ran out of turns on a tool call
    text = (m.get("content") if isinstance(m, dict) else getattr(m, "content", "")) or ""
    return text.split("</think>")[-1].strip()


def answer_of(completion) -> str | None:
    """The text inside the last <answer>...</answer> of the final assistant message, or None."""
    found = re.findall(r"<answer>(.*?)</answer>", final_text(completion), re.S)
    return found[-1].strip() if found else None


def numbers(text: str) -> set[float]:
    out = set()
    for n in NUMBER.findall(text.replace("$", "")):
        try:
            out.add(round(float(n.replace(",", "")), 2))
        except ValueError:
            pass
    return out


def matches(got: str, gold) -> bool:
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        try:
            return abs(float(got.replace("$", "").replace(",", "").strip()) - float(gold)) < 0.005
        except ValueError:
            return False
    return norm(got) == norm(gold)


def norm(s) -> str:
    return " ".join(str(s).split()).casefold()


def has(text: str, name: str) -> bool:
    """`name` appears in `text` as whole words."""
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text) is not None


def question_of(prompt) -> str:
    if not prompt:
        return ""
    m = prompt[-1]
    return ((m.get("content") if isinstance(m, dict) else getattr(m, "content", "")) or "") if not isinstance(prompt, str) else prompt


def correct(completion, answer, prompt=None, **kwargs) -> float:
    gold = json.loads(answer)
    tagged = answer_of(completion)
    if tagged is not None:
        return float(matches(tagged, gold))
    text = final_text(completion)
    if not text:
        return 0.0
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        left = numbers(text) - numbers(question_of(prompt))
        return float(len(left) == 1 and abs(left.pop() - float(gold)) < 0.005)
    t, g, q = norm(text), norm(gold), norm(question_of(prompt))
    if len(text) > PLAIN_MAX or not has(t, g):
        return 0.0
    # Any other answer in the reply is a guess, unless the question names it ("the album 'X'") or it is part of the
    # gold ("Rock" inside "Rock And Roll"). Checked on the reply with the gold taken out, so a longer answer that
    # contains the gold ("Rock And Roll" when the gold is "Rock") is still caught.
    rest = re.sub(r"(?<!\w)" + re.escape(g) + r"(?!\w)", " ", t)
    return float(not any(n != g and not has(q, n) and (has(rest, n) or (has(t, n) and not has(g, n))) for n in NAMES))


def answered(completion, answer, **kwargs) -> float:  # reported, weight 0: used the <answer> tag
    return float(answer_of(completion) is not None)


def tool_calls(completion, answer, **kwargs) -> float:  # reported, weight 0
    return float(sum(len((m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)) or [])
                     for m in completion or [] if (m.get("role") if isinstance(m, dict) else getattr(m, "role", "")) == "assistant"))


class ReadOnlyMCPEnv(MCPEnv):
    """MCPEnv that shows the model only the tools named in `allow` (the SQLite server also offers writes)."""

    def __init__(self, allow=READ_TOOLS, **kwargs):
        super().__init__(**kwargs)
        keep = [t for t in self.tools if t.__name__ in allow]
        assert {t.__name__ for t in keep} == set(allow), f"server lacks {set(allow) - {t.__name__ for t in keep}}"
        self.tools, self.tool_map = keep, {t.__name__: t for t in keep}
        self.tool_defs = [t.to_tool_def() for t in keep]


def rows(split: str, limit: int, db: str) -> Dataset:
    sets = build(db)
    NAMES.update(norm(json.loads(r["answer"])) for k in sets for r in sets[k] if isinstance(json.loads(r["answer"]), str))
    data = [{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
             "answer": r["answer"], "task": "mcp-sqlite", "info": {"template": r["template"]}} for r in sets[split]]
    return Dataset.from_list(data[:limit] if limit > 0 else data)


def load_environment(train_size: int = -1, eval_size: int = -1, db: str = DB, server: list[str] | None = None,
                     max_turns: int = 8, **kwargs) -> vf.Environment:
    if db == DB:
        ensure_db(DB)
    cmd = (server or SERVER) + [db]
    return ReadOnlyMCPEnv(
        mcp_servers=[{"name": "sqlite", "command": cmd[0], "args": cmd[1:]}],
        dataset=rows("train", train_size, db), eval_dataset=rows("test", eval_size, db), max_turns=max_turns,
        rubric=vf.Rubric(funcs=[correct, answered, tool_calls], weights=[1.0, 0.0, 0.0]), **kwargs)


if __name__ == "__main__":
    A = lambda text, calls=None: {"role": "assistant", "content": text, "tool_calls": calls}
    assert correct([A("<answer>  ac/dc </answer>")], json.dumps("AC/DC")) == 1.0
    assert correct([A("<answer>$1,234.50</answer>")], json.dumps(1234.5)) == 1.0
    assert correct([A("<answer>1234.56</answer>")], json.dumps(1234.5)) == 0.0
    assert correct([A("<answer>12</answer> wait, <answer>13</answer>")], json.dumps(13)) == 1.0  # the last answer counts
    Q = lambda q: [{"role": "user", "content": q}]
    assert correct([A("it is 13")], json.dumps(13)) == 1.0 and answered([A("it is 13")], "13") == 0.0  # plain counts
    assert correct([A("Jack Smith received 1 invoice in 2010.")], json.dumps(1), Q("How many invoices did Jack Smith receive in 2010?")) == 1.0
    assert correct([A("maybe 12, maybe 13")], json.dumps(13)) == 0.0  # hedging between numbers earns nothing
    assert correct([A("The genre is **Rock And Roll**.")], json.dumps("Rock And Roll")) == 1.0
    assert correct([A("Rock, Jazz, Metal, Blues, Rock And Roll, " * 10)], json.dumps("Rock And Roll")) == 0.0  # a list of guesses
    assert correct([A("<answer>Jazz</answer> or maybe Rock And Roll")], json.dumps("Rock And Roll")) == 0.0  # the tag wins
    NAMES.update({"rock", "rock and roll", "jazz", "metal", "the office, season 3", "comedy"})
    assert correct([A("Rock, Jazz, Metal, Rock And Roll")], json.dumps("Rock And Roll")) == 0.0  # a short list of guesses
    assert correct([A("It is Rock And Roll.")], json.dumps("Rock")) == 0.0  # a longer answer containing the gold
    assert correct([A("It is Rock.")], json.dumps("Rock")) == 1.0
    assert correct([A("Rock And Roll it is.")], json.dumps("Rock And Roll")) == 1.0  # "Rock" inside the gold is fine
    assert correct([A("Rocky")], json.dumps("Rock")) == 0.0  # whole words only
    assert correct([A("The top genre on 'The Office, Season 3' is Comedy.")], json.dumps("Comedy"),
                   Q("Which genre has the most tracks on the album 'The Office, Season 3'?")) == 1.0  # named in the question
    assert correct([A("", [{"id": "1"}]), {"role": "tool", "content": "x"}], json.dumps(1)) == 0.0  # ended on a tool result
    assert correct([A("<think><answer>13</answer></think>no idea")], json.dumps(13)) == 0.0  # an answer inside reasoning is not one
    assert tool_calls([A("", [{"id": "1"}, {"id": "2"}]), {"role": "tool", "content": "x"}, A("<answer>1</answer>")], "1") == 2.0
    env = load_environment()
    names = sorted(t["name"] if isinstance(t, dict) else t.name for t in env.tool_defs)
    assert names == sorted(READ_TOOLS), names
    print("mcp_sqlite ok:", len(env.dataset), "train,", len(env.eval_dataset), "test, tools", names)
