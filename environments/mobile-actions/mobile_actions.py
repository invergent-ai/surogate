"""Mobile Actions: turn a phone request into the right function calls (google/mobile-actions, CC-BY-4.0).

Scored the way Google scores FunctionGemma in its notebook (base 58%, fine-tuned 85%): the ordered list of
function names must equal the gold list, and the ordered list of argument dicts must equal the gold one.
Train on the 8,693 'train' rows; evaluate on the 961 'eval' rows.
"""
from __future__ import annotations

import json

import verifiers as vf
from datasets import Dataset
from huggingface_hub import hf_hub_download

S = {"type": "string"}
TOOLS = [  # the seven tools, exactly as the dataset declares them
    vf.Tool(name="turn_off_flashlight", description="Turns the flashlight off.", parameters={"type": "object", "properties": {}}),
    vf.Tool(name="open_wifi_settings", description="Opens the Wi-Fi settings.", parameters={"type": "object", "properties": {}}),
    vf.Tool(name="create_calendar_event", description="Creates a new calendar event.", parameters={"type": "object", "properties": {
        "title": {**S, "description": "The title of the event."},
        "datetime": {**S, "description": "The date and time of the event in the format YYYY-MM-DDTHH:MM:SS."}}, "required": ["title", "datetime"]}),
    vf.Tool(name="show_map", description="Shows a location on the map.", parameters={"type": "object", "properties": {
        "query": {**S, "description": "The location to search for. May be the name of a place, a business, or an address."}}, "required": ["query"]}),
    vf.Tool(name="send_email", description="Sends an email.", parameters={"type": "object", "properties": {
        "to": {**S, "description": "The email address of the recipient."}, "subject": {**S, "description": "The subject of the email."},
        "body": {**S, "description": "The body of the email."}}, "required": ["to", "subject"]}),
    vf.Tool(name="turn_on_flashlight", description="Turns the flashlight on.", parameters={"type": "object", "properties": {}}),
    vf.Tool(name="create_contact", description="Creates a contact in the phone's contact list.", parameters={"type": "object", "properties": {
        "first_name": {**S, "description": "The first name of the contact."}, "last_name": {**S, "description": "The last name of the contact."},
        "phone_number": {**S, "description": "The phone number of the contact."}, "email": {**S, "description": "The email address of the contact."}},
        "required": ["first_name", "last_name"]}),
]


def as_calls(calls) -> tuple[list[str], list[dict]]:
    """Names and argument dicts from vf.ToolCall objects (arguments as JSON text) or dataset dicts."""
    names, args = [], []
    for c in calls or []:
        if isinstance(c, dict):
            fn = c.get("function", c)
            name, a = fn["name"], fn.get("arguments") or {}
        else:
            name, a = c.name, c.arguments
        if isinstance(a, str):
            try:
                a = json.loads(a) if a.strip() else {}
            except json.JSONDecodeError:
                a = {"__unparsed__": a}
        names.append(name)
        args.append({k: str(v) for k, v in a.items()} if isinstance(a, dict) else {"__unparsed__": str(a)})
    return names, args


def first_calls(completion) -> list:
    for m in completion if isinstance(completion, list) else []:
        role = m.get("role") if isinstance(m, dict) else m.role
        if role == "assistant":
            return (m.get("tool_calls") if isinstance(m, dict) else m.tool_calls) or []
    return []


def gold(answer) -> list:
    # Stored as JSON text: as a nested column, datasets merges every row's argument keys into one
    # schema and hands back {"query": None, "to": None, ...} on every call, which nothing can match.
    return json.loads(answer["calls"])


def exact(completion, answer, **kwargs) -> float:
    return float(as_calls(first_calls(completion)) == as_calls(gold(answer)))


def name_match(completion, answer, **kwargs) -> float:  # a reported metric, weight 0: the right functions, any arguments
    return float(as_calls(first_calls(completion))[0] == as_calls(gold(answer))[0])


def rows(split: str, limit: int) -> Dataset:
    # The raw file, not load_dataset: that one turns "datetime" arguments into datetime objects.
    path = hf_hub_download("google/mobile-actions", "dataset.jsonl", repo_type="dataset")
    ds = [r for r in map(json.loads, open(path)) if r["metadata"] == split]
    out = []
    for r in ds[:limit] if limit > 0 else ds:
        msgs = r["messages"]
        out.append({"prompt": [{"role": "system", "content": msgs[0]["content"]}, {"role": "user", "content": msgs[1]["content"]}],
                    "answer": {"calls": json.dumps([{"function": {"name": c["function"]["name"],
                                                                  "arguments": {k: v for k, v in c["function"]["arguments"].items() if v is not None}}}
                                                    for c in msgs[2]["tool_calls"]])},
                    "task": "mobile-actions", "info": {}})
    return Dataset.from_list(out)


def load_environment(train_size: int = -1, eval_size: int = -1, **kwargs) -> vf.Environment:
    return vf.SingleTurnEnv(dataset=rows("train", train_size), eval_dataset=rows("eval", eval_size), tool_defs=TOOLS,
                            rubric=vf.Rubric(funcs=[exact, name_match], weights=[1.0, 0.0]), **kwargs)


if __name__ == "__main__":
    from verifiers.types import AssistantMessage, ToolCall
    gold_ = {"calls": json.dumps([{"function": {"name": "create_calendar_event", "arguments": {"datetime": "2025-06-06T14:00:00", "title": "Team Sync"}}}])}
    ok = [AssistantMessage(tool_calls=[ToolCall(id="1", name="create_calendar_event", arguments='{"title": "Team Sync", "datetime": "2025-06-06T14:00:00"}')])]
    late = [AssistantMessage(tool_calls=[ToolCall(id="1", name="create_calendar_event", arguments='{"title": "Team Sync", "datetime": "2025-06-06T15:00:00"}')])]
    assert exact(ok, gold_) == 1.0 and name_match(ok, gold_) == 1.0
    assert exact(late, gold_) == 0.0 and name_match(late, gold_) == 1.0
    assert exact([AssistantMessage(content="Sure!")], gold_) == 0.0
    two = {"calls": json.dumps([{"function": {"name": "turn_on_flashlight", "arguments": {}}}, {"function": {"name": "open_wifi_settings", "arguments": {}}}])}
    swapped = [AssistantMessage(tool_calls=[ToolCall(id="1", name="open_wifi_settings", arguments="{}"), ToolCall(id="2", name="turn_on_flashlight", arguments="")])]
    assert exact(swapped, two) == 0.0  # order counts, as in Google's scoring
    env = load_environment(train_size=50, eval_size=20)
    for row in env.eval_dataset:  # the gold, read back from the dataset, must be matchable by a perfect answer
        perfect = [AssistantMessage(tool_calls=[ToolCall(id=str(i), name=c["function"]["name"], arguments=json.dumps(c["function"]["arguments"]))
                                                for i, c in enumerate(gold(row["answer"]))])]
        assert exact(perfect, row["answer"]) == 1.0, row["answer"]
    print("mobile_actions ok", len(env.dataset), len(env.eval_dataset))
