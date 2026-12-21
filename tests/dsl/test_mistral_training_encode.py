"""Training encodes for Mistral tekken v15 checkpoints (NemoChonk-Nano), which ship no chat template.

The native tokenizer renders such a conversation with the serving engine's Mistral renderer
(csrc/src/tokenizer/mistral_training.cpp over serve/family/impl/frontend/mistral_render.cpp). These checks build a
small byte-level BPE tokenizer whose vocabulary spells the protocol markers as special tokens (no chat template), so
the native tokenizer takes that route, and read the rendering back:

- the prompt as mistral_common writes it: <s>, [SYSTEM_PROMPT], [AVAILABLE_TOOLS] (json.dumps of the tools),
  [MODEL_SETTINGS] with the reasoning effort (default "high"), [INST] ... [/INST];
- an assistant turn as the model writes it: [THINK] ... [/THINK], the answer or [TOOL_CALLS]name[ARGS]{json}, </s>;
- the loss masks: every assistant turn (default), the last one, the thought only, the answer only, all tokens;
- a tokenizer with a chat template keeps its template.

CPU only; skipped without the extension or the tokenizers package.
"""

from __future__ import annotations

import json

import pytest

tokenizers = pytest.importorskip("tokenizers")

MARKERS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
           "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[CALL_ID]", "[THINK]",
           "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]


def _native():
    try:
        from surogate._surogate import Tokenizer
    except ImportError:
        pytest.skip("surogate extension not built")
    return Tokenizer


def _write_tokenizer(path, chat_template=None):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    byte_vocab = {tok: i + len(MARKERS) for i, tok in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab = {m: i for i, m in enumerate(MARKERS)} | byte_vocab
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(MARKERS)
    path.mkdir(parents=True, exist_ok=True)
    tok.save(str(path / "tokenizer.json"))
    config = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "add_bos_token": True,
              "tokenizer_class": "PreTrainedTokenizerFast"}
    if chat_template:
        config["chat_template"] = chat_template
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    return path


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    return _native().from_pretrained(str(_write_tokenizer(tmp_path_factory.mktemp("mistral"))))


def _encode(tok, messages, tools=None, strategy="default", effort=None):
    tool_jsons = [[json.dumps(t) for t in tools]] if tools else None
    [r] = tok.encode_for_training_json_batch([json.dumps(messages)], tool_jsons, strategy=strategy,
                                             reasoning_effort=effort)
    return r["input_ids"], r["labels"]


def _text(tok, ids):
    return "".join(tok.decode([i], False) for i in ids)


def _trained(tok, ids, labels):
    """The trained spans' text, joined by |."""
    spans, cur = [], []
    for i, lab in zip(ids, labels):
        if lab != -100:
            assert lab == i
            cur.append(i)
        elif cur:
            spans.append(_text(tok, cur))
            cur = []
    if cur:
        spans.append(_text(tok, cur))
    return "|".join(spans)


CHAT = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet back."},
        {"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Bye."}]


def test_render_and_default_mask(tok):
    ids, labels = _encode(tok, CHAT)
    assert _text(tok, ids) == ("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": "
                               "\"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]Greet back.[/THINK]Hello!</s>"
                               "[INST]Bye[/INST]Bye.</s>")
    assert labels[0] == -100
    assert _trained(tok, ids, labels) == "[THINK]Greet back.[/THINK]Hello!</s>|Bye.</s>"


def test_sft_rows_carry_their_own_effort(tok):
    """`surogate sft` renders each conversation at the effort in its row, as the engine served it."""
    from surogate.train.tokenize import _encode_conversations

    turn = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet."}]
    rows = _encode_conversations(tok, [turn] * 4, None, ["max", "", "low", "max"])
    texts = [_text(tok, r["input_ids"]) for r in rows]
    for text, effort in zip(texts, ["max", "high", "low", "max"]):
        assert text == (f"<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]Hi[/INST]"
                        "[THINK]Greet.[/THINK]Hello!</s>")
    assert all(_trained(tok, r["input_ids"], r["labels"]) == "[THINK]Greet.[/THINK]Hello!</s>" for r in rows)


def test_strategies(tok):
    ids, labels = _encode(tok, CHAT, strategy="last_round")
    assert _trained(tok, ids, labels) == "Bye.</s>"
    ids, labels = _encode(tok, CHAT, strategy="thinking_only")
    assert _trained(tok, ids, labels) == "[THINK]Greet back.[/THINK]"
    ids, labels = _encode(tok, CHAT, strategy="final_only")
    assert _trained(tok, ids, labels) == "Hello!</s>"  # the second turn has no thought
    ids, labels = _encode(tok, CHAT, strategy="all")
    assert labels[0] == -100 and labels[1:] == ids[1:]


def test_effort_and_tools(tok):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
                                               "parameters": {"type": "object",
                                                              "properties": {"city": {"type": "string"}}}}}]
    chat = [{"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "abcdefghi", "type": "function", "function": {
                "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "abcdefghi", "content": "18 C"},
            {"role": "assistant", "content": "18 C."}]
    ids, labels = _encode(tok, chat, tools=tools, effort="max")
    text = _text(tok, ids)
    assert text.startswith("<s>[AVAILABLE_TOOLS][" + json.dumps(tools[0]) + "][/AVAILABLE_TOOLS]"
                           "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Weather in Paris?")
    # arguments re-spelled by json.loads / json.dumps
    assert _trained(tok, ids, labels) == "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>|18 C.</s>"
    assert "[TOOL_RESULTS]18 C[/TOOL_RESULTS]" in text


def test_history_turn_with_trailing_space(tok):
    # History keeps a turn's trailing space; a turn rendered alone (continue mode) would strip it.
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello "},
            {"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Bye."}]
    ids, labels = _encode(tok, chat)
    assert ids, "a history turn ending in a space must not drop the conversation"
    assert _trained(tok, ids, labels) == "Hello </s>|Bye.</s>"


def test_final_turn_with_tool_calls(tok):
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    chat = [{"role": "user", "content": "Call f"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "abcdefghi", "type": "function",
                                                                "function": {"name": "f", "arguments": "{}"}}]}]
    ids, labels = _encode(tok, chat, tools=tools)
    assert _trained(tok, ids, labels) == "[TOOL_CALLS]f[ARGS]{}</s>"


def test_final_only_skips_a_turn_without_a_thought(tok):
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Plain."}]
    ids, labels = _encode(tok, chat, strategy="final_only")
    assert all(x == -100 for x in labels)


def test_unsplittable_conversation_is_dropped(tok):
    # Consecutive assistant messages merge in the renderer: the first turn is not a prefix of the conversation.
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "A"},
            {"role": "assistant", "content": "B"}]
    ids, labels = _encode(tok, chat)
    assert ids == [] and labels == []


def test_a_chat_template_keeps_its_template(tmp_path):
    path = _write_tokenizer(tmp_path / "t", chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}")
    tok = _native().from_pretrained(str(path))
    ids, _ = _encode(tok, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}])
    assert _text(tok, ids).endswith("HiYo")
    assert "[INST]" not in _text(tok, ids)
