"""Each conversation of an SFT dataset is rendered at its own reasoning effort.

The served prompt carries the effort (NemoChonk-Nano's [MODEL_SETTINGS], the effort line of other templates), so a row
collected at "low" or "max" has to be trained behind that prompt, not behind the model's default. The effort travels in
an optional column from the dataset to the native encoder, which takes one effort per call.
"""

import json

import numpy as np
import pytest
from datasets import Dataset as HfDataset
from datasets import Value

from surogate.core.config.dataset_config import ConversationDatasetConfig, create_dataset_config
from surogate.core.datasets.loader import concat_datasets, pre_process
from surogate.train.tokenize import _encode_and_prepare_native, _encode_conversations
from surogate.utils.dict import DictDefault


def config(**kw):
    return ConversationDatasetConfig(DictDefault({"path": "x", "type": "conversation", **kw}))


def turns(i):
    return [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}]


def rows(efforts, column="reasoning_effort"):
    return [{"messages": turns(i), column: e} for i, e in enumerate(efforts)]


class RecordingTokenizer:
    """Stands in for the native tokenizer: a row's ids are [effort, row number], so a swap or a lost effort shows."""

    EFFORT = {None: 0, "low": 1, "high": 2, "max": 3}

    def __init__(self):
        self.calls = []

    def encode_for_training_json_batch(self, conversations, tools=None, strategy="default", reasoning_effort=None):
        assert tools is None or len(tools) == len(conversations)
        self.calls.append((reasoning_effort, len(conversations), strategy))
        numbers = [int(json.loads(c)[0]["content"].split()[1]) for c in conversations]
        effort = self.EFFORT[reasoning_effort]
        return [{"input_ids": [100 + effort, n, 7], "labels": [-100, n, 7]} for n in numbers]


def test_every_row_is_encoded_at_its_own_effort_and_in_order():
    tok = RecordingTokenizer()
    efforts = ["low", "", "max", "low", None, "high", "max"]
    out = _encode_conversations(tok, [turns(i) for i in range(7)], [""] * 7, efforts, "last_round")
    assert [r["input_ids"][:2] for r in out] == [[101, 0], [100, 1], [103, 2], [101, 3], [100, 4], [102, 5], [103, 6]]
    assert sorted(tok.calls, key=str) == sorted(
        [("low", 2, "last_round"), (None, 2, "last_round"), ("max", 2, "last_round"), ("high", 1, "last_round")], key=str
    )


def test_a_dataset_without_the_column_is_one_call_at_the_default():
    tok = RecordingTokenizer()
    ds = HfDataset.from_list([{"messages": turns(i)} for i in range(5)])
    tokens, _, _ = _encode_and_prepare_native(tok, ds)
    assert tok.calls == [(None, 5, "default")]
    np.testing.assert_array_equal(np.stack(tokens)[:, 0], 100)


@pytest.mark.parametrize("column, kw", [("reasoning_effort", {}), ("effort", {"reasoning_effort_field": "effort"})])
def test_the_column_reaches_the_encoder(column, kw):
    ds = pre_process(HfDataset.from_list(rows(["max", None, "low"], column)), config(**kw))
    tok = RecordingTokenizer()
    tokens, _, _ = _encode_and_prepare_native(tok, ds)
    np.testing.assert_array_equal(np.stack(tokens)[:, :2], [[103, 0], [100, 1], [101, 2]])


def text(cfg_type="text", **kw):
    return create_dataset_config(DictDefault({"path": "x", "type": cfg_type, **kw}))


def test_mixing_datasets_keeps_the_efforts():
    """A dataset with efforts, one without, one whose strings arrive as large_string, and text rows with an unrelated
    column of the same name: every conversation keeps its own effort, everything else is at the default."""
    wide = HfDataset.from_list(rows(["low"])).cast_column("reasoning_effort", Value("large_string"))
    parts = [
        pre_process(HfDataset.from_list(rows(["max", None])), config()),
        pre_process(HfDataset.from_list([{"messages": turns(5)}]), config()),
        pre_process(wide, config()),
        pre_process(HfDataset.from_list([{"text": "question 9", "reasoning_effort": 3}]), text(text_field="text")),
    ]
    both = concat_datasets(parts)
    assert both["reasoning_effort"][:] == ["max", "", "", "low", ""]
    tok = RecordingTokenizer()
    tokens, _, _ = _encode_and_prepare_native(tok, both)
    np.testing.assert_array_equal(np.stack(tokens)[:, :2], [[103, 0], [100, 1], [100, 5], [101, 0], [100, 9]])


def test_a_named_column_must_exist_and_hold_text():
    ds = HfDataset.from_list(rows([1, 2]))
    with pytest.raises(ValueError, match="Reasoning-effort field 'effort' is missing"):
        pre_process(ds, config(reasoning_effort_field="effort"))
    with pytest.raises(ValueError, match="must hold text"):
        pre_process(ds, config(reasoning_effort_field="reasoning_effort"))


def test_an_unrelated_column_of_that_name_is_ignored():
    out = pre_process(HfDataset.from_list(rows([1, 2])), config())
    assert out["reasoning_effort"][:] == ["", ""]


@pytest.mark.parametrize("column", ["messages", "conversations"])
def test_auto_datasets_with_chat_data_keep_the_effort(column):
    data = [{column: turns(i), "reasoning_effort": e} for i, e in enumerate(["max", None, "low"])]
    out = pre_process(HfDataset.from_list(data), text("auto"))
    tok = RecordingTokenizer()
    tokens, _, _ = _encode_and_prepare_native(tok, out)
    np.testing.assert_array_equal(np.stack(tokens)[:, :2], [[103, 0], [100, 1], [101, 2]])
