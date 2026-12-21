"""Each conversation of an SFT dataset is rendered at its own reasoning effort.

The served prompt carries the effort (NemoChonk-Nano's [MODEL_SETTINGS], the effort line of other templates), so a row
collected at "low" or "max" has to be trained behind that prompt, not behind the model's default. The effort travels in
an optional column from the dataset to the native encoder, which takes one effort per call.
"""

import json

import numpy as np
import pytest
from datasets import Dataset as HfDataset

from surogate.core.config.dataset_config import ConversationDatasetConfig
from surogate.core.datasets.loader import concat_datasets
from surogate.core.datasets.preprocessor.conversation import ConversationPreprocessor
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
    ds = ConversationPreprocessor(config(**kw))(HfDataset.from_list(rows(["max", None, "low"], column)))
    tok = RecordingTokenizer()
    tokens, _, _ = _encode_and_prepare_native(tok, ds)
    np.testing.assert_array_equal(np.stack(tokens)[:, :2], [[103, 0], [100, 1], [101, 2]])


def test_mixing_with_a_dataset_that_has_no_effort_keeps_the_efforts():
    a = HfDataset.from_list([{"messages": turns(0), "reasoning_effort": "max"}])
    b = HfDataset.from_list([{"messages": turns(1)}])
    both = concat_datasets([a, b])
    assert both["reasoning_effort"][:] == ["max", ""]


def test_a_named_column_must_exist_and_an_effort_must_be_text():
    config().validate_columns(["messages"])
    with pytest.raises(ValueError, match="Reasoning-effort field 'effort' is missing"):
        config(reasoning_effort_field="effort").validate_columns(["messages"])
    with pytest.raises(ValueError, match="must be a string"):
        ConversationPreprocessor(config()).preprocess_batch([{"messages": turns(0), "reasoning_effort": 3}])
