"""`get_eval_sampling_args` must hand verifiers plain dicts.

The orchestrator's config arrives as `DictDefault`. A nested option under
`eval.sampling.extra_body`, such as `chat_template_kwargs`, used to stay a
`DictDefault` inside the request, and verifiers' pydantic request model then
fails to serialize it ("'None' is not an instance of 'SchemaSerializer'"): the
orchestrator dies at the base-model eval, before the first training step.
`get_sampling_args` already converts the rollout side; eval has to as well.
"""

from __future__ import annotations

import pytest

from surogate.core.config.grpo_orch_config import GRPOEvalSamplingConfig
from surogate.grpo.orchestrator.eval_utils import get_eval_sampling_args
from surogate.utils.dict import DictDefault

NESTED = {"temperature": 0.0, "max_tokens": 64, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


def _args(cfg: dict) -> dict:
    return get_eval_sampling_args(GRPOEvalSamplingConfig(DictDefault(cfg)))


def _no_dict_default(value) -> bool:
    if isinstance(value, DictDefault):
        return False
    if isinstance(value, dict):
        return all(_no_dict_default(v) for v in value.values())
    if isinstance(value, list):
        return all(_no_dict_default(v) for v in value)
    return True


def test_a_nested_extra_body_reaches_the_request_as_plain_dicts():
    args = _args(NESTED)
    assert args["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert _no_dict_default(args)


def test_the_eval_request_serializes_with_a_nested_extra_body():
    """The failure as the orchestrator hit it: building and dumping the run_group request."""
    vf = pytest.importorskip("verifiers")
    from verifiers.serve.types import RunGroupRequest

    request = RunGroupRequest(
        group_inputs=[vf.RolloutInput(prompt=[{"role": "user", "content": "hi"}], example_id=0)],
        client_config=vf.ClientConfig(api_base_url="http://localhost:8000/v1"),
        model="m",
        sampling_args=_args(NESTED),
        max_retries=0,
        state_columns=[],
    )
    dumped = request.model_dump(mode="python", warnings=False)
    assert dumped["sampling_args"]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_server_side_extensions_still_land_in_extra_body():
    args = _args({**NESTED, "top_k": 20, "min_p": 0.05, "min_tokens": 4, "repetition_penalty": 1.1})
    assert args["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False},
        "top_k": 20,
        "min_p": 0.05,
        "min_tokens": 4,
        "repetition_penalty": 1.1,
    }
    assert args["temperature"] == 0.0 and args["max_tokens"] == 64
