"""An eval round never has more than `eval.max_concurrent` groups in flight.

Without the cap every eval prompt went to the rollout server at once, past its
admission bound, and came back 429 (see `surogate/grpo/utils/capacity.py`).
"""

from __future__ import annotations

import asyncio

from surogate.grpo.orchestrator import vf_utils


def test_the_semaphore_bounds_groups_in_flight(monkeypatch):
    live, peak = 0, 0

    async def fake_run_group(**kwargs):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.01)
        live -= 1
        return [{"example_id": kwargs["example"]}]

    async def fake_score(env, result, deferred):
        return result

    monkeypatch.setattr(vf_utils, "run_group", fake_run_group)
    monkeypatch.setattr(vf_utils, "score_group_best_effort", fake_score)

    async def client():
        return None

    async def run(semaphore):
        return await vf_utils.generate(env=None, model_name="m", examples=list(range(40)), rollouts_per_example=1,
                                       sampling_args={}, get_client=client, semaphore=semaphore)

    out = asyncio.run(run(asyncio.Semaphore(5)))
    assert len(out) == 40 and peak == 5
    peak = 0
    asyncio.run(run(None))
    assert peak == 40  # no cap: everything at once, as before
