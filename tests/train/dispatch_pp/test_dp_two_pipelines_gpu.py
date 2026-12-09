"""dispatch-PP cross-pipeline data parallelism on one host: two pipelines against one pipeline over the same rows.

Each pipeline is its own process (dp_worker.py) on its own GPUs, as on two hosts; they meet through the TCP rendezvous
and pair their GPUs with NCCL. A one-pipeline pass then computes every step's gradient and loss at the adapter the
pipelines started that step from. Lines (dp_compare.py): the pipelines' summed gradient and step loss equal the
one-pipeline step within fp32 summation-order noise, the pipelines hold bitwise identical adapters after every step, a
checkpoint resume replays the same bits, a one-ulp difference planted in one pipeline's adapter is caught by the
sync check, an apply with another step index on one pipeline is refused on both (data parallelism stays up), a
caller digest that differs is caught, a pipeline that fails on its own makes the other's apply fail promptly
while both trainers stay usable, and a stalled pipeline makes the other time out clearly with no update on either.

Four shapes: one GPU per pipeline (replicated adapters: the master GPU's gradients are summed), two GPUs per pipeline
with stage-local adapters (every GPU sums its own stage's gradients with its pair), two GPUs per pipeline with
replicated adapters (GPU 0 collects every stage's gradients, sums them with its pair and broadcasts the update), and
four GPUs per pipeline with stage-local adapters (more than two terms in the clip norm's sum; on one host the two
pipelines may still get the same ring order, so the cross-host case is covered by the two-host run, not here).
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

pytestmark = [pytest.mark.gpu]


def _visible_cards():
    """The physical GPUs this test may use: CUDA_VISIBLE_DEVICES (required; the workers run on these and only
    these), as the ids a child process must be given. No CUDA context is opened here."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not vis:
        return []
    cards = [c.strip() for c in vis.split(",") if c.strip()]
    if not torch.cuda.is_available() or torch.cuda.device_count() != len(cards):
        return []
    return cards


def _ports(n):
    """n distinct free ports below the ephemeral range (NCCL's own listeners take ephemeral ports, so a port picked
    there could be taken before the worker binds it)."""
    import random

    lo, _ = (int(x) for x in Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split())
    top = min(lo, 32768)
    if top - 20000 < 1000:
        pytest.skip(f"no room below the ephemeral port range (it starts at {lo}) for this test's rendezvous ports")
    rng = random.Random()
    out = []
    for _ in range(100 * n):
        if len(out) == n:
            break
        p = rng.randrange(20000, top)
        if p in out:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
        out.append(p)
    assert len(out) == n, f"no {n} free ports in 20000..{top}"
    return out


def _worker(work, gpus, cards, rank, size, port, plan, *extra, procs=None, shared_memory=False):
    assert len(cards) == gpus
    env = dict(os.environ)
    # The child sees exactly its own cards, named as the parent's CUDA_VISIBLE_DEVICES names them (physical ids or
    # UUIDs), not by the parent's renumbered indices.
    env.update(CUDA_VISIBLE_DEVICES=",".join(cards), NCCL_SOCKET_IFNAME=env.get("NCCL_SOCKET_IFNAME", "lo"),
               NCCL_IB_DISABLE="1", PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""))
    # Two processes on one host stand for two hosts: their pair traffic goes over sockets, as between hosts. NCCL's
    # peer-to-peer path would also fail here: the processes see different CUDA_VISIBLE_DEVICES, so a device index it
    # takes from one process does not exist in the other ("invalid device ordinal"). shared_memory keeps NCCL's
    # shared-memory path instead (peer-to-peer still off).
    env.update(NCCL_P2P_DISABLE="1", NCCL_SHM_DISABLE="0" if shared_memory else "1")
    with open(work.with_suffix(".log"), "w") as log:
        p = subprocess.Popen([sys.executable, "-B", str(HERE / "dp_worker.py"), "--work", str(work), "--gpus",
                              str(gpus), "--plan", plan, "--rank", str(rank), "--size", str(size), "--host",
                              "127.0.0.1", "--port", str(port), *extra], env=env, stdout=log,
                             stderr=subprocess.STDOUT, cwd=str(ROOT))
    if procs is not None:
        procs.append(p)
    return p


def _kill_all(procs):
    """No worker may outlive the test: a failed or timed-out one would keep its GPUs and wait in NCCL."""
    for p in procs:
        if p.poll() is None:
            p.kill()
    for p in procs:
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            pass


@pytest.mark.parametrize("gpus,replicated,plan,shm", [(1, False, "2,2", False), (2, False, "2,2", False),
                                                      (2, True, "2,2", False), (4, False, "1,1,1,1", False),
                                                      (1, False, "2,2", True)],
                         ids=["replicated-1gpu", "stage-local-2gpu", "replicated-2gpu", "stage-local-4gpu",
                              "replicated-1gpu-shm"])
def test_two_pipelines_match_one(tmp_path, gpus, replicated, plan, shm):
    """shm: the pipelines' pair traffic on NCCL's shared-memory path (peer-to-peer off). Over shared memory a dead
    peer's last posted data can still complete an exchange; the liveness link must refuse to start it, so F5's late
    pipeline must report exactly that refusal ("another pipeline left before this exchange started")."""
    cards = _visible_cards()
    if len(cards) < 2 * gpus:
        pytest.skip(f"needs CUDA_VISIBLE_DEVICES with {2 * gpus} GPUs reserved for this test")
    extra = ["--replicated"] if replicated else []
    procs = []
    try:
        ref = _worker(tmp_path / "ref", gpus, cards[:gpus], 0, 1, 0, plan, *extra, procs=procs)
        assert ref.wait(1800) == 0, (tmp_path / "ref.log").read_text()[-4000:]
        port, *rest = _ports(5)
        more = ",".join(str(p) for p in rest)
        shm_args = ["--expect-link-refusal"] if shm else []
        dps = [_worker(tmp_path / f"dp{r}", gpus, cards[r * gpus:(r + 1) * gpus], r, 2, port, plan, *extra,
                       "--more-ports", more, *shm_args, procs=procs, shared_memory=shm) for r in range(2)]
        for r, p in enumerate(dps):
            assert p.wait(1800) == 0, (tmp_path / f"dp{r}.log").read_text()[-4000:]
        shadow = _worker(tmp_path / "shadow", gpus, cards[:gpus], 0, 1, 0, plan, *extra, "--shadow",
                         str(tmp_path / "dp0"), procs=procs)
        assert shadow.wait(1800) == 0, (tmp_path / "shadow.log").read_text()[-4000:]
    finally:
        _kill_all(procs)
    from dp_compare import compare, verdict

    rep = compare(tmp_path / "shadow", tmp_path / "ref", [tmp_path / "dp0", tmp_path / "dp1"])
    v = verdict(rep)
    print(json.dumps({"verdict": v, "steps": rep["steps"], "replay": rep["replay"]}, indent=1, default=str))
    assert v["PASS"], v
