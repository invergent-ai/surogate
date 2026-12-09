"""dispatch-PP cross-pipeline data parallelism: the host-side helpers (no GPU).

* shard_rows splits a step's rows deterministically, balanced by tokens, and keeps a group's rows together;
* sample_mean_dloss seeds a sample mean over the GLOBAL batch, so the pipelines' summed gradients are the one-pipeline
  gradient;
* the TCP rendezvous hands pipeline 0's ids to the others and refuses a peer with another configuration, but not a
  stray connection.
"""

import json
import socket
import struct
import threading
import time

import numpy as np
import pytest

from surogate.train import dispatch_pp_dp as dp


def test_shard_rows_is_a_balanced_partition():
    rng = np.random.default_rng(0)
    tokens = rng.integers(1000, 262144, 37).tolist()
    shards = [dp.shard_rows(tokens, r, 2) for r in range(2)]
    assert sorted(shards[0] + shards[1]) == list(range(37))
    assert not set(shards[0]) & set(shards[1])
    loads = [sum(tokens[i] for i in s) for s in shards]
    assert abs(loads[0] - loads[1]) <= max(tokens)
    assert shards == [dp.shard_rows(tokens, r, 2) for r in range(2)]  # deterministic
    assert all(s == sorted(s) for s in shards)


def test_shard_rows_keeps_groups_together():
    tokens = [10, 20, 30, 40, 50, 60]
    groups = ["a", "b", "a", "c", "b", "c"]
    shards = [dp.shard_rows(tokens, r, 2, groups=groups) for r in range(2)]
    assert sorted(shards[0] + shards[1]) == list(range(6))
    for g in set(groups):
        rows = [i for i, x in enumerate(groups) if x == g]
        assert any(set(rows) <= set(s) for s in shards), g


def test_shard_rows_needs_a_row_per_pipeline():
    with pytest.raises(ValueError, match="at least one"):
        dp.shard_rows([5], 0, 2)
    with pytest.raises(ValueError, match="at least one"):
        dp.shard_rows([5, 6], 0, 2, groups=["x", "x"])


@pytest.mark.parametrize("tokens,size", [([5, 0, 0], 3), ([0, 0], 2), ([0, 0, 0, 7], 4), ([9, 9, 0, 0, 0], 3)])
def test_shard_rows_gives_every_pipeline_a_row_even_with_empty_rows(tokens, size):
    # Rows without supervised tokens weigh 0; they must still spread so that no pipeline is left without a row
    # (a pipeline without a row makes no apply, and its peers would wait for it).
    shards = [dp.shard_rows(tokens, r, size) for r in range(size)]
    assert all(shards), shards
    assert sorted(i for s in shards for i in s) == list(range(len(tokens)))


def test_shard_rows_every_pipeline_gets_a_group_random():
    rng = np.random.default_rng(3)
    for _ in range(300):
        size = int(rng.integers(2, 6))
        n = int(rng.integers(size, 3 * size + 1))
        tokens = (rng.integers(0, 4, n) * (rng.random(n) < 0.5)).tolist()  # many zero-token rows
        groups = rng.integers(0, n, n).tolist()
        if len(set(groups)) < size:
            continue
        shards = [dp.shard_rows(tokens, r, size, groups=groups) for r in range(size)]
        assert all(shards), (tokens, groups, shards)
        assert sorted(i for s in shards for i in s) == list(range(n))


def test_shard_rows_refuses_negative_counts():
    with pytest.raises(ValueError, match=">= 0"):
        dp.shard_rows([3, -1], 0, 2)


def test_sample_mean_dloss_sums_to_the_global_sample_mean():
    rng = np.random.default_rng(1)
    rows, S = 7, 64
    tgt = np.full((rows, S), -100, np.int32)
    for i in range(rows):
        lo, hi = sorted(rng.integers(0, S, 2))
        tgt[i, lo:hi + 1] = 5
    whole = dp.sample_mean_dloss(tgt, rows)
    # Each sample's seeds sum to 1 / N: every sample weighs the same, whatever its length.
    np.testing.assert_allclose(whole.sum(axis=1), np.full(rows, 1.0 / rows), rtol=1e-6)
    assert np.all(whole[tgt == -100] == 0)
    # Split over two pipelines with the global count: the same seeds, row for row.
    for r in range(2):
        mine = dp.shard_rows((tgt != -100).sum(axis=1).tolist(), r, 2)
        np.testing.assert_array_equal(dp.sample_mean_dloss(tgt[mine], rows), whole[mine])


def test_sample_mean_dloss_with_samples_over_several_rows():
    tgt = np.full((3, 8), -100, np.int32)
    tgt[0, :2] = 1  # sample 0: 2 + 6 tokens over rows 0 and 1
    tgt[1, :6] = 1
    tgt[2, :4] = 1  # sample 1: 4 tokens
    seeds = dp.sample_mean_dloss(tgt, global_samples=2, sample_rows=[0, 0, 1])
    np.testing.assert_allclose(seeds[0, :2], 1 / (8 * 2))
    np.testing.assert_allclose(seeds[1, :6], 1 / (8 * 2))
    np.testing.assert_allclose(seeds[2, :4], 1 / (4 * 2))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_pair(fp0, fp1, n_ids=3, size=2, n_ids1=None, before_peer=None, peer_delay=0.0, rank0_delay=0.0):
    """Pipeline 0 and pipeline 1 in threads; `before_peer(port)` runs once pipeline 0 listens, before pipeline 1
    starts (after `peer_delay` s); pipeline 0 starts after `rank0_delay` s."""
    port = _free_port()
    out, errs = {}, {}
    counter = iter(range(1000))

    def fake_id():
        return bytes([next(counter) % 256]) * 128

    def run(rank, fp, delay, ids):
        time.sleep(delay)
        try:
            out[rank] = dp.rendezvous(rank, size, "127.0.0.1", port, n_ids=ids, config_fingerprint=fp,
                                      timeout_s=20, generate_id=fake_id)
        except Exception as e:  # noqa: BLE001 - reported to the test
            errs[rank] = e

    t0 = threading.Thread(target=run, args=(0, fp0, rank0_delay, n_ids))
    t1 = threading.Thread(target=run, args=(1, fp1, peer_delay, n_ids if n_ids1 is None else n_ids1))
    t0.start()
    if before_peer is not None:
        _wait_listening(port)
        before_peer(port)
    t1.start()
    for t in (t0, t1):
        t.join(30)
    return out, errs


def _wait_listening(port, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            # A probe that sends nothing and closes at once: pipeline 0 must drop it and keep waiting.
            socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
            return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError("pipeline 0 did not listen")


def test_rendezvous_hands_out_pipeline_0_ids():
    out, errs = _run_pair("abc", "abc")
    assert not errs, errs
    assert out[0] == out[1]
    assert len(out[0]) == 3 and all(len(i) == 128 for i in out[0])
    assert len(set(out[0])) == 3  # one id per local GPU


def test_rendezvous_refuses_another_configuration():
    out, errs = _run_pair("abc", "xyz")
    assert set(errs) == {0, 1}, (out, errs)
    assert "fingerprint" in str(errs[0]) and "fingerprint" in str(errs[1])


def test_rendezvous_ignores_stray_connections():
    def strays(port):
        with socket.create_connection(("127.0.0.1", port)) as s:
            s.sendall(b"GET / HTTP/1.1\r\n\r\n")  # not this protocol at all
        with socket.create_connection(("127.0.0.1", port)) as s:
            body = json.dumps({"magic": "OTHER", "rank": 1}).encode()  # framed, but another protocol
            s.sendall(struct.pack("!Q", len(body)) + body)
        with socket.create_connection(("127.0.0.1", port)) as s:
            s.sendall(struct.pack("!Q", 1 << 40))  # an absurd length

    out, errs = _run_pair("abc", "abc", before_peer=strays)
    assert not errs, errs
    assert out[0] == out[1] and len(out[0]) == 3


def test_rendezvous_peer_waits_for_a_late_pipeline_0():
    out, errs = _run_pair("abc", "abc", rank0_delay=3.0)
    assert not errs, errs
    assert out[0] == out[1]


def test_rendezvous_refuses_another_gpu_count():
    out, errs = _run_pair("abc", "abc", n_ids=3, n_ids1=2)
    assert set(errs) == {0, 1}, (out, errs)
    assert "local GPUs" in str(errs[0]) and "local GPUs" in str(errs[1])


def test_rendezvous_keeps_the_links_open_for_liveness():
    port = _free_port()
    out, errs = {}, {}

    def fake_id():
        return b"\x07" * 128

    def run(rank):
        try:
            out[rank] = dp.rendezvous(rank, 2, "127.0.0.1", port, n_ids=2, timeout_s=20, generate_id=fake_id,
                                      keep_links=True)
        except Exception as e:  # noqa: BLE001 - reported to the test
            errs[rank] = e

    threads = [threading.Thread(target=run, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errs, errs
    (ids0, links0), (ids1, links1) = out[0], out[1]
    assert ids0 == ids1 and len(links0) == 1 and len(links1) == 1
    a, b = links0[0], links1[0]
    assert a.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
    # Open and silent: nothing to read yet. Closing one end is seen by the other as end of stream.
    b.setblocking(False)
    with pytest.raises(BlockingIOError):
        b.recv(1, socket.MSG_PEEK)
    a.close()
    b.setblocking(True)
    b.settimeout(5)
    assert b.recv(1) == b""
    b.close()


def test_rendezvous_refusal_reaches_the_pipelines_already_accepted():
    # Three pipelines; pipeline 2 brings another configuration. Pipeline 1, already accepted, must hear of the refusal
    # at once instead of waiting for its deadline.
    port = _free_port()
    errs, done = {}, {}

    def run(rank, fp, delay):
        time.sleep(delay)
        t0 = time.monotonic()
        try:
            dp.rendezvous(rank, 3, "127.0.0.1", port, n_ids=1, config_fingerprint=fp, timeout_s=60,
                          generate_id=lambda: b"\x01" * 128)
        except Exception as e:  # noqa: BLE001 - reported to the test
            errs[rank] = e
        done[rank] = time.monotonic() - t0

    threads = [threading.Thread(target=run, args=a) for a in ((0, "abc", 0.0), (1, "abc", 0.5), (2, "xyz", 2.0))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(90)
    assert set(errs) == {0, 1, 2}, errs
    assert "refused" in str(errs[1]) and "fingerprint" in str(errs[1])
    assert done[1] < 20, done


def test_rendezvous_needs_pipeline_0s_address_on_the_others():
    with pytest.raises(ValueError, match="address"):
        dp.rendezvous(1, 2, "0.0.0.0", 1, n_ids=1, timeout_s=1)


def test_build_digest_names_the_native_modules():
    pytest.importorskip("surogate._surogate")
    d = dp._build_digest()
    assert len(d) == 16 and int(d, 16) >= 0
    assert d == dp._build_digest()


def test_fingerprint_is_order_independent():
    assert dp.fingerprint(a=1, b="x") == dp.fingerprint(b="x", a=1)
    assert dp.fingerprint(a=1) != dp.fingerprint(a=2)
