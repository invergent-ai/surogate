"""Cross-pipeline data parallelism for dispatch-PP.

Several trainer processes, typically one per host, each run the same dispatch-PP stage plan on their own rows of a
step. Local GPU g of every pipeline holds the same stages, so the trainer pairs it with GPU g of the other pipelines
(one NCCL communicator per local GPU). At every optimizer apply of ``dispatch_pp_train_step_multigpu`` the LoRA
gradients and the step's valid tokens / loss are summed over the pipelines, and every pipeline applies the same
update.

What this module adds around the native calls:

* ``setup``: the TCP rendezvous that hands pipeline 0's NCCL ids to the others (no shared filesystem is needed or
  used), plus a check that every pipeline runs the same configuration fingerprint. Its connections stay open as a
  liveness link: the trainer polls them in every wait, so a pipeline that aborts or exits is noticed at once by the
  others whatever NCCL transport they use (TCP keepalive also ends the wait on a link that went silent).
* ``shard_rows``: a deterministic split of a step's rows over the pipelines, balanced by tokens, that keeps the rows of
  one group (e.g. one trajectory) together.
* ``sample_mean_dloss``: per-token loss seeds for a sample-mean objective over the GLOBAL batch.

The caller's contract:

* Every pipeline makes the same sequence of optimizer applies (same ``step_idx``, stages, loss kind and optimizer
  config; the trainer refuses, on every pipeline at once, an apply whose stages, step index, loss kind, value-head
  mode (critic or actor step) or optimizer config differ between the pipelines). Calls with ``apply_update=False`` stay local and may differ in number. Each
  pipeline needs at least one row per step.
* Errors: a failed exchange with the peers, or any error out of a dispatch-PP train / scoring call while data
  parallelism is on, tears it down on that pipeline and raises; the peers' next exchange then fails promptly. The
  trainer stays usable, but the pipelines may no longer hold the same adapters: resume every pipeline from the same
  checkpoint and set up again (``setup``), then ``check_sync``.
* ``custom_dloss`` seeds are normalized with GLOBAL counts; the pipelines' gradients are summed, not averaged.
  The built-in cross-entropy is normalized by the global valid-token count by the trainer itself.
* Parameters kept outside the trainer (e.g. a value head) are summed with ``trainer.dispatch_pp_dp_allreduce``.
* ``trainer.dispatch_pp_dp_check_sync()`` after every adapter / checkpoint load and at every checkpoint.
* ``NCCL_SOCKET_IFNAME`` (and, without RDMA, ``NCCL_IB_DISABLE=1``) must be in the environment before the trainer is
  built: NCCL fixes its network interface at its first use in the process.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import time
from typing import Iterable, Sequence

import numpy as np

_MAGIC = b"SGDPPDP1"


def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("dispatch_pp_dp: rendezvous peer closed the connection")
        buf += chunk
    return bytes(buf)


def _recv_msg(sock: socket.socket, limit: int = 1 << 20) -> bytes:
    (n,) = struct.unpack("!Q", _recv_exact(sock, 8))
    if n > limit:
        raise ConnectionError(f"dispatch_pp_dp: rendezvous message of {n} bytes")
    return _recv_exact(sock, n)


def _read_hello(conn: socket.socket) -> dict | None:
    """A peer's hello, or None if the connection does not carry one of this protocol within 60 s."""
    try:
        conn.settimeout(60.0)
        hello = json.loads(_recv_msg(conn, limit=1 << 16).decode())
        if not isinstance(hello, dict) or hello.get("magic") != _MAGIC.decode():
            return None
        hello["rank"] = int(hello.get("rank"))
        return hello
    except (OSError, ConnectionError, ValueError, TypeError, struct.error):
        return None


def fingerprint(**facts) -> str:
    """A short digest of what every pipeline must agree on (stage plan, sequence length, LoRA config, ...)."""
    blob = json.dumps(facts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _keepalive(sock: socket.socket) -> None:
    """A silent link (no reset, no packets) ends within ~6 min instead of only at the trainer's timeouts."""
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, val in (("TCP_KEEPIDLE", 120), ("TCP_KEEPINTVL", 30), ("TCP_KEEPCNT", 8)):
        if hasattr(socket, opt):
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), val)


def rendezvous(rank: int, size: int, host: str, port: int, *, n_ids: int, config_fingerprint: str = "",
               timeout_s: float = 1800.0, generate_id=None, keep_links: bool = False):
    """Hand pipeline 0's NCCL ids to every other pipeline over TCP; returns the ids (same list on every rank).

    Pipeline 0 listens on (host, port) and generates ``n_ids`` ids in its own process (the NCCL bootstrap root lives
    in the process that generates the id). ``host`` is pipeline 0's address as the others reach it; pipeline 0 binds
    exactly it ("" or "0.0.0.0": every interface, pipeline 0 only). Every other pipeline connects (retrying until
    ``timeout_s``) and sends its rank, id count and fingerprint; a mismatch is refused on every pipeline.

    ``keep_links``: return ``(ids, sockets)`` with the connections left open (pipeline 0: one per other pipeline;
    the others: the one to pipeline 0) for the trainer's liveness link (``setup``).

    Pipeline 0 ignores (closes) a connection that does not speak this protocol, and a second hello for a rank already
    seen replaces the first (a restarted peer). Only a real peer with another pipeline count, id count, rank range or
    fingerprint ends the rendezvous with an error.
    """
    if size < 2 or not 0 <= rank < size:
        raise ValueError(f"dispatch_pp_dp: pipeline {rank} of {size}")
    if rank > 0 and host in ("", "0.0.0.0"):
        raise ValueError("dispatch_pp_dp: the other pipelines need pipeline 0's address, not a wildcard")
    deadline = time.monotonic() + timeout_s
    if rank == 0:
        if generate_id is None:
            from surogate import _surogate

            generate_id = _surogate.generate_nccl_id
        ids = [bytes(generate_id()) for _ in range(n_ids)]
        srv = socket.create_server(("" if host in ("", "0.0.0.0") else host, port), reuse_port=False)
        srv.settimeout(5.0)
        seen: dict[int, socket.socket] = {}
        kept = False
        try:
            while len(seen) < size - 1:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"dispatch_pp_dp: {size - 1 - len(seen)} pipeline(s) did not connect to "
                                       f"{host}:{port} in {timeout_s:.0f} s")
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                hello = _read_hello(conn)
                if hello is None:
                    conn.close()  # not a peer of this protocol (or it went away mid-hello): keep waiting
                    continue
                rank_seen = hello["rank"]
                problem = ""
                if hello.get("size") != size:
                    problem = f"it runs {hello.get('size')} pipelines, pipeline 0 runs {size}"
                elif not 1 <= rank_seen < size:
                    problem = f"rank {rank_seen} is outside 1..{size - 1}"
                elif hello.get("n_ids") != n_ids:
                    problem = f"it has {hello.get('n_ids')} local GPUs, pipeline 0 has {n_ids}"
                elif hello.get("fingerprint") != config_fingerprint:
                    problem = (f"configuration fingerprint {hello.get('fingerprint')!r} differs from pipeline 0's "
                               f"{config_fingerprint!r}")
                if problem:
                    # Tell the refused pipeline, and those already accepted, so none waits for its deadline.
                    note = json.dumps({"error": f"pipeline {rank_seen} was refused: {problem}"}).encode()
                    for c in [conn, *seen.values()]:
                        try:
                            _send_msg(c, note)
                        except OSError:
                            pass
                    conn.close()
                    raise RuntimeError(f"dispatch_pp_dp: refused pipeline {rank_seen}: {problem}")
                old = seen.pop(rank_seen, None)
                if old is not None:
                    old.close()  # the same rank again: a restarted peer replaces the first connection
                seen[rank_seen] = conn
            for conn in seen.values():
                _send_msg(conn, json.dumps({"ok": True}).encode() + b"\n" + b"".join(ids))
            if keep_links:
                for conn in seen.values():
                    conn.settimeout(None)
                    _keepalive(conn)
                kept = True
                return ids, [seen[r] for r in sorted(seen)]
        finally:
            if not kept:
                for conn in seen.values():
                    conn.close()
            srv.close()
        return ids
    hello = json.dumps({"magic": _MAGIC.decode(), "rank": rank, "size": size, "n_ids": n_ids,
                        "fingerprint": config_fingerprint}).encode()
    while True:
        # Pipeline 0 may not listen yet, or may drop a connection (e.g. a slow hello): retry until the deadline.
        try:
            conn = socket.create_connection((host, port), timeout=10.0)
            ok = False
            try:
                conn.settimeout(max(60.0, deadline - time.monotonic()))
                _send_msg(conn, hello)
                reply = _recv_msg(conn)
                try:
                    status = json.loads(reply.partition(b"\n")[0].decode())
                except ValueError as e:
                    raise ConnectionError("dispatch_pp_dp: not a rendezvous reply") from e
                if not isinstance(status, dict) or ("error" not in status and status.get("ok") is not True):
                    raise ConnectionError("dispatch_pp_dp: not a rendezvous reply")  # e.g. a loopback self-connect
                ok = keep_links and "error" not in status
            finally:
                if not ok:
                    conn.close()
            break
        except OSError as e:  # ConnectionError and socket.timeout included
            if time.monotonic() > deadline:
                raise TimeoutError(f"dispatch_pp_dp: no ids from pipeline 0 at {host}:{port} in {timeout_s:.0f} s "
                                   f"({e})") from e
            time.sleep(2.0)
    head, _, blob = reply.partition(b"\n")
    status = json.loads(head.decode())  # checked in the loop above
    if "error" in status:
        raise RuntimeError(f"dispatch_pp_dp: pipeline 0 refused this pipeline: {status['error']}")
    if len(blob) != 128 * n_ids:
        if keep_links:
            conn.close()
        raise ConnectionError("dispatch_pp_dp: truncated NCCL ids")
    ids = [blob[i * 128:(i + 1) * 128] for i in range(n_ids)]
    if keep_links:
        conn.settimeout(None)
        _keepalive(conn)
        return ids, [conn]
    return ids


def setup(trainer, rank: int, size: int, host: str, port: int, *, config_fingerprint: str = "",
          rendezvous_timeout_s: float = 1800.0, timeout_s: float | None = None,
          barrier_timeout_s: float | None = None) -> None:
    """Rendezvous, then pair every local GPU with the same GPU of the other pipelines (collective).

    ``timeout_s`` (env ``SUROGATE_DPP_DP_TIMEOUT_S``, default 3600) bounds a wait on the peers; ``barrier_timeout_s``
    (env ``SUROGATE_DPP_DP_BARRIER_TIMEOUT_S``, default 4 x ``timeout_s``) bounds the first exchange of an apply,
    which also waits for the slowest pipeline. A peer that exits or aborts makes the waits fail at once; the timeouts
    are for a peer that hangs. If the caller cannot finish a step the other pipelines expect (its own error between
    trainer calls), it calls ``trainer.dispatch_pp_dp_abort()`` (or exits), so they fail promptly too.
    """
    if not os.environ.get("NCCL_SOCKET_IFNAME"):
        raise RuntimeError("dispatch_pp_dp: set NCCL_SOCKET_IFNAME (the interface that reaches the other "
                           "pipelines) before building the trainer; NCCL fixes its interface at first use")
    if timeout_s is None:
        timeout_s = float(os.environ.get("SUROGATE_DPP_DP_TIMEOUT_S", "3600"))
    if barrier_timeout_s is None:
        barrier_timeout_s = float(os.environ.get("SUROGATE_DPP_DP_BARRIER_TIMEOUT_S", "-1"))
    # Every pipeline must run the same build too: its native modules' bytes go into the fingerprint.
    fp = fingerprint(caller=config_fingerprint, build=_build_digest())
    ids, links = rendezvous(rank, size, host, port, n_ids=int(trainer.local_world_size), config_fingerprint=fp,
                            timeout_s=rendezvous_timeout_s, keep_links=True)
    # The trainer owns the sockets from here on (it closes them on teardown, which tells the other pipelines).
    fds = [s.detach() for s in links]
    try:
        trainer.dispatch_pp_dp_init(ids, rank, size, timeout_s, barrier_timeout_s, fds)
    except TypeError:
        for fd in fds:  # the arguments never reached the trainer: close here, so the peers do not wait
            os.close(fd)
        raise


def _build_digest() -> str:
    """sha256 (16 hex) of this module and of the native modules of this surogate package (the binding and its common
    library)."""
    import glob

    from surogate import _surogate

    here = os.path.dirname(os.path.realpath(_surogate.__file__))
    files = {os.path.realpath(_surogate.__file__), os.path.realpath(__file__)}
    pkg = os.path.dirname(os.path.abspath(_surogate.__file__))
    for d in {here, pkg}:
        files.update(os.path.realpath(f) for f in glob.glob(os.path.join(d, "libsurogate-common.so*")))
    h = hashlib.sha256()
    for f in sorted(files):
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def shard_rows(token_counts: Sequence[int], rank: int, size: int, groups: Sequence | None = None) -> list[int]:
    """This pipeline's rows of a step: a deterministic longest-first split by tokens over ``size`` pipelines.

    ``groups`` (one key per row) keeps rows with the same key on one pipeline (e.g. the turns of a trajectory).
    Every pipeline computes the same split from the same row list. Returns the row indices in their original order.
    """
    n = len(token_counts)
    if groups is not None and len(groups) != n:
        raise ValueError("dispatch_pp_dp.shard_rows: one group key per row")
    units: dict = {}
    order: list = []
    for i in range(n):
        key = groups[i] if groups is not None else i
        if key not in units:
            units[key] = []
            order.append(key)
        units[key].append(i)
    if any(int(t) < 0 for t in token_counts):
        raise ValueError("dispatch_pp_dp.shard_rows: token counts are >= 0")
    weights = [(sum(int(token_counts[i]) for i in units[k]), j) for j, k in enumerate(order)]
    if len(weights) < size:
        raise ValueError(f"dispatch_pp_dp.shard_rows: {len(weights)} row group(s) for {size} pipelines; every "
                         "pipeline needs at least one per step")
    load = [0] * size
    count = [0] * size
    owner = [0] * len(order)
    for w, j in sorted(weights, key=lambda x: (-x[0], x[1])):
        # Least load first, then fewest groups: while a pipeline has no group, it has load 0 and count 0 and so
        # wins over any other, so every pipeline gets a group (zero-token groups included) when there are enough.
        p = min(range(size), key=lambda q: (load[q], count[q], q))
        owner[j] = p
        load[p] += w
        count[p] += 1
    return sorted(i for j, k in enumerate(order) if owner[j] == rank for i in units[k])


def sample_mean_dloss(targets: np.ndarray, global_samples: int, sample_rows: Iterable[int] | None = None) -> np.ndarray:
    """Per-token seeds for the mean over samples of each sample's mean token loss, over the GLOBAL batch.

    ``targets`` [rows, S] (-100 = no loss). Every row is one sample unless ``sample_rows`` gives each row's sample
    id; a sample's tokens may then span several rows (all on this pipeline). The seed at a supervised position is
    1 / (n_i * global_samples), n_i = the sample's supervised tokens; the pipelines' gradients are summed, so the
    result is the 1-pipeline sample mean.
    """
    targets = np.asarray(targets)
    if targets.ndim != 2:
        raise ValueError("dispatch_pp_dp.sample_mean_dloss: targets are [rows, seq]")
    if global_samples < 1:
        raise ValueError("dispatch_pp_dp.sample_mean_dloss: global_samples >= 1")
    mask = targets != -100
    ids = np.arange(targets.shape[0]) if sample_rows is None else np.asarray(list(sample_rows))
    if ids.shape[0] != targets.shape[0]:
        raise ValueError("dispatch_pp_dp.sample_mean_dloss: one sample id per row")
    per_row = mask.sum(axis=1)
    count = {}
    for r, s in enumerate(ids.tolist()):
        count[s] = count.get(s, 0) + int(per_row[r])
    scale = np.array([1.0 / (max(1, count[s]) * global_samples) for s in ids.tolist()], dtype=np.float64)
    return (mask * scale[:, None]).astype(np.float32)
