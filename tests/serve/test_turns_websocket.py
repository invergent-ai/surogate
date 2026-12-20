"""Turn detection over a WebSocket (surogate-turns, Realtime1-Mini-ATD).

Starts real servers on a GPU; skipped unless SUROGATE_TURNS_MODEL names the checkpoint directory
(with its examples/), SUROGATE_TURNS_GOLDEN the golden data of scripts/serve_turns_reference.py,
and surogate-turns is built (SUROGATE_TURNS_BIN picks the binary). SUROGATE_TURNS_DEVICE picks
the CUDA device (default 0).

Every golden call is streamed in random piece sizes. Calls whose agent plays are cut at the chunk
boundaries, with {"playing": ...} sent before the piece that completes each chunk; the others are
sent in pieces that may complete several chunks at once. The per-chunk messages (probs=1) and the events must equal the golden
rows for both chains: the model's own (end=model) and end=eager with eager 0.8. Equality is exact
for servers that run one call per step (--max-batch 1): run it against golden data made with the
PyTorch release the server links (docs/inference/turns.md). Both sides round the probabilities to
5 decimals, as the reference's decode chain reads them. Calls that share steps are held to the
same tokens and events, except where the golden data is a near-tie.
"""

import contextlib
import json
import os
import random
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

websockets_sync = pytest.importorskip("websockets.sync.client")
from websockets.exceptions import ConnectionClosed, InvalidStatus  # noqa: E402

KEY = "turns-test-key"
CHUNK_SAMPLES, FIRST_CHUNK_SAMPLES = 5120, 5360  # chunk k is final at 5120 * (k + 1) + 240 samples


def _binary():
    env = os.getenv("SUROGATE_TURNS_BIN")
    if env and Path(env).is_file():
        return env
    try:
        from surogate.cli.serve import _resolve_binary
    except ImportError:
        return None
    return _resolve_binary("turns")


def _paths():
    model, golden, binary = os.getenv("SUROGATE_TURNS_MODEL"), os.getenv("SUROGATE_TURNS_GOLDEN"), _binary()
    if not model or not golden or binary is None or not (Path(golden) / "manifest.json").is_file():
        pytest.skip("set SUROGATE_TURNS_MODEL and SUROGATE_TURNS_GOLDEN, and build surogate-turns")
    return Path(model), Path(golden), binary


def _get(base, path, key=KEY):
    request = urllib.request.Request(f"http://{base}{path}", headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


class Server:
    def __init__(self, tmp, *flags):
        model, self.golden, binary = _paths()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        key_file = tmp / "key"
        key_file.write_text(KEY + "\n")
        key_file.chmod(0o600)
        self.log = tmp / "turns.log"
        with self.log.open("w") as output:
            self.process = subprocess.Popen(
                [binary, str(model), "--host", "127.0.0.1", "--port", str(port), "--device",
                 os.getenv("SUROGATE_TURNS_DEVICE", "0"), "--api-key-file", str(key_file), "--threads", "2",
                 "--served-model-name", "realtime1-mini-atd", *flags],
                stdout=output, stderr=subprocess.STDOUT)
        self.base = f"127.0.0.1:{port}"
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            assert self.process.poll() is None, self.log.read_text()
            try:
                if _get(self.base, "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.5)
        raise AssertionError("surogate-turns did not start:\n" + self.log.read_text())

    def stop(self):
        self.process.terminate()
        self.process.wait(timeout=60)

    def connect(self, query="", key=KEY):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return websockets_sync.connect(f"ws://{self.base}/v1/audio/turns{query}", additional_headers=headers,
                                       max_size=None, open_timeout=60)

    def connect_when_free(self, query):
        """A slot is given back once the server has seen the previous call's close: wait for it."""
        deadline = time.monotonic() + 30
        while True:
            try:
                return self.connect(query)
            except InvalidStatus as refused:
                if refused.response.status_code != 429 or time.monotonic() > deadline:
                    raise
                time.sleep(0.2)


def _pcm(model: Path, golden: Path, name: str, source: str) -> bytes:
    if source.startswith("examples/"):
        with wave.open(str(model / source)) as audio:
            assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
            return audio.readframes(audio.getnframes())
    return (golden / "inputs" / f"{name}.s16").read_bytes()


def _stream(connection, pcm: bytes, playing_chunks: set, chunks: int, seed: int):
    """Sends the call in random pieces; returns the chunk messages and the events.

    A call with `playing` changes is cut at the chunk boundaries, so the state reaches the chunk it
    belongs to; the others are sent in pieces of up to 2.5 s, which complete several chunks at once.
    """
    rng = random.Random(seed)
    samples, at, chunk, playing = len(pcm) // 2, 0, 0, False
    cut = bool(playing_chunks)
    while at < samples:
        n = min(rng.randint(1, 6000 if cut else 40000), samples - at)
        boundary = CHUNK_SAMPLES * (chunk + 1) + FIRST_CHUNK_SAMPLES - CHUNK_SAMPLES
        if cut and at < boundary <= at + n:
            n = boundary - at  # this piece completes `chunk`
            wanted = chunk in playing_chunks
            if wanted != playing:
                connection.send(json.dumps({"playing": wanted}))
                playing = wanted
            chunk += 1
        connection.send(pcm[2 * at:2 * (at + n)])
        at += n
    messages = []
    while sum(m["type"] == "chunk" for m in messages) < chunks:
        messages.append(json.loads(connection.recv(timeout=120)))
    # The last chunk's event follows its chunk message; nothing else may follow.
    while True:
        try:
            messages.append(json.loads(connection.recv(timeout=1)))
        except TimeoutError:
            break
    return [m for m in messages if m["type"] == "chunk"], [(m["type"], m["at"]) for m in messages if m["type"] != "chunk"]


# Server settings of the golden inputs (preroll, soft and hard reset chunks), step threads and
# CUDA graphs, with bf16 K/V: the results must not depend on how many steps run at once, nor on the graphs. Each
# server has SLOTS call slots and runs one call per step (--max-batch 1), and the golden calls run
# SLOTS at a time, so up to SLOTS steps run at once. A preroll of 4 chunks starts each call from
# the shared start state; one of 0 has none.
SLOTS = 4
CONFIGS = {
    "default": (4, None, None, 4, "on"),
    "default-eager": (4, None, None, 1, "off"),
    "preroll0": (0, None, None, 1, "on"),
    "soft40": (4, 40, 50, 3, "on"),
    "soft20": (4, 20, 30, 2, "on"),
}


def _settings(input_):
    return input_["preroll_chunks"], input_["soft_reset_chunks"], input_["hard_reset_chunks"]


@pytest.fixture(scope="module", params=list(CONFIGS))
def server(request, tmp_path_factory):
    preroll, soft, hard, step_threads, graphs = CONFIGS[request.param]
    # bf16 K/V, as the reference: the outputs must be its outputs.
    flags = ["--max-num-seqs", str(SLOTS), "--preroll-chunks", str(preroll), "--step-threads", str(step_threads),
             "--max-batch", "1", "--cuda-graphs", graphs, "--kv-cache-dtype", "bf16"]
    if soft is not None:
        flags += ["--soft-reset-chunks", str(soft), "--hard-reset-chunks", str(hard)]
    instance = Server(tmp_path_factory.mktemp(f"turns-{request.param}"), *flags)
    instance.config = request.param
    yield instance
    instance.stop()


def _check_call(server, manifest, name, input_, pcm, chain, rows):
    query = "?probs=1" if chain == "released" else f"?probs=1&eager={manifest['wrapper_eager_theta']}&end=eager"
    with server.connect_when_free(query) as connection:
        ready = json.loads(connection.recv(timeout=60))
        assert ready["type"] == "ready" and ready["end"] == ("model" if chain == "released" else "eager")
        chunks, events = _stream(connection, pcm, set(input_["playing_chunks"]), len(rows), seed=len(rows))
    assert len(chunks) == len(rows), (name, chain)
    for got, want in zip(chunks, rows):
        assert got["chunk"] == want["chunk"] and got["at"] == want["at"], (name, chain, got)
        assert got["raw"] == want["raw"] and got["decoded"] == want["decoded"], (name, chain, got, want)
        assert got["probs"] == list(want["probs"].values()), (name, chain, got["chunk"])
        assert got["reset"] == want["reset_reason"], (name, chain, got["chunk"])
        assert got["playing"] == (want["state"] == "<|asst_playing|>"), (name, chain, got["chunk"])
    assert events == [(r["event"], r["at"]) for r in rows if r["event"]], (name, chain)


def test_golden_calls(server):
    model, golden = Path(os.environ["SUROGATE_TURNS_MODEL"]), server.golden
    manifest = json.loads((golden / "manifest.json").read_text())
    calls = []
    assert ("with CUDA graphs" in server.log.read_text()) == (CONFIGS[server.config][4] == "on")
    for name, input_ in manifest["inputs"].items():
        if _settings(input_) != CONFIGS[server.config][:3]:
            continue
        pcm = _pcm(model, golden, name, input_["source"])
        for chain in input_["chains"]:
            rows_path = golden / "sdpa" / f"{name}__{chain}" / "rows.jsonl"
            assert rows_path.is_file(), f"the golden data has no rows for {name}__{chain}"
            rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
            calls.append((name, input_, pcm, chain, rows))
    assert calls
    # As many calls at a time as the server has slots, so steps of different calls run at once.
    with ThreadPoolExecutor(max_workers=SLOTS) as pool:
        for done in [pool.submit(_check_call, server, manifest, *call) for call in calls]:
            done.result()
    if server.config != "default":
        return
    # Endpoints and protocol errors, on the default server.
    assert _get(server.base, "/health")[0] == 200
    assert _get(server.base, "/v1/models", key=None)[0] == 401
    status, body = _get(server.base, "/v1/models")
    assert status == 200 and json.loads(body)["data"][0]["id"] == "realtime1-mini-atd"
    with pytest.raises(InvalidStatus) as refused:
        server.connect(key=None)
    assert refused.value.response.status_code == 401
    for query in ("?eager=abc", "?eager=0", "?end=never", "?probs=2"):
        with pytest.raises(InvalidStatus) as refused:
            server.connect(query)
        assert refused.value.response.status_code == 400, query
    with contextlib.ExitStack() as stack:
        for _ in range(SLOTS):
            connection = stack.enter_context(server.connect_when_free(""))
            ready = json.loads(connection.recv(timeout=60))
            assert ready == {"type": "ready", "sample_rate": 16000, "channels": 1, "encoding": "pcm_s16le",
                             "model": "realtime1-mini-atd", "eager": 0.6, "end": "model"}
        metrics = _get(server.base, "/metrics")[1]
        assert f'surogate_streams_open{{model="realtime1-mini-atd"}} {SLOTS}' in metrics
        with pytest.raises(InvalidStatus) as refused:
            server.connect()
        assert refused.value.response.status_code == 429
    # An eager threshold alone keeps the model's end rule.
    with server.connect_when_free("?eager=0.7") as connection:
        ready = json.loads(connection.recv(timeout=60))
        assert (ready["eager"], ready["end"]) == (0.7, "model")
    for message, code in ((b"\x00", 1007), ("not json", 1007), (json.dumps({"playing": 1}), 1007),
                          (b"\x00" * 320002, 1009)):
        with server.connect_when_free("") as connection:
            json.loads(connection.recv(timeout=60))
            connection.send(message)
            with pytest.raises(ConnectionClosed) as closed:
                while True:
                    message_in = json.loads(connection.recv(timeout=60))
                    assert message_in["type"] == "error"
            assert closed.value.rcvd is not None and closed.value.rcvd.code == code
    # The server is still serving after every refused message.
    assert _get(server.base, "/health")[0] == 200


def _gpu_used_mib(pid):
    """The process's GPU memory as nvidia-smi reports it (NVML), or None when it is not listed with a figure."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        listed, used = (part.strip() for part in line.split(","))
        if listed.isdigit() and int(listed) == pid:
            return int(used) if used.isdigit() else None
    return None


def _refusal(*flags):
    """Runs the server with flags that must not fit; returns its message."""
    model, _, binary = _paths()
    run = subprocess.run([binary, str(model), "--device", os.getenv("SUROGATE_TURNS_DEVICE", "0"), *flags],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode != 0, run.stderr
    return run.stderr


NAMES = ["<|background_user_silent|>", "<|background_user_speak|>", "<|background_third_party|>",
         "<|user_turn_taken|>", "<|user_backchannel|>", "<|user_turn_end_eager|>", "<|user_turn_resumed|>",
         "<|user_turn_end|>"]
EVENTS = NAMES[3:]


VOICE = {NAMES[1], NAMES[3], NAMES[4], NAMES[6]}


def _decode(model: Path) -> dict:
    """The model's decode settings that the near-tie classes read, as the server reads them from
    config.json: the event threshold and the state machine's timers."""
    config = json.loads((model / "config.json").read_text())["turn_detection"].get("decode_defaults", {})
    defaults = {"theta": 0.6, "k_confirm": 2, "max_silent_chunks": 6, "confirm_extra_chunks": 1}
    return {key: config.get(key, value) for key, value in defaults.items()}


# Near-tie classes of a call that shares its steps, as the engine's C++ test defines them
# (test_turns_model.cpp): logit near-ties, where the golden top-2 logit gap is <= 0.25 and the chunk
# may differ in any token; threshold near-ties, where the score of an event class is within
# THRESHOLD_TIE of its threshold, the raw tokens stay unchanged and that event may move by exactly
# one chunk; and turn ends within the same silent run (_same_silent_run). THRESHOLD_TIE is
# kThresholdTie, fixed: the largest drift of an event class's score from the reference's in any
# configuration but BF16 alone measured before the paged attention kernel (0.0637, BF16 in steps of
# one against steps of two, 2026-12-19, rounded up; see test_turns_model.cpp). Every other chunk is
# exact; no event is added or lost. What differs from the C++
# test is what the WebSocket shows: the steps depend on timing, so the logit near-ties are found in
# the golden data rather than listed; the chunk messages carry no aggregated token and no rule
# fields, so a moved event's class is the golden aggregated token where the golden data fires it,
# and the chunk after a logit near-tie, which may differ only in rule fields, looks exact here.
LOGIT_TIE, THRESHOLD_TIE = 0.25, 0.0638


def _logit_tie(rows, k):
    logits = sorted(rows[k]["logits"].values(), reverse=True)
    return logits[0] - logits[1] <= LOGIT_TIE


def _event_margin(rows, k, event, theta, eager):
    """How close golden row k's score for an event class comes to its threshold (`eager` for the
    eager event, else `theta`). The score adds the previous row's probability, except at the first
    row; after a row with a context reset the aggregator may have forgotten it, so both scores count
    there."""
    row, previous = rows[k], rows[k - 1] if k else None
    after_reset = previous is not None and previous["reset_reason"] is not None
    p, threshold = row["probs"][event], eager if event == NAMES[5] else theta
    scores = ([p] if previous is None or after_reset else []) + ([p + previous["probs"][event]] if previous else [])
    return min(abs(score - threshold) for score in scores)


def _score_margin(rows, k, theta, eager):
    return min(_event_margin(rows, k, event, theta, eager) for event in EVENTS)


def _same_silent_run(rows, ref_at, run_at, theta, eager, decode):
    """The "same silent run" near-tie class, by the rule of test_turns_model.cpp's same_silent_run.
    The decode chain ends a turn with the model's own end or with the state machine's timer (the
    silence timeout, or the confirmation of a pending eager end); when the model's end score is within
    THRESHOLD_TIE of its threshold inside a silent run that the timer ends, either may end the turn.
    Decided from the golden rows for a golden end at ref_at and a run's end at run_at: the golden data
    ends the turn later with its timer and the run earlier, or earlier with the model's end and the
    run later; the golden end score at lo is within THRESHOLD_TIE; no golden voice from lo to hi and
    no context reset before hi; and hi is the chunk where the golden timer ends the turn: the last
    golden voice before lo plus max_silent_chunks, or, with an eager end pending at lo, that eager's
    chunk plus k_confirm + confirm_extra_chunks. The caller checks the rest."""
    end = NAMES[7]
    if ref_at == run_at or rows[ref_at]["decoded"] != end:
        return False
    rule = rows[ref_at]["state_machine_rule"]
    timeout, confirm = rule == "silence_timeout_turn_end", rule == "eager_confirm_turn_end"
    model_end = rows[ref_at]["aggregated"] == end and rule is None
    if not ((timeout or confirm) if run_at < ref_at else model_end):
        return False
    lo, hi = min(ref_at, run_at), max(ref_at, run_at)
    if _event_margin(rows, lo, end, theta, eager) > THRESHOLD_TIE:
        return False
    if any(rows[j]["aggregated"] in VOICE or (j < hi and rows[j]["reset_reason"] is not None)
           for j in range(lo, hi + 1)):
        return False
    eager_at = voice_at = None
    for j in range(lo - 1, -1, -1):  # the last voice, decoded eager or decoded end before lo
        if rows[j]["reset_reason"] is not None or rows[j]["decoded"] == end:
            return False
        if rows[j]["aggregated"] in VOICE:
            voice_at = j
            break
        if rows[j]["decoded"] == NAMES[5]:
            eager_at = j
            break
    if timeout if eager_at is not None else (confirm or voice_at is None or decode["max_silent_chunks"] <= 0):
        return False
    if eager_at is not None:
        return hi == eager_at + decode["k_confirm"] + decode["confirm_extra_chunks"]
    return hi == voice_at + decode["max_silent_chunks"]


def test_same_silent_run_rule():
    """_same_silent_run on made-up rows, the cases and rows of test_turns_model.cpp's
    silent_run_rule_check, so the two implementations of the rule agree. Voice at chunks 0-2, silence
    after; the model's end score 0.5865 at 5, 0.0135 under the threshold 0.6; the silence timeout ends
    the turn at 8."""
    speak, silent, eager, end = NAMES[1], NAMES[0], NAMES[5], NAMES[7]
    p_end = [0, 0, 0, 0.01, 0.3, 0.2865, 0.05, 0.01, 0.01, 0, 0, 0, 0]

    def row(agg, dec, rule, p):
        return {"aggregated": agg, "decoded": dec, "state_machine_rule": rule, "reset_reason": None,
                "probs": {**{name: 0.0 for name in NAMES}, end: p}}

    def base():
        rows = [row(speak if k < 3 else silent, speak if k < 3 else silent, None, p_end[k]) for k in range(13)]
        rows[8] = row(silent, end, "silence_timeout_turn_end", p_end[8])
        return rows

    decode = {"theta": 0.6, "k_confirm": 2, "max_silent_chunks": 6, "confirm_extra_chunks": 1}

    def fits(rows, ref_at, run_at):
        return _same_silent_run(rows, ref_at, run_at, 0.6, 0.6, decode)

    far = base()
    far[5]["probs"][end] = 0.22
    voiced = base()
    voiced[6]["aggregated"] = speak
    reset = base()
    reset[6]["reset_reason"] = "soft"
    reverse = base()
    reverse[5], reverse[8] = row(end, end, None, p_end[5]), row(silent, silent, None, p_end[8])
    pending = base()
    pending[4] = row(eager, eager, None, p_end[4])
    pending[7], pending[8] = row(silent, end, "eager_confirm_turn_end", p_end[7]), row(silent, silent, None, p_end[8])
    pending_late = [dict(r) for r in pending]
    pending_late[7], pending_late[8] = row(silent, silent, None, p_end[7]), row(silent, end, "eager_confirm_turn_end", p_end[8])
    timeout_pending = base()
    timeout_pending[4] = row(eager, eager, None, p_end[4])
    early = base()
    early[3]["probs"][end] = 0.5865
    too_early = [dict(r) for r in early]
    too_early[2] = row(silent, silent, None, 0.5865)
    tie_at_timer = base()
    tie_at_timer[8]["probs"][end] = 0.59
    reverse_early = [dict(r) for r in reverse]
    reverse_early[3] = row(silent, silent, None, 0.5865)
    reverse_pending = base()
    reverse_pending[4], reverse_pending[5] = row(eager, eager, None, p_end[4]), row(end, end, None, p_end[5])
    reverse_pending[8] = row(silent, silent, None, p_end[8])
    reset_before = base()
    reset_before[3]["reset_reason"] = "soft"
    assert fits(base(), 8, 5) and fits(early, 8, 3) and not fits(too_early, 8, 2) and not fits(base(), 8, 6)
    assert not fits(tie_at_timer, 8, 10) and not fits(reverse, 5, 7) and not fits(reverse_early, 5, 3)
    assert fits(reverse_pending, 5, 7) and not fits(reverse_pending, 5, 8) and not fits(reset_before, 8, 5)
    assert not fits(far, 8, 5) and not fits(voiced, 8, 5) and not fits(reset, 8, 5)
    assert fits(reverse, 5, 8) and not fits(reverse, 5, 11) and not fits(reverse, 8, 5)
    assert fits(pending, 7, 5) and not fits(pending_late, 8, 5) and not fits(timeout_pending, 8, 5)


def _check_shared(server, manifest, decode, name, input_, pcm, chain, rows):
    """A call whose steps other calls share: its tokens and events equal the golden ones except in
    the near-tie classes above. Returns the chunks that differed, the threshold near-ties, the
    events that moved one chunk and the turn ends that moved within a silent run."""
    theta, eager = decode["theta"], manifest["wrapper_eager_theta"]
    query = "?probs=1" if chain == "released" else f"?probs=1&eager={eager}&end=eager"
    with server.connect_when_free(query) as connection:
        json.loads(connection.recv(timeout=60))
        chunks, events = _stream(connection, pcm, set(input_["playing_chunks"]), len(rows), seed=len(rows))
    assert len(chunks) == len(rows), (name, chain)
    eager_theta = theta if chain == "released" else eager
    chunk_at = {row["at"]: k for k, row in enumerate(rows)}
    assert all(at in chunk_at for _, at in events), (name, chain, events)
    got_event = {chunk_at[at]: kind for kind, at in events}
    want_event = {k: row["event"] for k, row in enumerate(rows) if row["event"]}
    same_raw, same = [], []
    for k, (got, want) in enumerate(zip(chunks, rows)):
        assert got["chunk"] == want["chunk"] and got["at"] == want["at"], (name, chain, got)
        assert got["playing"] == (want["state"] == "<|asst_playing|>"), (name, chain, got["chunk"])
        same_raw.append(got["raw"] == want["raw"] and got["reset"] == want["reset_reason"])
        same.append(same_raw[k] and got["decoded"] == want["decoded"] and got_event.get(k) == want_event.get(k))
    explained, ties, moved = set(), 0, 0
    for t in range(len(rows)):
        if _score_margin(rows, t, theta, eager_theta) > THRESHOLD_TIE:
            continue
        ties += 1
        if t + 1 >= len(rows) or t in explained or (same[t] and same[t + 1]) or not (same_raw[t] and same_raw[t + 1]):
            continue
        g, o = (want_event.get(t), want_event.get(t + 1)), (got_event.get(t), got_event.get(t + 1))
        if not ((g[0] and not g[1] and o == (None, g[0])) or (not g[0] and g[1] and o == (g[1], None))):
            continue
        fired = rows[t if g[0] else t + 1]["aggregated"]
        if fired in EVENTS and _event_margin(rows, t, fired, theta, eager_theta) <= THRESHOLD_TIE:
            explained.update((t, t + 1))
            moved += 1
    reach = max(0, decode["max_silent_chunks"] - 1, decode["k_confirm"] + decode["confirm_extra_chunks"] - 1)
    silent_run = 0
    for k in range(len(rows)):
        if want_event.get(k) != "end" or got_event.get(k) == "end" or k in explained:
            continue
        for j in range(max(0, k - reach), min(len(rows), k + reach + 1)):
            lo, hi = min(j, k), max(j, k)
            if hi == lo or got_event.get(j) != "end" or want_event.get(j):
                continue
            span = range(lo, hi + 1)
            if not _same_silent_run(rows, k, j, theta, eager_theta, decode) or \
                    not all(same_raw[i] and i not in explained and (i == j or not got_event.get(i)) and
                            (i == k or not want_event.get(i)) for i in span):
                continue
            explained.update(span)
            silent_run += 1
            print(f"{name} {chain}: turn end moved {hi - lo} chunks within a silent run, golden {k} "
                  f"({rows[k]['state_machine_rule']}), here {j}")
            break
    differed = []
    for k in range(len(rows)):
        if same[k] or k in explained:
            continue
        assert _logit_tie(rows, k), (name, chain, chunks[k], rows[k])
        differed.append((name, chain, k))
    assert len(events) == len(want_event), (name, chain, events)
    return differed + [(name, chain, k) for k in sorted(explained)], ties, moved, silent_run


@pytest.mark.parametrize("step_threads", [1, 2])
def test_calls_share_steps(tmp_path, step_threads):
    """Calls streamed at once share model steps (--max-batch 8), on one step thread or two, each with its
    own CUDA graphs: each call keeps its golden tokens and events except at near-ties, and the server's
    steps held several calls."""
    model, golden, _ = _paths()
    manifest = json.loads((golden / "manifest.json").read_text())
    calls = []
    for name, input_ in manifest["inputs"].items():
        if _settings(input_) != CONFIGS["default"][:3]:
            continue
        pcm = _pcm(model, golden, name, input_["source"])
        for chain in input_["chains"]:
            rows = [json.loads(line) for line in
                    (golden / "sdpa" / f"{name}__{chain}" / "rows.jsonl").read_text().splitlines()]
            calls.append((name, input_, pcm, chain, rows))
    server = Server(tmp_path, "--max-num-seqs", "8", "--max-batch", "8", "--step-threads", str(step_threads),
                    "--kv-cache-dtype", "bf16")
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            decode = _decode(model)
            results = [done.result() for done in [pool.submit(_check_shared, server, manifest, decode, *call)
                                                   for call in calls]]
        differed = [d for result in results for d in result[0]]
        ties, moved = sum(result[1] for result in results), sum(result[2] for result in results)
        silent_run = sum(result[3] for result in results)
        metrics = _get(server.base, "/metrics")[1]
        most = int(re.search(r'surogate_turns_step_calls_max\{model="realtime1-mini-atd"\} (\d+)', metrics).group(1))
        steps = int(re.search(r'surogate_turns_steps_total\{model="realtime1-mini-atd"\} (\d+)', metrics).group(1))
        in_steps = int(re.search(r'surogate_turns_step_calls_total\{model="realtime1-mini-atd"\} (\d+)',
                                 metrics).group(1))
    finally:
        server.stop()
    print(f"{len(calls)} calls on {step_threads} step threads; steps held up to {most} calls, "
          f"{in_steps / steps:.2f} on average; "
          f"near-tie chunks that differed: {differed}; {ties} threshold near-ties, {moved} events moved one chunk, "
          f"{silent_run} turn ends within a silent run")
    assert most > 1 and in_steps > steps


# A budget that holds the weights, two step threads and a few call slots.
LIMIT_MIB = int(os.getenv("SUROGATE_TURNS_LIMIT_MIB", "14000"))


def test_placement_within_a_memory_limit(tmp_path):
    """--max-num-seqs auto fits the slots in --gpu-memory-limit-mib; the process stays within it.

    With the default --max-batch 32, fewer slots fit than a step could hold: the server measures the
    working memory of steps as large as the slots instead, and fits the slots again. The storage is the
    default, FP8."""
    server = Server(tmp_path, "--gpu-memory-limit-mib", str(LIMIT_MIB), "--max-num-seqs", "auto")
    try:
        line = next(line for line in server.log.read_text().splitlines() if " holds " in line)
        assert " K/V blocks of 64 chunks (fp8, " in line, line
        held, slots, batch = re.search(r"holds (\d+) MiB .* (\d+) call slots \(auto\) .* up to (\d+) calls",
                                       line).groups()
        assert 2 <= int(batch) <= int(slots) < 32 and int(held) + 1024 <= LIMIT_MIB, line
        # Calls run their steps within the budget too: as many calls as slots, 20 s of speech each.
        pcm = (server.golden / "inputs" / "ro_call.s16").read_bytes()[: 2 * 16000 * 20]

        def call(_):
            with server.connect_when_free("?probs=1") as connection:
                json.loads(connection.recv(timeout=60))
                for at in range(0, len(pcm), 32000):
                    connection.send(pcm[at:at + 32000])
                chunks = 0
                while chunks < 60:
                    chunks += json.loads(connection.recv(timeout=120))["type"] == "chunk"

        with ThreadPoolExecutor(max_workers=int(slots)) as pool:
            list(pool.map(call, range(int(slots))))
        used = _gpu_used_mib(server.process.pid)
        assert used is None or used <= LIMIT_MIB, (used, line)
    finally:
        server.stop()
    # An explicit call count fits when each call has its slot and one K/V block (more calls than auto
    # admits, sharing fewer blocks); one that does not is refused, naming the count that would.
    message = _refusal("--gpu-memory-limit-mib", str(LIMIT_MIB), "--max-num-seqs", "512", "--max-batch", batch)
    most = int(re.search(r"--max-num-seqs 512 does not fit .*: at most (\d+) calls fit", message).group(1))
    assert int(slots) <= most < 512, message
    # A limit below the weights is refused before they load.
    assert "is too small: the weights take" in _refusal("--gpu-memory-limit-mib", "4096")
    if used is None:
        pytest.skip("nvidia-smi does not list the server's usage (PID namespace?): its usage under load is unchecked")


def _long_pcm(server, seconds):
    pcm = (server.golden / "inputs" / "ro_call.s16").read_bytes()
    return (pcm * (1 + 2 * 16000 * seconds // len(pcm)))[: 2 * 16000 * seconds]


def _metric(server, name):
    metrics = _get(server.base, "/metrics")[1]
    return int(re.search(name + r'\{model="realtime1-mini-atd"\} (\d+)', metrics).group(1))


def test_context_memory_full(tmp_path):
    """Two calls share three K/V blocks: each holds one from its start, the first to pass 64 chunks
    takes the third, and the other, needing one when none is free, is closed with code 4429 while
    the first goes on to its last chunk. The blocks all come back with the calls, and the warm-ups and
    CUDA graph captures at startup hold none. BF16 storage, so that the server runs it too: the tests
    without --kv-cache-dtype run the default, FP8."""
    server = Server(tmp_path, "--max-num-seqs", "2", "--kv-blocks", "3", "--max-batch", "2", "--step-threads", "1",
                    "--kv-cache-dtype", "bf16")
    pcm = _long_pcm(server, 30)
    chunks_in_call = 93  # session chunks final in 30 s

    def call(_):
        with server.connect("?probs=1") as connection:
            assert json.loads(connection.recv(timeout=60))["type"] == "ready"
            for at in range(0, len(pcm), 64000):
                connection.send(pcm[at:at + 64000])
            messages = []
            try:
                while sum(m["type"] == "chunk" for m in messages) < chunks_in_call:
                    messages.append(json.loads(connection.recv(timeout=120)))
            except ConnectionClosed as closed:
                return closed.rcvd.code, closed.rcvd.reason, messages
            return None, None, messages

    try:
        assert _metric(server, "surogate_turns_kv_blocks") == 3
        assert _metric(server, "surogate_turns_kv_blocks_used") == 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(call, range(2)))
        closed = [r for r in results if r[0] is not None]
        finished = [r for r in results if r[0] is None]
        assert len(closed) == 1 and len(finished) == 1, [(r[0], len(r[2])) for r in results]
        code, reason, messages = closed[0]
        assert (code, reason) == (4429, "context memory full")
        assert messages[-1] == {"type": "error", "error": {"message": "context memory full"}}
        # It ran until its context needed a second block: 64 engine chunks, the preroll's among them.
        assert 55 <= sum(m["type"] == "chunk" for m in messages) <= 64
        assert sum(m["type"] == "chunk" for m in finished[0][2]) == chunks_in_call
        assert _metric(server, "surogate_turns_context_full_total") == 1
        deadline = time.monotonic() + 30
        while _metric(server, "surogate_turns_kv_blocks_used") != 0:
            assert time.monotonic() < deadline
            time.sleep(0.2)
    finally:
        server.stop()


def test_new_call_starts_under_load(tmp_path):
    """While 8 calls send two minutes of audio each at once, so that steps run back to back, a new
    call's ready message comes within 2 s: its start does not wait behind the queued steps. The new
    call opens once each of the 8 has 20 chunks answered, and they are all still running chunks when
    its ready comes."""
    server = Server(tmp_path, "--max-num-seqs", "9", "--step-threads", "1")
    pcm = _long_pcm(server, 120)
    chunks_in_call = 374  # session chunks final in 120 s
    answered = [0] * 8
    lock = threading.Lock()

    def burst(c):
        with server.connect("?probs=1") as connection:
            assert json.loads(connection.recv(timeout=60))["type"] == "ready"
            for at in range(0, len(pcm), 64000):
                connection.send(pcm[at:at + 64000])
            while True:
                with lock:
                    if answered[c] >= chunks_in_call:
                        return
                message = json.loads(connection.recv(timeout=120))
                assert message["type"] != "error", message
                if message["type"] == "chunk":
                    with lock:
                        answered[c] += 1

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            calls = [pool.submit(burst, c) for c in range(8)]
            deadline = time.monotonic() + 120
            while True:
                with lock:
                    if min(answered) >= 20:
                        break
                assert time.monotonic() < deadline, answered
                assert not any(call.done() for call in calls), [call.exception() for call in calls if call.done()]
                time.sleep(0.01)
            opened = time.monotonic()
            with server.connect() as connection:
                assert json.loads(connection.recv(timeout=120))["type"] == "ready"
                ready = time.monotonic() - opened
                with lock:
                    at_ready = list(answered)
            for call in calls:
                call.result()
        assert ready < 2.0, (ready, at_ready)
        assert max(at_ready) < chunks_in_call, at_ready
    finally:
        server.stop()


def test_context_reset_frees_blocks(tmp_path):
    """A call's context takes a second block after 64 chunks and gives it back when it resets (at a
    quiet pause after 70 chunks, at the latest at 80), keeping the first: after a reset the call
    holds one block. With two blocks, a 70-second call (over 200 chunks, several resets) runs to its
    end. The audio goes in 2-second pieces, the next once the server has answered every chunk final
    in the audio sent, so that the blocks are counted while the server waits for audio."""
    server = Server(tmp_path, "--max-num-seqs", "1", "--kv-blocks", "2", "--soft-reset-chunks", "70",
                    "--hard-reset-chunks", "80")
    pcm = _long_pcm(server, 70)
    chunks_in_call = 218
    try:
        held, held_after_reset = [], []
        with server.connect("?probs=1") as connection:
            assert json.loads(connection.recv(timeout=60))["type"] == "ready"
            chunks = []
            for at in range(0, len(pcm), 64000):
                connection.send(pcm[at:at + 64000])
                sent = min(len(pcm), at + 64000) // 2
                final = (sent - FIRST_CHUNK_SAMPLES) // CHUNK_SAMPLES + 1 if sent >= FIRST_CHUNK_SAMPLES else 0
                reset = False
                while len(chunks) < final:
                    message = json.loads(connection.recv(timeout=120))
                    assert message["type"] != "error", message
                    if message["type"] == "chunk":
                        chunks.append(message)
                        reset = reset or message["reset"] is not None
                used = _metric(server, "surogate_turns_kv_blocks_used")
                held.append(used)
                if reset:
                    held_after_reset.append(used)
        assert len(chunks) >= chunks_in_call
        assert sum(c["reset"] is not None for c in chunks) >= 2
        assert max(held) == 2 and len(held_after_reset) >= 2 and set(held_after_reset) == {1}, held
        assert _metric(server, "surogate_turns_context_full_total") == 0
        deadline = time.monotonic() + 30
        while _metric(server, "surogate_turns_kv_blocks_used") != 0:
            assert time.monotonic() < deadline
            time.sleep(0.2)
    finally:
        server.stop()
