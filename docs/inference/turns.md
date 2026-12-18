# Turn detection

`surogate serve --turns` tells a voice agent when the caller speaks, pauses and finishes a turn. The agent streams
the caller's microphone audio over a WebSocket and says when its own reply is playing. The server answers with the
caller's turn events as they happen: the caller takes the turn, gives a backchannel ("mm-hm"), may have finished,
resumes, or has finished.

The server runs Fish Audio's
[Realtime1-Mini-ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) on a CUDA GPU. Built with Fish Audio.

## The model and its license

Realtime1-Mini-ATD reads the caller's 16 kHz audio in chunks of 0.32 seconds. For each chunk it predicts one of
eight turn tokens: silence, speech, a third party, turn taken, backchannel, a possible end of turn (`eager`), turn
resumed, and end of turn. A fixed decode chain turns these predictions into events. The model has 4.9 billion
parameters in BF16: a 32-layer audio encoder and a 32-layer language model with 24 Gated DeltaNet layers and 8
attention layers. See the model's
[technical report](https://arxiv.org/abs/2612.21921) for how it was trained and evaluated.

The checkpoint is licensed under the **Fish Audio Community License, Version 1.1**, not under the engine's Apache
2.0 license. Read its `LICENSE` before you deploy it. Among its terms:

- Commercial use is allowed only while your annual revenue is below USD 500,000.
- Offering the model to third parties as a hosted service, such as a turn-detection API or a WebSocket endpoint
  they send their own audio to, needs a separate written license from Fish Audio, whatever your revenue. The
  license names three uses that aren't a hosted service: running the model as a component of your own product
  that you control, such as a voice agent, where users use your product and not the model directly; a service in
  which you run each job and deliver only the finished output; and a free, non-commercial research or demo
  service that isn't offered as a production service or API.
- A product or service that uses the model must display "Built with Fish Audio" prominently.
- The model's outputs may not be used to train or improve other turn-detection, speech or audio models.

The engine reimplements the model in C++ with LibTorch. It doesn't import or run the checkpoint's Python code.

## Start the server

```bash
surogate serve --turns fishaudio/realtime1-mini-atd --device 0 \
  --host 0.0.0.0 --port 9000 --api-key-file /run/secrets/turns-key \
  --max-num-seqs 8 --served-model-name realtime1-mini-atd
```

The first start downloads the checkpoint (about 10 GB) and prepares it under `~/.cache/surogate/serve`. It reads
only the configuration, tokenizer, weights and license files, and checks each of them against the checkpoint's
`SHA256SUMS`, which must list them all. The preparation checks the model's geometry and token ids, and refuses
another model with a message.
Later starts reuse the prepared directory. Set `SUROGATE_SERVE_CACHE` to move the cache. A local directory with
the same files works in place of the repo id.

The server needs a CUDA GPU with about 9 GB for the weights, plus the calls' context (see
[Capacity](#capacity)). Before it accepts calls, it loads the weights, prepares every call slot, and warms up each
step thread: a few steps on silence and one step at the longest context. The first call is then no slower than
later ones, and the working memory of the steps is already reserved.

| Flag | Default | Meaning |
|---|---|---|
| `--host H` | `127.0.0.1` | Bind address |
| `--port N` | 8080 | HTTP port |
| `--device N` | `0` | CUDA device |
| `--served-model-name NAME` | model argument | Model ID that `/v1/models` lists and `ready` messages carry |
| `--api-key KEY` | none | Require `Authorization: Bearer KEY` on every endpoint |
| `--api-key-file PATH` | none | Read the key from a file, which keeps it off the process's command line |
| `--max-num-seqs N` | 8 | Concurrent calls, 1 to 256; each holds its context on the GPU from startup |
| `--eager-theta X` | the model's (0.6) | Default threshold of the `eager` event, in (0, 2] |
| `--end-rule model\|eager` | `model` | Default end rule; see [Two end rules](#two-end-rules) |
| `--soft-reset-chunks N` | the model's (906) | A quiet context reset is allowed after N chunks; below the hard limit |
| `--hard-reset-chunks N` | the model's (2000) | The context is reset after N chunks, at most 2000 |
| `--preroll-chunks N` | the model's (4) | Chunks of silence the model reads before the call's audio; below the hard limit |
| `--threads N` | 2 | CPU threads for the log-mel front end |
| `--step-threads N` | 4 | Model steps that run at once, 1 to 8 and at most `--max-num-seqs`, each on its own CUDA stream; see [Capacity](#capacity) |

Keep the model's reset and preroll values unless you are reproducing a reference run: the model was trained with
them.

## Detect turns in a call

Open `GET /v1/audio/turns` as a WebSocket, with the same `Authorization` header as the other endpoints. One
connection is one call. Optional query fields set the call's turn policy; the server flags give the defaults:

| Field | Values |
|---|---|
| `eager` | Threshold of the `eager` event, in (0, 2] |
| `end` | `model` or `eager`; see [Two end rules](#two-end-rules) |
| `probs` | `1` adds one `chunk` message per chunk, with the model's probabilities; default `0` |

A bad query value gets HTTP 400, a missing or wrong key HTTP 401, and a full server HTTP 429, all before the
upgrade.

The first message from the server describes the call:

```json
{"type": "ready", "sample_rate": 16000, "channels": 1, "encoding": "pcm_s16le",
 "model": "realtime1-mini-atd", "eager": 0.6, "end": "model"}
```

Then send the call's audio as binary messages: mono, 16 kHz, signed 16-bit little-endian PCM, without a header, in
pieces of any size up to ten seconds. Send the caller's silence too: the model needs every sample, at the rate it
was recorded.

Send `{"playing": true}` as a text message when your agent's reply starts playing to the caller, and
`{"playing": false}` when it stops. The model reads the state with each chunk, and a caller who talks while the
agent plays is interrupting. A chunk uses the last state you sent before the audio message that completes it.
Other keys in the text message are ignored.

The server answers each event as a text message, in order:

```json
{"type": "taken", "at": 2.255}
```

| Type | Means |
|---|---|
| `taken` | The caller started a turn |
| `backchannel` | The caller gave a short acknowledgement without taking the turn |
| `eager` | The caller may have finished: a reply can be drafted now |
| `resumed` | The caller went on talking after an `eager` event: drop the draft |
| `end` | The caller finished the turn |

`at` is the time of the event in seconds of the call's audio, to the millisecond: the end of the chunk that
decided it, plus the 15 ms the model's front end looks ahead. A chunk is decided as soon as its last sample arrives, so the event
comes one model step after the audio that completes the chunk.

With `probs=1`, every chunk also gets a message before its event:

```json
{"type": "chunk", "chunk": 6, "at": 2.255, "playing": false,
 "raw": "<|user_turn_taken|>", "decoded": "<|user_turn_taken|>",
 "probs": [0.00042, 0.01391, 0.0, 0.98475, 0.0, 0.00087, 0.0, 5e-05], "reset": null}
```

`probs` lists the probabilities of the eight turn tokens in this order: `background_user_silent`,
`background_user_speak`, `background_third_party`, `user_turn_taken`, `user_backchannel`, `user_turn_end_eager`,
`user_turn_resumed`, `user_turn_end`, rounded to 5 decimals as the decode chain reads them. `raw` is the most likely token and `decoded` what the decode chain made of it.
`reset` is `"quiet"` or `"hard"` when the call's context was reset after this chunk.

Close the WebSocket to end the call; the server answers with status 1000. On an error, the server sends
`{"type": "error", "error": {"message": …}}` and closes with a status code:

| Code | Cause |
|---|---|
| 1007 | Half a sample (an odd number of bytes), a text message that isn't JSON with a boolean `playing`, or text that isn't valid UTF-8 |
| 1009 | A message over ten seconds of audio (320,000 bytes) |
| 1002 | Any other WebSocket protocol error, such as an unmasked frame |
| 1011 | The model step failed; the server log has the cause |

A connection that sends nothing for 60 seconds, not even a ping, is closed with status 1001, without an error
message. A call stops when the server can no longer send to its client; audio it has already received may still be
run until then.

```python
import json
from websockets.sync.client import connect

headers = {"Authorization": "Bearer KEY"}
with connect("ws://localhost:9000/v1/audio/turns", additional_headers=headers) as ws:
    print(ws.recv())                          # ready
    for piece, playing in pieces:             # PCM16 bytes, and whether the agent is speaking
        ws.send(json.dumps({"playing": playing}))
        ws.send(piece)
    for message in ws:
        print(message)                        # taken, eager, end, ...
```

A real client reads the events in another thread or task while it sends, so it hears about a turn as soon as the
server decides it.

### Two end rules

With `end=model`, the default, the model's own chain decides: an `end` comes either from the model, or after
1.92 seconds without speech inside a turn.

With `end=eager`, an `end` needs an `eager` event first, which the caller then confirms by staying quiet. Pair it
with a higher `eager` threshold, such as `eager=0.8`, so that an `eager` event is a firmer signal. This rule is a
variant of the model's chain that the server adds; it isn't part of the model's release.

The aggregation thresholds, the state machine and the 1.92-second silence rule are the model's, as its release
defines them.

## Endpoints and metrics

- `GET /health` answers `{"status": "ok"}` once the model is loaded and warmed up.
- `GET /v1/models` lists the served model ID.
- `GET /metrics` reports the server in Prometheus text format, like the [speech recognition server](speech.md#metrics):
  `surogate_streams_open` counts the open calls, `surogate_requests_total{endpoint="turns",outcome}` the calls
  accepted (`ok`) and those refused for a bad query or a full server (`error`), and `surogate_audio_seconds_total`
  the caller audio received. Requests refused for a missing key or a failed WebSocket handshake aren't counted.

With an API key set, every endpoint needs it.

## Capacity

Each call holds a context slot on the GPU for the whole connection: up to 16,000 tokens of attention cache
(500 MiB) and 49 MiB of DeltaNet state. All slots are allocated at startup, so `--max-num-seqs` decides the GPU
memory. The warm-up also reserves each step thread's working memory at the longest context, about 0.4 GB a thread,
so an accepted call doesn't need more GPU memory later. With 24 slots and 4 step threads, the server uses 23.8 GB of
an RTX 5090 in all.

Every call needs one model step each 0.32 seconds, as soon as the audio that completes a chunk arrives. A step
runs one call's chunk and takes about 27 ms on an RTX 5090, most of it spent by the CPU launching kernels. The
server therefore runs several steps at once: `--step-threads` threads take the due chunks in the order they
complete, each on its own CUDA stream. A step's results don't depend on the thread or on the other calls.

Measured on one RTX 5090 with 6 CPU cores, with calls of continuous speech that send audio in real time in 40 ms
pieces, from the piece that completes a chunk to that chunk's answer:

| Step threads | Calls | Latency, 99th percentile |
|---:|---:|---:|
| 1 | 4 | 90 ms |
| 1 | 6 | 271 ms |
| 2 | 14 | 109 ms |
| 3 | 18 | 110 ms |
| 4 (default) | 18 | 64 ms |
| 4 (default) | 20 | 145 ms |

So one RTX 5090 serves about 20 calls with the default settings. At about 70 steps a second the GPU is saturated,
and with more calls the answers fall further and further behind. Set `--max-num-seqs` to the number of calls the
card keeps up with, so the server refuses the next call with HTTP 429 instead. Each step thread keeps a CPU core
busy while the server is loaded.

## Parity with the reference

The engine computes each stage with the same operations, in the same order and data types, as the checkpoint's
PyTorch reference: the log-mel front end, the audio encoder, the language model, and the decode chain. With the
PyTorch release the engine links (2.11), every stage matches the reference bit for bit: log-mel windows, encoder
outputs, hidden states of every layer, attention and DeltaNet caches, the turn logits and probabilities, and every
token, event, rule and reset of the decode chain.

Another PyTorch release can pick other cuDNN algorithms for the encoder's BF16 convolutions. Their last-bit
differences grow through the encoder's 32 layers: against PyTorch 2.14 the encoder outputs differ by up to 11 %
(relative L2, cosine 0.994 or more), and the turn logits by one BF16 step (0.125). On the golden calls, three
chunks of nine calls then decided differently, each at a probability tie or within 0.002 of a threshold. cuDNN's
autotuning (`benchmark` mode) can find the reference's algorithms, but not reliably from run to run, so the engine
keeps cuDNN's deterministic heuristics. For bit-exact parity, compare with a reference that uses the same PyTorch
release. Bit-exactness was verified on an RTX 5090; on another GPU, the libraries can choose other kernels for
both sides.

The tests compare the engine with golden data that `scripts/serve_turns_reference.py` writes from the reference.
That script imports the checkpoint's Python code, so run it only inside a container without network access, as its
docstring shows. With the golden data and the checkpoint:

```bash
make serve-turns-build
SUROGATE_TURNS_MODEL=/models/realtime1-mini-atd SUROGATE_TURNS_GOLDEN=/data/turns-golden make serve-turns-test
```

The tests require bit-exact results when the golden data's PyTorch release equals the engine's, and the gates
above otherwise.

See also: [Romanian speech recognition](speech.md), which streams audio over a WebSocket the same way.
