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
[Capacity](#capacity)). Before it accepts calls, it loads the weights, computes the start of a call (below),
prepares every call slot, captures the CUDA graphs of each step thread (see [CUDA graphs](#cuda-graphs)), and warms up
each step thread: its largest step at the longest context (`--max-batch` calls, at most `--max-num-seqs`), then
steps on silence of every size down to one call. The first calls are then no slower than later ones, and the
working memory of the steps is already reserved.

Each call begins with the model's preroll: `--preroll-chunks` chunks of silence (four, 1.28 s) before the caller's
audio. The preroll is the same for every call, so the server runs it once at startup and copies its state into
each new call's slot: the language model's caches, and the audio front end's and the decoder's state. The start
runs in steps of one call, so every call starts from the state the reference computes for the preroll, bit for
bit, whatever other calls are running. Only the last preroll chunk still runs per call: its window reaches 15 ms
into the caller's audio.

| Flag | Default | Meaning |
|---|---|---|
| `--host H` | `127.0.0.1` | Bind address |
| `--port N` | 8080 | HTTP port |
| `--device N` | `0` | CUDA device |
| `--served-model-name NAME` | model argument | Model ID that `/v1/models` lists and `ready` messages carry |
| `--api-key KEY` | none | Require `Authorization: Bearer KEY` on every endpoint |
| `--api-key-file PATH` | none | Read the key from a file, which keeps it off the process's command line |
| `--max-num-seqs N\|auto` | 8 | Concurrent calls, 1 to 256; each holds its context on the GPU from startup. `auto` starts as many as fit; see [Placement](#placement) |
| `--gpu-memory-limit-mib N` | whole card | Cap everything the server holds on its GPU; see [Placement](#placement) |
| `--eager-theta X` | the model's (0.6) | Default threshold of the `eager` event, in (0, 2] |
| `--end-rule model\|eager` | `model` | Default end rule; see [Two end rules](#two-end-rules) |
| `--soft-reset-chunks N` | the model's (906) | A quiet context reset is allowed after N chunks; below the hard limit |
| `--hard-reset-chunks N` | the model's (2000) | The context is reset after N chunks, at most 2000 |
| `--preroll-chunks N` | the model's (4) | Chunks of silence the model reads before the call's audio; below the hard limit |
| `--threads N` | 2 | CPU threads for the log-mel front end |
| `--max-batch N` | 32 | Calls one model step runs together, 1 to 256 and at most `--max-num-seqs`; see [Capacity](#capacity) |
| `--step-threads N` | 1 | Model steps that run at once, 1 to 8 and at most `--max-num-seqs`, each on its own CUDA stream; see [Capacity](#capacity) |
| `--cuda-graphs on\|off` | `on` | Replay each step's fixed-shape parts from CUDA graphs captured at startup; the results are the same either way. See [CUDA graphs](#cuda-graphs) |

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
  `surogate_turns_steps_total` counts the model steps, `surogate_turns_step_calls_total` the call chunks they ran,
  `surogate_turns_step_seconds_total` their time from start to results, and `surogate_turns_step_calls_max` the
  most calls one step has run.

With an API key set, every endpoint needs it.

## Capacity

Each call holds a context slot on the GPU for the whole connection: up to 16,000 tokens of attention cache
(500 MiB) and 49.5 MiB of DeltaNet state, 550 MiB in all. All slots are allocated at startup, so `--max-num-seqs`
decides the GPU memory. The warm-up also reserves the working memory of the largest step at the longest context,
so an accepted call doesn't need more GPU memory later: about 1.5 GiB for steps of 32 calls, which the default
`--max-batch 32` allows once `--max-num-seqs` is 32 or more. With 32 slots, the server holds about 27.4 GiB of an
RTX 5090 in all.

Every call needs one model step each 0.32 seconds, as soon as the audio that completes a chunk arrives. The server
runs the due chunks together: a step takes every call with a chunk waiting, up to `--max-batch` calls in the order
their chunks completed, and runs their encoder and language model as one batch. A step of one call takes about 18 ms
on an RTX 5090, and a step of a few calls takes little more. In a step of several calls, each call's attention over
its cache runs as two matrix products, which cost about a tenth of the reference's attention kernel at 8,000 cached
tokens, so a long call adds little to a step. As the load grows, each step runs more calls. `--step-threads` runs
several steps at once, each on its own CUDA stream; on an RTX 5090, without CUDA graphs, one thread was fastest,
because steps that run at once slow each other down.

### CUDA graphs

A step runs about 2,000 GPU kernels, and launching them from the CPU takes longer than the GPU needs for a step of
a few calls. So at startup each step thread captures CUDA graphs of a step's parts whose shapes don't change: the
audio encoder, and the language model's layers between its 8 attention layers, for every step size from one call
to its largest step, up to 32 calls (a larger `--max-batch` runs its larger steps without graphs). A step whose calls all continue their context replays these graphs, and runs each call's
attention over its cache between them. A step with a call's first chunk replays the encoder's graph and runs the
language model without graphs. Either way, the step computes the same operations on the same data as without
graphs, and the results are the same, bit for bit. A step of one call then takes 18 ms instead of 30 ms on an
RTX 5090.

The capture and its measurement add about 11 seconds to the startup: 21.5 s instead of 10.5 s with
`--max-num-seqs auto` on an RTX 5090. The steps' working memory and the graphs share one memory pool per step
thread, since a step runs either its graphs or its other work at any one time, so the graphs add about 0.3 GiB
to what the server holds for steps of 26 to 32 calls, and less for smaller steps: `auto` starts as many slots as
without graphs on an RTX 5090, alone or beside the speech servers. Under a tight `--gpu-memory-limit-mib`, the
graphs can cost a slot: with a limit of 24,700 MiB, `auto` starts 24 slots instead of 25, and a `--max-num-seqs`
that only just fitted without graphs may be refused. `--cuda-graphs off` runs every step without graphs.

Measured on one RTX 5090 with 6 CPU cores and [`surogate-turns-bench`](#measure-a-server): calls of continuous
speech that send audio in real time in 40 ms pieces, each starting at a random point of a chunk, from the piece
that completes a chunk to that chunk's answer. GPU busy is the share of time the GPU ran a kernel, as `nvidia-smi`
reports it, while all the calls stream. One step thread, the default:

| Calls | Latency, 99th percentile | Median | GPU busy | Without CUDA graphs: 99th percentile, median |
|---:|---:|---:|---:|---:|
| 1 | 20 ms | 19 ms | 6 % | 34 ms, 32 ms |
| 8 | 34 ms | 20 ms | 43 % | 67 ms, 33 ms |
| 32 | 39 ms | 28 ms | 95 % | 63 ms, 45 ms |

These calls lasted 20 seconds, so their context stayed short. Over whole 11-minute calls, whose context grows to
the 16,000 tokens of the hard reset, 32 calls had a 99th percentile of 45 ms (median 32 ms, largest
58 ms), with the GPU 96 % busy; without CUDA graphs, 64 ms (median 44 ms, largest 103 ms) with the GPU 79 %
busy. So one RTX 5090 serves 32 calls. With graphs the GPU is busier at the same load: each step takes less
time, so steps run fewer calls each (2.2 on average over the whole calls, against 3.0 without graphs), and more
of them. Each step thread keeps a CPU core busy while the server is loaded.

### Measure a server

`make serve-turns-build` also builds `surogate-turns-bench`, which loads a running server with calls:

```bash
csrc/build-turns/surogate-turns-bench 127.0.0.1:9000 --audio call.s16 --api-key-file /run/secrets/turns-key \
  --calls 8,16,32 --seconds 20 --gpu 0
```

`--audio` is raw 16 kHz mono 16-bit PCM (little-endian, no header), repeated as long as the calls last. For each
number of calls, the tool streams that many calls at once for `--seconds` and prints a JSON line: the latency
percentiles (`p50_ms`, `p90_ms`, `p99_ms`, `max_ms`), the chunks answered, the calls refused and the errors, the
GPU's busy share (`gpu_busy_pct`, from NVML for the GPU that `--gpu` names, as `nvidia-smi` numbers it), and,
from the server's metrics, the steps it ran (`steps`, `calls_per_step`, `step_ms_mean`) and the most calls one step
has run since the server started (`calls_per_step_max`).

## Placement

Turn detection can have a GPU of its own, or share one with other servers. Its memory needs are:

| Part | GPU memory |
|---|---|
| Weights | 7.9 GiB (8,046 MiB) |
| CUDA context and GPU libraries | about 0.9 GiB |
| Each step thread's working memory | about 0.3 to 0.4 GiB for steps of up to 8 calls, 1.5 GiB for 32 |
| Each call slot | about 0.55 GiB (550 MiB) |

The smallest start, with one call slot and one step thread, holds 9.7 GiB (9,904 MiB). The defaults, 8 calls in
steps of up to 8 calls on one step thread, hold about 13.5 GiB.

Two flags control the memory:

- `--gpu-memory-limit-mib N` caps everything the server holds on its GPU, as it does for the
  [LLM server](cli.md#sharing-a-gpu): weights, call slots, working memory and the CUDA context, as `nvidia-smi`
  reports the process. 1024 MiB of the limit stay free for working buffers that grow later. A limit below the
  weights is refused before they load.
- `--max-num-seqs auto` starts as many call slots as fit, up to 256: within the limit, or without one, within the
  device's free memory at startup, again with 1024 MiB left free. A number of calls that doesn't fit is refused,
  and the message gives the most that fit.

The warm-up first measures the working memory of steps of `--max-batch` calls, and halves the steps until that
fits. If fewer slots fit than a step would hold, the server measures the working memory of steps as large as the
slots that fit, which is smaller, and fits the slots again. With [CUDA graphs](#cuda-graphs), it then captures the
graphs for steps of that size and measures again, and if fewer slots fit, it shrinks the steps once more. Steps
then hold at most that many calls; the startup line gives the size.

At startup the server prints what it holds, for example:

```
surogate-turns: holds 12568 MiB on cuda:0 of --gpu-memory-limit-mib 14000: 8046 MiB of weights, 6 call slots (auto) of 2000 chunks, 1 step threads of up to 5 calls (about 286 MiB of working memory, with CUDA graphs); ...
```

The server measures its own usage through NVML, as the LLM server does. Inside a container that hides host
process IDs, it counts every allocation on the device since it started, plus 512 MiB for the CUDA context, and
prints a warning. Run such containers with `--pid=host` for an exact figure.

Each step thread keeps a CPU core busy while the server is loaded. Steps also take GPU time: on a shared card they
compete with the other servers' work, so turn detection serves fewer calls there.

### A GPU of its own

```bash
surogate serve --turns fishaudio/realtime1-mini-atd --device 0 --max-num-seqs 32
```

On an RTX 5090, `auto` starts 37 call slots. The card serves 32 calls at a 99th percentile of 45 ms over whole
calls (see [Capacity](#capacity)). Give `--max-num-seqs` the number of calls the card serves at the latency you
need, so the server refuses the next call with HTTP 429 instead of falling behind.

### A GPU shared with speech recognition and synthesis

Start the [speech servers](speech.md) first, then turn detection with a limit or a fixed number of calls, so each
server keeps the memory it started with. Without either, `auto` takes the memory that is free at startup, and a
server started later, or one that grows, can run out.

Measured on one RTX 5090 with the Romanian speech recognition server (about 1 GiB) and the
[text-to-speech](tts.md) server with two workers (2.4 GiB each). Turn detection, with `--max-num-seqs auto` and the
other flags at their defaults, then held 24.5 GiB in 27 slots, and 1.0 GiB of the device stayed free: the 1 GiB
margin. The speech servers and turn detection shared 6 CPU cores. Synthesis was kept busy with two requests at a
time, so the GPU was 99 % busy. Over whole 11-minute calls, whose context grows to 16,000 tokens, the 27 calls had a
99th percentile of 58 ms (median 36 ms, largest 85 ms), and each synthesis request took 6.7 s on average. Without
CUDA graphs, the same run had a 99th percentile of 74 ms (median 51 ms, largest 108 ms), with the GPU 89 % busy,
and synthesis took 7.3 s. So a card shared with busy speech synthesis serves the 27 calls that fit at a 99th
percentile under 60 ms.

### A GPU shared with an LLM

Give both servers a limit, and keep the sum of the limits below the card's memory less what the driver reserves.
Processes without a limit can still take memory the others counted on.

```bash
surogate serve MODEL --device 0 --gpu-memory-limit-mib 17500 ...
surogate serve --turns fishaudio/realtime1-mini-atd --device 0 --gpu-memory-limit-mib 14000 --max-num-seqs auto
```

On an RTX 5090, this limit gives turn detection 6 calls, in steps of up to 5 calls.

The arithmetic for an RTX 5090: the card has 31.8 GiB (32,607 MiB), and about 0.5 GiB of it is reserved, so 31.3
GiB can be shared. Turn detection needs a limit of at least 10.7 GiB: 9.7 GiB for one call slot and one step
thread, plus the 1 GiB the limit keeps free. Each further call adds 0.55 GiB, and each further step thread 0.3 to
1.5 GiB. That leaves an LLM at most 20.6 GiB for its weights, its context, its KV cache and its own free 1 GiB. An LLM whose
weights take about 19 GiB or more therefore leaves no room for turn detection on a 32 GB card, and one with 22 GiB
of weights, such as a 35B mixture-of-experts model in NVFP4, does not fit beside it at all. Put such a model and
turn detection on different cards.

The LLM's steps and turn detection's steps take turns on the GPU, so each runs slower than alone. Measure the
calls you need at the latency you need before you rely on a shared card.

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

These results hold for a call whose steps run it alone. A step of several calls computes the same operations on
all their rows at once, but the convolutions and matrix products then run in other kernels, which round
differently, and each call's attention over its cache runs as two matrix products with an FP32 softmax instead of
the reference's attention kernel. So a call's results depend slightly on the calls that share its steps. On the
golden calls run 7 or 32 at a time, the turn logits differed from the call alone by up to 0.19 and the
probabilities by up to 0.054, and chunks decided differently from the reference only at near-ties of two kinds,
which the tests allow:

- A logit near-tie: the reference's two top logits are 0.25 or less apart. The chunk's tokens can differ.
- A threshold near-tie: the score of an event is within 0.054 of its threshold in the reference. The model's
  tokens stay the same, and that event can come one chunk (0.32 s) earlier or later.

No event was added or lost over a call. Run 32 at a time, 8 of 6,000 chunks were logit near-ties that decided
differently, all the same chunk of one recording, whose two top logits are 0.125 apart; of 116 threshold near-ties,
3 moved their event by one chunk, all the same eager end of turn, whose score is 0.001 from its threshold. With 7
calls at a time, none of 878 chunks differed. One call run to about 12,000 tokens in steps shared with another had
the raw tokens of the call run alone at all but one of 1,500 chunks, a logit near-tie. `--max-batch 1` runs each
call in steps of its own, and keeps it bit-exact.

[CUDA graphs](#cuda-graphs) don't change these results: a replayed step computes the same operations on the same
data as the step without graphs, and the tests require the same outputs from both, bit for bit, for steps of 1 to
32 calls, and the same contexts after them. A call that starts from the server's shared preroll state holds the
same state, bit for bit, as one that ran its own preroll in steps of its own.

The tests compare the engine with golden data that `scripts/serve_turns_reference.py` writes from the reference.
That script imports the checkpoint's Python code, so run it only inside a container without network access, as its
docstring shows. With the golden data and the checkpoint:

```bash
make serve-turns-build
SUROGATE_TURNS_MODEL=/models/realtime1-mini-atd SUROGATE_TURNS_GOLDEN=/data/turns-golden make serve-turns-test
```

The tests require bit-exact results when the golden data's PyTorch release equals the engine's, and the gates
above otherwise. Calls that share steps must decide every chunk as the golden data does, except within the two
near-tie classes above. The tests run the calls, alone and sharing steps, with and without CUDA graphs.

See also: [Romanian speech recognition](speech.md), which streams audio over a WebSocket the same way.
