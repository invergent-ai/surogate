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
[Context memory](#context-memory)). Before it accepts calls, it loads the weights, computes the start of a call
(below), prepares every call slot and the pool of K/V blocks, captures the CUDA graphs of each step thread (see [CUDA graphs](#cuda-graphs)), and warms up
each step thread: its largest step at the longest context (`--max-batch` calls, at most `--max-num-seqs`), then
steps on silence of every size down to one call. The first calls are then no slower than later ones, and the
working memory of the steps is already reserved.

Each call begins with the model's preroll: `--preroll-chunks` chunks of silence (four, 1.28 s) before the caller's
audio. The preroll is the same for every call, so the server runs it once at startup and copies its state into
each new call's slot: the language model's caches, and the audio front end's and the decoder's state. The start
runs in steps of one call, so every call starts from the same state, bit for bit, as a call that ran its preroll
alone, whatever other calls are running; with `--kv-cache-dtype bf16`, that is the state the reference computes. Only the last preroll chunk still runs per call: its window reaches 15 ms
into the caller's audio.

| Flag | Default | Meaning |
|---|---|---|
| `--host H` | `127.0.0.1` | Bind address |
| `--port N` | 8080 | HTTP port |
| `--device N` | `0` | CUDA device |
| `--served-model-name NAME` | model argument | Model ID that `/v1/models` lists and `ready` messages carry |
| `--api-key KEY` | none | Require `Authorization: Bearer KEY` on every endpoint |
| `--api-key-file PATH` | none | Read the key from a file, which keeps it off the process's command line |
| `--max-num-seqs N\|auto` | 8 | Concurrent calls, 1 to 1024. `auto` admits as many as the K/V blocks that fit hold, with a margin: a memory bound, not a latency bound; see [Context memory](#context-memory) and [Calls a card serves](#calls-a-card-serves) |
| `--kv-cache-dtype auto\|fp8\|bf16` | `auto` (`fp8`) | Storage of the attention keys and values: e4m3 with a power-of-two scale per token and head, or BF16, the reference's; see [Context memory](#context-memory). `fp8_e4m3` is the same as `fp8` |
| `--kv-blocks N` | see [Context memory](#context-memory) | K/V blocks of 64 chunks that the calls share |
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
upgrade. A server is full when it has admitted `--max-num-seqs` calls ("maximum concurrent calls reached"), or when
the open calls' contexts hold every K/V block ("context memory full").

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
| 4429 | Context memory full: the call's context needed another K/V block and none was free; see [Context memory](#context-memory) |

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
1.92 seconds without speech inside a turn, or 0.96 seconds after an `eager` event that no speech followed.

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
  most calls one step has run. `surogate_turns_kv_blocks` gives the K/V blocks of the pool,
  `surogate_turns_kv_blocks_used` those the open calls hold, and `surogate_turns_context_full_total` the calls
  closed with code 4429.

With an API key set, every endpoint needs it.

## Capacity

Each call holds 49.5 MiB of DeltaNet state for the whole connection, and the keys and values of its context in
blocks that it takes as the context grows; see [Context memory](#context-memory). The warm-up also reserves the
working memory of the largest step at the longest context, so a step doesn't need more GPU memory later: about
1.3 GiB for steps of 32 calls, which the default `--max-batch 32` allows once `--max-num-seqs` is 32 or more.

Every call needs one model step each 0.32 seconds, as soon as the audio that completes a chunk arrives. The server
runs the due chunks together: a step takes every call with a chunk waiting, up to `--max-batch` calls in the order
their chunks completed, and runs their encoder and language model as one batch. A step of one call takes about 18 ms
on an RTX 5090, and a step of a few calls takes little more. In a step of several calls, an attention kernel of the
server's own runs every continuing call's attention in one set of launches per attention layer, reading the keys and
values in place from the calls' blocks, so a long call adds little to a step. `SUROGATE_TURNS_ATTENTION=gemm`
selects the matrix products the server used before, which first copy each call's keys and values out of its blocks;
a GPU that the kernel has no code for uses them too. A second kernel of the server's own runs the delta rule of the
24 Gated DeltaNet layers for every call of such a step in one launch per layer: token by token in FP32, on each
call's state in place in its slot. The reference's chunked form, which a step of one call keeps, pads a chunk's 8
tokens to 64, and in a step of several calls it would first copy each call's state out of its slot and back. `SUROGATE_TURNS_GDN=chunked` selects the chunked
form for every step; a GPU that the kernel has no code for uses it too. As the load grows, each step runs more calls. `--step-threads` runs
several steps at once, each on its own CUDA stream; on an RTX 5090, without CUDA graphs, one thread was fastest,
because steps that run at once slow each other down.

### Context memory

The language model's 8 attention layers keep the keys and values of the call's context: 8 tokens a chunk, up to
2,000 chunks (16,000 tokens) at the hard reset. The server keeps them in blocks of 64 chunks (512 tokens), from
one pool that all calls share. A call takes its first block when it is admitted, and another each time its context
passes the end of a block, about every 20 seconds. A reset, quiet or hard, gives back every block but the first,
and the end of the call gives back all of them.

`--kv-cache-dtype` sets how the blocks store the keys and values:

| Storage | A block | A call at the hard reset |
|---|---:|---:|
| `fp8`, the default | 8.06 MiB | 258 MiB |
| `bf16` | 16 MiB | 512 MiB |

FP8 stores each value as e4m3, with one scale for each token and head (256 values): the smallest power of two
that keeps the row's largest magnitude within 448, e4m3's largest. Multiplying back by a power of two is exact,
so rounding to e4m3's 3-bit mantissa is the only change: about 2.7 % of a row's size (relative L2) on the golden
calls' caches. Their largest values, 19.5 for keys and 38 for values, are far from 448, so a scale of 1, as the
LLM server uses, rounds them the same; the scales keep any audio within range, for 0.8 % more bytes. BF16 storage
is the reference's: with it, every result in [Parity with the reference](#parity-with-the-reference) holds bit for
bit. FP8 halves the context memory and changes the top token of about 0.1 % of the chunks, all at near-ties; see
[FP8 keys and values](#fp8-keys-and-values). Before December 20, 2026, BF16 was the default.

`--max-num-seqs` sets how many calls the server admits; it refuses the next one with HTTP 429. The pool doesn't
have to hold every admitted call at the hard reset: calls are at different ages, and resets and ends give blocks
back. If a call needs a block and none is free, the server sends that call an error message and closes it with
code 4429 (context memory full), counts it in `surogate_turns_context_full_total`, and the other calls go on
without waiting. For that call, turn detection ends; a new call starts with an empty context, if the server
admits it.

The pool holds every block that fits beside the calls' state, the steps' working memory and the 1024 MiB margin,
up to the blocks of every call at the hard reset: no call could use more. With a fixed `--max-num-seqs` whose whole
contexts fit the pool, no call is closed for memory. `--kv-blocks N` sets the pool to N blocks.

`auto` admits as many calls as the pool holds at their expected ages, with a margin. A call whose age is equally
likely anywhere from 0 to the hard reset, 2,000 chunks, holds 16.1 blocks on average, with a standard deviation
of 9.0 blocks. So n such calls hold 16.1 × n blocks on average, with a standard deviation of 9.0 × √n. `auto`
admits the largest n for which the pool holds 16.1 × n + 4 × 9.0 × √n blocks, or the whole contexts of the n
calls if they take fewer (as for a few calls), and at least one block a call.
In simulations of calls that open and close continuously at such ages, 50 to 150 calls, the most blocks held over
a whole 2,000-chunk cycle exceeded the average by 3.4 standard deviations in 1 % of 600 runs, and by 4.3 at most.
So under `auto`, a call is still closed with 4429 in the rare cycles whose peak passes 4 standard deviations.
Calls that end or reset before the hard reset hold fewer blocks. With another `--hard-reset-chunks`, the average
and the deviation are those of its ages.

The rule assumes calls of independent ages. Calls that start together grow together: after a restart, or under
`surogate-turns-bench --calls N` without `--soak` if the calls last long enough, their contexts reach the end of the
pool at the same time, and calls are closed with 4429 until enough have ended or reset. With FP8 on an RTX 5090,
98 such calls share 1,960 blocks, 20 each: 1,280 chunks, or about 6.8 minutes; with BF16, 53 calls share 1,130
blocks, 21 each: 1,344 chunks, or about 7 minutes. With the default `--soft-reset-chunks`, a context resets at its
first quiet pause after 906 chunks (15 blocks), so only calls without such a pause by then reach that point.

When a number of calls gets fewer blocks than this rule asks for them, as with a tight `--kv-blocks` or a large
`--max-num-seqs` on a small card, the server starts and prints a warning with the blocks the rule asks for.

`auto` is a memory bound: it admits as many calls as the card's memory holds, whatever the latency at which the
GPU then serves them. On an RTX 5090 of its own, it admits 98 calls with FP8 storage (1,960 blocks, 15.4 GiB),
which the GPU serves at a 99th percentile of 43 ms in the [churn soak](#churn-soak), and 53 with BF16 (1,130
blocks, 17.7 GiB), which it serves at 43 ms too. For a latency bound, set
`--max-num-seqs` to the number of calls the card serves at that latency; see
[Calls a card serves](#calls-a-card-serves).

### CUDA graphs

A step runs about 2,000 GPU kernels, and launching them from the CPU takes longer than the GPU needs for a step of
a few calls. So at startup each step thread captures CUDA graphs of a step's parts whose shapes don't change: the
audio encoder, and the language model's layers between its 8 attention layers, for every step size from one call
to its largest step, up to 32 calls (a larger `--max-batch` runs its larger steps without graphs). A step whose calls all continue their context replays these graphs, and runs each call's
attention over its cache between them. A step with a call's first chunk replays the encoder's graph and runs the
language model without graphs. Either way, the step computes the same operations on the same data as without
graphs, and the results are the same, bit for bit. A step of one call then takes 18 ms instead of 30 ms on an
RTX 5090.

The capture and its measurement add about 6.5 seconds to the startup: 13.6 s instead of 7.1 s with
`--max-num-seqs auto` and BF16 storage on an RTX 5090. The steps' working memory and the graphs share one memory pool per step
thread, since a step runs either its graphs or its other work at any one time, so the graphs add about 0.36 GiB
to what the server holds for steps of 32 calls (1,364 MiB of working memory instead of 1,000), and less for
smaller steps. That can cost a slot: on an RTX 5090 of its own, `auto` starts 53 slots with BF16 storage instead of
54, and with BF16 and a limit of 24,700 MiB, 32 slots instead of 33; a `--max-num-seqs` that only just fitted without
graphs may be refused. `--cuda-graphs off` runs every step without graphs.

Measured before the kernels of steps of several calls (see [Capacity](#capacity)), with BF16 storage, the default
then, on one RTX 5090 with 6 CPU cores and [`surogate-turns-bench`](#measure-a-server): calls of continuous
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
busy. So one RTX 5090 serves 32 calls well within 100 ms; for how many more, see
[Calls a card serves](#calls-a-card-serves). With graphs the GPU is busier at the same load: each step takes less
time, so steps run fewer calls each (2.2 on average over the whole calls, against 3.0 without graphs), and more
of them. Each step thread keeps a CPU core busy while the server is loaded.

### Churn soak

In calls with pauses, a context resets at its first quiet pause after 906 chunks (the default
`--soft-reset-chunks`), well before the hard reset. A churn soak, as in the model's technical report, keeps calls
at every age up to the hard reset. Each call starts at an age drawn evenly from 0 to 1,990 chunks, and a new call
replaces it when it reaches 1,990 chunks. The server runs with
`--soft-reset-chunks 1999`, so that each call's context holds its whole age. See
[Measure a server](#measure-a-server).

Measured over 10 minutes on an RTX 5090 of its own, with 6 CPU cores and the other flags at their defaults:

| Calls | Storage | Median | 95th percentile | 99th percentile | Largest | GPU busy | Closed (4429) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 98 (`auto`) | FP8, the default | 30 ms | 39 ms | 43 ms | 53 ms | 95 % | 0 |
| 53 | FP8 | 28 ms | 40 ms | 46 ms | 51 ms | 96 % | 0 |
| 53 (`auto`) | BF16 | 28 ms | 38 ms | 43 ms | 50 ms | 97 % | 0 |

The calls streamed the whole time (`chunks_streamed_share` 1.0), and every call that replaced another had its
`ready` message within 0.05 s. A replacement call was refused with 429 at most once in a run, while the call before
it still held its slot, and tried again. At most, the calls held 1,706 of the 1,960 blocks with FP8 at 98 calls
and 983 of the 1,130 with BF16 at 53.

Memory limits the calls before the GPU's compute does, with either storage: the GPU serves the 98 calls that `auto`
admits with FP8 at 43 ms, and the 53 it admits with BF16 at 43 ms too. A step of 53 calls with FP8 storage takes
about as long as with BF16 (18.7 ms on average, against 18.3 ms; 3.1 and 3.0 calls a step). At 98 calls a step
takes 19.2 ms and runs 5.9 calls.

Before the delta rule kernel of steps of several calls (see [Capacity](#capacity)), with the same soak, except that
those runs began measuring earlier, the 99th percentile was 52 ms with BF16 at 53 calls, 52 ms with FP8 at 53, and
85 ms with FP8 at 98, whose steps took 34.5 ms on average and ran 10.6 calls. Those runs began measuring as the
calls went live, up to 0.64 s before each call's first live chunk, where the soak now begins 0.7 s later.

Earlier soaks let each call stream in real time as soon as it had reached its starting age, while the others were
still taking theirs (383 seconds for 98 calls). The ages bunched, and the calls held more blocks than
evenly spread ages do: with FP8 at 98 calls, up to all 1,940 blocks of the pool at the time, and two runs closed
25 and 18 calls with 4429 in the 10 minutes. With that start and the attention kernel of steps of several calls (see [Capacity](#capacity)), the
99th percentile was 54 ms with BF16 at 53 calls, and with FP8 55 ms at 64 calls, 69 ms at 80, and 81 and 97 ms at
98 in the two runs. Before the attention kernel, with that start, BF16 had 64 ms at 53 calls and FP8 126 ms at 64.
These runs came before the delta rule kernel.

On an RTX 5090 shared with the speech servers, with synthesis kept busy (see
[A GPU shared with speech recognition and synthesis](#a-gpu-shared-with-speech-recognition-and-synthesis)), the
soak with the earlier start, before the attention and delta rule kernels, had 99th percentiles of 67 and 72 ms at 32
and 36 calls, with no call closed.

### Calls a card serves

`--max-num-seqs auto` sets the calls by memory: as many as the card's memory holds. How many calls the GPU serves
at a given latency depends on the card, the K/V storage and what else runs on the card. The
[churn soak](#churn-soak) measured:

| Card | Storage | `auto` admits (memory bound) | Calls: 99th percentile | Calls at a 99th percentile under 100 ms |
|---|---|---:|---|---|
| RTX 5090 of its own | FP8, the default | 98 | 53: 46 ms, 98: 43 ms | 98, all that `auto` admits |
| RTX 5090 of its own | BF16 | 53 | 53: 43 ms | 53, all that `auto` admits |
| RTX 5090 with the speech servers, synthesis busy, before the attention and delta rule kernels and the soak's even start | BF16 | 36 | 32: 67 ms, 36: 72 ms | 36, all that `auto` admits |
| RTX 5090 with the speech servers, synthesis busy | FP8, the default | 68, at the startup of the BF16 runs above | not measured | not measured: set `--max-num-seqs 36`, or measure |

On the card of its own, the attention kernel of steps of several calls (see [Capacity](#capacity)) lowered the 99th
percentile from 64 ms with BF16 at 53 calls and 126 ms with FP8 at 64 calls, measured with the soak's earlier
start, to 54 and 55 ms with that start. The delta rule kernel then lowered it from 52 to 43 ms with BF16 at 53
calls and from 85 to 43 ms with FP8 at 98, with the soak's even start; see [Churn soak](#churn-soak).

Where the last column is below what `auto` admits, set `--max-num-seqs` to it for a latency bound, or measure the
card in its own setting with `surogate-turns-bench --soak` (see [Measure a server](#measure-a-server)). The server
then refuses the next call with HTTP 429 instead of falling behind.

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

`--soak MINUTES` runs a churn soak instead, like the one in the model's technical report. Each call starts at an
age drawn evenly from 0 to `--cap-chunks` (1,990 by default): it sends that much audio at once and waits for its
answers. It stays at that age until every call has reached its own, and then streams in real time, from a random
point of a chunk. A call that reaches `--cap-chunks` chunks closes, and a new call opens in
its place at age 0, so the ages stay spread evenly while calls keep opening and closing. Once every call has
reached its starting age, the tool measures for MINUTES and prints a JSON line: the latency percentiles
(`p50_ms`, `p95_ms`, `p99_ms`, `max_ms`), the calls the server closed with code 4429 in that time
(`closed_4429`, and `closed_4429_per_call_hour`), the GPU's busy share and the steps. A new call replaces each
closed one. More fields check the load itself, over the same time:

- `chunks_streamed_share`: the chunks answered, as a share of those the calls would send if each streamed the
  whole time;
- `audio_sent_share` and `audio_received_share`: the audio the tool sent and the audio the server counted
  (`surogate_audio_seconds_total`), as shares of the same;
- `unanswered`: chunks sent and never answered;
- `gap_s_per_call` and `gap_s_max`: the seconds a call's place in the tool stayed empty between one call's last
  piece of audio and the next call's first, summed and divided by the calls, and the longest;
- `late_max_ms`: the most a piece of audio was sent after its time; `send_ms_max`: the longest a send took (a
  server that does not read its sockets holds the sends); `close_s_max`: the longest from the tool closing a
  call to the server's close;
- for the calls that replace others, the longest times from the previous call's last piece of audio to the new
  connection (`reopen_s_max`, which includes waiting up to 2 s for its last answers and its close), from there
  to the WebSocket upgrade (`connect_s_max`), and from the upgrade to the `ready` message (`ready_s_max`).

A soak whose calls stream less than the whole time (`chunks_streamed_share` below 1) loads the server less than
its number of calls says, and its latencies read low.

Run the server with a `--soft-reset-chunks` above `--cap-chunks`, so that a call's context holds its whole age:

```bash
surogate serve --turns fishaudio/realtime1-mini-atd --device 0 --max-num-seqs 40 --soft-reset-chunks 1999 ...
csrc/build-turns/surogate-turns-bench 127.0.0.1:9000 --audio call.s16 --api-key-file KEY_FILE --soak 10 \
  --calls 40 --gpu 0
```

## Placement

Turn detection can have a GPU of its own, or share one with other servers. Its memory needs are:

| Part | GPU memory |
|---|---|
| Weights | 7.9 GiB (8,046 MiB) |
| CUDA context and GPU libraries | about 0.9 GiB |
| Each step thread's working memory | about 0.25 to 0.45 GiB for steps of up to 8 calls, 1.3 GiB for 32 |
| Each call | 49.5 MiB of state, and its context: 8.06 MiB (FP8, the default) or 16 MiB (BF16) for each 64 chunks, up to 258 MiB or 512 MiB at the hard reset |

The smallest start, with one call and one step thread, holds 9.5 GiB (9,754 MiB; 9,984 MiB with BF16 storage). The
defaults, 8 calls in steps of up to 8 calls on one step thread, hold about 11.6 GiB (11,830 MiB; 13,870 MiB with
BF16): with a number of calls and no limit, the pool holds every call's whole context.

Two flags control the memory:

- `--gpu-memory-limit-mib N` caps everything the server holds on its GPU, as it does for the
  [LLM server](cli.md#sharing-a-gpu): weights, call slots, working memory and the CUDA context, as `nvidia-smi`
  reports the process. 1024 MiB of the limit stay free for working buffers that grow later. A limit below the
  weights is refused before they load.
- `--max-num-seqs auto` admits as many calls as the K/V blocks that fit hold, by the rule in
  [Context memory](#context-memory), up to 1024: within the limit, or without one, within the device's free memory
  at startup, again with 1024 MiB left free. A number of calls fits if each has its state and one block; one that
  doesn't is refused, and the message gives the most that fit.

The warm-up first measures the working memory of steps of `--max-batch` calls, and halves the steps until that
fits. If fewer slots fit than a step would hold, the server measures the working memory of steps as large as the
slots that fit, which is smaller, and fits the slots again. With [CUDA graphs](#cuda-graphs), it then captures the
graphs for steps of that size and measures again, and if fewer slots fit, it shrinks the steps once more. Steps
then hold at most that many calls; the startup line gives the size.

At startup the server prints what it holds, for example:

```
surogate-turns: holds 12958 MiB on cuda:0 of --gpu-memory-limit-mib 14000: 8046 MiB of weights, 13 call slots (auto) of up to 2000 chunks sharing 349 K/V blocks of 64 chunks (fp8, 2814 MiB), 1 step threads of up to 11 calls (about 498 MiB of working memory, with CUDA graphs); ...
```

The server measures its own usage through NVML, as the LLM server does. Inside a container that hides host
process IDs, it counts every allocation on the device since it started, plus 512 MiB for the CUDA context, and
prints a warning. Run such containers with `--pid=host` for an exact figure.

Each step thread keeps a CPU core busy while the server is loaded. Steps also take GPU time: on a shared card they
compete with the other servers' work, so turn detection serves fewer calls there.

### A GPU of its own

```bash
surogate serve --turns fishaudio/realtime1-mini-atd --device 0 --max-num-seqs auto
```

On an RTX 5090, `auto` admits 98 calls with FP8 storage, the default, and the card serves them at a 99th
percentile of 43 ms in the [churn soak](#churn-soak). The server holds 30.3 GiB, 1,960 K/V blocks among them. With
`--kv-cache-dtype bf16`, `auto` admits 53 calls (1,130 blocks), which the card serves at 43 ms too; for a tighter
bound, give
`--max-num-seqs` the number of calls the card serves at the latency you need (see
[Calls a card serves](#calls-a-card-serves)), so the server refuses the next call with HTTP 429 instead of falling
behind.

### A GPU shared with speech recognition and synthesis

Start the [speech servers](speech.md) first, then turn detection with a limit or a fixed number of calls, so each
server keeps the memory it started with. Without either, `auto` takes the memory that is free at startup, and a
server started later, or one that grows, can run out.

Measured on one RTX 5090 with the Romanian speech recognition server (about 1 GiB) and the
[text-to-speech](tts.md) server with two workers (2.4 GiB each). Turn detection, with `--max-num-seqs auto`, BF16
storage, the default then, and the other flags at their defaults, then held 24.6 GiB and admitted 36 calls (804 K/V
blocks; 68 with FP8 storage), and 1.0 GiB of the device stayed free: the 1 GiB margin. The speech servers and turn
detection shared 6 CPU cores. Synthesis was kept busy with two requests at a time, so the GPU was 99 % busy. In the
[churn soak](#churn-soak), 32 calls had a 99th percentile of 67 ms (median 43 ms, largest 96 ms), and the 36
calls that `auto` admits had 72 ms (median 45 ms, largest 106 ms), with no call closed. Each synthesis request
took 9.3 s on average in these runs, against 6.1 s in the runs before the step-job fix of December 19, whose calls streamed only part of the time. So a
card shared with busy speech synthesis serves all the calls that `auto` admits with BF16 storage at a 99th
percentile under 100 ms. With FP8 storage, the default, `auto` admits 68 calls on that card, which has not been
measured with synthesis busy: give such a card `--max-num-seqs 36`, or measure it in its own setting (see
[Measure a server](#measure-a-server)).
These runs came before the attention and delta rule kernels of steps of several calls, and with the soak's earlier
start, whose ages bunched above an even spread (see [Churn soak](#churn-soak)).

### A GPU shared with an LLM

Give both servers a limit, and keep the sum of the limits below the card's memory less what the driver reserves.
Processes without a limit can still take memory the others counted on.

```bash
surogate serve MODEL --device 0 --gpu-memory-limit-mib 17500 ...
surogate serve --turns fishaudio/realtime1-mini-atd --device 0 --gpu-memory-limit-mib 14000 --max-num-seqs auto
```

On an RTX 5090, this limit gives turn detection 13 calls with FP8 storage, in steps of up to 11 calls, and 7 calls
in steps of up to 5 with `--kv-cache-dtype bf16`.

The arithmetic for an RTX 5090: the card has 31.8 GiB (32,607 MiB), and about 0.5 GiB of it is reserved, so 31.3
GiB can be shared. Turn detection needs a limit of at least 10.5 GiB: 9.5 GiB for one call with its whole context
and one step thread, plus the 1 GiB the limit keeps free (10.8 GiB with BF16 storage). Each further call adds 49.5
MiB and the blocks `auto` counts for it, about 0.2 to 0.3 GiB with FP8 storage (0.3 to 0.5 GiB with BF16), and each
further step thread 0.25 to 1.3 GiB. That leaves an LLM at most 20.8 GiB for its weights, its context, its KV cache
and its own free 1 GiB. An LLM whose weights take about 19 GiB or more therefore leaves no room for turn detection
on a 32 GB card, and one with 22 GiB
of weights, such as a 35B mixture-of-experts model in NVFP4, does not fit beside it at all. Put such a model and
turn detection on different cards.

The LLM's steps and turn detection's steps take turns on the GPU, so each runs slower than alone. Measure the
calls you need at the latency you need before you rely on a shared card.

## Parity with the reference

The engine computes each stage with the same operations, in the same order and data types, as the checkpoint's
PyTorch reference: the log-mel front end, the audio encoder, the language model, and the decode chain. With the
PyTorch release the engine links (2.11), every stage matches the reference bit for bit: log-mel windows, encoder
outputs, hidden states of every layer, attention and DeltaNet caches, the turn logits and probabilities, and every
token, event, rule and reset of the decode chain. These results are with BF16 storage of the keys and values
(`--kv-cache-dtype bf16`); the default, FP8, rounds them and changes a few decisions at near-ties (see
[FP8 keys and values](#fp8-keys-and-values)).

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
differently, the attention over the calls' caches runs in the server's own kernel, with an FP32 softmax,
instead of the reference's attention kernel, and the Gated DeltaNet layers' delta rule runs token by token in the
server's own kernel instead of the reference's chunked form, which sums in another order. So a call's results depend
slightly on the calls that share its steps. On the
golden calls run 7 or 32 at a time, the turn logits differed from the call alone by up to 0.125 and a
probability by up to 0.062, and chunks decided differently from the reference only at near-ties of three kinds,
which the tests allow:

- A logit near-tie: the reference's two top logits are 0.25 or less apart. The chunk's tokens can differ.
- A threshold near-tie: the score of an event is within 0.0638 of its threshold in the reference. The model's
  tokens stay the same, and that event can come one chunk (0.32 s) earlier or later.
- A turn end in the same silence. The decode chain ends a turn either with the model's own end of turn or with
  its timer: after 6 chunks without speech (`max_silent_chunks`), or 3 chunks after an eager end of turn that no
  speech followed (`k_confirm` plus `confirm_extra_chunks`). When the model's end score is within 0.0638 of its
  threshold in that silence, a near-tie decides which of the two ends the turn, so the end of turn can come up to
  5 chunks (1.6 s) earlier or later, or, while an eager end of turn waits for confirmation, up to 2 chunks
  (0.64 s) earlier or later. The reference must have no speech and no context reset in between, the model's
  tokens stay the same except at logit near-ties, and no other event changes.

The margin of 0.0638 is fixed. It is the largest drift measured on December 19, before the attention kernel of
steps of several calls (see [Capacity](#capacity)): the most that an event's score moved from the reference's in
any configuration other than a call in steps of its own with BF16 storage, on an RTX 5090: 0.0637 for four long calls with BF16 storage in steps of their own against two to a step, 0.0599 for
the golden calls 32 at a time against alone, 0.0537 for FP8 against BF16 storage, and 0.0612 for FP8 in shared
steps against BF16 alone; the margin is the largest, 0.0637, rounded up. (An event's score adds two chunks'
probabilities, so it drifts further than a single probability.) The largest drift is a single chunk among tens of
thousands, and any change in the last bits of a step of several calls draws it anew: with the attention kernel it
was 0.0788 for the long calls in BF16 steps of their own against two to a step, and with the delta rule kernel
0.0729. So the tests report it without gating it. They gate the body of the drift instead, for each
comparison its 99.9th percentile at most 0.035 and its 99th at most 0.02, and the events strictly: no event added,
lost or moved outside the three classes, and for FP8 against BF16 (the golden calls each in steps of its own, and
the long calls) at most 0.15 % of the top tokens changed. With both kernels, the
99.9th percentiles measured 0.031 to 0.035 (0.0347 for FP8 in shared steps against BF16 alone, the closest to
its bound) and the 99th 0.007 to 0.017. The comparisons include calls that switch between steps of their own and
shared steps, whose states pass between the reference's delta rule and the kernel's.

No event was added or lost over a call. Run 32 at a time, 8 of 6,000 chunks were logit near-ties that decided
differently, all the same chunk of one recording, whose two top logits are 0.125 apart; of 116 threshold near-ties,
2 moved their event by one chunk, the same eager end of turn in two copies of one recording, whose score is 0.001
from its threshold. With 7 calls at a time, none of 878 chunks differed. One call run to about 12,000 tokens in
steps shared with another had the raw tokens of the call run alone at all but two of 1,500 chunks, both logit
near-ties. `--max-batch 1 --kv-cache-dtype bf16` runs each
call in steps of its own with the reference's storage, and keeps it bit-exact.

[CUDA graphs](#cuda-graphs) don't change these results: a replayed step computes the same operations on the same
data as the step without graphs, and the tests require the same outputs from both, bit for bit, for steps of 1 to
32 calls, and the same contexts after them. A call that starts from the server's shared preroll state holds the
same state, bit for bit, as one that ran its own preroll in steps of its own.

The tests compare the engine with golden data that `scripts/serve_turns_reference.py` writes from the reference.
That script imports the checkpoint's Python code, so run it only inside a container without network access, as its
docstring shows. The build needs the CUDA toolkit of PyTorch's CUDA major version, for the server's two kernels
(set `CUDACXX` to its nvcc if it isn't on the path). With the golden data and the checkpoint:

```bash
make serve-turns-build
SUROGATE_TURNS_MODEL=/models/realtime1-mini-atd SUROGATE_TURNS_GOLDEN=/data/turns-golden make serve-turns-test
```

The tests require bit-exact results when the golden data's PyTorch release equals the engine's, and the gates
above otherwise. Calls that share steps must decide every chunk as the golden data does, except within the
three near-tie classes above. The tests run the calls, alone and sharing steps, with and without CUDA graphs.

### FP8 keys and values

To check FP8 storage, the default, the tests run the same calls with FP8 and with BF16 storage and compare their
decisions:

| Calls | Chunks | Top token differs | Events, BF16 / FP8 | Moved one chunk | Turn end moved in the same silence | Changed at a near-tie | Changed otherwise |
|---|---:|---:|---:|---:|---:|---:|---:|
| The golden calls, each in steps of its own | 1,500 | 0 | 92 / 92 | 1 | 0 | 0 | 0 |
| 32 golden calls sharing steps, starts staggered | 3,000 | 2 (0.07 %) | 184 / 184 | 1 | 0 | 0 | 0 |
| 4 calls of 1,990 chunks, two to a step | 7,960 | 11 (0.14 %) | 479 / 484 | 3 | 0 | 5 | 0 |
| Rows 2 and 3 in FP8, against BF16 in steps of their own | 10,960 | 15 (0.14 %) | 667 / 668 | 7 | 0 | 3 | 0 |

For comparison, the same 4 long calls with BF16 storage, each in steps of its own against two to a step, changed
12 of 7,960 top tokens (0.151 %), all at logit near-ties; 2 events moved one chunk and 4 changed at a near-tie (483 events in
steps of their own, 479 two to a step). That is what sharing steps does without FP8.

The tests also run the 4 long calls switching between steps of their own and two to a step, in runs of 1 to 24
chunks, so that each call's state passes back and forth between the two kinds of step, with BF16 and with FP8
storage. Against BF16 in steps of their own, 20 of 15,920 top tokens changed (0.13 %), all at logit near-ties; 9
events moved one chunk and 11 changed at a near-tie (965 events over the BF16 and the FP8 switching run together,
against 966 for the 483 in steps of their own counted once for each), none otherwise.

Every chunk whose top token differed was a logit near-tie. Over the golden calls and the long calls, 0.12 % of the
chunks' top tokens differed; in the long calls, 0.15 % of the first 500 chunks and 0.05 % of the last 500. Against
the golden events, both storages found all 92 at the same chunk or one chunk off. With the three classes, no FP8
event changed outside a near-tie, and the share of changed top tokens stays within the 0.15 % that the tests allow
(Fish's figure for its server). These results are with the attention and delta rule kernels of steps of several
calls (see [Capacity](#capacity)). With the attention kernel alone, 0.08 % of those top tokens differed. Before it, one end of turn in a long call came three chunks (0.96 s) earlier with FP8: with
BF16 storage the silence timer ended that turn, and three chunks before, the model's end score was 0.0135 below its
threshold; with FP8 it was 0.0001 above it there, so the model's own end of turn ended the turn instead, a turn end
in the same silence.

FP8 has been the default since December 20, 2026. The attention kernel of steps of several calls reads the e4m3 blocks in
place and converts them to BF16 as it goes, and an FP8 step takes about as long as a BF16 one: in the churn soak
with 53 calls on an RTX 5090, 18.7 ms on average against 18.3 ms (2 % longer), with 99th percentiles of 45.6 and
43.4 ms. FP8 holds 98 calls on that card, where BF16 holds 53, and the GPU serves them at a 99th percentile of 43
ms (see [Calls a card serves](#calls-a-card-serves)). It holds twice the context in the same memory, which also
helps on a card that is short of memory. `--kv-cache-dtype bf16` keeps the reference's storage, with which a call
in steps of its own decides every chunk as the reference does, bit for bit.

See also: [Romanian speech recognition](speech.md), which streams audio over a WebSocket the same way.
