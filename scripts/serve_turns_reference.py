#!/usr/bin/env python3
"""Golden data for the native turn-detection server (Fish Audio Realtime1-Mini-ATD).

This script imports the model's released Python reference (streaming_engine.py and friends)
from --model-dir and runs it. Run it ONLY inside a container without network, for example:

  docker run --rm --network none --gpus device=0 --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v MODEL_DIR:/atd:ro -v SCRIPTS:/dump:ro -v INPUTS:/in:ro -v OUT:/out \
    --entrypoint python3 IMAGE /dump/serve_turns_reference.py --model-dir /atd --in /in --out /out

IMAGE needs torch, transformers, soundfile and safetensors (torchaudio is optional: without it the
model's mel front end uses its own filterbank). The script refuses to run outside a container, with
a network interface other than loopback, or with fla, causal_conv1d or flash_attn installed (they
replace the torch code paths the engine follows). The serving engine never
imports or runs this code; the engine's tests only read what it writes.

Inputs: the model's examples/ WAVs, and FLEURS dev clips read from --in/fleurs_ro/dev.tar.gz and
--in/fleurs_en/dev.tar.gz (16 kHz WAV members dev/<id>.wav).

What it writes (under --out):
  manifest.json                      versions, kernels in use, inputs, fixture checks, timings
  static.safetensors                 mel filterbank, Hann window, encoder RoPE table, LM inv_freq, token ids
  inputs/<input>.s16                 the PCM16 fed to every call built from FLEURS (raw little endian)
  <pass>/<input>__<chain>/rows.jsonl one row per session chunk (the model's quickstart columns + event, at)
  <pass>/<input>__released/tensors.safetensors
                                     per engine chunk: mel window, LM input embeddings, 4 encoder rows,
                                     last-position final-norm hidden, 8 turn logits, input ids;
                                     for selected chunks: encoder stages and all 32 LM layer outputs
  <pass>/<input>__released/state_ec<NNNN>.safetensors
                                     KV + GDN state after one engine chunk (single-step LM test)

Passes: "default" = whatever attention backend the encoder picks in this image;
        "sdpa"    = FISH_ATD_FORCE_SDPA=1 (encoder attention through torch SDPA, as the engine).
Chains: "released" = the model's decode_defaults (eager threshold 0.6, the model's own end);
        "wrapper"  = eager threshold --eager (0.8) and "end needs a pending eager" (end=eager).

Then, with the engine built:
  SUROGATE_TURNS_GOLDEN=OUT test_turns_decode_chain
  SUROGATE_TURNS_GOLDEN=OUT SUROGATE_TURNS_MODEL=MODEL_DIR test_turns_mel
  SUROGATE_TURNS_GOLDEN=OUT SUROGATE_TURNS_MODEL=MODEL_DIR SUROGATE_TURNS_DEVICE=0 test_turns_model
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import platform
import sys
import tarfile
import time
import traceback
from pathlib import Path

import numpy as np

RATE = 16000
CHUNK_SAMPLES = 5120
OVERHANG = 240

# FLEURS dev clips (16 kHz float32 WAV inside dev.tar.gz as dev/<name>). All ro_ro dev speakers are male.
RO_A = "10015838705897580692.wav"  # 6.2 s
RO_B = "10079749733289859357.wav"  # 8.4 s
RO_C = "10096581817385879300.wav"  # 9.5 s
EN_F = "10312254140358477897.wav"  # 9.5 s, female

ENC_LAYERS = (0, 15, 31)


def refuse_unless_isolated() -> None:
    nets = set(os.listdir("/sys/class/net")) if os.path.isdir("/sys/class/net") else set()
    if not nets <= {"lo"} or not os.path.exists("/.dockerenv"):
        sys.exit(f"refusing to run: needs a `docker run --network none` container (interfaces: {sorted(nets)})")


def pcm16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, np.float64) * 32768.0), -32768, 32767).astype(np.int16)


def as_float(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) / np.float32(32768.0)).astype(np.float32)


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def fleurs_clip(tar_path: Path, name: str) -> np.ndarray:
    import soundfile as sf

    with tarfile.open(tar_path) as t:
        member = t.getmember(f"dev/{name}")
        data = t.extractfile(member).read()
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if sr != RATE:
        raise ValueError(f"{name}: {sr} Hz, expected {RATE}")
    return pcm16(x.mean(axis=1))


def zeros(seconds: float) -> np.ndarray:
    return np.zeros(int(round(seconds * RATE)), np.int16)


def n_session_chunks(n_samples: int) -> int:
    return max(0, (n_samples - OVERHANG) // CHUNK_SAMPLES)


class Capture:
    """Collects tensors per engine chunk while `active`; `sel` chunks also keep the heavy stages."""

    def __init__(self) -> None:
        self.active = False
        self.ec = -1
        self.sel: set[int] = set()
        self.snap: set[int] = set()
        self.all: dict[str, dict[int, object]] = {}
        self.some: dict[str, object] = {}
        self.meta: dict[int, dict] = {}
        self.states: dict[int, dict] = {}
        self.layout: dict[str, str] = {}

    def start(self, sel: set[int], snap: set[int]) -> None:
        self.__init__()
        self.active, self.sel, self.snap = True, set(sel), set(snap)

    def put_all(self, name: str, t) -> None:
        if self.active:
            self.all.setdefault(name, {})[self.ec] = t.detach().to("cpu").clone().contiguous()

    def put_sel(self, name: str, t) -> None:
        if self.active and self.ec in self.sel:
            self.some[f"{name}/ec{self.ec:04d}"] = t.detach().to("cpu").clone().contiguous()


CAP = Capture()


def cache_tensors(cache, layer_types) -> tuple[dict, dict]:
    """KV and GDN state of a transformers DynamicCache, whatever the installed version calls them."""
    import torch

    out, layout = {}, {}
    layers = getattr(cache, "layers", None)
    if layers is None:
        return out, {"error": f"cache {type(cache).__name__} has no .layers"}
    for i, layer in enumerate(layers):
        kind = layer_types[i]
        names = (("conv_states", "conv"), ("recurrent_states", "rec"), ("conv_state", "conv"),
                 ("recurrent_state", "rec")) if kind == "linear_attention" else (("keys", "k"), ("values", "v"))
        for attr, short in names:
            v = getattr(layer, attr, None)
            if isinstance(v, (list, tuple)):
                v = v[0] if v else None
            elif isinstance(v, dict):  # transformers 5.19: {state index: tensor}
                v = v.get(0)
            if torch.is_tensor(v) and f"layer{i:02d}/{short}" not in out:
                out[f"layer{i:02d}/{short}"] = v.detach().to("cpu").clone().contiguous()
                layout[f"{type(layer).__name__}.{attr}"] = str(v.dtype)
    return out, layout


def install_capture(mods: dict, model) -> None:
    """Wrap Fish's chunk forward and mel window; hook encoder and LM modules of the loaded model."""
    import torch

    se, am = mods["streaming_engine"], mods["audio_mel"]
    orig_fwd = se.AtdStreamingEngine._forward_one_chunk
    orig_hw = am.StreamingLogMel.history_window

    def fwd(self, pcm_new, playing):
        ec = self._engine_chunk
        state = self._state_ids[se.STATE_PLAYING if playing else se.STATE_IDLE]
        ids = [int(self._next_token), *[int(i) for i in self._body_ids], int(state)]
        pos0 = int(self._cache.get_seq_length())
        CAP.ec = ec
        out = orig_fwd(self, pcm_new, playing)
        raw, full, logits, probs, _ms = out
        if CAP.active:
            CAP.all.setdefault("ids", {})[ec] = torch.tensor(ids, dtype=torch.int64)
            CAP.all.setdefault("turn_logits", {})[ec] = torch.tensor(logits, dtype=torch.float32)
            CAP.meta[ec] = {"ec": ec, "pos0": pos0, "ctx_start_chunk": int(self._ctx_start_chunk),
                            "playing": bool(playing), "raw": raw, "full_vocab_token": full, "probs": list(probs)}
            if ec in CAP.snap:
                tensors, layout = cache_tensors(self._cache, self.model.config.text_config.layer_types)
                CAP.states[ec] = tensors
                CAP.layout.update(layout)
        return out

    def hw(self, chunk, frames=300, start_frame=0):
        w = orig_hw(self, chunk, frames, start_frame)
        if w is not None:
            CAP.put_all("mel", w.float())
        return w

    se.AtdStreamingEngine._forward_one_chunk = fwd
    am.StreamingLogMel.history_window = hw

    enc = model.audio_encoder
    lm = model.model.language_model
    lo, hi = 35, 39  # turn_detection.chunk_encoder_frames, checked against the engine in main()
    enc.conv2d3.register_forward_hook(lambda m, i, o: CAP.put_sel("enc_conv3_pre_gelu", o))
    enc.conv_out.register_forward_hook(lambda m, i, o: CAP.put_sel("enc_conv_out", o))
    for li in ENC_LAYERS:
        enc.layers[li].register_forward_hook(lambda m, i, o, li=li: CAP.put_sel(f"enc_layer{li:02d}", o))
    enc.ln_post.register_forward_hook(lambda m, i, o: CAP.put_sel("enc_ln_post", o))

    def enc_out(m, i, o):
        CAP.put_all("enc_sel", o[lo:hi])
        CAP.put_sel("enc_out", o)

    enc.proj2.register_forward_hook(enc_out)

    def lm_in(m, args, kwargs):
        emb = kwargs.get("inputs_embeds")
        if emb is not None:
            CAP.put_all("lm_in", emb[0])

    lm.register_forward_pre_hook(lm_in, with_kwargs=True)
    for li, layer in enumerate(lm.layers):
        layer.register_forward_hook(
            lambda m, i, o, li=li: CAP.put_sel(f"lm_layer{li:02d}", (o[0] if isinstance(o, tuple) else o)[0]))

    def lm_norm(m, i, o):
        CAP.put_all("lm_norm_last", o[0, -1])
        CAP.put_sel("lm_norm", o[0])

    lm.norm.register_forward_hook(lm_norm)


def versions(torch, transformers) -> dict:
    found = {n: importlib.util.find_spec(n) is not None
             for n in ("fla", "causal_conv1d", "flash_attn", "flash_attn_interface", "kernels", "torchaudio",
                       "soundfile", "safetensors")}
    info = {
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "transformers": transformers.__version__, "packages_present": found,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }
    try:
        q = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        info["qwen3_5_gdn_functions"] = {
            n: f"{getattr(getattr(q, n, None), '__module__', None)}.{getattr(getattr(q, n, None), '__qualname__', None)}"
            for n in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                      "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
            if hasattr(q, n)}
    except Exception as e:  # noqa: BLE001
        info["qwen3_5_gdn_functions"] = f"unavailable: {e!r}"
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", default="/atd")
    ap.add_argument("--in", dest="inp", default="/in", help="holds fleurs_ro/dev.tar.gz and fleurs_en/dev.tar.gz")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--passes", default="default,sdpa")
    ap.add_argument("--only", default="", help="comma list of input names (default: all)")
    ap.add_argument("--eager", type=float, default=0.8, help="eager theta of the wrapper chain")
    args = ap.parse_args()
    refuse_unless_isolated()

    model_dir, out = Path(args.model_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(model_dir))
    import torch
    import transformers
    from safetensors.torch import save_file

    mods = {n: importlib.import_module(n) for n in ("streaming_engine", "audio_mel", "decode_chain", "quickstart")}
    se, am, dc, qs = mods["streaming_engine"], mods["audio_mel"], mods["decode_chain"], mods["quickstart"]

    class EagerFirst(dc.TurnStateMachine):  # end=eager: a raw end without a pending eager is not trusted
        def step(self, token):
            return super().step(dc.BG_SILENT if token == dc.EV_TURN_END and not self.pending else token)

    events = {dc.EV_TAKEN: "taken", dc.EV_BACKCHANNEL: "backchannel", dc.EV_EAGER: "eager",
              dc.EV_RESUMED: "resumed", dc.EV_TURN_END: "end"}

    # The engine follows the reference's torch code paths; these packages replace them (the GDN
    # kernels, the causal convolution, flash attention), and golden data made with them is not
    # comparable op for op.
    kernel_packages = [n for n in ("fla", "causal_conv1d", "flash_attn", "flash_attn_interface")
                       if importlib.util.find_spec(n) is not None]
    if kernel_packages:
        raise SystemExit(f"refusing to run: the image has {', '.join(kernel_packages)}; use an image without them")

    t0 = time.perf_counter()
    base = se.AtdStreamingEngine(str(model_dir), device="cuda", preroll_chunks=4)
    load_s = round(time.perf_counter() - t0, 1)
    if base.enc_frame_slice != (35, 39) or base.enc_frames != 300:
        raise SystemExit(f"unexpected encoder geometry {base.enc_frames} {base.enc_frame_slice}")
    install_capture(mods, base.model)
    base.warmup()
    enc_mod = sys.modules[type(base.model.audio_encoder).__module__]

    manifest = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model_load_s": load_s,
        "versions": versions(torch, transformers), "numerics": base.numerics,
        "engine_info": base.info(), "decode_defaults": dict(base.model.config.turn_detection.get("decode_defaults", {}))
        if isinstance(getattr(base.model.config, "turn_detection", None), dict) else None,
        "inputs": {}, "runs": [], "fixtures": [], "errors": [], "wrapper_eager_theta": args.eager,
    }

    # Static tables for front-end unit tests.
    mel_t = am.LogMelSpectrogram(base.calibration)
    static = {
        "mel_fb": mel_t.fb.float().contiguous(), "hann_window": mel_t.window.float().contiguous(),
        "enc_freqs_cis_39": base.model.audio_encoder.freqs_cis[:39].to("cpu").contiguous(),
        "lm_inv_freq": base.model.model.language_model.rotary_emb.inv_freq.float().to("cpu").contiguous(),
        "turn_ids": torch.tensor(base.turn_ids_list, dtype=torch.int64),
        "body_ids": torch.tensor(base._body_ids, dtype=torch.int64),
        "state_ids": torch.tensor([base._state_ids[se.STATE_IDLE], base._state_ids[se.STATE_PLAYING]], dtype=torch.int64),
        "turn_slot_id": torch.tensor([base._turn_slot_id], dtype=torch.int64),
    }
    save_file(static, str(out / "static.safetensors"))

    # Inputs: (name, float PCM fed to Fish, int16 PCM for the engine, playing per session chunk, settings).
    inputs = []
    ex = model_dir / "examples"
    for name, wav, fixture, preroll, soft, hard in (
        ("fish_preroll4", "sample_speech.wav", "reference_chunks_preroll4.jsonl", 4, None, None),
        ("fish_preroll0", "sample_speech.wav", "reference_chunks_preroll0.jsonl", 0, None, None),
        ("fish_multiturn", "sample_multiturn.wav", "reference_chunks_multiturn_reset.jsonl", 4, 40, 50),
    ):
        f32 = qs.load_wav_16k(ex / wav)
        q = pcm16(f32)
        rows = [json.loads(line) for line in (ex / fixture).read_text().splitlines() if line.strip()]
        playing = [r["state"] == se.STATE_PLAYING for r in rows]
        inputs.append(dict(name=name, f32=f32, q=q, pcm16_exact=bool(np.array_equal(as_float(q), f32)),
                           playing=playing, preroll=preroll, soft=soft, hard=hard, fixture=ex / fixture,
                           chains=("released", "wrapper") if name == "fish_multiturn" else ("released",),
                           source=f"examples/{wav}"))

    ro_tar, en_tar = Path(args.inp) / "fleurs_ro" / "dev.tar.gz", Path(args.inp) / "fleurs_en" / "dev.tar.gz"
    a, b, c = (fleurs_clip(ro_tar, n) for n in (RO_A, RO_B, RO_C))
    parts = [zeros(1.0), a, zeros(0.6), b, zeros(3.0), c, zeros(3.0)]
    edges = np.cumsum([0] + [len(p) for p in parts]) / RATE
    ro = np.concatenate(parts)
    speech = [[round(edges[i], 3), round(edges[i + 1], 3)] for i in (1, 3, 5)]
    spans = [(0.0, 2.0), (edges[4] + 1.0, edges[5] + 1.2)]  # assistant heard; caller barges in twice
    n_ro = n_session_chunks(len(ro))
    en = np.concatenate([zeros(0.5), fleurs_clip(en_tar, EN_F), zeros(3.0)])
    rng = np.random.default_rng(20261218)
    noise = pcm16(rng.normal(0.0, 10 ** (-50 / 20), 30 * RATE))
    for name, q, playing, soft, hard, src in (
        ("ro_call", ro, [False] * n_ro, None, None, f"fleurs ro_ro dev {RO_A},{RO_B},{RO_C}; speech {speech}"),
        ("ro_call_playing", ro, [qs.is_in_reply(k, spans) for k in range(n_ro)], None, None,
         f"as ro_call; assistant spans {[[round(x, 3) for x in s] for s in spans]}"),
        ("ro_call_resets", ro, [False] * n_ro, 20, 30, "as ro_call; soft 20 / hard 30 resets"),
        ("en_call", en, [False] * n_session_chunks(len(en)), None, None, f"fleurs en_us dev {EN_F}"),
        ("silence_60s", zeros(60.0), [False] * n_session_chunks(60 * RATE), None, None, "digital zeros"),
        ("noise_30s", noise, [False] * n_session_chunks(len(noise)), None, None, "white noise -50 dBFS, seed 20261218"),
    ):
        inputs.append(dict(name=name, f32=as_float(q), q=q, pcm16_exact=True, playing=playing, preroll=4,
                           soft=soft, hard=hard, fixture=None, chains=("released", "wrapper"), source=src))

    only = {s for s in args.only.split(",") if s}
    inputs = [i for i in inputs if not only or i["name"] in only]
    (out / "inputs").mkdir(exist_ok=True)
    for i in inputs:
        if not i["source"].startswith("examples/"):
            (out / "inputs" / f"{i['name']}.s16").write_bytes(i["q"].astype("<i2").tobytes())
    for i in inputs:
        manifest["inputs"][i["name"]] = {
            "source": i["source"], "samples": int(len(i["q"])), "pcm16_sha256": sha256(i["q"]),
            "pcm16_exact": i["pcm16_exact"], "session_chunks": n_session_chunks(len(i["q"])),
            "preroll_chunks": i["preroll"], "soft_reset_chunks": i["soft"], "hard_reset_chunks": i["hard"],
            "playing_chunks": [k for k, p in enumerate(i["playing"]) if p], "chains": list(i["chains"])}

    def make(i: dict, chain: str):
        e = copy.copy(base)  # shares the weights; reset() gives the copy its own cache, clock and chain
        e.preroll_chunks = i["preroll"]
        e._soft_reset = base._soft_reset if i["soft"] is None else int(i["soft"])
        e._hard_reset = base._hard_reset if i["hard"] is None else int(i["hard"])
        if chain == "wrapper":
            e._agg_params = dataclasses.replace(base._agg_params, label_theta=((dc.EV_EAGER, args.eager),))
        e.reset()
        if chain == "wrapper":
            e.state_machine = EagerFirst(e._k_confirm, e._max_silent_chunks, e._confirm_extra_chunks)
        return e

    def run(i: dict, chain: str, capture: bool) -> tuple[list[dict], float]:
        eng = make(i, chain)
        pcm, n = i["f32"], n_session_chunks(len(i["f32"]))
        if len(i["playing"]) < n:
            raise ValueError(f"{i['name']}: playing has {len(i['playing'])} entries for {n} chunks")
        p = i["preroll"]
        sel = {0, p, p + 5, p + 8, p + 9, p + 12, p + 25, p + n - 1} if capture else set()
        snap = {p + 8} if capture and i["name"] == "ro_call" else set()
        if capture:
            CAP.start(sel, snap)
        rows, fed, t = [], 0, time.perf_counter()
        try:
            for k in range(n):
                need = am.chunk_available_at_samples(k)
                res = eng.step(pcm[fed:need], playing=bool(i["playing"][k]))
                fed = need
                rows.append({
                    "chunk": res.chunk, "engine_chunk": res.engine_chunk, "ctx_chunk": res.ctx_chunk,
                    "t_end_s": res.t_end_s, "state": res.state, "raw": res.raw_token,
                    "aggregated": res.aggregated_token, "decoded": res.decoded_token,
                    "aggregator_rule": res.aggregator_rule, "state_machine_rule": res.state_machine_rule,
                    "reset_reason": res.reset_due.reason if res.reset_due is not None else None,
                    "probs": dict(zip(eng.turn_names, res.probs)),
                    "logits": dict(zip(eng.turn_names, [round(v, 5) for v in res.logits])),
                    "step_ms": res.step_ms, "full_vocab_token": res.full_vocab_token,
                    "event": events.get(res.decoded_token), "at": round(fed / RATE, 3),
                    "preroll_tokens": list(eng.preroll_tokens) if k == 0 else None,
                })
        finally:
            CAP.active = False
        return rows, round(time.perf_counter() - t, 2)

    def save_capture(d: Path) -> None:
        stacked = {}
        for name, per in CAP.all.items():
            ecs = sorted(per)
            if ecs != list(range(len(ecs))):
                raise RuntimeError(f"{name}: engine chunks not contiguous: {ecs[:5]}...")
            stacked[name] = torch.stack([per[e] for e in ecs]).contiguous()
        stacked.update(CAP.some)
        save_file(stacked, str(d / "tensors.safetensors"))
        (d / "chunks.json").write_text(json.dumps([CAP.meta[e] for e in sorted(CAP.meta)]) + "\n")
        for ec, tensors in CAP.states.items():
            if tensors:
                save_file(tensors, str(d / f"state_ec{ec:04d}.safetensors"))

    for pass_name in [s for s in args.passes.split(",") if s]:
        if pass_name == "sdpa":
            os.environ["FISH_ATD_FORCE_SDPA"] = "1"
        elif pass_name == "default":
            os.environ.pop("FISH_ATD_FORCE_SDPA", None)
        else:
            raise SystemExit(f"unknown pass {pass_name!r}")
        backend = enc_mod.active_audio_attention_backend(is_cuda=True)
        for i in inputs:
            released_logits = None
            for chain in i["chains"]:
                d = out / pass_name / f"{i['name']}__{chain}"
                d.mkdir(parents=True, exist_ok=True)
                try:
                    rows, wall = run(i, chain, capture=chain == "released")
                    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                    ev = [{"type": r["event"], "at": r["at"], "chunk": r["chunk"]} for r in rows if r["event"]]
                    (d / "events.json").write_text(json.dumps(ev) + "\n")
                    logits = [list(r["logits"].values()) for r in rows]
                    entry = {"pass": pass_name, "encoder_attention": backend, "input": i["name"], "chain": chain,
                             "chunks": len(rows), "wall_s": wall, "events": ev,
                             "resets": [[r["chunk"], r["reset_reason"]] for r in rows if r["reset_reason"]]}
                    if chain == "released":
                        save_capture(d)
                        released_logits = logits
                        entry["cache_layout"] = dict(CAP.layout)
                    elif released_logits is not None:
                        entry["logits_equal_released"] = logits == released_logits
                    if i["fixture"] is not None and chain == "released":
                        for tol_name, pt, lt in (("default", qs.DEFAULT_PROB_TOL, qs.DEFAULT_LOGIT_TOL),
                                                 ("strict", qs.STRICT_PROB_TOL, qs.STRICT_LOGIT_TOL)):
                            ok, summary = qs.verify_against_fixture(rows, i["fixture"], prob_tol=pt, logit_tol=lt)
                            manifest["fixtures"].append({"pass": pass_name, "input": i["name"], "tolerance": tol_name,
                                                         "ok": ok, "summary": summary})
                    if pass_name == "default" and i["name"] == "fish_preroll4" and chain == "released":
                        again, _ = run(i, chain, capture=False)
                        entry["rerun_logits_identical"] = [list(r["logits"].values()) for r in again] == logits
                    manifest["runs"].append(entry)
                    print(json.dumps({k: entry[k] for k in ("pass", "input", "chain", "chunks", "wall_s")}
                                     | {"events": len(ev)}), flush=True)
                except Exception as e:  # noqa: BLE001  keep going; the manifest says what failed
                    manifest["errors"].append({"pass": pass_name, "input": i["name"], "chain": chain,
                                               "error": repr(e), "trace": traceback.format_exc()[-4000:]})
                    print(f"ERROR {pass_name} {i['name']} {chain}: {e!r}", flush=True)

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    bad = [f for f in manifest["fixtures"] if f["tolerance"] == "default" and not f["ok"]]
    print(json.dumps({"fixture_checks": len(manifest["fixtures"]), "default_tolerance_failures": len(bad),
                      "errors": len(manifest["errors"])}), flush=True)
    return 1 if manifest["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
