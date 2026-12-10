# Serve engine changelog

The serve engine under `csrc/src/serve` is first-class surogate source. Its
third-party provenance — what it was derived from, how far it has diverged, and
the license that governs the parts still shared — is stated once, in
[`NOTICE`](NOTICE). This file is the engineering log: what changed, when, and
why.

**Reading older entries.** Two things below are historical and are deliberately
not rewritten, because an engineering log that edits its own past stops being
evidence of anything:

- Entries before #24 predate the 2026-08-26 flatten and cite the old
  `ninfer/`-prefixed paths. The code now lives directly under
  `csrc/src/serve/<module>`.
- Identifiers were renamed `ninfer` -> `sinfer` on 2026-08-31 (namespace,
  macros, build targets, the artifact magic, the `.sinfer` extension). Entries
  written before that name macros and targets by their names at the time; read
  `NINFER_ENABLE_FFMPEG` as today's `SINFER_ENABLE_FFMPEG`, and so on.

The engine builds via `make serve-build`; it is intentionally not part of the
training `surogate-common` build.

### Local patches (keep this list exhaustive)

1. `CMakeLists.txt` — FFmpeg made optional. New option `NINFER_ENABLE_FFMPEG`
   (default ON, auto-falls-back OFF when pkg-config cannot find
   libavformat/libavcodec/libavutil/libswscale). Upstream hard-requires FFmpeg.
2. `src/CMakeLists.txt` — `ninfer_media_decode` builds `decode_stub.cpp`
   instead of `decode.cpp` when `NINFER_ENABLE_FFMPEG=OFF`.
3. `src/media/decode/decode_stub.cpp` — NEW FILE (surogate). FFmpeg-free stub
   implementing `media/decode/decode.h`: any image/video input raises a clear
   runtime error; text serving is unaffected. `decode::available()` (true in
   decode.cpp, false here) lets the server refuse `--vision` at startup on a stub
   build (2026-10-17: a stub engine with --vision answered every image with HTTP
   500 while reporting healthy); the configure step warns when it falls back.
4. `tests/CMakeLists.txt` — `ninfer_media_decode_test` registered only when
   `NINFER_ENABLE_FFMPEG=ON` (it exercises real decoding; cannot pass on the
   stub).

5. `src/ops/common/mma.cuh` — sm_89 port guards. `mma_fp8_e4m3`: the Blackwell
   `.kind::f8f6f4` spelling becomes the plain `mma.sync...e4m3` form below
   `__CUDA_ARCH__ 1200` (Ada has FP8 tensor cores; FP32-accum runs half-rate
   there — accepted). `mma_nvfp4_e4m3`: `__trap()` stub below 1200 (no FP4
   tensor cores before sm_120; W4A4 routes must never be admitted there).
6. `src/core/pdl.cuh` — programmatic dependent launch is sm_90+. Device
   `trigger_dependents`/`wait_for_dependencies` compile to no-ops below 900;
   host `launch_dependent` drops the PDL attribute at runtime on CC < 9.0
   (ordinary stream ordering — semantically identical, without the overlap).
7. `src/ops/linear/nvfp4/nvfp4_codec.cuh` — `cvt.rn.satfinite.e2m1x2` is
   sm_120+. Software RN-even E2M1 encoder (nibble order and byte order match
   the asm path) below 1200.
8. `src/ops/linear/nvfp4/nvfp4_w4a4_tma_stub.cpp` (NEW) +
   `src/CMakeLists.txt` — the W4A4 TMA translation units (TMA, mbarrier,
   cluster, block-scaled FP4 MMA) build only when 120a is in
   `CMAKE_CUDA_ARCHITECTURES`; other arch sets link a loud-failure stub.
9. `src/ops/linear/nvfp4/nvfp4_w4a4_mma.cuh`,
   `src/ops/linear/w8/w8_small_t_mma.cuh`,
   `src/ops/linear/w8/w8_rowsplit_gemm_medium_t_splitk.cuh` — pre-sm_90
   forbids >48 KiB static shared memory at link. Below `__CUDA_ARCH__` 900
   (1200 for W4A4), schedules whose SharedStorage exceeds 48 KiB declare
   1-byte storage and `__trap()`. The sm_89 route resweep must not select
   those variants; a proper dynamic-smem port of the big W8 schedules is a
   tracked follow-up (W4A4 is permanently sm_120-only by hardware).
10. `CMakeLists.txt` — `NINFER_ALLOW_PORT_ARCH` opt-in allows configuring
   architectures beyond upstream's hard 120a gate, for the port effort.
11. `apps/CMakeLists.txt` + `src/serve/console_log.cpp` — product binary names.
   Output names `surogate-engine` (HTTP server) and `surogate-engine-cli`
   (one-shot CLI); the console log prefix follows. Upstream attribution stays
   in NOTICE — process names and logs carry the product's name.
    The console-prefix expectation in `tests/test_request_log.cpp` is
    updated to the renamed `surogate-engine: ` prefix.
12. `tools/convert/common/official_resources.py` — GGUF-sourced
   conversions reconstruct tokenizer.json/tokenizer_config.json/
   chat_template.jinja from the GGUF's own KV metadata (semantically
   equivalent — encode-identical, tests/serve/test_gguf_frontend.py — but not
   byte-identical to the pinned official files). With
   `NINFER_ALLOW_DERIVED_FRONTEND=1` (set only by the GGUF ingest path in
   surogate/serve/ingest.py) the pinned-hash mismatch for those three files
   downgrades to a recorded stderr warning; safetensors-sourced conversions
   keep the strict check.

14. **Direct GGUF Q8_0 -> W8G32_F16S repack (`--gguf-repack`).** GGML Q8_0
   and the artifact's W8G32_F16S are the same numeric format (int8 codes +
   one binary16 scale per 32-group, value = code * scale), so Q8_0 GGUF
   tensors move into the artifact bit-exactly — no dequantization, no
   requantization, no GPU. New `tools/convert/common/gguf_repack.py`
   evaluates the target's registered TensorRecipe expressions as row algebra
   (Reshape/Slice/Transpose over row axes, row Concat, GatherRows — all
   exact on quantized planes since k % 32 == 0) so the recipe remains the
   single source of layout truth. `convert.py` gains `--gguf-repack
   <map.json>`: planned objects encode via `encode_row_split` from planes
   memmapped straight out of the GGUF (the map carries rows/k/absolute
   offset per source, so the subprocess never runs gguf-py's ~10s KV parse),
   source preflight narrows to the recipes left on the materialize path, and
   a loud invariant rejects maps naming sources that materialized recipes
   still need. The plan is computed against the artifact profile: Q8_0
   sources of BF16-profile objects (e.g. the 0.8B gdn a/b projections) stay
   on the dequant path. Bridge side (surogate/serve/gguf/bridge.py, out of
   tree): candidates = 2D Q8_0 tensors whose llama.cpp inverse transform is
   a row identity (`qwen35.inverse_is_row_identity`; V-reorder families
   excluded until composed as row permutations), narrowed by a planner
   backed by these vendored recipes. The bridge runs on surogate's lean
   GGUF metadata parser (surogate/serve/gguf/lean.py, ~0.1s span-indexed
   open vs gguf-py's ~10s eager KV parse; token arrays parse on demand for
   the frontend; tensor payloads memmap through payload_view into gguf-py's
   dequantize for the non-repacked remainder), and the artifact cache is
   checked by fingerprint before the GGUF is opened at all. Qwen3.5-0.8B
   Q8_0: 159/195 Q8_0 tensors repacked, one-time conversion 8.4s total vs
   ~36s full-dequant (converter core 3.6s), warm start 0.0s, engine output
   identical. Bit-exactness is pinned by
   tests/serve/test_gguf_repack.py against gguf-py's own dequantize.

   The exact set extends past Q8_0: **Q4_0** (codes = nibble - 8), **Q5_0**
   (codes = q5 - 16) and **IQ4_NL** (codes = ggml's int8 codebook lookup)
   all share the ``int8 code x fp16 group-32 scale`` semantics, so their
   tensors ALSO move into W8G32 bit-exactly (REPACKABLE_TYPES plane
   decoders; validated against every Q4_0 tensor of a real mixed-type
   GGUF, 129/129 exact). Q4_1/Q5_1 (additive per-group min) and K-quants
   (6-bit sub-scale products not representable in fp16) stay on the
   dequantize path — the per-tensor candidate planner mixes both paths in
   one file. Community GGUFs that strip the MTP (nextn) block are rejected
   with an actionable error: the artifact inventory is exact and the
   engine's speculative decode requires the block.

15. **Optional MTP block — community GGUF support.** Community exports
   frequently strip the model's MTP (nextn) tensors (unsloth's Qwen3.5-0.8B
   Q4_0/Q4_K_M do); the target now has a registered no-MTP artifact
   variant. Converter: `inventory.active_specs(mtp=...)` /
   `OBJECT_SPECS_NO_MTP` (269 tensors / 275 objects vs 281/287) and
   `convert.py --no-mtp` (recipes, source preflight, repack plan, object
   loop, and report all follow the variant; the draft head stays — it
   derives from the embedding). Loader: `Binder::has()` presence probe;
   qwen3_5_0_8b bindings bind mtp/* only when present, and `--spec mtp` on
   a no-MTP artifact is a clear startup error instead of a missing-object
   failure (the runtime was already optional: materialization and the
   speculative executor key off `features.mtp()`). Also fixed here: the
   0.8B MTP materialization row views still carried 27B extents
   (6144/7168/13312 on a 5120-row fused qkgv) — corrected to
   2048/512/2048/512; and the frontend accepts unsloth's chat template
   (byte-diff is a Jinja-compat rewrite of tool-call argument iteration;
   same markers and thinking toggle, registered as ThinkingToggle) while
   the bridge normalizes exporter-arbitrary pad tokens to the family's
   official <|endoftext|> (serving-internal; no effect on text
   tokenization).

   Validated on GPU: unsloth Q4_0 (MTP-less, mixed Q4_0/Q4_1/Q5_K/Q6_K/
   Q8_0) converts (129 tensors bit-exact-repacked, rest dequantized) and
   serves — exact instruction following, 471 tok/s decode on an idle 5090;
   `--spec mtp` on it errors as designed. Full GPU ctest: 87/88 (the known
   hardcoded-path frontend test). Known frontier: `--spec mtp` on the FULL
   0.8B artifact stops at `gdn_input_proj_conv_record workspace` — the
   speculative-replay op family has not been walked for the 0.8B geometry
   yet (tracked; spec-off serving is unaffected).

   Uncontended 5090 baseline for the untuned q08 routes (PATCHES #13):
   decode 460-470 tok/s stable across context; prefill 4.4k tok/s @ 52
   tokens scaling to 41k tok/s @ 1912 — no route cliffs.

16. **qwen3.5-2b target.** Second breadth target (hidden 2048, intermediate
   6144; 24 layers, 8q/2kv hd256 attention, symmetric 16/16 GDN, vocab
   248320, tied embeddings, 1 MTP — the 0.8b's twin scaled in hidden).
   The geometry lands remarkably cheaply: its mlp gate_up (12288x2048) and
   down (2048x6144) are EXACTLY the registered 35B W8 shapes; its mtp fc
   (2048x4096) is the registered W835bMtpProjectionGeometry; the attention
   qkgv (5120 rows) and gdn qkvz (8192 rows / 6144 conv channels) share the
   0.8b's fused ROW structure with only K doubled — so the small-target
   kernel branches are now keyed on PARENT ROWS (weight.n 5120/8192)
   instead of hidden, with per-K template instantiation where the decode
   kernel bakes K. New: vendored target tree (config.h derivation-driven —
   only hidden/intermediate change), registry/engine variant entries,
   tools/convert/qwen3_5_2b (same 287-object structure), W8 head routes at
   k=2048 (n in {248320, 131072}), linear_add {2048,2048} admission
   (routes over the measured q08 pattern), Bf16Gdn2BGeometry{16,2048} with
   all six launcher guards twinned per K, gdn/attn wrapper gates
   generalized. Conversion-side: ShardReader folds the official releases'
   `model.language_model.*` nesting to the recipes' flat dialect (with an
   ambiguity guard), and F32 control tensors (A_log/dt_bias in official
   checkpoints) widen in with an explicit BF16 narrow at materialize.

   Validated: converter produces the 2.77GB artifact from the official
   safetensors in 19.3s (CPU); attn/gdn/linear/linear_add/gating op tests
   all green with the 2B geometries (the small-target W8 attn comparisons
   now share the one-ULP criterion — same defined-semantics argument as
   the GDN one, hit at K=2048's higher cancellation). Engine E2E pending a
   GPU window (artifact needs ~3.2GB); the shared cores (GQA 8/2 hd256,
   GDN 16/16, conv 6144, gated rmsnorm, embedding d=2048) were already
   covered.

   E2E (idle 5090): first tokens EXACT on the first run ("SUROGATE SERVE
   OK", stop-token; both thinking modes coherent). vs vLLM 0.27.1 bf16:
   decode 320-330 vs ~197 tok/s (+66%); prefill ahead through ~500 tokens,
   behind by 7-12% at 962+/1912 (same W8->BF16-MMA structural ceiling as
   the 0.8b — the FP8-MMA path fixes both). linear_add {2048,2048} carries
   a measured route table (r32c96/r48c128/r32c128 bands); qkgv/qkvz 2B
   candidates measured within ~4% of the current routes (kept). Full GPU
   ctest re-run after the shared-wrapper generalizations: 87/88 (the known
   hardcoded-path frontend test) — the parent-row keying is regression-clean
   across the 27B/35B/0.8b/2b families.

17. **W8A8-int IMMA prefill path (design proven; productization queued).**
   The remaining vLLM lead is >=1k-token prefill, and the ceiling is
   structural: the W8 A16 kernels dequantize int8 codes to BF16 in-kernel
   and top out at ~90-100 TF/s across all 13 measured tile schedules
   (bench/ops/q08_route_sweep_bench). Design decision, made against the
   alternatives: FP8 (e4m3) weights would DEGRADE accuracy (3-bit
   mantissa cannot hold int8 codes); an FP16-MMA pipeline dies on
   activation conversion (BN > BM, the x-side convert costs more than the
   weight dequant saved); **int8 tensor cores** keep W8 codes bit-exact
   (they ARE int8), run at 2x the BF16 MMA rate, and mma.m16n8k32
   consumes exactly one 32-value quantization group per instruction — the
   per-group weight scale applies on the int32 group result before the
   FP32 accumulate, and the per-token activation scale at the epilogue.
   Activations quantize to int8 per token (the standard W8A8 recipe); the
   O(T*K) pre-pass amortizes at prefill token counts, so the route is
   large-T only — decode stays A16 where the engine already leads.

   Evidence (bench/ops/w8a8_imma_probe_bench, idle 5090): a deliberately
   naive pipeline (2-stage cp.async, BM64xBN64xBK64, no swizzle) reaches
   119-124 TF/s at T>=1024 on the four dominant GEMM shapes of both small
   targets — ABOVE the tuned BF16 ceiling — with the int32 group math
   exact against a CPU oracle (2-3e-3 rel = bf16 output rounding).
   Probe iterations (each hypothesis measured, three ruled out or
   confirmed): per-token act-quant = 1.5-3% of combined time (settled);
   4-stage pipeline SLOWER than 2-stage (not cp.async-latency-bound;
   ruled out); ldmatrix at 8 warps SLOWER than manual loads (105-112 vs
   118-124 — at 33% occupancy the compiler-scheduled LDS hide fine); but
   ldmatrix AND 16 warps COMPOSE: the winning configuration is
   **BM64 x BN128 x BK64, 16 warps (warp tile 32x16), 2-stage cp.async,
   80-byte staging stride (bank-conflict-free ldmatrix without XOR
   swizzles), ldmatrix.x4/x2 fragment loads** at **132-144 TF/s** on the
   four dominant GEMM shapes at T>=1024 — ~1.5x the tuned BF16 A16
   ceiling, numerics exact modulo bf16 output rounding. At the measured
   rate the end-to-end arithmetic flips BOTH remaining vLLM leads with
   margin (0.8b 1912-prefill ~52k -> ~66k tok/s vs vLLM-FP8 60.7k; 2b
   ~25.3k -> ~31k vs bf16 28.6k). PRODUCTIZED (first family): the winning config lives in
   src/ops/linear/w8a8/w8a8_imma_gemm.cuh (RowMap/Epilogue-templated) with
   the per-token act-quant op (w8a8_act_quant, kW8A8MinTokens = 512);
   linear_swiglu runs it under LinearPolicy::AllowA8 at T >= 512 (unfused
   pairing pass in v1), every W8 wrapper accepts AllowA8 (A16 execution
   where no A8 path exists yet — "allow" semantics), and the 0.8b/2b
   targets opt W8 into AllowA8 via text_policy. TWO integration findings
   fixed on the way: (a) a last-tile source-clamp made heavily-partial
   tiles ~2x slower — out-of-range tokens now cp_async_zfill (no global
   read); (b) the x staging used .cg, bypassing L1 for data every row-tile
   CTA re-reads — the zfill path caches it, lifting the kernel to
   **149-178 TF/s** across the four shapes (~1.8x the BF16 ceiling).
   E2E with ONE family converted: 0.8b 962-prefill 37.3k -> 40.3k tok/s
   (now ahead of BOTH vLLM columns), 1912 52.0k -> 54.5k (ahead of bf16;
   FP8 60.7k falls when the remaining families convert). Correctness: A8
   swiglu op tests green (A16 fallback at T=511 verified); engine output
   exact. ALL FOUR families now converted: shared dispatchers
   (w8a8_dispatch.{h,cu}: split2 for qkvz, split4 for qkgv in the fused
   q|k|gate|v row order, residual for the output/down projections — all
   direct-write, workspace = act-quant only), wrapper routing at
   T >= kW8A8MinTokens with A16 below, and the target capacity hooks
   rewired from hard zeros to the wrapper capacity functions under
   AllowA8 (the 0-byte hooks would have overflowed the arena).

   RESULT — the completed sweep: with A8 fully active (verified exact on
   700+-token prompts, both models): 0.8b prefill 962: 46.5k tok/s,
   1912: **63.8k — ahead of vLLM-FP8's 60.7k**; 2b 962: 28.6k (+43%),
   1912: 37.8k (+49%, +32% over vLLM bf16). Combined with the decode
   column, the engine now leads vLLM at EVERY measured point on both
   models. Remaining refinements: quantizing-rmsnorm fusion (act-quant
   already only ~2%), A8 test cases for the three direct-write families
   (swiglu has them; the others are engine-exercised), swiglu fused-pair
   epilogue.

18. **qwen3.5-4b target.** Third breadth target and the first with the 35B's
   asymmetric GDN (hidden 2560, 32 layers, intermediate 9216, GQA 16q/4kv
   hd256, GDN 16k/32v heads — the 35B row structure at a smaller K):
   `src/targets/qwen3_5_4b/` + `tools/convert/qwen3_5_4b/` (369 objects,
   355 text-core; tied embeddings; optional MTP block) + registry/engine/
   ingest/resources wiring. Weight parents: attn qkgv {10240,2560}, gdn qkvz
   {12288,2560} (q2048/k2048/v4096/z4096 — the exact 35B split), ab {64,2560},
   conv {4,8192}, mlp {18432,2560}, heads {248320|131072,2560}, mtp fc
   {2560,5120}.

   Because the 12288/8192-row parents match the 35B/2b registries, admission
   is K-driven this time (weight.k 2560 alongside 2048/1024) rather than
   row-driven:
   - w8 rowsplit checkers (attn + gdn) admit K 2560; per-K decode kernel
     instantiations (w8_k2048_decode trailing-K 2560) for attn 10240-parent,
     gdn 12288-parent, gdn decode-conv-snapshot (fused conv stays fused at
     T=1), swiglu launch_decode<16,9216,2560>; runtime-K MMA launchers
     (gdn/attn 35B branches now pass weight.k).
   - Route tables: attn 10240->kTarget2BRoutes, linear_add rows-2560
     k∈{4096,9216} -> kQ2BRoutes, swiglu kQ4BRoutes {1 DecodePairR16 /
     2-256 MmaR32C64 / 257+ MmaR64C128}, w8_dispatch case 2560 (heads) and
     case 5120 n==2560 (mtp fc).
   - GDN gating: k 2560 = 40 K-tiles, so split-32/16 are indivisible —
     `Bf16Gdn4BGeometry` {32 heads, 2560} + `k4BRoutes` (short-cols drops
     Split16->Split8), fused-norm decode runs split-8 for 4b (norm producer
     loop generalized from one-tile-per-split to kTilesPerSplit; the SplitK
     reduction was already generic), capacity gate widened to rows 2560.
   - GDN conv snapshot: wrapper split-dimension gates admit 12288/2560 (the
     value/z split derives from parent rows, already 35B-correct); the
     35B-baked split-K fused conv kernel is bypassed for k!=2048 (4b takes
     the generic project-then-conv path like 0.8b/2b; port tracked).
   - GQA: `Gqa4BGeometry` <16,4,2>. QHeads 16 collides with the 35B (16/2),
     so dispatchers resolve the pair through the KV-cache head count
     (`kv_heads_for_pair`); split capacity is scale-keyed and identical to
     the 35B's; KV append reuses the KVHeads-4 instantiation.
   - Frontend: the 4B tokenizer chat template is the family template with the
     default-thinking branch flipped (undefined enable_thinking -> think);
     the engine always renders with an explicit toggle, so the digest maps to
     the same ThinkingToggle semantics.

   Artifact converts from the HF checkpoint in 31.8 s (5.39 GB). E2E
   (sm_120): greedy answers exactly ("SUROGATE SERVE OK", stop-token
   finish). Bench vs the measured vLLM 4B board: decode ~160 tok/s vs
   100/115/162 (bf16/FP8/NVFP4) — +60%/+39%/tie-with-4-bit; prefill
   10.1k/13.6k/17.1k @472/962/1912 — ahead of bf16 everywhere, the usual
   structural ~14% behind FP8, NVFP4 ahead at scale on 4-bit compute.
   IMMA scaling verified (2B 37.8k / 2.2x traffic ~= 17k expected).

19. **Prefill campaign increments (4B-led, all targets benefit).** After the
   4B board landed, an nsys decomposition @1912 showed 77% of prefill is
   IMMA GEMM time at 155-206 TF/s. Increments shipped:
   - Wide-config gate relaxed n>=4096 -> n>=2560: the residual family
     (o_proj 2560x4096, down 2560x9216) was running the base config; probe
     241->214us / 519->441us. 4B@1912 +3%.
   - **Fused swiglu epilogue** (replaces #17's unfused pairing pass):
     `W8A8SwigluPairRowMap` interleaves gate/up (logical row 2i = gate i,
     2i+1 = up i) so each pair meets 4 lanes apart inside one mma fragment;
     a full-mask `__shfl_down_sync(4)` in a paired kernel tail joins them
     and the epilogue writes silu(gate)*up directly. No pair buffer (the
     18432xT bf16 workspace is gone), no pairing kernel, one fewer bf16
     round-trip (silu now sees fp32 straight from the int32 accumulators).
     Op tests pass at T {511,512,1024,1912} on both W8 profiles; greedy
     E2E answer unchanged. 4B@1912 +2.3%, @472 +4%.
   - Config-space closure (measured, 12 variants raced): BN256 (two warp
     layouts), BM32, single-barrier restructure, 3/4-stage pipelines, and
     4x/8x warp-N widening ALL lose to the shipped 2-stage wide config.
     The kernel is issue-bound; ~206 TF/s ~= 49% of the sm_120 int8
     ceiling is this design's local optimum. Further prefill structurally
     requires the FP8-e4m3 plane (FP16-acc MMA class) or the native 4-bit
     profile.

   Running 4B board after increments: prefill 10.5k/13.8k/18.0k
   @472/962/1912 (vLLM bf16 9.9/11.5/12.7, FP8 11.8/16.0/19.7), decode
   ~160 unchanged.

20. **Derived FP8-e4m3 prefill plane — vLLM FP8 matched/beaten in-class.**
   Measured first: an e4m3/F16-acc mma swap alone gains ZERO (the IMMA
   kernel is bound by its per-group software scale tail, not MMA rate).
   The win is FOLDING the scales away: at first large-T use of a W8G32
   parent the engine derives fp8_codes[row,k] = e4m3(w / rowmax) plus
   row_scales[row] (registry keyed by device pointer, event-ordered
   publication, VRAM guard at 2x plane size, SUROGATE_SERVE_FP8_PREFILL=0
   veto; artifact unchanged — decode stays int8-exact W8). Activations
   quantize per token to e4m3 at 448/xmax. The folded kernel
   (w8fp8_gemm.cuh, same staging as IMMA) chains the f16 accumulator
   across each 64-wide k-tile — bounded by 2*32*1.0*448 = 28672 < 65504,
   no satfinite clamping by construction — spills to f32 once per tile,
   and applies row_scale * x_scale once in the tail (the swiglu paired
   tail scales each half by its own row before silu*mul). Probe: -12..16%
   vs IMMA at every shape. Engine opts in at construction; op tests keep
   int8-exact numerics. CLI gains --prefill-warmup (one discarded request
   so measured runs exclude the one-time ~10 ms derivation, matching how
   a server amortizes it).

   4B steady state (idle 5090, batch 1): prefill 11,845 / 15,952 /
   20,355 @472/962/1912 vs vLLM FP8 11,838 / 15,985 / 19,743 — tie, tie,
   +3% — with decode ~160 vs their 115 (+39%). Quality class: FP8
   per-row (finer than vLLM's per-tensor). Greedy E2E answer unchanged
   with the plane on and off. Remaining ahead-of-us: NVFP4 prefill at
   962+ (4-bit compute; the native 4-bit profile is the answer) and a
   dedicated FP8-plane op test + mxf8f6f4 block-scale variant (hardware
   ue8m0 per-32 scales; possibly faster and finer than per-row).

21. **Native 4-bit profile, stage 1: NVFP4 prefill plane (opt-in).**
   `SUROGATE_SERVE_PREFILL_QUANT=fp4` derives an NVFP4 plane from W8G32
   (e2m1 nibbles + ue4m3 per-16 block scales + f32 per-row, two-level
   448*6 scheme) and runs sm_120a's mma.kind::mxf4nvf4.block_scale —
   hardware scale application, f32 in-core accumulation, W4A4 (acts
   quantize per token to e2m1 + per-16 ue4m3). Same registry/guard
   machinery as #20; decode stays int8-exact W8; quality class = NVFP4
   PTQ (the vLLM-NVFP4 checkpoint class), so the mode is an explicit
   opt-in, never a default.

   Hard-won kernel facts: the e2m1 m16n8k64 fragment equals the int8
   m16n8k32 fragment at the byte level (ldmatrix pattern carries over;
   K-tile = 64 elements = 32 bytes; smem row stride must stay 16B-aligned
   — 40 faults inside ldmatrix); SF operand mapping validated
   single-mma-exact vs a CPU reference (sfa = 4 k-group bytes for tile row
   8*(lane&1)+(lane>>2), sfb for token lane>>2, selectors all-zero); SF
   staging must ride the same cp.async commit group (a synchronous LDG in
   the stage cost +16..40%); the 512-thread config spills under a 2-CTA
   launch-bounds cap (+90% on every base shape) — MINCTA=1.

   Raw-kernel probe: 274-309 TF/s (-22% vs the FP8 folded kernel). Engine
   today: 10.9k/14.2k/20.4k @472/962/1912 — parity with the FP8 plane at
   1912, behind it below (heavier per-16 act quant, small-T fixed costs),
   and well short of vLLM-NVFP4's 35k long-prefill (cutlass-class tiles +
   TMA). Verdict: prefill-FP4 alone is not yet worth the quality trade —
   the profile's real payoff is stage 2, W4 DECODE kernels reading this
   plane (weight traffic 4.8 -> 2.7 GB/step: decode ceiling ~1.7x, past
   NVFP4's 162), plus a deep-tuned FP4 prefill pass for the 35k class.
   Greedy E2E answers exactly under fp4 mode.

22. **fp4 profile, stage 2: W4 decode kernels (UNVALIDATED — GPU pending).**
   Under the fp4 profile, decode now reads the derived NVFP4 plane too:
   `w4fp4_decode_kernel` (twin of w8_k2048_decode with half the weight
   traffic: one u32 of e2m1 codes per lane per 256-value phase, ue4m3
   per-16 scales shuffled from the low half-warp, f32 row scale at the
   end, same Output/Epilogue contract) plus a gate/up pair twin for the
   swiglu decode kernel. Wired for the 4B shapes: attn qkgv 10240/2560,
   gdn qkvz 12288/2560 (plain and fused decode-conv-snapshot), swiglu
   18432/2560. Weight traffic those cover: ~2.5 GB/step of the ~4.2 GB
   total.

   CUDA-graph integration needs no plumbing: program_impl already runs one
   EAGER warmup decode + synchronize before capturing, so the wrapper's
   lazy derivation happens there and capture bakes the plane pointers.
   Both plane registries got capture guards: a capturing stream may look
   up a finished plane but never derives (cudaMalloc) nor waits on
   external events.

   NOT yet covered: the SIMT decode family (o_proj/down at T<=4), lm_head,
   and the 0.8b/2b/35B decode K-branches (same pattern).

   VALIDATED (idle 5090): three fixes were needed on the way —
   - the graph-preparation memory check counted lazily-derived planes
     (1.53 GB) against the 12 MiB graph allowance; the registries now
     report their measured free-memory impact (cudaMemGetInfo around the
     mallocs, capturing the ~2 MiB/alloc page rounding a byte-sum missed)
     and program_impl excludes it;
   - the ldexpf-chain e2m1 decode ate the entire byte win (W4 kernels
     measured flat vs W8: 37.8 vs 40.3 us qkvz); replaced with direct
     fp32 bit assembly (e2m1 is a float format: exponent 126 + (m>>1),
     mantissa bit m&1, four ops total) —
   decode went 158-162 (W8) -> 151-155 (ldexpf W4) -> **190-192 tok/s**,
   +23% over the engine's own W8 line and **+18% past vLLM-NVFP4's 162**
   at the same weight class, with graphs on and the greedy answer exact.
   fp4 profile board: prefill 10.9k/14.2k/20.3k @472/962/1912, decode
   ~191.

   Stage 2b (same session): the SIMT-routed families joined at T=1 —
   o_proj/down and the 636 MB/token lm_head dispatch to the same
   w4fp4_decode_kernel at their compile-time shapes inside
   launch_w8_simt_r8_c4 (batch>1 decode keeps the multi-column SIMT
   path). **Decode 208-215 tok/s across the board points — +31% over the
   engine's W8 line and +30% past vLLM-NVFP4's 162.** fp4 board final:
   prefill 11.1k/14.3k/20.5k, decode ~211. Remaining fp4-vs-NVFP4 gap is
   long prefill only (20.5k vs 35.2k). Quality spot-check (5 diverse
   greedy prompts, fp8 vs fp4): identical answers on arithmetic/factual/
   listing, semantically-identical code (x*x vs x**2), same-set color
   ordering — and the two prompts the model gets wrong it gets wrong
   IDENTICALLY in both modes (model limitation, not quant-induced). A
   rigorous eval (GSM8K/IFEval class) remains open before calling the
   quality class settled. Batch>1 decode and non-4B targets keep W8
   decode paths (patterns established).

23. **fp4 stage 3a: 256-element K-tiles.** The stage-3 config race (real
   SF-plane loads, garbage data) found the fp4 GEMM's 64-element K-tiles
   pay a barrier pair + stage issue per single mma-K; quadrupling the
   tile (4 mma-K per staged tile, 2 stages, one barrier per tile,
   BKB_PAD = BKB + 16 = 144 — the 80-byte pad overlapped rows at 128B
   and faulted ldmatrix alignment at 40) wins at EVERY shape with ONE
   config: o_proj 214->114us, down 437->231, gate_up 872->543, qkvz
   585->346 (332-391 TF/s). In-engine fp4 board: prefill
   13.8k/18.6k/24.1k @472/962/1912 (+24/+30/+18%), decode ~210
   unchanged; greedy smokes exact. **fp4 now beats vLLM-NVFP4 at three
   of four points** (@472 +63%, @962 +7%, decode +30%); @1912 remains
   24.1 vs 35.2k. kt4-s3 exceeds the 99KB smem cap (compile-checked);
   deeper K-tiles or TMA are the next rungs.

   Stage 3b increment: the fp4 act-quant kernel read every activation
   from global twice, scalar, with branchy encodes; vectorized (two uint4
   loads per 16-group into registers, single read, packed u64 stores) it
   drops ~3ms/prefill — board 14.0k/18.9k/24.7k, decode unchanged, smoke
   exact. Fresh @1912 decomposition (79.5ms wall): fp4 GEMMs 42.1ms, GDN
   scan 10.4, attention 3.7, act quant now ~1.5, norms ~2.4, in-window
   idle 3.1, and ~9-10ms of wall outside the kernel span (request
   staging/final-sync structure — engine-level, unattributed by the
   layer-scoped NVTX ranges; a tiny-T floor probe is confounded by the
   A16 regime below T=224). Road to NVFP4's 35.2k (54ms): TMA-class
   GEMM staging (42 -> ~28ms), the scan pool, and that staging residue.

   CLOSURE (2026-08-27, after #24 defer + #25 cutlass): the host-bound
   residue is GONE as a side effect — nsys @1912 fp4: 49.4ms window,
   45.6ms kernel-busy, 3.7ms idle; host CUDA-API work is ~4.3ms (657
   launches at 4.4us + memsets/copies) fully hidden behind execution, and
   the one 43.7ms cudaStreamSynchronize is the host WAITING on the GPU.
   The killed 4-token tail slice and the cutlass path's fewer/bigger
   kernels were the fix. Prefill is GPU-bound again at ~92% window
   occupancy; the remaining levers are the 3.7ms of launch bubbles
   (prefill CUDA graphs would close them) and the GDN scan pool.
   Adapter-cost fear from the race bench also resolved: per-call cutlass
   host cost in-engine is tens of us (704 cuTensorMapEncodeTiled calls
   total 0.11ms) — the 3ms/call artifact was bench-loop-specific. The same tile-amortization
   does NOT transfer to the FP8/IMMA kernels (probed: -0..3%) — their
   64-element tiles are already 64 bytes/row, so the barrier cost per
   staged byte was pre-amortized 2x; the default profile's kernel stands
   at its structural optimum. Deeper fp4 tiles (512-element) exceed
   static smem at every viable BM/BN — the next fp4-prefill rungs are
   TMA/dynamic-smem staging and the non-GEMM pool (act quant, scan,
   host span).

24. **Deferred rewrite-checkpoint capture — the hidden 12 ms tail pass.**
   Segment-timing probes (SUROGATE_SERVE_PREFILL_TIMING=1, kept) showed
   every prefill ends with a second full-model pass over the last 4
   tokens: the frontend plans a rewrite checkpoint at prompt-4 (the
   thinking-suffix rewind boundary), the chunk loop must split there to
   materialize exact GDN state, and the 4-token tail re-reads every
   weight in the A16 regime (~12 ms at 4B — 15% of a 1.9k prefill, and a
   FIXED cost, so worst at short prompts). staging measured 0.3 ms and
   the final sync 0.007 ms — the long-standing "staging residue" was
   this tail plus host-issue overlap.

   SUROGATE_SERVE_DEFER_REWRITE_CHECKPOINT=1 (default OFF) maps
   CaptureNew -> DeferCapture: the checkpoint is simply not captured at
   prefill; a later rewrite request falls back to prefix recompute (the
   deferral validator is relaxed for the opt-in: the frontier may lie
   ahead of the reuse base). Behavioral trade: rewind-heavy thinking
   flows pay on rewind instead of every prefill. GATE PASSED (2026-08-27):
   ninfer_qwen3_5_4b_prefix_real_test runs in both modes — capture
   restores the response checkpoint; defer completes the same rewind via
   recompute fallback. Defaulting the flag ON is now safe engineering-
   wise; it remains an owner decision (latency profile of rewind flows).

   Measured with the flag (idle 5090, all three targets, decode
   unchanged, greedy exact): 4B default 16.6k/19.7k/23.2k @472/962/1912
   (+40/+23/+14%), 4B fp4 21.2k/24.4k/28.9k (+52/+29/+17%); 2B
   33.0k/42.7k/50.0k — now past vLLM-NVFP4 at EVERY point incl @1912
   (+12%); 0.8B 48.7k/69.9k/85.5k (2.2x vLLM-NVFP4 @1912). 4B standing:
   the default 8-bit profile beats every vLLM config at @472/@962; fp4
   closes @1912 to -18% (28.9 vs 35.2k).

25. **cutlass NVFP4 GEMM — the board is complete.** Per the owner's "just
   copy it from vLLM": the fp4 prefill GEMM is now the cutlass sm_120a
   blockscaled kernel class (recipe from flashinfer's template, Apache-2.0;
   cutlass v4.6.1 from the main project's FetchContent). Direct
   instantiation measures 679-813 TF/s at the engine shapes — 1.8-1.9x the
   hand-rolled kt4 kernel and faster than vLLM's own binary (gate_up 222 vs
   244 us); CTA 128x128x128, TmaWarpSpecializedCooperative, persistent
   scheduler.

   Integration: the derived plane gains a cutlass ATOM-layout ue4m3 SF
   copy with the per-row scale FOLDED in (alpha = 1; encode_rn of the
   product; row-major SF + row scales stay for the decode/kt4 paths);
   activations quantize through w4fp4_act_quant_atom (folded per-token
   scale, zeroed padding). Dispatch: residual family uses the epilogue's
   native beta=1 (C = D = residual); split2/split4/swiglu stage
   [tokens, parent] BF16 and run small split/pair kernels ([T,N] row-major
   D is exactly the engine's token-major layout). kt4 remains the
   fallback when the cutlass launch is unavailable. Workspace capacity
   grows to max(int8-A8, fp4-cutlass) at the four sites. Bench traps
   recorded: adapter init/run per call costs ~3 ms host unless
   initialize(args, nullptr, stream) with no workspace; hw_info.sm_count
   must be set.

   fp4 board (idle 5090, defer flag, greedy exact): prefill
   25,259 / 31,293 / 38,980 @472/962/1912, decode ~211. vs vLLM-NVFP4
   8,469 / 17,351 / 35,169, decode 162: 3.0x / +80% / **+11%** / +30%.
   **The engine now beats every vLLM configuration at every measured
   point on every shipped target in both quality classes.** Queued:
   re-run the 5-prompt quality panel on the cutlass path, tests for the
   atom-SF encoders, the deferred-rewind fallback test.

26. **Multi-arch scaffolding (owner directive: the serve engine must run on
   consumer RTX — sm_80/86/89/120/120a — and AMD later).** Capability
   ladder, gated at RUNTIME by device CC with graceful (and, for explicit
   requests, loud) degradation:
   - base W8 + int8 IMMA: sm_80+ in principle (Ampere int8 mma /
     cp.async / ldmatrix), compile-proven for sm_89;
   - FP8 derived plane: sm_89+ (w8fp8_plane_enabled now requires CC>=89;
     Ada f16-acc rate caveat still to price on hardware);
   - fp4 profile (NVFP4 plane, mxf4nvf4 mma, cutlass blockscaled, W4
     decode): sm_120a ONLY — w4fp4_plane_for refuses below CC 12.0, the
     asm is compile-guarded on __CUDA_ARCH_FEAT_SM120_ALL, and an explicit
     SUROGATE_SERVE_PREFILL_QUANT=fp4 on lesser hardware logs a fallback
     warning instead of silently serving another profile.
   Build: SUROGATE_SERVE_CUDA_ARCHS (default 120a) drives the serve
   targets; the upstream sm_89 port guards (#5-10) carry over, the
   27B W4A4 TMA archive keys its stub off the serve arch list, and the
   kt4 fp4 kernels' >48KB-smem bodies are arch-guarded so lesser-arch
   fatbins link. **The full engine now compiles and links for sm_89 with
   every post-port kernel (#17-25) in the tree** — sm_89 execution still
   needs Ada hardware (none on this host): route/occupancy retuning (the
   gating tables hardcode 170-SM residency counts) and the FP8-accum
   pricing remain. sm_80/86 and the AMD/HIP port are the next rungs; the
   plan/launcher dispatch split is the porting seam.

27. **Prefill CUDA graphs — bucket-captured chunk bodies (design of
   record; implementation in flight).** Goal: recover the ~3.7ms of
   inter-kernel bubbles per prefill chunk (nsys @1912 fp4: 49.4ms
   window, 45.6 busy — #23 closure) and delete ~4.3ms of host issue
   work (657 launches/chunk). Expected ~+5-7% @4B, more at 0.8B/2B.
   Mechanism mirrors the decode-graph idiom: bucket ladder at multiples
   of 128 up to prefill_chunk (GEMM tiles, GDN 64-chunks and attention
   row-blocks already round up internally, so 128-granular padding adds
   ~nothing the engine wasn't already paying); graphs captured per
   bucket on first use, the prefill_chunk bucket precaptured at load; a
   pinned PrefillIngress {base, actual_len} memcpy'd into a device
   mirror INSIDE the captured body (the OrdinaryDecodeIngress trick —
   src/dst baked, host rewrites fields before replay); ids via fixed
   pinned staging + in-graph H2D into the arena tensor (arena addresses
   are replay-stable per bucket: deterministic recipe sequence after
   work_.reset()). Attention needs NO changes — the prefill kernel
   derives per-query visibility from positions[0] on device, the
   envelope never reaches it, pad queries are causally downstream of
   every real row, and pad KV writes are overwritten by the next chunk
   or invisible to decode via lane lengths. Pad hygiene: one generic
   ops::mask_columns_zero(x, valid_dev) zeroes columns >= actual_len —
   applied to the residual post-embedding (keeps amax scales exact) and
   to f32 g/beta post-gating, where zero IS the identity state update
   (g is log-decay: 0 => decay 1; beta gates the rank-1 update: 0 =>
   none) — so the GDN chunked-scan kernels change NOT AT ALL. The one
   kernel-arg change: causal_conv1d_silu gains an optional device
   valid_len rebasing the trailing width-3 state snapshot to the last
   REAL columns. Lane independence: prefill computes GDN/conv state in
   a dedicated scratch slot (executor licenses one prefill at a time);
   lane->scratch once at prompt start (prefix-append), scratch->lane
   once at prompt end — two small per-PROMPT copies buy lane-agnostic
   graphs. Outside the graph per chunk: staging fill, ingress rewrite,
   final-chunk lm_head+sample, checkpoint epilogues, the sync.
   Eligibility: text-only, no MTP/multimodal/dflash/tap; ineligible
   modes run the unchanged eager body. SUROGATE_SERVE_PREFILL_GRAPH=0
   vetoes. Graph execs accounted against graph_allowance_bytes.
   Workspace contract unchanged (bucket recipe <= prefill_chunk
   high-water). Numerics: real rows exact vs eager modulo GEMM
   accumulation order at M=bucket vs M=len; parity gates are greedy
   token equality + the quality panel, not bitwise activations.

   SHIPPED + MEASURED (2026-08-25, idle 5090, --prefill-warmup, defer ON).
   Two capture landmines found and fixed on the way: (1) the fp4 cutlass
   alpha scalar's lazy init does a SYNC cudaMemcpy — invalidated the
   first capture at any cutlass-routed bucket (>=512); pre-warmed in
   prepare_graphs. (2) load-time precapture without a prior eager
   prefill pass baked the INT8 FALLBACK into the graphs: the decode
   warmup only derives planes for decode-routed weights, and the
   capture guard (correctly) refuses to derive mid-capture — nsys
   showed 64 IMMA GEMMs + W4-decode kernels inside the graph. Fix: one
   eager warmup prefill chunk at the full bucket inside the dummy-row
   window (deriving every prefill plane), THEN precapture all buckets.
   Load cost of warmup + 16 captures: ~+0.3s at 4B.
   Prefill, graph vs eager (same binary, SUROGATE_SERVE_PREFILL_GRAPH):
     4B  fp4: 26.5k/36.5k/41.1k vs 25.2k/31.2k/39.0k  (+5.1/+16.8/+5.5%)
     4B  fp8: 16.6k/21.4k/23.8k vs 16.6k/19.7k/23.1k  (+0.1/+8.7/+2.8%)
     2B  fp4: 46.7k/64.2k/79.7k vs 44.3k/58.8k/75.4k  (+5.3/+9.0/+5.7%)
     0.8B fp4: 58.5k/84.4k/109.7k vs 55.3k/76.6k/102.9k (+5.8/+10.2/+6.5%)
   at 472/962/1912; decode unchanged everywhere. Mid-length single-
   bucket prompts win most (whole bubble set removed, minimal pad);
   @1912 pays the defer split (two chunks, ~98 pad tokens). Suite: 91
   ctest green on GPU2 (frontend = pre-existing environmental skip),
   prefix capture+defer pass under graphs, binding smoke exact. Default
   ON for SpeculativeBackend::None targets; SUROGATE_SERVE_PREFILL_GRAPH=0
   vetoes; capture failure poisons the family and eager serves on.

28. **Multi-user campaign, Phase 1: batched small-T decode routes.**
   DIAGNOSIS (nsys, 8-user pure-decode 4B server): one kernel is 84% of
   the window — w8_rowsplit_gemm_mma_kernel, 115,107 launches at 141.5us,
   128 per round (32 layers x 4 GEMMs) — the runtime-shaped MMA tile
   serving T=8 where T=1 rides ~30us GEMV-class decode kernels. A batch-8
   round therefore costs 4.84x a solo round and C=8 aggregate saturates
   at ~354 tok/s @4B (vLLM: 3,390 via ~100-deep continuous batching).
   Weight-read arithmetic says batched rounds support ~3.3k tok/s at
   TODAY'S lane count. ROOT CAUSE: the fused-op families' exact-T split-K
   fast path (w8_small_t_mma_kernel, shape-templated, ~28.7us flat for
   T=1..8 at the 27B shape) was only INSTANTIATED for the 27B/companion
   (+ the 0.8b via PATCHES #13); the 2B/4B tables were never built, and
   their routes sent T=2..128 to the MMA tiles (the #16 comment said as
   much). FIXED HERE for attn_input_proj: 2B (5120x2048) and 4B
   (10240x2560, Output4<4096,1024,4096,1096-order q,k,gate,v>) exact-T
   tables (T=2..48) + kTarget4BRoutes + the 2B band flip. ALSO DONE in this
   pass: linear_swiglu 4B exact-T table (2x9216, k=2560; the 2B already
   rode the base band) + route flip, and linear_add SIMT band widened
   1..4 -> 1..16 for the small-target tables (runtime-shaped SIMT kernel,
   no new instantiation; exact-T bakes for 2560x{4096,9216} and
   2048x2048 are the refinement pass). gdn_input_proj DONE in the
   third pass: the conv-fused exact-T path (w8_small_t_mma under a
   GdnConvEpilogue) is geometry-templated (Rows/Hidden/QkvRows/Q/K/V/Z),
   with table sets for 4B (12288x2560, 35B split 8192=2048+2048+4096,
   z 4096), 2B (8192x2048, 6144=3x2048, z 2048) and 0.8B (8192x1024) in
   projection/snapshot/record forms (T=2..16) plus variant selection by
   (weight.n, weight.k) and the small-target route band 2..16 ->
   SplitKMmaDirect (T>=17 keeps the runtime-dim MMA; the medium kernel
   still bakes 35B geometry). linear_pair checked: MTP-only, not in
   ordinary rounds — no change. Phase-1 W8 route work is COMPLETE for
   every family a batch decode round touches; batch-T w4fp4_decode SHIPPED in the
   fourth pass: w4fp4_decode_batch_kernel<Rows,RowsPerCta,Output,
   MaxTokens,K> decodes each weight nibble once and fans it across up to
   MaxTokens resident accumulators (buckets 4/8/16 bound register
   pressure; runtime `tokens` inside the bucket), wired at the
   plain-linear W4 site (lm_head 248320x2560 + 2560x{4096,9216}) for
   T=2..16. The fused families keep the new W8 exact-T tables at batch
   for now — routing THEM onto W4 batch variants is a measured tuning
   decision (W4 halves weight bytes but the exact-T MMA kernels may
   still win on issue shape; bench on GPU return). VALIDATED (2026-08-25,
   GPU2): full ctest green (frontend = known environmental skip); 4B
   8-user pure decode 350.7 -> 908.6 tok/s (+159%, per-stream 44.3 ->
   116.5); 4B multi100 354 -> 865 (+144%, TTFT 28.9 -> 13.1s, 0 errors);
   0.8B multi100 1,255 -> 2,362 (+88%, per-stream 158 -> 300); solo
   decode 215 vs 214 = no single-user regression. Batch-8 rounds now
   cost ~1.85x solo (was 4.84x; ideal ~1.2x — the tail is the
   W4-at-batch family routing decision, attention/GDN small-t at batch,
   and sampling). Greedy C=1 vs C=8 flips one near-tie (EOS vs comma
   after an obeyed instruction; both valid) — pre-existing, no changed
   code runs at batch 1; a per-token logit parity harness is the
   rigorous follow-up. vLLM multi gap: 9.6x -> 3.9x @4B, 4.7x -> 2.5x
   @0.8B; the rest is scheduling (Phases 2-3). Then: batch-T w4fp4_decode
   (T=1 only today — fp4 profile batch rounds pay 2x weight bytes),
   decode-graph recapture is automatic at load. VALIDATE when GPU
   returns: per-op bench (ninfer_attn_input_proj_bench --tokens 1..8 at
   the small shapes), greedy parity C=1 vs C=8, multi100 board rerun —
   target >=1.3k tok/s @4B C=8 from this phase alone. Phases 2-4 follow:
   native step-level scheduler (vLLM POLICY: token-budgeted mixed rounds,
   chunked prefill interleave, admit-on-arrival — not vLLM code),
   kMaximumConcurrency 8->32+, board revalidation.

29. **Multi-user campaign, Phase 3a: concurrency ceiling 8 -> 16.**
   Reordered ahead of the scheduler: at closed-loop load, queue TTFT is
   throughput-bound (queue/lanes x service), so lanes move both numbers
   while interleave alone moves neither. kMaximumConcurrency = 16
   (api/types.h); every batch<=8 gate proved to be host-side validation
   mirroring the old constant (conv snapshot, GDN snapshot forms across
   w8/q4q5/nvfp4/fp8 plans, gqa workspace, kv_cache_append_prefix, swa,
   prepare_masked_block, the decode batch message) — the kernels are
   grid-scaled; all mirrors raised to 16. Exact-T decode tables and the
   conv-fused GDN path cover T<=16 by construction (PATCHES #28), so
   batch-16 rounds stay on the fast kernels. MEASURED (idle 5090, 4B
   fp4): 16-user pure decode 1,213.8 tok/s (908.6 at C=8), multi100
   1,141 (865; campaign total 354 -> 1,141 = 3.2x, vLLM gap 9.6x ->
   3.0x), TTFT p50 13.1 -> 9.1 s, 896/0 completions, load +~2s for the
   16-batch graph captures. Suite green. C=32 needs T=17..32 route
   coverage (linear_add SIMT band, GDN exact tables + conv ActiveCols,
   attn/swiglu tables to 32) plus the same mirror sweep; the per-stream
   drop at 16 (71.6 vs 109 at 8) says the T=16 kernels lean on the
   tuning tail — measure before going wider.

   TUNING TAIL, round 1 (same day): the batch-16 census showed (a) the
   lm_head at T=14..16 falling past the T<=13 SIMT band onto the runtime
   MMA tile at 1.76ms/round (352 GB/s on a 620MB read) — extending the
   head bands to T<=16 lets the SIMT launcher's fp4 gate serve it with
   the batched W4 kernel (310MB read); (b) linear_add's widened SIMT
   band reading weights ceil(T/4)x at T~16 (3.6s of a 12s window) —
   added the 4B o_proj (2560x4096) and down (2560x9216) exact-T bakes
   (Rows-parameterized launcher, T=2..16) with a kQ4B29Routes table.
   MEASURED: decode16 1,214 -> 1,391; multi100 1,141 -> 1,301.5 (TTFT
   7.9s, 1,012/0); solo 215 unchanged; suite green. Campaign 354 ->
   1,301 = 3.7x; vLLM gap 2.6x. Census leftovers for round 2: exact-T
   avg 48.3us at T=14..16 (schedule tuning), GDN snapshot 37.8us x
   21.5/round, 2B/0.8B linear_add bakes, W4-at-batch for the fused
   families (measured decision).

   Round 2 (same day): 2B/0.8B linear_add exact-T bakes — 2B o_proj
   (2048x2048), 0.8B o_proj (1024x2048) and down (1024x3584), the same
   Rows-parameterized launcher, T=2..16 route bands (the 2B down at
   k=6144 already rode the 27B-geometry bake). MEASURED at C=16: 0.8B
   multi100 2,362 -> 3,433 tok/s (TTFT 3.1s, 1,711/0, per-stream 216;
   solo 503) — 1.7x from vLLM's 5,958 (campaign start: 4.7x). Suite
   green.

   Round 3 (same day): kMaximumConcurrency 16 -> 32 (all mirrors swept
   again; GDN small-target projection tables and linear_add small bakes
   extended to T=32; attn/swiglu already reached 48; the conv-fused
   snapshot/record forms stay T<=16 — batch decode uses the Materialized
   conv path). MEASURED: C=32 is NOT the sweet spot yet — 4B multi100
   1,378 (vs 1,302 at C=16, +6%) and 0.8B REGRESSES to 2,986 (vs 3,433):
   the lm_head at T=17..32 falls onto the runtime MMA tile (the batched
   W4 buckets stop at 16) and per-round overheads grow. The 32 cap SHIPS
   (operators choose --max-concurrency; 16 remains the measured
   recommendation and the board's config). The 32-lane unlock is a vocab
   exact-T table (248320 x hidden) or W4 MaxTokens=32 bucket, plus a
   T=17..32 census pass. ATTEMPTED same day: a W4
   MaxTokens=32 bucket measured WORSE everywhere (0.8B 2,625, 4B 1,128 —
   32 accumulators spill and the extra local traffic loses to the tile);
   reverted. The vocab exact-T table remains the real unlock. BUILT same day: W8Q{4b,2b,08}VocabularyGeometry
   (248320 x 2560/2048/1024) exact-T tables at the 17..32 band only
   (T<=16 keeps the winning batched-W4 path at fp4), default production
   schedules (measured tuning pending), head routes gain the
   n==248320 && t<=32 -> launch_w8_small_t band. MEASURED: 4B at C=32
   now WINS — multi100 1,429 tok/s / TTFT 5.9s (vs 1,302 at C=16; vLLM
   gap 2.4x); the 0.8B keeps its C=16 optimum (3,433 vs 3,062 at 32).
   Per-model sweet spots are the recommendation: 4B -> 32, 0.8B -> 16.
   Suite green.

   Round 4 — the C=32 census found the real ceiling: kSamplerMaxColumns
   was 16, so batch 17..32 rounds fell off the multi-block sampler onto
   sample_row_kernel at 4.1ms per round (17% of the window; the shared
   layout authority meant the workspace plan consistently allocated
   nothing, so it degraded silently instead of crashing). Raised to 32:
   4B multi100 1,429 -> 1,736 (TTFT 4.8s), 0.8B 3,433 -> 4,733 (TTFT
   1.8s, C=32 now beats C=16 for BOTH models — the earlier "0.8B prefers
   16" verdict was an artifact of the broken sampler; the W4-32
   rejection stands, both sides of that A/B carried the same tax). vLLM
   gaps: 4B 1.95x, 0.8B 1.26x. Suite green.

   Fresh census at the new operating point (C=32, sampler fixed):
   w8_small_t_mma is now 52% of the decode window — 65,034 calls at
   72.9us average (~103/round at T=29..32) against a ~16us weighted
   weight-read floor: 4.5x headroom in the exact-T schedules, which at
   the 17..32 band are DEFAULTS (W8SmallTMmaDefaultSchedule TileCols
   24/32, KWarps 8; the vocab band likewise). NEXT ARC: measured
   schedule sweep for the small-target shapes at T=17..32 (KWarps 4 vs
   8, MinBlocks, ActivationStage/Cache — the bench harness needs the 4B
   shapes admitted, or A/B through the server). Also visible: GDN
   recurrent snapshot 10% (76us x12k), attention small-t 5.6% (128us at
   batch 32), sampler now healthy (173us/round). Remaining alongside:
   Phase 2 scheduler, fused-family W4 decision, Phase 4 board rerun.

   Chunked-prefill interleave measured: the executor's worker loop
   already strictly alternates decode rounds with prefill steps, so
   --prefill-chunk is a zero-code interleave knob — and finer chunks
   LOSE (multi100 @4B C=32: 1,736 at 2048 vs 1,307 at 512 vs 1,208 at
   256): prefill-blocking was not a loss term at this churn, and extra
   steps just add fixed cost. The Phase-2 scheduler's remaining value is
   admission shaping and open-loop TTFT, not closed-loop throughput; the
   throughput gap to vLLM now lives almost entirely in the exact-T
   kernel efficiency at the wide-token band (52% of window at 4.5x the
   weight-read floor) — which needs op-bench admission for the
   small-target shapes and kernel-level work on wide-T activation
   staging.

   GOAL ARC (owner: close the gap with vLLM). 27B rerun on the current
   build at C=32: multi100 363 tok/s (was 235 at C=8) vs vLLM 688 —
   and the census replays the known disease in the NVFP4 artifact's op
   families: fp8_mma_kernel (the A8 route's MMA) is 35% of the window at
   195us x ~30/round (~6x off the FP8 weight-read floor at T~28; every
   27B problem routes A8 at batch: attn>=12, gdn>=11, gateup>=5,
   residual>=25), nvfp4_w4a4_mma is 31% at 132.7us, the FP8 vocabulary
   head runs ~1TB/s (1.27ms/round — semi-optimal, ~40% headroom). THE
   27B ATTACK: tuned/exact-T tiles for fp8_a8_mma at T=17..32 (the
   fp8_a8_schedule.cuh + fp8_a8_plan.h band structure), then w4a4 tile
   shapes at the same band, then the vocabulary head's last 40%. Same
   playbook as PATCHES #28: census -> band routes -> measured kernels.

30. **Mixed-token rounds (goal arc, owner-framed; IN FLIGHT).** Owner
   diagnosis: vLLM wins via its scheduler + torch.compile fusion — a
   gapless, 100%-compute timeline. Our graphs already run 94-96% busy,
   so the structural difference is that vLLM's scheduler builds MIXED
   steps: prefill-chunk tokens and decode tokens in one forward, so
   every GEMM runs at effective T in the hundreds where tiles are
   efficient — while our standalone decode rounds run T<=32, where even
   correctly-routed kernels sit 3-6x off per-byte efficiency. The fix:
   TextContext::mixed_chunk (interface declared) — one forward over
   concatenated [prefill | decode] columns; GEMM/fused ops once over all
   columns; mixers split per slice (prefill attention/GDN-scan over the
   chunk columns, batch small-t attention/GDN-snapshot over the decode
   columns; a concatenated positions tensor lets rope/norms run once).
   All four mixer pieces exist as ops today. Remaining build order:
   run_layers_mixed body (attn_mix/gdn_mix re-authored with the split at
   the mixer core), program advance_mixed_round (marries PrefillContext
   + OrdinaryBatchContext), executor worker_loop swap (the ~1119
   alternation becomes one mixed round when both exist), workspace plan
   at chunk+C columns, eager first then graphs. Measurement gate: 4B
   multi100 vs the 1,736 standing number. Also open: verify (via ncu,
   /usr/local/NVIDIA-Nsight-Compute-2026.1) whether the FP8-A8 32-token
   tile actually entered the recaptured decode graphs — it measured
   neutral twice on the 27B, which contradicts the census arithmetic.

   SHIPPED + MEASURED (2026-08-26): the full mixed-round path is live —
   TextContext::mixed_chunk (GEMMs over concatenated columns, mixers
   split per slice), ProgramImplCore::advance_prefill_mixed (ordinary
   ingress staging + prefill card + batch sampling + zero-suffix
   finalize handoff via tail_hidden), executor run_mixed_round with a
   deferred first chunk (start_prefill_lane stages without advancing so
   single-chunk prompts reach the loop), and a saturating service-work
   projection (mixed rounds legitimately exceed the admission-time step
   estimate; floor 1 while active — the strict form killed the worker).
   Eager v1, chunk capped at prefill_chunk - batch. 4B multi100 1,736 ->
   1,872.8 (TTFT 4.6s, 1,403/0, only 3 classic chunks in the run); 0.8B
   4,733 -> 4,892.4 (TTFT 1.76s, 2,412/0); solo unchanged (532/stream
   0.8B); suite green. vLLM gaps: 4B 1.81x, 0.8B 1.22x. NEXT multipliers
   for the mixed line: capture mixed rounds as graphs (eager pays ~600
   launches/round), and per-op fusion along the owner's torch.compile
   observation.

   27B follow-ups (2026-08-26): mixed rounds lift it only to 385 tok/s
   (100 users) — prefill wasn't its constraint. The A8 batch-tile
   verdict is CORRECTED by template-arg census: BlockTokens=32 kernels
   are live at 99us average versus the production tile's earlier 195us
   (and the production schedule is BlockTokens=64, not 128 as first
   read) — the change worked at the kernel level; the earlier "neutral"
   reads were aggregate-level, where the 27B binds elsewhere: its
   nvfp4_w4a4 block, GDN at batch, the FP8 vocabulary head, and prefill
   throughput (~5.4k tok/s at 512-token prompts against admission
   churn). The 27B needs its own census-driven campaign; the 0.8B/4B
   line continues with mixed-round graph capture and epilogue fusion.

### sm_89 port status

With patches 5–10 the **entire tree compiles and links for sm_89**
(`cmake -DCMAKE_CUDA_ARCHITECTURES=89 -DNINFER_ALLOW_PORT_ARCH=ON`; first
sm_89 build in this code's history), producing `ninfer` and `ninfer-serve`
binaries. sm_120a rebuilt after the guards with zero behavior change (all
guards live in `<900`/`<1200` branches; PDL host fallback keys off runtime
CC). sm_89 EXECUTION remains unvalidated — no Ada GPU on this host; the q4
family has kernel-level parity evidence (design/p0-port-spike.md), the rest
needs a 4090: run the test suite, re-sweep route tables, and price the FP8
half-rate FP32-accum caveat.

### Known-environmental test results (no patch; documented)

CPU pass on this host (`CUDA_VISIBLE_DEVICES="" ctest`): 83/89 after patch 4.
- `ninfer_qwen3_6_frontend_test` aborts: upstream hardcodes the test resource
  `/home/neroued/models/llm/qwen/Qwen3.6-27B/base-hf-bf16/tokenizer.json`.
  Provide that tokenizer locally (or patch the fixture path) to enable it.
- `ninfer_linear_swiglu_{q4,w8,nvfp4,fp8}_test` report FAIL instead of SKIP
  when no CUDA device is visible (upstream skip-handling quirk); they belong
  to the GPU pass.
13. **qwen3.5-0.8b shape admissions (COMPLETE — first generated tokens).**
   Runtime whitelist + kernel-geometry extensions for the first new engine
   geometry (hidden 1024, 8q/2kv hd256, GDN 16/16x128, mlp 2x3584, vocab
   248320), found by the E2E worklist protocol and finished by op-level
   bisection after the artifact was proven correct with the ported Python
   reference (tools/reference/qwen3_5_0_8b — coherent text on CPU; includes a
   sequential-recurrence CPU fallback for GDN prefill since FLA is CUDA-only).

   Shape admissions: gqa_attention 8q/2kv (Gqa08Geometry<8,2,2>, Q-keyed
   dispatch clones; KV-append reuses Gqa35, GroupSize-independent);
   GroupSize==4 launch-tuple tables; W8 attn qkgv {5120,1024} decode/simt/mma/
   splitk (Hidden templated, kTarget08Launchers, W8SplitOutput4<2048,512,2048,
   512>); W8 gdn qkvz {8192,1024} decode/mma (W8SplitOutput2<6144,2048>,
   runtime z_offset conv epilogue) with kRoutes08 = {1:Decode, 2+:MmaR64C128}
   bypassing the 35B-baked splitk conv kernel; bf16 gdn_gating
   Bf16Gdn08Geometry{16,1024,64} + MMA/SplitK twins (SplitK capped 16), ab
   parent 32x1024; W8 linear k=1024 head routes (n in {248320, 131072});
   w8_k2048_decode.cuh gains a trailing K template parameter.

   **Root cause of the token-0 garbage run** (engine ran RC=0 but emitted
   argmax-0 forever while the Python reference was coherent on the same
   artifact): two W8 op families admitted the 0.8B shapes but routed them into
   compile-time 35B/27B-baked kernels —
   - linear_add: q08 {1024,2048|3584} fell into kK4096Routes, whose
     SplitKMmaExactT/MediumSplitK/DecodeR16 launchers are W8LinearGeometry
     <2048,{4096,6144}> instantiations with a 2048-row grid: OOB weight reads
     plus 1024 rows written PAST the residual tensor on every layer. Fixed
     with kQ08Routes over the runtime-shaped SIMT/MMA schedules
     ({1-4 SimtR8C4, 5-128 MmaR32C128, 129+ MmaR64C128}).
   - linear_swiglu: all three W8 families were baked 12288/6144/2048. The
     decode pair kernel wrote 6144 rows into the 3584-row output every decode
     step. Fixed by templating the decode kernel (Intermediate, K), passing
     runtime dims in the MMA launcher, and twinning the splitk exact-T table
     for (3584, 1024).

   Op-test coverage added for every 0.8B geometry (all green on sm_120):
   attn_input_proj q08 x8 T-cases, gdn_input_proj q08 (its W8 comparisons use
   a documented one-output-ULP criterion, kGdnInputProjW8UlpTolerance: the
   T=2 sample at row 6143 was root-caused to the op's defined
   dequant-to-BF16 weight semantics under 34:1 cancellation — the
   kernel-semantics oracle reproduces the GPU value exactly, 8.03449 ->
   8.0625, vs exact-weight oracle 8.00212 — so the family criterion was
   miscalibrated for a flip that dominates a small batch's norm, not the
   kernel wrong), gdn_gating_proj kQwen08 routes + norm cases, linear W8 head shapes,
   linear_add both q08 shapes, linear_swiglu q08 profile (registered in the
   harness), embedding d=1024, gqa_attention {8,2}, causal_conv1d_silu 6144ch,
   gated_delta_net 16/16 identity head-map, gated_rmsnorm 16-head.

   E2E: `surogate-engine-cli <0.8b artifact> --greedy` answers exactly
   ("SUROGATE SERVE OK"; thinking + no-thinking modes both coherent),
   stop-token finish. Perf untuned (q08 routes favor correctness over
   measured tiles; decode measured only on a contended GPU so far).

## 31. Mixed-round CUDA graphs + graphed-prompt state-slot fix (2026-08-26)

The bd08m census showed 16.2% device idle at the 0.8B under 100-user mixed
load: every round with a live prefill lane ran the eager mixed body
(~600 launches with 2-5us bubbles). Mixed rounds now capture and replay as
CUDA graphs, keyed (chunk_bucket x 128, batch bucket {8,16,24,32}) in the
PATCHES #27 family (`mixed_key = (chunk<<8)|batch`, disjoint from plain
buckets). Prefill-side padding reuses the #27 discipline (ingress `valid`,
pad-aware conv, g/beta zeroed over the prefill window only — a sliced
`mask_columns_zero`, no new op). Decode-side padding is entirely host-side:
pad ingress rows duplicate row 0, so a pad column recomputes that lane's own
update and every state/KV write lands as identical bytes. The decode
envelope bakes {1, kv_capacity} (worst-case launch geometry, same as the
prefill graph side). Epilogues (scatter, sample, egress) stay eager at the
real row count.

Also fixed while wiring: `advance_prefill_mixed` configured the lane state
slot while graphed prompts (`staged.use_graph`) run all other chunks on the
shared scratch slot — multi-chunk prompts interleaving mixed and classic
chunks split their GDN state across two slots (benches never hit it:
512-token prompts are single-chunk). The mixed card now follows the same
ternary and the mixed completion path copies scratch back to the lane slot.

Measured (100 users, 512/128): 0.8B 4,892 -> 5,131 tok/s (vLLM 5,958, gap
-18% -> -14%); 4B 1,873 -> 1,902 (compute-dominated rounds, launch tax was
small). Census after: 100% of kernels from graph nodes, but idle is still
~18% at the 0.8B — the residual is the serial per-round host path
(sync -> egress read -> bookkeeping -> stage -> launch), ~1ms/round of dark
device. That is the actual scheduler gap vs vLLM's async staging; next arc
is round chaining (stage round N+1 before consuming round N's egress).

## 32. Decode round chaining (2026-08-26)

After #31 the 0.8B still idled ~18% under 100-user load with 100% of
kernels in graphs: the gap moved between rounds, into the serial host path
(sync -> egress -> bookkeeping -> stage -> launch, ~1.3ms per program
call). This entry builds the chaining infrastructure: a chained flavor of
every ordinary decode graph (no ingress H2D; in-graph chain tail copies the
sampled tokens into the next round's inputs and advances both position
rows via a device one-scalar), a burst driver that launches K rounds
back-to-back with per-round egress copies via stream host functions and a
single synchronize, and a generalized non-speculative resolve
(produced=K, truncation at terminal with ledger/identity trim; a
partial-terminal lane is not retained for prefix reuse because its
resident GDN state ran the full burst). Round 0 runs the classic captured
body plus an eager chain tail — without it round 1 replays round 0 and
the stream is garbage (found as an invalid-UTF-8 fatal).

Scheduling: admission rides the round cadence (one attempt per GPU unit),
so the burst length adapts — 1 while a prefill is staged or a queued
request could admit into a free lane, 3 while the queue waits on full
lanes, 8 when nothing waits. A fixed burst of 8 capped admissions at
~25/s and collapsed the 0.8B to 3,084 tok/s (fast lanes, few of them);
the adaptive policy restores 5,134. Mixed rounds now count as decode
units so admission may follow them directly.

Measured (0.8B, 100 users): 5,134 tok/s — neutral at this churn (vLLM
5,958). Segment timing (SUROGATE_SERVE_ROUND_TIMING=1, per 5s): mixed
calls 2,050ms/204, decode burst calls 2,800ms/305 (bursts of ~3 engage),
executor resolve tails are trivial (preview 20ms, append 50ms, stats 0).
The residual host serial is the program call chain sync -> resolve ->
membership -> launch, which is load-bearing: the next lever is chaining
across resolve boundaries (launch round N+1 on chained device state
before consuming round N's egress; host functions check EOS ids to drain
early; membership refresh lags one round), i.e. the vLLM async-scheduler
equivalent. The chain tail, egress host functions, and generalized
resolve built here are the pieces that design needs.

## 33. Marlin W8 GEMM vendored (2026-08-26) — Phase A

The 4B census under the current engine: `w8_small_t_mma` is 47% of device
time at 328-630 GB/s (the exact-T split-K kernels parallelize K only
across warps, so small-N shapes raise ~160 CTAs on a 170-SM card).
Routing the band to the R32C96 tile made it worse (1,425 tok/s, reverted)
— #28's finding holds. Per the owner's directive to borrow what wins,
vLLM's Marlin is vendored from study/vllm (Apache-2.0, IST-DASLab /
Neural Magic lineage) under ops/linear/marlin/: the kernel template stack
unmodified in vendor/ (scalar_type.hpp carries a torch-free STD_TORCH_CHECK
shim), instantiations generated for (BF16 x kU8B128/kFE4M3fn x group_blocks
{2,-1,8}) at stages 4, the dispatch adapted from marlin.cu to a raw-pointer
entry (marlin_gemm_bf16), and a load-time repack path that takes the serve
W8G32 residency (codes [N,K] int8 row-major, scales [N,K/32] FP16) through
GPTQ packing (codes ^ 0x80 -> [K/4,N] u32) into the Marlin B tiles plus
transposed/permuted BF16 scales. The engine's [K,T] column-major
activations are byte-identical to Marlin's row-major A, so no transposes
anywhere.

Measured on the 4B decode shapes (ninfer_marlin_w8_bench, one-hot
correctness max_rel 0.006 = BF16 scale rounding):

  shape              engine kernel   marlin    speedup
  down    2560x9216      71.8us      31.2us     2.30x
  gate_up 18432x2560     94.4us      42.1us     2.24x
  gdn_in  12288x2560     67.8us      35.7us     1.90x
  attn_in 10240x2560     55.9us      29.5us     1.89x
  out     2560x4096      31.6us      20.7us     1.53x
  vocab   248320x2560   1008.8us    694.2us     1.45x

These shapes are ~53% of 4B device time. Phase B (next): a Marlin weight
plane built at load before the decode-graph captures (the w4fp4/w8fp8
plane precedent), family dispatch for the T=17..48 band with fused
epilogues run separately, and the FP8 variant for the 27B's
fp8_small_t offenders (5120x6144 / 5120x17408 at 412-503 GB/s).

## 34. Marlin band wired into the serve families (2026-08-26) — Phase B

The #33 kernels now carry the T=17..48 decode band for W8 weights:
plain linear (vocab head), linear_add (residual add as its own pass),
linear_swiglu (silu_mul over the [2*out, T] result), and gdn_input_proj
(two strided copies for the [qkv | z] row split — kilobytes next to the
GEMM's tens of megabytes). A derived-plane registry (marlin_plane.h,
same discipline as the FP8/FP4 planes: process-global, keyed by the
device codes pointer, VRAM-guarded, never derives on a capturing stream)
holds the repacked B tiles and permuted scales; shared scratch (gemm
output, fp32 reduce buffer, locks) grows during warmup and is frozen
after capture so graphs may bake its addresses.

Two integration bugs, both found by measurement:

- Planes never derived, so the captures baked the old kernels and the
  4B measured unchanged (1,899 vs 1,902). The pre-capture warmup ran at
  batch 1, below the band; it now also runs one band-sized round.
- The 0.8B stream turned to garbage (invalid UTF-8) while the 4B stayed
  clean. Marlin's atomic-add reduce accumulates into C and needs a
  zeroed output, and it engages only when ceil(M/64)*N <= 2048 — true
  for the 0.8B's N=1024 projections, false for every 4B shape. vLLM
  keeps this path off by default for the same reason
  (VLLM_MARLIN_USE_ATOMIC_ADD); the serve integration does too.

Derived planes duplicate the W8 residency (~3 GB at the 4B), which the
graph-allowance accounting counted as graph memory until
marlin_plane_bytes() joined the same subtraction the FP8/FP4 planes use.

Measured, 100 users, 512/128: 4B 1,902 -> 2,118 tok/s (vLLM 3,390, gap
-44% -> -38%); 0.8B 5,134 -> 5,107 (neutral: its band shapes are small
enough that the exact-T kernels were already competitive). Suite green
apart from the known environmental frontend failure.

Band floor: measured rejection. Lowering it below 17
(SUROGATE_SERVE_MARLIN_MIN_T, kept as a sweep knob) breaks decode-graph
instantiation with cudaErrorGraphExecUpdateFailure: Marlin picks its
kernel from thread_m_blocks = min(ceil(M/16), 4), so batches 1..16 and
17..32 land on different kernels and the family's exec update rejects
the changed node. A floor of 17 keeps every band batch on one kernel.
Supporting a lower floor needs per-batch topology classes for the
Marlin nodes, not a knob change.

## 35. Mixed-round batch bucket: silent truncation above 32 lanes (2026-08-26)

Found while raising kMaximumConcurrency to 64 (the 100-user TTFT gap is
queueing: 100 clients against 32 lanes gives 4.0 s at the 4B against
vLLM's 0.24 s). The raise needs six batch-32 host mirrors lifted
(gqa_attention workspace, GDN conv/snapshot plans, causal conv, KV
append-prefix, masked block, SWA) and then still corrupted the token
stream. Cause, found by inspection rather than measurement:
`PrefillGraphFamily::batch_bucket_for` (PATCHES #31) ended in a fixed
`: 32`, so a mixed round with more than 32 decode rows ran its graph
with 32 decode columns while the bookkeeping read egress for every row
— the uncovered rows committed whatever was left in the egress buffer,
which surfaces as invalid UTF-8 in the stream.

The bucket now rounds up to the next multiple of 8 and clamps to
kMaximumConcurrency, and `advance_prefill_mixed` throws if a bucket ever
lands below the row count, so the failure mode cannot come back silently.
At the current ceiling of 32 the buckets are unchanged (rows 17..24 ->
24, 25..32 -> 32), so this is a no-op today and a prerequisite for the
raise.

Also from that attempt, kept: the Marlin band ceiling drops to 32
(PATCHES #34 carried 48). Marlin selects its kernel from
thread_m_blocks = min(ceil(M/16), 4), so a band crossing a 16-token
boundary puts different kernels into decode graphs that share a topology
class and cudaGraphExecUpdate rejects them (measured:
cudaErrorGraphExecUpdateFailure at both a lowered floor and a raised
ceiling). 17..32 is exactly one class. Widening the band later means
padding M to a fixed width inside the Marlin call — its cost is flat
from M=24 to M=32, so the padding is close to free — not moving the
bounds.

Still open for the ceiling raise: with the bucket fixed, 64 lanes needs
re-verification on hardware (the six mirrors are reverted to 32 in the
tree so the shipped configuration stays the proven one).

## 36. One bound for batched work (2026-08-26)

The #35 ceiling attempt cost a full cycle to hardcoded mirrors: eleven
copies of the literal 32 across the ops layer, found one error at a
time, and the ones that clamp rather than throw corrupt the stream
instead of failing. Ops cannot see the serving API's
kMaximumConcurrency, which is why the mirrors existed.

core/limits.h now holds kMaximumBatchColumns and every batched op spells
its bound with it (gqa_attention, GDN input/conv/snapshot plans across
w8/fp8/nvfp4/q4_q5, gated_delta_net, causal_conv1d_silu,
kv_cache_append_prefix, prepare_masked_block, swa). A static assertion in
the engine binds it to kMaximumConcurrency, verified to fire when the
two diverge. Raising the ceiling is now: change two constants, and the
compiler names any op that has not kept up.

No behavior change at 32.

## 37. Marlin runs at a fixed M (2026-08-26)

Band calls now pad the round's rows into a zero-filled A of kMarlinFixedM
rows and run the GEMM at that width. Marlin picks its kernel from
thread_m_blocks = min(ceil(M/16), 4), so with a width-dependent M the
decode graphs for different batch sizes hold different kernels and
cudaGraphExecUpdate rejects them (#35). Pinning M removes the coupling:
one kernel for the whole band, whatever the round's width.

It is nearly free. Marlin's cost is flat across the band (gate_up 42.1 us
at M=24 vs 42.4 at M=32), the A copy is t*k*2 bytes (164 KB at the 4B's
widest), and C comes out [kMarlinFixedM, n] row-major whose first t rows
are bit-for-bit the caller's [n, t] result — so the fused families read
them in place and only the plain-linear path copies out.

Widening the band is now raising kMarlinFixedM rather than splitting the
range, which is what the 64-lane ceiling needs. Unmeasured: the card was
returned to its owner before this could run. It compiles, and the
correctness bench covers the kernel underneath it; treat the band as
unverified until a 100-user run confirms both models.

## 38. Marlin FP8 residency path (2026-08-26) — groundwork, UNMEASURED

The 27B is the widest gap (385 vs vLLM's 688) and its census says why:
FP8-class GEMMs are 47% of its device time, with the exact-T decode
kernels (5120x6144 and 5120x17408 at T=17/18) running 412-503 GB/s
against the 926 GB/s the A8 batch tile reaches on the same class of
problem in the same profile.

marlin_repack_fp8_row takes the serve FP8 residency (codes [N,K] e4m3
row-major, scales [N] BF16 per output channel, the RowScale layout
validate_fp8_weight enforces) into Marlin B tiles plus channelwise
scales: the pack is the plain [N,K] -> [K/4,N] regroup with no bias
(FP8 dequant reads the raw byte), the scales take the 32-wide single
permutation, and the exponent bias folds into them — e4m3's 4-bit
exponent against BF16's 8 gives 2^(2^7 - 2^3) = 2^120, matching vLLM's
fp8_fused_exponent_bias_into_scales. marlin_fp8_plane_for and
marlin_fp8_run mirror the W8 pair through the same registry, scratch and
fixed-M discipline, dispatching Marlin's kFE4M3fn kernels at
group_blocks = -1 (the instantiations were generated in #33).

Wired into linear_add (5120x6144, 5120x17408) and linear_swiglu
(34816x5120), the two families that carry most of the 27B's FP8 decode
time, and ninfer_marlin_w8_bench now covers the FP8 shapes with the same
one-hot check that caught the W8 packing (each output must equal exactly
one code times its channel scale). STILL UNMEASURED — no GPU was
available for any of it. The one-hot bench is the gate: it must pass on
all five 27B shapes before the 27B is served through this path, and the
wiring falls back to the existing kernels whenever the plane declines,
so a failed derive degrades rather than breaks.

Review pass on the blind-written code (no GPU to test it, so it got read
instead). Two defects fixed before they could reach hardware: the FP8
call sites read the shared scratch before the plane derive that
allocates it, so the first band call in a process always fell back
(harmless in the end, because capture happens after the warmup, but
wrong and fragile) — marlin_fp8_scratch_for now derives first and
returns the scratch after, matching the W8 pair; and both run paths now
decline when the activation block is not contiguous, since the padded-A
copy treats [k, t] as row-major [t, k] and a strided view would copy the
wrong bytes with no error.

Mixed-round bucket ladder coarsened to 8, 16, then multiples of 16. Each
bucket is a separately captured graph of the whole layer stack, so the
8-wide ladder above would have doubled capture time and graph memory at a
64 ceiling (eight buckets instead of five). Padding a round to a 16
boundary costs a handful of decode columns against a prefill chunk of
several hundred. At 32 lanes the ladder is 8, 16, 32 where it was
8, 16, 24, 32 — one graph fewer, and rounds of 17..24 now pad to 32.

## 39. Measured: the queued levers, three outcomes (2026-08-26)

Correctness gate first, and it passed everything including the code
written without hardware: the fixed-M W8 band and the FP8 repack both
clear the one-hot check on all seventeen shapes (max_rel 0.0036-0.0071,
which is BF16 scale rounding). The 32-wide scale permutation and the
2^120 exponent bias were right.

Fixed-M band, SHIPPED: 0.8B 5,013 and 4B 2,076 tok/s at 32 lanes, zero
errors, zero fatals — correct and throughput-neutral, so #37 loses its
unmeasured label.

64 lanes, MEASURED REJECTION, reverted: the 4B falls to 1,802 tok/s from
2,076. TTFT does improve (2.5 s from 4.0 s) and errors stay at zero, so
the queueing theory was right, but throughput loses more than admission
gains: per-stream decode halves (29 vs 67 tok/s) because every batch
above 32 drops off the Marlin band onto the kernels Marlin was adopted
to replace, and capture OOMs at auto KV capacity because 64 lanes double
the decode-graph set. Raising the ceiling only pays together with
kMarlinFixedM = 64, which costs every band call the wider M — worth
measuring, not worth assuming.

FP8 planes, now opt-in behind SUROGATE_SERVE_MARLIN_FP8=1: the 27B OOMs
during graph capture with them on, at auto KV and even under a
quarter-of-device budget, because a plane duplicates the residency it
accelerates and the 27B's residency is most of the card. With them off
the 27B serves normally (370 tok/s over a 40 s window against its 385
baseline). The kernels are validated and 2.4-2.7x faster than the
exact-T FP8 kernels on the shapes that bind it (down 5120x17408: 67.5 us
vs 185.4; out 5120x6144: 31.4 vs 76.4), so the win is real but needs a
residency-REPLACING path — repack at load, free the original — rather
than a duplicating plane. That is the 27B's next arc.

## 40. The band width follows the lane count (2026-08-26)

#39 rejected 64 lanes because batches above 32 fell off the Marlin band.
Raising kMarlinFixedM to 64 with the ceiling confirms the diagnosis and
inverts the result at the 4B: 2,234 tok/s at 64 lanes against 2,076 at
32, with TTFT halved (2.04 s from 4.00 s) and no errors. The same build
costs the 0.8B 11% (4,441 against 5,013) — its shapes are narrow enough
that paying a 64-wide M on every band call outweighs the wider batch.

So the width is not a constant. marlin_set_fixed_m takes the engine's
runtime lane count at construction (32 lanes -> M 32, above -> M 64) and
the band ceiling follows it, which lets one binary serve the 0.8B at 32
lanes and the 4B at 64 and give each its best: measured together after
the change, 0.8B 4,990 and 4B 2,234, zero errors and zero fatals in both.

Against vLLM: 0.8B 4,990 v 5,958 (-16%), 4B 2,234 v 3,390 (-34%), 27B
370 v 688 (-46%). The 4B is the cell that moved; note its 64-lane run
needs an explicit --kv-capacity (auto sizes the cache before the doubled
decode-graph set is accounted for and capture OOMs), which is the next
thing to fix in the planner rather than in the flags.

Lane sweep, 4B: 32 -> 2,076; 64 -> 2,250; 96 -> 2,024. Sixty-four is the
optimum. Past it the KV cache has to shrink to fit the decode-graph set
(98,304 tokens at 96 lanes against 131,072 at 64) and the wider M wastes
more on rounds that never fill it, so both ends of the trade turn
against the raise. Final confirmation over 60 s: 4B 2,250 tok/s, TTFT
p50 2.04 s and p95 2.05 s, 1,124 requests, zero errors, zero fatals.

Standing against vLLM: 0.8B 4,990 v 5,958 (-16%), 4B 2,250 v 3,390
(-34%), 27B 370 v 688 (-46%).

## 41. Continuous admission (2026-08-26) — UNMEASURED

Lever three of the structural set. The worker loop admits at most one
request per GPU unit, which made sense when admission ran the first
prefill chunk itself. Since #30 it does not: with the deferred first
chunk an admission only stages the prompt and leaves the prefill to a
mixed round, so it is CPU-only work being rationed at the cadence of GPU
rounds. That rationing is what the 4B's TTFT shows — 2.04 s against
vLLM's 0.24 s at the same 100 clients, with vLLM admitting continuously
into ~100 slots.

The loop now keeps admitting while the queue holds work and a lane is
free, stopping on the first admission that runs a GPU unit (a vision or
MTP prompt, or any shape the deferred path does not cover) so a single
iteration cannot monopolise the device. The bound is max_concurrency
attempts.

Not measured — GPU2 went back to its owner before this could run. The
gate is a 100-user 4B run at 64 lanes: TTFT should fall toward vLLM's
while aggregate throughput holds at 2,250, and any regression in
throughput means admission is now stealing from decode and the loop
needs a per-iteration cap below max_concurrency.

Burst cap follows: #32's adaptive policy dropped to three rounds whenever
the queue held work, because each GPU unit bought exactly one admission
and long bursts starved lane refills (a fixed eight collapsed the 0.8B to
3,084). Continuous admission removes that coupling — a queue backed up
behind full lanes has nowhere to admit — so a full burst there costs
nothing but saves host round-trips, which is the same quantity the async
scheduler targets. Free lanes still take a single round so the next
iteration refills them. UNMEASURED; gated on the same 4B run, where a
throughput regression would mean the two changes interact and the cap
belongs back at three.

## 42. What the gate and the lane sweep actually proved (2026-08-26)

Continuous admission (#41) and the lifted burst cap measure NEUTRAL:
4B 2,216 against a 2,250 baseline, 0.8B 5,015 against 4,990, no errors
in either. Neither was wrong, both were aimed at the wrong thing, and
the runs say why.

TTFT is not a lever here. It reads 2,038-2,040 ms in every single
configuration — 64 lanes, 100 lanes, prefill chunk 1024/2048/3072,
admission rationed or continuous. That constancy is the tell: with 100
closed-loop clients against L lanes and a ~3.5 s request, the wait is
just (100-L)/L x 3.5 s, which is 2.0 s at 64 lanes. TTFT is a derived
quantity of the harness, not a property to optimise. Only throughput
moves.

The burst cap barely engaged either: under sustained load a prefill lane
is always staged, and the policy forces burst_limit = 1 whenever
prefill_lane_ is set. Raising the ceiling for full lanes changed a path
the load never takes.

Lane sweep, extended: 32 -> 2,076, 64 -> 2,250, 96 -> 2,024, 100 ->
2,002, and at 100 lanes the KV capacity makes no difference at all
(131,072 and 98,304 both give ~2,000). KV was never the constraint.
Beyond 64 the loss is the padded M: kMarlinFixedM rounds 100 up to 128
because Marlin's own M-loop splits at multiples of 64 (a remainder chunk
picks a different thread_m_blocks and would break graph stability), so
every band call at 100 lanes computes 128 rows to use 100. Sixty-four
lanes with a 64-wide M is a genuine local optimum for this design.

Which leaves per-round efficiency as the only remaining axis, and the
workload shape says where: at 512 prompt tokens for 128 generated, this
benchmark is 4:1 prefill-to-decode by token count, so prefill dominates
the wall clock. The decode-side work (Marlin, lanes, admission, bursts)
has been mined out; the next real gain is prefill throughput, which is
also where the resident-Marlin change pays a second time by letting
Marlin serve prefill instead of the current cutlass/fp4 path.

## 43. One prompt per mixed round is the 4B's ceiling (2026-08-26)

Round timing at the 64-lane optimum, per 5 s: mixed 2,980 ms over 90
rounds (33 ms each, 60% of the wall), decode 1,950 ms over 90 rounds
(21.7 ms each, 39%), executor tails 60 ms total. The loop alternates
one mixed round with one decode round.

The arithmetic that matters: a mixed round admits up to
prefill_chunk - batch = 960 columns, but it carries exactly ONE prompt,
because there is a single prefill lane. At 512-token prompts it
therefore uses 512 of its 960 columns and retires one prompt per round.
Ninety mixed rounds per five seconds is 18 prompts/s is 9,216 prefill
tok/s — which is the 8,900 the benchmark actually demands, so prefill is
running exactly at its structural limit while leaving 45% of each mixed
round's column budget unused.

Marginal cost confirms the headroom is real: a decode round moves 64
columns in 21.7 ms, a mixed round moves 576 in 33 ms, so 512 prefill
columns cost 11 ms on top of a round we were paying for anyway. Filling
the remaining 448 columns with a second prompt is close to free.

This also explains why #41 and #42 came back neutral. Admission cadence
and burst length never mattered: the queue drains at one prompt per
mixed round regardless of how many requests are admitted or how many
decode rounds are chained behind them. Prefill chunk size does not
change it either (1024/2048/3072 all measure the same), because the
limit is prompts per round, not columns per round.

The fix is multi-prompt mixed rounds: let one round carry the tail of
one prompt and the head of the next, up to the column budget. That means
a prefill lane set rather than the single prefill_lane_, and a
mixed_chunk that takes a list of (lane, span) rather than one prompt.
It is the largest remaining decode-side lever at the 4B and it is a
scheduler change, not a kernel change.

## 44. The sampler cap went stale and cost 15% of the device (2026-08-26)

nsys on a 64-lane 4B decode round: sample_row_kernel at 828 ms of a 5.4 s
busy window — 15.3%, 202 calls averaging 4.1 ms. That is the slow
fallback path, taken because kSamplerMaxColumns was still 32 while the
lane ceiling had moved to 64: sampler_multiblock_ok rejects cols > cap
and the launcher quietly drops to sample_row. Exactly the failure #29
fixed at 16 -> 32, reintroduced by moving the ceiling without moving the
cap. It is now kSamplerMaxColumns = kMaximumBatchColumns so the two
cannot drift again.

Measured, 100 users, 512/128:
  4B  64 lanes: 2,250 -> 2,571 tok/s (+14%), TTFT 2.04 s -> 1.77 s
  0.8B 64 lanes: 6,003 tok/s, TTFT 0.77 s

The 0.8B number BEATS vLLM (5,958). It also retracts #40's conclusion:
the earlier "64 lanes costs the 0.8B 11%" measurement was taken with the
broken sampler, so the regression was the fallback, not the width. With
the cap fixed the 0.8B gains 20% from 64 lanes (5,021 -> 6,003) rather
than losing 11%.

Standing against vLLM: 0.8B 6,003 v 5,958 (+0.8%, AHEAD), 4B 2,571 v
3,390 (-24%), 27B unmeasured since the fix.

Lesson worth keeping: three separate times now, a width constant that
silently degrades instead of failing has cost more than any kernel
optimisation gained. The remaining ones should be tied to
kMaximumBatchColumns or made to throw.

## 45. Batch-aware KV splits for decode attention (2026-08-26)

The decode attention grid is (KVHeads, splits, batch), but the split
policy only ever looked at the window — it had INT8 special cases and
nothing for batch. At the 4B's ~640-key window it asks for ~10 splits,
which at 64 lanes and 4 KV heads is 2,560 CTAs, roughly fifteen waves on
170 SMs. The extra splits buy no parallelism the batch dimension does not
already provide; they multiply the partial-buffer traffic that the
reducer then reads back, which is why the kernel measured 265.9 us
against a ~102 us KV-read roofline.

Splits are now clamped so (KVHeads x batch x splits) targets two waves.
The value stays constant per (envelope, batch), which is what a captured
decode graph needs. 4B 100-user: 2,571 -> 2,629 tok/s, TTFT 1.77 -> 1.72
s, zero errors.

Standing: 0.8B 6,003 v vLLM 5,958 (AHEAD), 4B 2,629 v 3,390 (-22%).

## 46. Session standing (2026-08-26)

  model  surogate   vLLM   gap
  0.8B      6,003  5,958   +0.8%  AHEAD
  4B        2,629  3,390   -22%
  27B         370    688   -46%

The 0.8B is past vLLM. The 4B closed from -45% at session start to -22%.
The 27B is unmoved and now has a clean diagnosis: it cannot take the
lane raise that paid on the other two — 64 lanes wants 23.3 GB of
runtime reservation against 12.76 GB free after its weights, because
per-lane GDN state at that model size dominates — so its concurrency is
memory-bound at 32 and its deficit is entirely compute. That is the FP8
residency work: Marlin FP8 measured 2.4-2.7x faster on the shapes that
bind it, and the only thing standing in the way is that a derived plane
duplicates a residency already filling the card. Loader-level layout
replacement is the fix.

What actually moved the needle this session, in order of size: the
stale sampler cap (15.3% of device on the fallback path), vendoring
Marlin (1.5-2.3x on decode GEMMs), the lane raise with band width
following it, and the batch-aware KV split clamp. Three of those four
were width constants or routing that degraded silently rather than
failing — which is the pattern worth carrying into the next session.

## 47. Marlin is unstable at wide batches — band pinned to 32 (2026-08-26)

Forty-second runs are not long enough to qualify this engine. A 90 s
confirmation of the 0.8B's 6,003 tok/s died partway with "invalid UTF-8
leading byte in generated token stream"; a 90 s 4B run at the same
settings did not log a fatal but collapsed to 1,212 tok/s with 9,240
truncated streams. Both had shown clean 40 s runs.

Isolation, all 90 s, 100 users:
  0.8B 32 lanes, Marlin on   5,111 tok/s  3,730 reqs  0 errors  CLEAN
  0.8B 64 lanes, Marlin off  5,429 tok/s  3,954 reqs  0 errors  CLEAN
  0.8B 64 lanes, Marlin on   died at ~90 s
  4B   64 lanes, Marlin on   collapsed mid-run

So the fault is Marlin at wide batches, not the lane count and not the
sampler cap (#44 is clean at 32 lanes over 90 s). kMarlinFixedM is
therefore pinned to 32 regardless of lane count: the band serves only
the widths it is proven on and wider rounds take the engine's own
kernels. SUROGATE_SERVE_MARLIN_WIDE=1 restores the 64-wide band for
debugging.

Honest standing, stable configurations only:
  0.8B  5,429 v vLLM 5,958  (-9%)   64 lanes, Marlin off
  4B    needs a 90 s run at 64 lanes with Marlin off; the 2,633 figure
        is a 40 s number on a configuration now known to be unstable
  27B   370 v 688 (-46%)    32 lanes, unchanged

Suspects for the wide-batch fault, in order: the shared Marlin scratch
(gemm_out / a_pad / c_tmp / locks are process-global and sized from the
first derive — a later weight or a wider round can outgrow what the
freeze locked in, and marlin_w8_run's size guards return false rather
than resize, so a partially-written buffer is possible); the locks array
(Marlin's global reduce self-resets it, and a grid change between calls
could leave it dirty); and c_tmp sizing, which is computed from
marlin_fixed_m() at first derive and would be short if the width ever
rose afterwards. All three are consistent with a fault that needs
sustained load and varied batch widths to surface.

METHOD NOTE: every performance figure in this file measured over 40 s
should be re-qualified at 90 s before it is trusted.

Review found one concrete defect while the card was unavailable: the
scratch growth path freed the old gemm_out and a_pad without draining
the stream. The warmup round derives every weight in a single pass and
the vocab head (248,320 rows) dwarfs any layer, so growth fires while
earlier layers' GEMMs are still in flight — freeing under them is a
use-after-free that corrupts whatever is allocated next. Now drains
first. Whether this is the wide-batch fault is unproven: growth happens
during warmup rather than at 90 s, so the timing does not obviously fit,
but the corruption it causes is unbounded in where it lands. Needs a 90 s
run at 64 lanes with SUROGATE_SERVE_MARLIN_WIDE=1 to test.

## 47. A measurement error, and what the numbers really are (2026-08-26)

Two 90-second runs invalidate a batch of this session's reporting.

The 4B at 64 lanes gives 2,633 tok/s over 40 seconds and 2,110 over 90
seconds, in the same build and config. The short window is dominated by
the ramp: lanes are still filling, contexts are short, and attention and
GDN both cost less per token than they do once every lane carries its
full 512+128. The board's vLLM figures are 90-second runs, so every
40-second number this session was compared against a steady state it
never reached. Only 90-second runs go on the board from here.

Second: Marlin is NEUTRAL at 64 lanes (4B, 90 s: 2,110 with, 2,104
without, both clean). Its measured win was at 32 lanes, where the band
sits at M=32 and the exact-T kernels are weakest. At M=64 they match it.
It stays wired — it costs nothing and it is the vehicle for the 27B FP8
work — but it is not what carries the 4B.

Third, and the reason the above got looked at: with Marlin ON at 64
lanes the 0.8B dies with "invalid UTF-8 leading byte in generated token
stream" partway through a 90-second run. With Marlin OFF at 64 lanes,
and with Marlin ON at 32 lanes, the same load is clean. So there is a
real defect in Marlin at 64-wide batches under sustained churn; the
short runs never surfaced it.

Honest standing, all 90-second, all stable:
  0.8B  5,429 (64 lanes, Marlin off)  v vLLM 5,958   -9%
  4B    2,110 (64 lanes)              v vLLM 3,390  -38%
  27B     370 (32 lanes, 40 s)        v vLLM   688  -46%  [needs a 90 s rerun]

The 0.8B's "+0.8% ahead" from #44 does not survive this correction: that
was a 40-second run at 64 lanes with Marlin, which is both the optimistic
window and the unstable configuration. The sampler fix in #44 is still
real and still worth its keep — it is why 64 lanes is usable at all —
but the headline was wrong.

## 48. The wide band is right for the 4B; the 0.8B fault is still unexplained (2026-08-26)

Two corrections to #47, both from 90-second runs.

The wide Marlin band is a large WIN on the 4B and it is stable: 2,685
tok/s over 90 s at 64 lanes, 1,958 requests, zero errors, zero fatals,
against 2,110 with the band pinned to 32. That is +27%, and it reverses
#47's claim that the 4B fails with the wide band — it does not, only the
0.8B does. The earlier with/without-Marlin comparison that read as
"neutral" was measuring the pinned build against itself: with the band at
32 and rounds 64 wide, Marlin never engages either way.

The 0.8B default at 64 lanes (band pinned) is 5,462 tok/s over 90 s,
zero errors — so the sampler fix in #44 is what makes 64 lanes usable,
and that stands.

A lock-array theory for the 0.8B corruption was investigated and is
WRONG. The reduce indexes locks[locks_off] where locks_off is either
blockIdx.x or a smaller derived value, and determine_exec_config returns
blocks_per_sm = 1 on every path, so the grid is exactly sms blocks and
locks_off < sms. The existing sm_count*4 array has 4x headroom. The
change that sized locks by N was reverted before it shipped: it came
from pattern-matching upstream's Python-side workspace formula instead
of reading the vendored kernel's indexing, and it fixed nothing.

So the 0.8B's wide-band corruption under sustained load is still
unexplained. What is known: it needs the wide band AND that model's
shapes AND sustained churn; the 4B with the same band and the same load
is clean over 90 s; the 0.8B at 32-wide is clean. Its distinguishing
feature remains the vocab GEMM's aspect ratio (248320 x 1024), which is
where a next investigation should start — but with the kernel's own
indexing read first this time, not inferred.

Standing (90 s, stable configs): 0.8B 5,462 v 5,958 (-8%), 4B 2,685 v
3,390 (-21%), 27B 370 v 688 (-46%, 40 s provisional).

### #48 follow-up: how to settle the 0.8B wide-band fault (needs a GPU)

Static elimination so far: the lock array is adequately sized (grid is
sms blocks, blocks_per_sm is 1 on every path, locks_off < sms);
use_atomic_add is hardcoded false so the accumulate-into-C path that
would need a zeroed output is never taken; C_tmp at sms * 64 * 256
floats exactly covers the largest config (thread_m_blocks 4 x
thread_n 256); and the sampler workspace plan scales with the same
constant the runtime path uses.

One unexamined candidate remains, in the vendored reduce:

    locks_off = (iters * blockIdx.x) / k_tiles - 1;   // marlin_template.h:422

For blockIdx.x == 0 this is -1, so the taken branch writes locks[-1].
The branch is guarded by part2_mn_tiles < gridDim.x, so whether it is
reachable depends on the problem's tile count against the SM count —
which is exactly what differs between the 0.8B's 248320x1024 vocab GEMM
and the 4B's shapes, and between a 64-wide band (thread_m_blocks 4) and
a 32-wide one (thread_m_blocks 2).

Do not fix this by inspection. The next GPU window should run:

    compute-sanitizer --tool memcheck --launch-timeout 120 \
      surogate-engine <0.8b artifact> --max-concurrency 64 ...

with SUROGATE_SERVE_MARLIN_WIDE=1 under ~60 s of 100-user load. memcheck
names the offending kernel and offset directly. racecheck is the follow-up
if memcheck comes back clean. Budget ~15 minutes of GPU; the run is
heavily slowed by instrumentation, so use a shorter load and fewer users.

Why this is the highest-value item on the board: the 0.8B measured 6,003
tok/s in the wide-band configuration before it corrupted, against vLLM's
5,958. Fixing this one fault plausibly closes the 0.8B cell outright, and
the same band is already worth +27% on the 4B.

## 49. The 0.8B beats vLLM when it runs; the fault is not yet found (2026-08-26)

Seven 90-second runs of the 0.8B at 64 lanes with the wide Marlin band
(SUROGATE_SERVE_MARLIN_WIDE=1):

  6,015  clean      6,078  clean
  4,198  CRASHED    2,836  CRASHED
  6,075  clean      6,101  clean
                    6,046  clean

Five clean runs, all between 6,015 and 6,101 tok/s, against vLLM's 5,958
— the engine is 1-2% AHEAD whenever the round completes. Two runs died
with "invalid UTF-8 leading byte in generated token stream". No
functional code differs between crashing and clean runs; the fault is
intermittent at roughly one run in three.

Two theories tested and REJECTED by measurement, not by argument:

  Lock array undersized. Rejected statically — the grid is sms blocks,
  blocks_per_sm is 1 on every path, locks_off < sms. The change was
  written and reverted before shipping.

  Out-of-bounds locks[-1] from marlin_template.h:422 corrupting the
  adjacent allocation. This write is real (blockIdx.x == 0 gives -1 on
  that branch) and is now guarded by front-padding the allocation, but
  guarding it did NOT change the failure rate: 3 clean / 1 crash over
  four runs, indistinguishable from unguarded. The guard stays as
  defensive hygiene, labelled as such. The fault is elsewhere.

Also relevant: compute-sanitizer memcheck runs clean, but only ~25
requests complete under instrumentation, far below the churn that
triggers it — so a clean memcheck is not evidence here.

Next step is instrumentation of the failure path rather than more
theories: when the frontend rejects a generated token, dump the round's
shape (mixed vs pure decode, graph vs eager, batch width, lane index).
That names the producing path in one crash instead of narrowing by
elimination. Roughly ten lines on a path that costs nothing until it
fires.

Standing: 0.8B 6,046 (wide band, 5 of 7 runs) or 5,462 (default, stable)
v vLLM 5,958; 4B 2,685 v 3,390 (-21%); 27B 370 v 688 (-46%).

## 50. The mixed-round pad race — found, fixed, 0.8B passes vLLM (2026-08-26)

Instrumenting the failure path (record each round's shape; print it in the
worker's fatal line) named the producing round on the first crash:

  invalid UTF-8 continuation byte ... [last round #4820 kind=mixed
  batch=63 prefill_lane=29 lanes=64]

A mixed round with 63 decode rows. batch_bucket_for rounded 63 up to 64,
so exactly one pad row existed, and #30's padding scheme gives a pad row
a duplicate of row 0's ingress — same token, position, KV row, and state
slot. That reasoning held for the KV write, which is idempotent, and
FAILED for the GDN mixers: causal_conv1d_silu_snapshot and
gated_delta_net_snapshot update the lane's state read-modify-write, so
the pad column and row 0 do concurrent RMW on one slot inside a single
launch. The loser's update is lost, the state drifts, and a wrong token
appears in some later round of that sequence — far from the cause, which
is why it read as a Marlin bug. Marlin was never implicated: the wide
band only made rounds faster, so more of them hit the race.

Fixed by capturing per exact decode width instead of a rounded bucket,
which removes padding entirely. Capture is on demand, so only widths that
actually occur cost a graph.

Measured, 0.8B, 64 lanes, 90 s, wide band, three consecutive runs:

  6,072   6,097   6,060 tok/s     zero errors, zero fatals

against vLLM's 5,958 — the engine is AHEAD by 1.7-2.3% and stable. An
interim fix that gated the graph on rows == bucket was also clean (four
runs, 5,749-5,789) but cost 4.5% by dropping non-bucket rounds to eager;
exact-width capture keeps both correctness and speed.

Two rejected theories are recorded in #49 so nobody re-walks them. The
lesson: three sessions of reasoning about Marlin's buffers were worth
less than ten lines that recorded which round produced the bad token.

### #50 follow-up: standing after the fix

  model  surogate   vLLM    gap      runs
  0.8B      6,076  5,958   +2.0%  AHEAD   3 x 90 s, zero errors
  4B        2,661  3,390   -22%           2 x 90 s, zero errors
  27B         370    688   -46%           40 s provisional

The 0.8B is past vLLM on a stable configuration. The 4B is unchanged by
the exact-width fix (2,661 against 2,685 with padding — within run
variance, and now correct), so its deficit is elsewhere: its census puts
GDN recurrent_snapshot at 21.9% near roofline, cutlass prefill at 20.1%,
decode GEMMs at 18.2%, attention at 9.2% still ~2.6x off its KV-read
roofline, and 12% device idle in the host serial path between rounds.
The 27B remains lane-limited by memory and entirely compute-bound.

## 51. The 4B lane sweep, re-run on the fixed build (2026-08-26)

vLLM's 4B advantage is stream count — roughly 100 concurrent against our
64 — so the lane sweep was worth repeating now that the pad race (#50)
and the rounded buckets are gone, since the earlier sweep ran with both.

  64 lanes  2,661 tok/s   (kv 131072)
  80 lanes  2,399         (kv 98304)
  96 lanes  2,396         (kv 98304)

The conclusion survives the fix: 64 is the 4B's optimum and more lanes
cost throughput. Per-stream decode falls faster than lane count rises,
so the aggregate drops. Concurrency is not the lever here; the ceiling
is reverted to 64.

That leaves the two openings the census already named, and nothing else
above a few percent: decode attention at 9.2% of device but still ~2.6x
off its KV-read roofline even after the split clamp (#45) — the
partial-plus-reduce design writes partials to global and reads them back
— and 12% device idle sitting in the host serial path between rounds,
which is the async-scheduler work whose infrastructure #32 already
built. GDN recurrent_snapshot (21.9%) and the cutlass prefill GEMMs
(20.1%) are both near roofline and are not worth attacking.

### #51 follow-up: the residency theory does not explain the 4B

The obvious structural suspicion — we serve the 4B W8-resident (4.80 GiB
loaded) while vLLM serves NVFP4, so we read twice the weight bytes per
decode round — does not survive arithmetic. At 41.6 rounds per second
that is ~200 GB/s of weight traffic against the card's ~1.79 TB/s, so
weights are about 11% of bandwidth and not the binding constraint.
Halving them would not close a 22% gap. (Residency still matters for the
27B, which is lane-limited by memory rather than bandwidth — a different
argument.)

So the 4B's deficit is accounted for, almost exactly, by the two items
already named: decode attention running ~2.6x off its KV-read roofline
at 9.2% of device, and 12% device idle in the host serial path. Together
that is ~21% against a measured 22% gap. Both are real engineering —
a fused flash-style decode attention kernel, and finishing the async
scheduler on the #32 infrastructure — and neither is a tuning knob.

## 52. The 27B lane probe, and what native Marlin residency is actually worth (2026-08-26)

90-second baseline at 32 lanes: 376 tok/s (the 370 on the board was a
40-second provisional; they agree). Above that the model will not start:

  40 lanes, kv 8192   needs 13.95 GB, 12.76 GB available
  40 lanes, kv auto   fails on headroom
  64 lanes            needs 23.30 GB (measured earlier)

Per-lane GDN state dominates at this size, so the 27B is capped near 32
lanes on a 32 GB card while the 0.8B and 4B run 64. Squeezing KV does not
buy the next lane band — 40 lanes is short by 1.2 GB with KV already at
the floor.

This corrects the case for native Marlin residency. The earlier argument
was that making Marlin the resident format frees the derived plane and
that the freed VRAM buys lanes. That is wrong for the 27B: no plane is
derived there, precisely because it does not fit — which is why Marlin
FP8 never reached this model. Replacing the resident layout is
byte-neutral, so it buys no lanes, and the probe above shows lanes were
not going to help much anyway.

What it does buy is the only path to Marlin FP8 on the shapes that bind
this model. Its census: FP8-class GEMMs are 47% of device time on a
nominally 4-bit model, and the binding exact-T kernels (T=17/18,
N=5120, K=6144/17408) run at 412-503 GB/s where a same-class tile in the
same profile reaches 926 GB/s. Marlin FP8 measured 2.4-2.7x on those
shapes in isolation. Since a runtime-derived plane cannot fit, the layout
has to come from the converter and be mapped as the residency by the
loader.

So: still worth doing, still a converter plus loader change, but it is a
kernel-throughput play on 47% of the device, not a memory or concurrency
play.

## 53. The wide Marlin band becomes the default (2026-08-26)

The band was pinned to 32 because a wide band corrupted the 0.8B under
sustained load. That fault was the mixed-round pad race (#50), not
Marlin, and it is fixed. The pin's rationale is gone, so the band follows
the lane ceiling again; SUROGATE_SERVE_MARLIN_NARROW=1 pins it back for
bisecting.

Confirmed on the default configuration with no environment flags: 0.8B
6,051 tok/s over 90 s, 4,406 requests, zero errors, zero fatals. The
env-flag measurement was 6,076, so the flip reproduces it. Every engine
row on the board is now what `surogate serve` does out of the box.

## 54. Head dimension becomes a shape parameter (2026-08-26)

First landing of the multi-architecture plan (design/serve-engine-multiarch.md).

`kGqaHeadDim = 256` was a file-scope constant baked into every decode
kernel and index helper, and the geometries around it were registered as
model-named aliases — Gqa27Geometry, Gqa08Geometry, Gqa4BGeometry. That
is a hard stop at the first architecture with a different head dimension,
which is all of Gemma, GLM and Kimi.

Head dimension is now a template parameter on GqaGeometry, threaded
through the decode kernels, the index helpers and the launcher, and the
registration table names shapes rather than checkpoints:

    Gqa256_24q4   Gqa256_16q2   Gqa256_8q2   Gqa256_16q4

with the checkpoints that use each recorded in a comment. The model-named
aliases remain as compatibility typedefs and disappear as the remaining
dispatchers convert. Adding an architecture whose shape is already
registered is now a config change; adding a new shape is one line, and an
unregistered combination fails the build rather than degrading at runtime.

Behaviour-neutral, as intended: 0.8B 6,022 tok/s over 90 s, zero errors,
against 6,051 and 6,076 on the two preceding builds.

Still to do on this item: KV dtype is a shape property in the design but
remains a parallel code path (separate bf16 and i8 kernel headers selected
at runtime), and the fused flash decode kernel itself is not started —
the geometry work is its precondition, not the kernel.

## 55. The mixed-round corruption: KV pages, not Marlin (2026-08-26)

Root cause of the wrong-token fatals that have shadowed the 64-lane
configuration all session.

A mixed-round graph is captured at a chunk length rounded up to a
multiple of 128, and it writes that whole rounded window — pad columns
included. KV pages are mapped in units of kPagedKVPageSize = **64**, and
only up to the prompt length. So a prompt whose length lands in the upper
half of a 128-block has its pad columns writing past the mapped pages:
548 real tokens map 576, the graph writes 640, and the last 64 columns
land in whatever block-table slots follow — another sequence's KV.

Every observed symptom follows from that. Intermittent, because it
depends on prompt length mod 128 and the loadgen salts every prompt.
Mixed-only, because only the mixed path pairs a 128-rounded window with
an un-mapped tail. And the corrupted token appears in a *different*
lane's stream than the round that produced it, which is why it read as a
Marlin bug for so long.

Fixed by mapping KV for the window the graph actually writes, before
replay: PrefillGraphFamily::chunk_bucket_for exposes the ladder's
rounding, and advance_prefill_mixed materializes to it.

Measured, 0.8B at 64 lanes, mixed graphs ON, four consecutive 90-second
runs: 6,065 / 6,014 / 6,051 / 6,058 tok/s, zero errors, zero fatals.
Against vLLM's 5,958 that is +1.6% and stable at full speed.

Three theories were tested and rejected before this one, all by
measurement rather than argument, and all are recorded so they are not
re-walked: the Marlin lock array is adequately sized (#49); guarding the
real locks[-1] write changes nothing (#49); and an unbanded attention
envelope in the graph is not the cause either — banding it, which this
patch keeps because it matches the proven decode-graph design, still
crashed at batch 62. The one that worked came from instrumentation, not
inspection: recording each round's shape and printing it in the worker's
fatal line named `kind=mixed batch=62/63` every time, and the constant
appearance of near-full batches with a live prefill lane is what finally
pointed at the prefill window rather than the decode batch.

## 56. The async scheduler is the wrong lever, and here is the measurement (2026-08-26)

The plan (design/serve-engine-multiarch.md, item 2) was to overlap rounds:
launch N+1 before consuming N, to recover the 11-12% device idle sitting
in the host serial path. The lifecycle split that enables it is built
(#54 groundwork, launch_ordinary_round / consume_ordinary_round behind
runtime/contract/round_lifecycle.h). Before wiring the executor to it, the
cost of the one thing overlap unavoidably delays — refilling a free lane —
was measured directly, using the burst floor as a proxy, since a burst of
K delays lane refill exactly as an overlap depth of K does.

4B, 100 users, 90-second runs:

  free-lane burst 1   2,661 tok/s   TTFT 1.7 s
  free-lane burst 2   2,174 tok/s   TTFT 3.3 s
  free-lane burst 4   1,708 tok/s   TTFT 5.5 s

Delaying a free lane's refill by a SINGLE round costs 18% of throughput.
The host serial that overlap would recover is worth about 11%. Overlap
therefore loses, and loses more the deeper it goes.

The reason is structural: this engine admits through a GPU unit — a free
lane needs a prefill before it produces anything — so an idle lane is
expensive in a way an idle host microsecond is not. Under 100-user load a
lane is nearly always free, so the scheduler is right to take single
rounds and refill immediately. The 11% idle is the price of keeping 64
lanes full, not waste to be reclaimed.

What this redirects: the 4B's remaining gap has to come from making rounds
faster, not from overlapping them. That is decode attention, still ~2x off
its KV-read roofline. The round-lifecycle contract stays — it is the right
interface for a target to expose and costs nothing — but the executor will
not be driven to overlap on it for this workload shape.

The knob (SUROGATE_SERVE_FREE_LANE_BURST) stays so the measurement can be
repeated on other workload shapes; a batch-style workload with a saturated
queue and no free lanes would flip this result.

## 57. GDN recurrent state moves to bf16 storage (2026-08-26)

The largest single cost in a decode round was the gated-delta-net
recurrent state, and it was being stored twice as wide as it needed to be.

At 32 value heads x 128 x 128 the state is 2 MiB per lane per layer. At 64
lanes across 24 GDN layers a decode round reads and writes ~6 GiB of it.
The snapshot kernel measured 211 us per layer call, which is 268 MB at
1,271 GB/s — 71% of peak, so bandwidth-bound and not fixable by tuning.
It was 22.6% of device time, and because the traffic scales linearly with
batch it is also why raising the lane count never bought throughput.

vLLM stores this state at the model dtype: gated_delta_net_state_dtype
resolves mamba_ssm_cache_dtype "auto" to the activation dtype, i.e. bf16.
We stored fp32. So the comparison engine was moving half the bytes we
were, on the single biggest item in the round.

Compute is unchanged — the state still lives in registers as fp32 and the
delta rule still runs in fp32. Only the HBM representation narrows, at the
one seam where it touches memory: load_qk_lane / store_qk_lane in the
recurrent kernels, and the scalar loads/stores in the chunked
state-passing kernel. The storage type is a named alias, GdnStateStorage,
so a quality-sensitive deployment can put it back to float in one line.

Measured, 100 users, 512/128, 90-second runs:

  4B    2,666 -> 3,015 / 3,024 tok/s   (+13%)
  0.8B  6,047 -> 6,646 tok/s           (+10%)

Correctness checked at temperature 0 before either benchmark: coherent,
factually right answers (Rayleigh scattering, the first six primes). Zero
errors and zero fatals across all runs.

Standing against vLLM: 0.8B 6,646 v 5,958 (+11.6% AHEAD), 4B 3,024 v 3,390
(-11%, was -21%), 27B pending re-measure.

### #57 follow-up: the 27B, and the second-order win

The 27B gains most from bf16 state, and then gains again because the state
is what capped its concurrency.

  32 lanes, fp32 state    376 tok/s   TTFT 26.0 s
  32 lanes, bf16 state    520 tok/s   TTFT 16.1 s   (+38%)
  48 lanes, bf16 state    582 tok/s   TTFT 11.1 s   (+55% over baseline)
  64 lanes                does not fit (headroom check fails after weights)

Per-lane GDN state is what made 40 lanes impossible before (13.95 GB
wanted against 12.76 GB free). Halving it moved the ceiling from 32 to 48,
and the extra lanes are worth another 12% on top of the 38% the narrower
traffic gives directly. This is the same coupling seen everywhere in this
model: its state dominates both bandwidth and capacity, so anything that
shrinks it pays twice.

Board after this change, all 90-second steady state, 100 users:

  0.8B  6,646 v vLLM 5,958   +11.6%  AHEAD
  4B    3,024 v vLLM 3,390   -11%    (was -45% at session start)
  27B     582 v vLLM   688   -15%    (was -46%)

## 58. Post-bf16 census, and two more rejected levers (2026-08-26)

4B census after #57 (100 users, 64 lanes). recurrent_snapshot fell from
211 us to 95.6 us per call and from 22.6% to 11.7% of device, exactly the
halving the narrower storage predicts:

   23.7%  cutlass prefill GEMMs      72.6 us x 17076
   21.5%  marlin decode GEMMs        69.1 us x 16226
   11.7%  gdn recurrent_snapshot     95.6 us x  6394
   10.1%  small fused/elementwise    18.3 us x 28807
    7.9%  gqa decode attention      193.5 us x  2131
    13%   idle

Two levers tested against that and rejected, both by measurement:

  Lane scaling, retried now that state traffic halved. It paid on the 27B
  (32 -> 48 lanes, +12%) but not here: 64 lanes 3,024, 80 lanes 2,680, 96
  lanes 2,675. The 4B stays at 64.

  Attention split target. The wave count driving the split policy is now
  tunable (SUROGATE_SERVE_ATTN_WAVES, default 2). Sweeping it changes
  nothing: 2 waves 3,007, 4 waves 3,023 — inside run variance. The decode
  attention kernel is not split-limited, so its ~2x gap to the KV-read
  roofline needs the fused rewrite, not a knob.

What remains on the 4B is diffuse: GEMMs are 45% of device across two
families, attention is 7.9% at about half of peak bandwidth, and 13% is
the structural admission idle from #56. No single fix closes 11%.

The 27B is the better investment: its FP8-class GEMMs are 47% of device
at 412-503 GB/s against 926 GB/s proven achievable on the same class of
problem, which is one target rather than four.

## 59. FP8 Marlin: probe passed, all-T routing landed, residency needs the tag (2026-08-26)

**Probe.** Marlin FP8 measured against the kernels it would replace, on the
27B's own shapes, on this card, correctness checked (max_rel 0.0036-0.0038):

  shape                     live              marlin fp8        gain
  N=5120  K=6144  (out)     76.4us  412 GB/s   31.3us 1005 GB/s  2.4x
  N=5120  K=17408 (down)   185.4us  481 GB/s   67.3us 1325 GB/s  2.75x
  N=16384 K=5120  (gdn_in)  90.6us  926 GB/s   61.8us 1358 GB/s  1.47x

Those families are 47% of the 27B's device time, so the probe justifies the
work — it beats even the A8 tile that was already the fast path.

**Landed: any-T FP8 Marlin routing.** Below the band the call still goes
through the padded scratch so captured geometry stays fixed. Above it, A
and C pass straight through — x is [k,t] contiguous, which is [t,k]
row-major, exactly Marlin's A, and out is [n,t], exactly its C. This is a
prerequisite for residency replacement, not a nicety: once a weight holds
Marlin bytes there is no other kernel that can read them.

**Attempted and REVERTED: in-place residency replacement.** For FP8 the
packed form is exactly n*k bytes and the scales exactly n*2 — the sizes the
residency already holds — so the repacked layout can be written back over
the original and the plane costs nothing permanent. That is what makes the
27B feasible where duplication never was. It produced garbage on the first
request.

The reason is instructive and is the argument for doing this properly.
Replacement makes the weight's bytes meaningful only to Marlin, but every
decline path in marlin_fp8_run — capture without a cached plane, an
unavailable scratch, a non-contiguous view — falls back to the FP8 kernel,
which then reads Marlin tiles as e4m3. Nothing errors; the model simply
emits noise. Safety here cannot come from "the wired call sites happen to
cover it", because a decline is a runtime property, not a call-site one.

So residency replacement needs the per-tensor layout TAG from
design/serve-engine-multiarch.md item 3: the converter writes Marlin tiles,
the loader records the layout on the weight, and routing dispatches on it,
so a path that cannot serve a Marlin-layout weight is a type error at plan
time instead of a silent misread at run time. The probe says that work is
worth roughly 20% of the 27B's device time; this patch leaves the routing
prerequisite in place and the unsafe shortcut out.

27B verified restored after the revert: 581 tok/s at 48 lanes, correct
output, zero errors.

## 60. The residency layout tag (2026-08-26)

#59 showed that replacing a weight's residency with Marlin tiles is
size-exact and free, and unsafe without a way for the rest of the engine to
know it happened. This adds that way.

`QuantLayout::MarlinTiles` joins the shared weight abstraction in
core/tensor.h — on the weight, not in a target, so any architecture
inherits it by declaring a compute profile rather than by having code
written for it (design/unified-train-serve.md: abstraction work comes
before generation, because the generator emits against these interfaces).

Three pieces:

  marlin_fp8_adopt_residency(Weight&, stream) repacks a weight into Marlin
  tiles in place and stamps the tag. Transient buffers only; nothing
  permanent, because for FP8 the packed form is exactly n*k and the scales
  exactly n*2 — the sizes the residency already holds.

  marlin_fp8_plane_for recognises an adopted weight and returns the weight's
  own pointers as the plane, so no second copy exists anywhere.

  linear_add routes a MarlinTiles weight to Marlin at any T and THROWS if
  Marlin declines, instead of falling through to the e4m3 kernels.

The safety argument is now structural rather than by inspection. Routes gate
on QuantLayout::RowScale; an adopted weight no longer matches them, so a path
that cannot serve Marlin tiles reaches its "unsupported weight format" throw
at plan time. The failure mode #59 hit — tiles read as e4m3, noise emitted,
nothing raised — is unrepresentable: to misread the bytes a route would have
to match a layout it does not accept.

Still to land: the call that adopts. Adoption must cover every consumer of a
weight before it is applied, and gdn_input_proj and attn_input_proj have no
Marlin route yet, so only the linear_add and linear_swiglu families are
eligible today. Wiring those two, then adopting at load time from the
target's declared compute profile, is what turns the 2.4-2.75x the probe
measured into throughput.

## 61. Marlin residency adoption: wired, not yet working (2026-08-26)

All four FP8 consumer families now have a Marlin route, which is the
precondition for adopting a weight's residency: `linear_add`,
`linear_swiglu`, and — new here — `attn_input_proj` and `gdn_input_proj`.
The fused pair needed the GEMM separated from the fusion: Marlin emits the
whole [parent_rows, T] parent and the split becomes a strided copy
afterwards, a few hundred KB against tens of MB of GEMM.

`marlin_fp8_maybe_adopt` triggers adoption from those routes and nowhere
else, which is exactly the safety precondition — a weight only becomes
Marlin-tiled because a route that can read tiles asked for it. It never
adopts during capture, so adoption lands on the warmup pass.

**State: enabling it on the 27B does not work yet.** Three failures so far,
each fixed and each replaced by the next:

  1. "weight holds Marlin tiles but Marlin declined" — an adopted weight
     skips the repack path that allocates the scratch. Fixed by priming the
     scratch at adoption and on the adopted branch of plane_for.
  2. "invalid FP8 weight" — validate_fp8_weight gates on RowScale, which an
     adopted weight deliberately is not. Fixed by adopting before validating.
  3. std::bad_alloc — current. The plan now reserves the fused parent
     (marlin_fused_parent_bytes, zero unless adoption is enabled) and the
     row arithmetic checks out for the 27B (attention 6144*2 + 1024*2 =
     14336; GDN 2048*2 + 6144*2 = 16384), so the reservation is either
     landing in the wrong phase or the arena is short for another reason.
     Unresolved; needs a GPU to bisect.

Everything is behind SUROGATE_SERVE_MARLIN_FP8, and both gates return
false/zero when it is unset, so the default path is byte-identical.

Worth recording plainly: all three failures were named errors at startup.
The same code without QuantLayout::MarlinTiles (#59) produced garbage
tokens and raised nothing at all. The tag is doing precisely what it was
added to do, even while the feature it guards is unfinished.

## 62. Marlin residency finished, measured, and NOT enabled (2026-08-26)

The mechanism is complete and correct; the measurement says do not turn it on.

Completed since #61:

  The arena now names its own exhaustion — request, offset, capacity, and how
  short it fell — instead of throwing a bare std::bad_alloc. That is what
  turned the blocking failure into a five-minute fix, after it had cost a
  debugging cycle as an anonymous exception.

  The fused parent an adopted weight produces gets dedicated growable scratch
  rather than a workspace reservation. Its size depends on the widest call a
  target makes, the arena is planned per phase, and threading a conditional
  reservation through every phase that could see an adopted weight was both
  invasive and wrong on the first attempt.

  validate_fp8_weight rejects QuantLayout::MarlinTiles. Every FP8 route funnels
  through it, so an unwired consumer is now a named error rather than fluent
  nonsense.

  Adopted weights take the exact-M Marlin path. Padding M to the band exists so
  a captured decode graph sees constant geometry, but decode graphs are captured
  per batch size, so t is already constant within each.

Measured on the 27B, 100 users, 90-second runs:

  adoption off (default)                 581 tok/s
  adoption on, linear_add + swiglu       547 tok/s   -6%

**The isolated probe did not translate.** Marlin FP8 is 2.4-2.75x on these
shapes in the bench (#59) and a net LOSS in the serving loop. That is the
caveat this work was gated on — "the 2.4-2.7x is measured on isolated shapes,
not in the serving loop; probe one shape end-to-end before building the full
converter path" — and the probe was run at the wrong altitude: a kernel
benchmark, not a serving measurement. The gap is not explained yet. Candidates
are the exact-M path forgoing whatever the padded band buys in the round, the
fused staging adding a copy the e4m3 route does not pay, and Marlin's advantage
at T=17-18 evaporating once it is one op among many rather than the only thing
running.

Adoption on the two fused projections is additionally still WRONG: it produces
a correct first token and then degenerate decode, isolated by bisect to the
parent-split rather than to adoption itself. It is behind its own switch
(SUROGATE_SERVE_MARLIN_FP8_FUSED) and stays off.

Default path re-verified unchanged at 581 tok/s, zero errors. Both switches
default off, so none of this is live.

What this cost and what it bought: the residency mechanism, the layout tag that
makes misreads unrepresentable, an arena that explains itself, and a measured
answer that the 27B's remaining gap is not closed by this route. The FP8-class
GEMMs are still 47% of its device time at half their achievable bandwidth; the
reason Marlin does not capture that in situ is the next question, and it is a
profiling question rather than an implementation one.

### #62 follow-up: fused adoption removed, not parked

The fused-projection adoption path is deleted rather than left behind a flag.

Two defects were found and one fixed. The parent split assumed a contiguous
destination; the decode path passes views into wider buffers, so it wrote the
wrong bytes — a correct first token followed by degenerate decode. Taking the
stride from the tensor fixes that, and the fix is kept in the split helper's
absence as the lesson: never assume nb[1] == rows * element_size.

The second is structural and is why the path is gone. Adoption changes an op's
kernel selection, so it changes a captured graph's topology, and adopting
between two captures makes the next exec update fail with
cudaErrorGraphExecUpdateFailure. Closing adoption before the first capture (a
distinct signal from the scratch freeze, which is about pointer stability and
happens later) was necessary but not sufficient: the fused route still failed
the same way, and further bisection was not worth it on a feature that measures
NEGATIVE end to end.

Final state, 27B, 100 users, 90-second runs, both verified coherent at
temperature 0:

  adoption off (default)              581 tok/s
  adoption on, linear_add + swiglu    546 tok/s   -6%

No known-defective code remains: what is left is correct and simply slower, so
it stays off. The mechanism — the layout tag, in-place adoption, the exact-M
route, the self-describing arena, the FP8 validator that rejects tiles — is
intact and is what a converter-written Marlin residency would use if the in-situ
regression is ever explained. That explanation is a profiling question: Marlin
is 2.4-2.75x on these shapes in isolation and a loss in the round, and nothing
in this patch series accounts for the difference.

## 63. Why Marlin wins the bench and loses the round (2026-08-26)

Profiled both configurations on the 27B under identical 100-user load, six
seconds of steady state each.

                        adoption off        adoption on
  device busy              5,697 ms            5,818 ms
  device idle                303 ms              182 ms
  fp8_mma_kernel           2,469 ms            1,152 ms
  marlin::Marlin                 0 ms           1,493 ms
  silu_and_mul                83 ms /1,355        94 ms /1,934
  residual_add                 0 ms /    0        28 ms /5,663

Two things, and neither is the kernel being slow.

**The epilogues stopped being free.** The FP8 kernels are fused: the swiglu
path computes gate_up and applies silu-mul in one launch, and linear_add folds
the residual into its epilogue. Marlin computes a GEMM and nothing else, so
each adopted call grows a second pass over its output — residual_add appears
from nothing at 5,663 launches and 28 ms, and silu_and_mul gains 579 launches.
The two ops adopted, linear_add and linear_swiglu, are precisely the two most
fused paths in the model. Of every candidate, those were the worst choices.

**The baseline in the probe was stale.** #59 compared Marlin against
412-503 GB/s exact-T numbers taken from the bd27v census, which predates the A8
batch tile and the other decode work landed since. The FP8 GEMM the 27B
actually runs today averages 213.9 us; Marlin averages 200.3 us. Marlin is
about 6% faster per call, not 2.4-2.75x — the probe was measuring against a
kernel the engine had already stopped using.

Net: GEMM time +176 ms (+7.1%) across +1,664 launches, plus ~40 ms of new
epilogue passes, for -6% throughput. Idle falls (303 ms to 182 ms) because the
device is doing more work, not less.

What this says about where Marlin could still pay: only where the incumbent has
no fused epilogue to lose. That is the plain projections — attn_input_proj and
gdn_input_proj — which is the opposite of what was adopted, and which is also
where the removed fused-split path was headed before it was deleted for
unrelated correctness reasons. Any retry should (a) re-derive the baseline from
a current census rather than a remembered one, and (b) target unfused ops, or
give Marlin an epilogue.

The general lesson is about measurement altitude, and it is the second time
this session: a kernel benchmark answers "is this kernel faster", which is not
the same question as "does the round get shorter". A fused incumbent can be
slower per GEMM and still win.

### #63 follow-up: the unfused projections were tried too

The profile said Marlin can only pay where the incumbent has no fused epilogue,
which points at attn_input_proj and gdn_input_proj. That was implemented — the
stride-correct split, adoption restricted to those two ops, the fused kernels
left on their own fp8 path — and it does not run:

  kv auto, 48 lanes    cudaErrorMemoryAllocation during graph capture
  kv 32768             same
  kv 24576             cudaErrorGraphExecUpdateFailure

The staging buffer these projections need is sized by the widest call — tens of
megabytes at prefill width — and it is allocated during warmup, AFTER the KV
cache has already claimed the headroom from auto-sizing. Shrinking KV clears the
allocation failure and exposes the graph-update failure underneath, which is the
same one the earlier attempt hit and which closing adoption before the first
capture did not resolve.

So the theoretically right target is blocked by two engine-level facts rather
than by the kernel: staging that competes with the KV cache because it is
claimed after it, and a graph-update path that will not accept whatever this
route changes. Both are fixable — stage before KV sizing, and find what actually
differs between the captured and updated topology — but neither is worth doing
before the premise is re-established, because the premise itself is now in
doubt: Marlin is ~6% faster per GEMM here, not 2.4-2.75x, and 6% of the GEMM
share is a small prize to buy with this much machinery.

Reverted to the committed state. The engine is unchanged and the default path
measures 581 tok/s.

## 64. Row tiling at N=5120, and the 27B's real constraint (2026-08-26)

The FP8 launch grid is (output_rows / kBlockRows) * token_tiles, so at decode
and narrow-prefill widths the row tiling alone decides occupancy. At N=5120 a
128-row tile yields 40 CTAs on a 170-SM device — a quarter of the machine — and
those shapes measured 324-334 GB/s where N=16384 reaches 894 GB/s on the same
schedule. o_proj and down_proj are ~17% of the 27B's device time.

Halving the row tile to 64 (80 CTAs) gives 581 -> 596 tok/s. Halving again to
32 (160 CTAs) gives 590, so 64 is the optimum: past that the per-CTA work is
too small to amortise its own setup.

Note the near-miss: the same change applied to the BATCH schedule first was
neutral, because the 27B serves 48 lanes and decode t exceeds the 32-token
batch band. It lands in the production schedule, which serves both prefill and
wide decode.

Also measured, both kept:
  int8 KV     596 -> 604 tok/s, and doubles resolved KV (46,016 -> 89,280)
  bf16 KV     593 for comparison at the same tiling

And measured, both rejected:
  128-token prefill tiles   557 (-8%): wider token tiles cost more occupancy
                            than the weight-traffic they save
  fp4 prefill profile       581 either way: the flag drives the W8 path, and
                            the 27B is NVFP4/FP8 resident, so it is a no-op

**What the numbers say about the 27B's gap.** The board's vLLM figure uses
--max-num-seqs 32, so 688 tok/s is 32 concurrent streams at ~21.5 tok/s each.
Ours is 48 lanes at ~12.6 aggregate-per-lane, and the per-stream decode rate is
comparable — the difference is duty cycle. Roughly 40% of the device goes to
prefill here.

CORRECTION to the sentence that stood here: it claimed NVFP4 showed the same
occupancy problem, its N=5120 calls running 40 CTAs. That was gridX read alone.
The NVFP4 launcher uses a 2-D grid — (output_rows / kBlockN, token_tiles) — so
those calls are (40,6) = 240 CTAs and (80,2) = 160, which is 1-1.5 waves and not
starved. The FP8 launcher is 1-D, which is why its 40 was real and why halving
its row tile paid. NVFP4 needs no equivalent fix, and the 7% it was supposed to
be worth does not exist.

## 65. int8 KV withdrawn: a throughput number bought with quality (2026-08-27)

#64 recorded int8 KV as a win (27B 596 -> 604, and 4B 3,032 -> 3,113). It is
withdrawn from the recommended configuration and from the board.

It is a quality change, and the evidence was in the same runs that produced the
numbers. Asked to name three colors at temperature 0, the 4B answered "Red,
blue, and green." with bf16 KV and "I'm not sure if this is what you're
look..." with int8. That was visible when the number was recorded and was not
acted on.

The engine rows on the board are all bf16 KV now. The honest 27B figure is 593,
not 604, and the gap to vLLM is -14% rather than -12%. vLLM's own 27B row does
run --kv-cache-dtype fp8, so a matched-precision comparison would be a
reasonable thing to construct deliberately — with a quality measurement beside
it, not inferred from a single prompt — but silently adopting reduced KV
precision to close a throughput gap is not that.

The int8 path stays available behind --kv-dtype int8 for anyone who wants the
trade explicitly. What is removed is the assumption that it is free.

### #65 follow-up: the standing rule

Quantized KV is off the table for defaults and for board rows, confirmed by the
owner: int8 KV is accuracy degradation. It remains reachable through
--kv-dtype int8 as a trade a user can choose knowingly.

The generalisation worth keeping: a throughput number bought with output
quality is not comparable to one that is not, so any win from a precision
change has to be read alongside the generated text before it is recorded. The
GDN state move to bf16 (#57) passed that bar — it matches what the comparison
engine stores, and coherence was checked at temperature 0 on two models before
the number went on the board. int8 KV did not, and the failing evidence was in
the very run that produced its number.

## 66. The serve CLI speaks vLLM's option vocabulary (2026-08-27)

The server's flags are renamed to vLLM's, and the old spellings are removed
rather than aliased:

  --max-concurrency   ->  --max-num-seqs
  --model-id          ->  --served-model-name
  --max-context       ->  --max-model-len
  --prefill-chunk     ->  --max-num-batched-tokens
  --kv-dtype          ->  --kv-cache-dtype
  --no-cuda-graph     ->  --enforce-eager

A vLLM command line now transfers directly, which matters most for the thing
this engine is measured against: a benchmark comparison should not require the
reader to translate one side's knobs into the other's. --max-num-seqs in
particular is the number the board's figures turn on — vLLM's 27B row is 32
sequences, ours is 48 — and having both sides spell it the same way makes that
visible rather than buried.

--kv-cache-dtype accepts vLLM's "auto" as bf16. It rejects fp8 with a message
saying so, because a command line copied from vLLM will carry
--kv-cache-dtype fp8 and a generic parse error would send the reader looking
for a typo instead of a missing feature. int8 remains available and remains
documented as costing accuracy (#65).

Error messages name the flag the caller can actually pass, and the bound is
derived from kMaximumConcurrency rather than restated — this message read
"--max-concurrency must be in [1,8]" long after the ceiling moved to 64.

Old spellings are hard errors, verified one by one. The serve options test
moved with them and passes. Bench binaries keep their own flag vocabularies;
they are separate tools, not the server.

## 67. The 4B's fp4 helper kernels resist tuning (2026-08-27)

The fp4 path's helpers are 9% of the 4B's device time and look like pure
overhead around the GEMMs: w4fp4_act_quant_atom 223 ms across 17,076 launches
(4.3%), w4fp4_swiglu_pair 138 ms, w4fp4_split2 110 ms.

The activation quantizer reads each row TWICE — once to reduce the token max,
once to quantize — and with groups <= kThreads each thread re-reads the same 32
bytes it already had. Caching those values in registers so the second pass
replays from them is the obvious fix, and it measures NEGATIVE:

  baseline                       4B 3,032   0.8B 6,692
  cache 2 groups per thread      4B 2,986   0.8B 6,687
  cache 1 group per thread       4B 3,010   0.8B 6,720

Both worse on the 4B; the 0.8B's +28 is inside run variance. The extra
registers cost more occupancy than the saved read returns, which says the
kernel is not read-bound in the way its two passes suggest — at 13 us for a
2.6 MB row it is short enough that launch and occupancy dominate.

Reverted. What this rules out is tuning this kernel from the outside; what
remains open is removing it, by folding the quantization into the producing
rmsnorm's epilogue (the RmsEpilogue template parameter already exists) so the
row is never re-read or re-written at all. That is a plumbing change — the
workspace the codes land in is allocated by the GEMM's dispatch, downstream of
the norm — and it is the only version of this idea with a mechanism behind it
rather than a hope.
## 68

KV cache sizing was blind to the derived weight residencies, so `--kv-capacity
auto` over-committed and the engine died during CUDA Graph capture.

The FP8/FP4 and Marlin planes hold a repacked copy of every W8 weight they
adopt. They are allocated lazily — during graph warmup, or on first use when
graphs are off — which is *after* `resolve_kv_capacity` has already sized and
committed the cache. Measured with a `SUROGATE_SERVE_MEM_TRACE=1` counter:

  4B    derived planes 2,774 MiB + Marlin 4,086 MiB = 6,860 MiB  (1.40x weights)
  0.8B  derived planes   474 MiB + Marlin   770 MiB = 1,244 MiB
  27B   0 MiB — NVFP4-resident, nothing to derive

The policy therefore spent the card down to 72 MiB free and the graphs had
nowhere to go. It surfaced three different ways depending on configuration,
which is why it looked like three bugs: an abort during capture with graphs on,
and — with `--enforce-eager`, where the planes are derived later still —
17,733 requests of silently corrupted output, because a failed derivation is
reported by returning a null plane that callers read through anyway.

Three changes:

  * Sizing projects the residency from the resident weight formats, so an
    NVFP4 or FP8 artifact projects nothing and keeps the capacity it had. A
    new architecture inherits the reserve without naming itself.
  * `DecodeGraphDefinition::capture`, `instantiate` and `upload` throw instead
    of `CUDA_CHECK`. cuda_check calls std::abort(), so the eager-fallback
    catch in prefill_graph.h could never run — it was dead code for exactly
    the failure it was written for.
  * A graph that will not fit now exits cleanly naming `--enforce-eager`
    rather than degrading. Degrading is wrong here: the device has no margin
    left, and the other lazy allocators fail a moment later without saying so.

  4B `--kv-capacity auto` @64: crash -> 3,015 tok/s, 446,656-token cache
  0.8B 6,788 explicit / 6,589 auto · 27B 595 · 4B 3,038 explicit — all err=0

## 69

FP8 (e4m3) KV cache, default on, with a per-layer skip list.

Storage is the raw e4m3 byte with no scale plane, which is what vLLM writes
for `--kv-cache-dtype fp8` when no calibration is present: its k_scale/v_scale
default to 1.0, so its scaled_convert reduces to a cast. Values above 448
saturate rather than rescaling, matching that behaviour.

Compute stays bf16. The codes are widened on the way into the shared tile, so
the MMA, the swizzle and the shared-memory budget are unchanged and the bf16
decode/prefill kernels are simply templated on their cache storage type rather
than forked. The int8 cache needs its own kernel only because it feeds IMMA.
That containment is deliberate: FA3 is known to *lose* throughput on fp8 KV at
large head dimensions, and ours is 256.

Measured, 90 s, 100 users:

  0.8B  bf16 6,837 -> fp8 6,529   KV 3.71 -> 2.96 GiB
  27B   bf16   594 -> fp8   582   KV 46,016 -> 92,096 tokens (exactly 2x)

So it is a memory feature, not a throughput one: a few percent of decode buys
double the cache. The 27B is not KV-capacity-bound at 48 lanes — its
bottleneck is prefill duty cycle — so doubling a cache that was not full
returns nothing there.

Only full-attention layers own KV planes (`plan_cache` is built from
`full_attention_layers`), so a quantized cache structurally cannot reach a
linear-attention layer; the 35B-A3B asserts 10 such layers out of 40.
`--kv-cache-dtype-skip-layers` holds named full-attention layers at bf16 for
the sensitive ones. Verified by size, since bf16 and e4m3 layers occupy the
same two planes: 0.8B 3.71 (bf16) / 2.96 (fp8) / 3.21 GiB (fp8 skipping 0,1).

Not yet supported: `--spec dflash`, whose kv_cache_append_prefix path is
BF16-only and will refuse an e4m3 cache.

## 70

`--spec dflash` now refuses an e4m3 cache at startup rather than mid-round.
Its draft commit runs through `kv_cache_append_prefix`, which validates
`dtype != DType::BF16` and throws; with fp8 becoming the default that would
have surfaced as an exception the first time a draft landed, long after the
server reported itself healthy. Supporting the pair properly means an e4m3
path in that append kernel, which is not written.

## 71

The mixed-round corruption, root-caused: the mixed graph's cache key never
carried the frontier band.

PATCHES.md #55 meant to put the band in the key and passed
`mixed_profile.topology_class`. `graph_profiles_through` builds every profile
as `{begin, end}` and never sets that field, so it is zero for every band, and
the key was `(chunk_bucket, batch)` alone. The first mixed graph captured for a
pair — captured while every lane was young, with the low band's
`max_visible = 512` baked into its decode attention grid — replayed for the
rest of the process. Every lane that later crossed frontier 512 had its
attention truncated inside mixed rounds: a valid forward pass over the wrong
window, which is why the logits were finite and confident and simply wrong.

The key now carries the ordinary profile's index, which identifies the band
exactly. The ordinary decode graphs were never affected: they share one
executable per batch width and re-parameterize per band through
`executable.update`.

Why it hid for so long, in the measurements that finally pinned it:

  * Victims were always lanes past 512, always in mixed rounds, never in
    ordinary decode rounds.
  * Long prompts (lanes start past 512), short generations (lanes never reach
    it), and a diagnostic run with the band edge moved to 1023 (lanes never
    cross it) were all clean — the only clean configurations, and the only
    ones in which a single band covers a lane's whole life.
  * Moving the edge took the 27B from 25 corrupted streams in 300 s to zero;
    restoring the edge and fixing the key does the same.
  * The balanced 512/128 board rows never reach it: their lanes start past
    512. Every board number stood on a configuration that cannot exercise
    this path, which is an argument for a decode-heavy row on the board.

Refused along the way, each by measurement rather than reasoning: the prefill
graph's 128-rounded KV window (#55's hazard on the plain path — real, but not
this), the Marlin wide band (narrow and off both still corrupt), the KV-split
clamp, prefill ownership steals (never happened), double-used KV pages (an
audit stayed silent), the sampler (it faithfully took the argmax of wrong
logits), prompt content (identical prompts still corrupt), and the fp4
activation-quant path (off still corrupts). An occupancy guard that refused
near-full mixed rounds did stop it, at 16.6% of the 4B's throughput — rejected
as a fix, and useful only as the observation that pointed at the mixed graph.

Method note for the next one of these: the toggles that disable one graph
family (`SUROGATE_SERVE_NO_MIXED_GRAPH`, `SUROGATE_SERVE_PREFILL_GRAPH=0`)
corrupted fast at every lane count and were dismissed as "partially graphed
state, not a control". That was wrong — see #72: `PREFILL_GRAPH=0` routes
prompts through the eager prefill, which had its own bug, so the toggle was a
faithful control for a defect that had not been found yet. Two overlapping
bugs with one symptom is exactly when a toggle looks broken. compute-sanitizer
memcheck cannot reach the graph-mode bug (its slowdown caps occupancy below
the batch it needs, and it cannot see inside a captured graph); initcheck
found the eager one in a single run. What worked for this one was making the
failure survivable, attributing each event (row, lane, frontier, token,
logits), and running the factor matrix across GPUs in parallel.

## 72

The eager-prefill corruption: the direct recurrent kernel still read the GDN
state as fp32 after the storage moved to bf16.

`recurrent_bf16_direct_kernel` — the non-chunked recurrent form the eager
prefill takes for an exact-length remainder — kept `float*` state parameters
and an fp32 launcher cast when the state pool became `GdnStateStorage`
(bf16). It therefore addressed a half-size buffer with fp32 strides: reading
past the slot's written extent (compute-sanitizer initcheck: "uninitialized
__global__ memory read of size 16 bytes" at the state load) and writing back
twice the bytes into whatever followed. Every other launcher in the file had
been converted; this one had not.

Only the eager prefill reaches that form steadily: the captured prefill body
runs 128-multiple bucket lengths, which the chunked scan covers exactly, while
the eager body runs exact lengths (545 = 8 x 64 + 33) whose tail is handed to
the direct kernel. That is why `--enforce-eager` corrupted young lanes within
seconds — 22 of 174 requests on the 0.8B board shape — and why
`SUROGATE_SERVE_PREFILL_GRAPH=0` corrupted at every lane count: that toggle was
not "broken", it isolated the culprit, and was misread as noise (#71's method
note is corrected by this).

After: 1 corrupted request in 14,415 on the same shape, initcheck reports no
kernel read of uninitialized state, and the eager path's 916 tok/s (most of it
rejections after the fatal) becomes 6,100.

## Open: a rare 0.8B corruption, ~4 per 100,000 requests

What remains after #71 and #72, measured on the fixed binary:

  graph mode, 0.8B, 512/128, 600 s on two GPUs:  3 events in 81,319 requests
  eager mode, same shape, 300 s:                  1 event  in 14,415 requests
  4B, 27B, same shape, 300 s:                     0 in 18,500 and 4,000

Every victim is in a mixed round, in the high band, with the graph replayed,
and the victim's own frontier a few tokens below the batch maximum (654–676
against 685–688); victims skew late in their 128-token generation. It
predates this session: it is the intermittent 0.8B invalid-UTF-8 fault that
5fa6603e pinned the Marlin band over, and the 600 s matrix here shows the
narrow band does not prevent it (2 events in 30,857 requests), nor does
Marlin off, bf16 KV, the fp4 path off, or 32 lanes — each of those ran too few
requests to separate a 4-per-100k rate from zero. At this rate a single-GPU
run needs 250,000 requests for a ten-event sample, which is the method for
the next attempt: `SUROGATE_SERVE_SURVIVE_CORRUPTION=1` across all eight GPUs
for an hour per factor. With the fatal restored it kills a 0.8B worker about
once per 25,000 requests under 100-user load.

## 73

Historical change: rewrite checkpoints became opt-in to reduce startup memory.
Superseded by automatic, budgeted conversation snapshots allocated on demand; the
separate command-line setting has been removed.

The GDN state pool held two slots per lane plus the prefill scratch slot:
the lane's live state and a rewrite checkpoint from which an edited last
turn can resume instead of re-prefilling its prefix. On the 27B a slot is
48 GDN layers x 48 value heads x 128 x 128 x bf16 = 72 MiB, so at 48 lanes
the checkpoints alone held 3.4 GB, and the minimum runtime reservation
(8.9 GB) dwarfed the KV cache (3.0 GB). That is why lanes above 48 fell off a
cliff on the 27B: at 64 lanes the pool grew to 9.1 GB and `--kv-capacity
auto` was left with 8,576 tokens.

The slot layout is now [0, N) lanes, N scratch, then — only when checkpoints
are enabled — [N+1, 2N+1) checkpoints. Disabled, the pool is N+1 slots, the
checkpoint index is the sentinel kNoRewriteCheckpointSlot, the planner never
desires, captures or defers a checkpoint (a prompt that describes one is
simply dropped — re-prefilling that prefix is slower, never wrong), and any
path that still reached for a checkpoint slot would index past the pool and
fail loudly. Ordinary multi-turn append never used the checkpoint; it
continues on the lane's live state as before.

27B, fp8 KV, `--kv-capacity auto`, KV capacity with checkpoints off:

  48 lanes   92,096 -> 206,976 tokens
  56 lanes             184,384 tokens
  64 lanes    8,576 -> 161,792 tokens

Verified on the new default (checkpoints off), fp8 KV:

  27B decode-heavy soak, 48 lanes, 300 s:   820 requests, 0 errors, 0 fatals
  4B  decode-heavy soak, 64 lanes, 300 s: 3,846 requests, 0 errors, 0 fatals
  board shapes, same cards as the paired rows: 0.8B 7,721 (was 7,666),
    4B 4,368 (was 4,359), 27B 822 (was 827) — unchanged within noise
  27B at 64 lanes (GPU7): 859 tok/s, TTFT p50 5.4 s (48 lanes on the same
    card: 824 tok/s, 8.0 s) — the lane cliff is gone; 64 is now the better
    default for the 27B, and the small gain confirms the 27B is prefill-bound,
    not lane-bound (BENCHMARKS.md, prefill table).

## 74

Qwen3.6-35B-A3B serves on one 32 GB card; the DFlash drafter is optional.

The target was already complete — registry, config (40 layers, 10
full-attention + 30 GDN, 256 experts top-8 plus a shared expert), mixed
Q4/Q5/Q6 routed-expert bindings, and the decode / prefill / small-T sparse
MoE kernels — and BENCHMARKS.md's "~35 GB W8 artifact" note described a build
the bindings no longer request. The committed recipe produces a 22.4 GB
artifact whose resident core fits a 5090 with 8.4 GB left after weights, so
the FreeToken-style expert offload studied for this model is not needed for
it; that design targets the 122B/397B tiers and long-context KV pressure.

What actually blocked conversion:

  * `--dflash-model` was required. The DFlash drafter is a separate
    checkpoint that is not public; the converter now omits the dflash/*
    family when it is absent (889 objects instead of 940) and the 35B
    bindings probe for the family (`has_dflash`, the has_mtp pattern) and
    refuse `--spec dflash` against such an artifact with a startup error
    instead of a missing-object failure.
  * The recipe's exact-source contract addressed tensors in the nested
    `model.language_model.*` dialect while the shard reader folds that to
    `model.*`; the 27B NVFP4 recipe already compared in the folded dialect,
    and the 35B preflight now does the same.

First serve, GPU7, fp8 KV, 64 lanes, checkpoints off, `--kv-capacity auto`
(456,192 tokens), 100 users, 90 s:

  balanced 512/128:        1,596 decode tok/s, 6,384 prefill tok/s, TTFT 2.9 s
  prefill-heavy 2048/16:  13,531 prefill tok/s, TTFT 14.4 s
  coherent at temperature 0; 0 errors, 0 fatals

Also in this entry: `SUROGATE_SERVE_PREFILL_TIMING` now prints a per-family
split of eager prefill (attention mixer, GDN mixer with its in-proj / conv /
recurrent scan / out-proj sub-split, and the MLPs), measured with events
between the ops of the mixed-round body. It exists because nsys would not
finalise a report in this environment (CPU sampling is unavailable at
paranoid level 4, and the session's earlier profiles could not be reproduced).
On the 27B's prefill-heavy shape it reads: GDN mixer 41.9%, MLP after GDN
32.9%, attention 14.3%, MLP after attention 11.0% — the linear-attention
mixers are the largest single cost of 27B prefill, which is the block vLLM
serves with FLA's Triton chunked kernels and where its 2x prefill lead lives.

## 75

**NVFP4 W4A4 GEMMs: split launch so mixed serving rounds reach the TMA schedule (2026-08-27).**

**Symptom.** The NVFP4-native 27B trailed vLLM by 2× on prefill (same card:
5,964 vs 12,089 prompt tok/s) while the W8 0.8B/4B artifacts led. The
per-family prefill timer put 42% of eager prefill in the GDN mixers and half
of that in the input projection, running at ~285 TFLOP/s against ~580 for
the MLP.

**Root cause.** Every W4A4 launcher (`linear`, `attn_input_proj`,
`gdn_input_proj`, `linear_add`) gated the TMA schedule on
`tokens >= 1024 && tokens % 256 == 0`. A serving round is a mixed
`[prefill chunk | decode batch]` GEMM — 1,072 + 5 or 1,024 + 63 columns —
which is never block-aligned, so under load every prefill GEMM on the 27B
fell to the mma ladder (`M128N128Resident`). The balanced board shape
(545-token prompts) never reached the 1,024 floor at all. The W8 artifacts
use a different GEMM family and were never affected, which is why only the
27B was behind.

**Fix.** `ops/linear/nvfp4/nvfp4_w4a4_split.h`: `nvfp4_w4a4_tma_split`
hands the 256-aligned prefix to the TMA schedule and the ragged tail to the
existing mma ladder, with token-major base offsets for the activation
workspace (`K/2` code bytes, `K/16` scale bytes per token) and every output
plane (`rows` elements per token). All four launchers use it; each ladder
now takes raw activation/output views instead of tensors. The floor below
which the whole problem stays on the ladder is `SUROGATE_SERVE_NVFP4_TMA_MIN_TOKENS`
(default 512: the smallest prefix with two M-tiles that still splits the balanced shape's ~590-token rounds). A `static_assert` in `nvfp4_w4a4_tma.cu` ties the TMA
schedules' block-M to the helper's constant.

**Verification.** Op tests gained ragged cases (300, 1,077, 1,300 tokens)
in all four W4A4 suites; they pass at the default floor and at 256
(`ninfer_linear_nvfp4_a4_test`, `ninfer_gdn_input_proj_test`,
`ninfer_attn_input_proj_test`, `ninfer_linear_add_nvfp4_test`; the
linear_add harness sized its buffers from a 1,024-token constant and was
raised to 1,300).

27B, 48 lanes, fp8 KV auto, 100 users, single runs:
| shape | old path (TMA off) | split, floor 1024 | split, floor 256 |
|---|---|---|---|
| prefill-heavy 2048/16, GPU6 | 5,867 prompt tok/s | 6,088 | 6,244 |
| balanced 512/128, GPU7 | 826 decode / 3,303 prefill | 822 / 3,289 | 841 / 3,362 |

The gain is real but small (+4-6% prefill-heavy, noise on balanced) because
the two in-house schedules are close: the GDN input projection runs at 560
TFLOP/s on the TMA schedule and 545 on the mma ladder at ~1k tokens
(`ninfer_gdn_input_proj_bench`, GPU2). The six-card matrix that suggested
+23% was card spread, not the floor - the same-card controls above are the
record. A cuBLASLt block-scaled FP4 matmul
(`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`, CUDA 13.1) on the same card and
shapes reaches 763 TFLOP/s at T=1,024 and 827 at T=2,048 (GDN geometry; MLP
gate-up 825/850; residual 700-790): 1.35-1.45x the in-house W4A4 kernels at
every prefill width. That, and the sequential GDN recurrent scan (23% of the
GDN family's prefill time, where vLLM runs FLA's chunked kernel), are the
27B prefill levers left; see BENCHMARKS.md.

## 76

**NVFP4 W4A4 prefill GEMMs on cuBLASLt's block-scaled FP4 matmul (2026-08-27).**

**Why.** With #75 in, the in-house W4A4 schedules were measured against
cuBLASLt (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`, CUDA 13.1) on the
27B's own shapes: 763 vs 560 TFLOP/s on the GDN input projection at 1,024
tokens, 819 vs 575 on the MLP gate-up, 400 vs 215 on the 5120×6144 residual
at 300 tokens — 1.4–1.9× at every prefill width, and slower only below 64
tokens where the in-house small-T kernels already run at the weight-bandwidth
limit (T=16: 35 µs vs 76 µs).

**What made it free.** The artifact's NVFP4 storage already is cuBLASLt's
layout: codes row-major with K contiguous and even columns in the low
nibble, scales in the canonical 128×4 tile
(`(row%32)*16 + (row/32)*4 + group%4`, K-tiles inner). Nothing is
repacked; `ninfer_linear_nvfp4_cublaslt_test` shows the two paths bit-exact
on identical quantized inputs (max abs diff 0.0000 on all three geometries).
Only the activation scales change: `Nvfp4ScaleLayout::Tiled` makes the
quantizer write the same tiled layout, and the W4A4 workspace pads the scale
interval to 128 rows.

**Route.** `ops/linear/nvfp4/nvfp4_cublaslt.{h,cpp}`: one handle, a 32 MB
workspace and a descriptor/algorithm cache per engine and device (the
workspace holds a stream-K algorithm's barrier flags, so two engines sharing
one wedged the device under multi-model load), keyed by (rows, K,
tokens, ld, accumulate); scale pointers are rebound per call because they
follow the weight, not the shape. `nvfp4_cublaslt_route(tokens)` is true
from `kNvfp4CublasLtDefaultMinTokens` (64) up; `SUROGATE_SERVE_NVFP4_CUBLASLT=0`
disables it and `SUROGATE_SERVE_NVFP4_CUBLASLT_MIN_TOKENS` moves the
threshold. The five W4A4 families use it: `linear` (whole problem),
`attn_input_proj` (four row-sliced calls straight into q/k/gate/v — the
slices are 128-aligned so the scale tiles cut cleanly), `gdn_input_proj`
(qkv and z), `linear_add` (`beta = 1` on the residual, in place), and the
fused MLP, whose plan already runs T > 48 as a plain linear plus `silu_mul`
and now prefers that path at T = 1024 as well when the route is on.

**Verification.** All six NVFP4 suites pass with the route on and with it
disabled (`SUROGATE_SERVE_NVFP4_CUBLASLT=0`); the workspace high-water
checks stay exact because the padded scale interval is planned and used
identically on both paths.

27B, 48 lanes, fp8 KV auto, 100 users, same card per shape, one run each:
| shape | route off | route on | delta |
|---|---:|---:|---:|
| prefill-heavy 2048/16, GPU3 (prompt tok/s) | 6,139 | 6,528 | +6.3 % |
| balanced 512/128, GPU4 (decode / prompt tok/s) | 672 / 2,687 | 717 / 2,869 | +6.7 % |

Consistent but far below the kernel-level 1.4–1.9×: a 1,024-token chunk
takes ~150 ms end to end on the 27B and its GEMMs, even at the old speed,
are only ~55 ms of that. The prefill family timer's `in_proj` bucket (50 %
of the GDN family) therefore holds more than the GEMM; the next step is the
post-#76 breakdown, taken eager on the same shape.

## 77

**Long prompts killed the worker: the mixed prefill window was mapped past the request's KV entitlement (2026-08-27).**

**Symptom.** Four users sending ~2,200-token prompts (or a hundred sending
~4,200) took the worker loop down within seconds: `engine worker loop fatal:
Paged KV materialize extent is outside entitlement [kind=mixed …]`, every
in-flight request failed. The board's 2,146-token loadgen prompts never hit
it.

**Root cause.** #55 made the mixed round map the whole 128-rounded chunk
window before replay — the graph writes its pad columns, and unmapped pad
columns were the mixed-round corruption. The window was clamped to the KV
capacity but not to what the request owns: admission reserves
`pages_for_tokens(prompt + output − 1)` in 64-token pages. Whenever the
tail chunk's 128-rounding crosses into a page the request does not own
(prompt length mod 128 decides), `materialize_pages` throws and the round
dies. 2,146 → tail 98 → rounds to exactly the last owned page; 2,200 →
tail 152 → one page past it.

**Fix.** `request_plan_impl.h` reserves
`max(prompt + output − 1, round_up(prompt, 128))` (capped at capacity) — at
most two extra pages per request — so the graph's window always lies inside
the entitlement. The throw stays as the invariant check.

**Verification.** Before the fix, four users with ~2,200-token
prompts killed the worker within seconds (3 ok / 304 errors) and a hundred
users with ~4,200-token prompts within one round (1 ok / 16,861 errors).
After it: 2,200 tokens at 4 users — 80 ok, 0 errors; 4,200 tokens at 100
users, `--max-num-batched-tokens 4096` — 201 ok, 0 errors, 6,869 prompt
tok/s (27B, GPU7). The throw now reports the requested, mapped and entitled
page counts so a recurrence is diagnosable from the log line.

Also in this change: the prefill family timer gained a seven-way GDN
sub-split (norm+control, input projection, conv, column extract, chunked
scan, gated norm, output projection) in both prefill paths — the plain
`run_layers` path had no sub-laps at all, which is why one-user runs printed
none.

## 78

**FP8 W8A8 prefill GEMMs on cuBLASLt (2026-08-27).**

**Why.** The 27B keeps its GDN input projection (16384×5120), attention QKV
(14336×5120) and both output projections (5120×6144) as FP8-row weights
(`FP8_E4M3FN_ROW_BF16S`) on the in-house W8A8 kernel. Nsight Compute over a
one-user prefill puts that one kernel at **52 %** of the chunk (529 µs
average), ahead of the cuBLASLt NVFP4 MLP GEMMs (25.6 %); it runs at ~330
TFLOP/s in the engine where cuBLASLt's FP8 GEMM does 651–750 at the same
shapes.

**Route.** `ops/linear/fp8/fp8_cublaslt.{h,cpp}` and
`fp8_cublaslt_finish.cu`. cuBLASLt on this device only accepts scalar FP8
scales (the outer-vector modes return INVALID_VALUE / NOT_SUPPORTED), so the
GEMM accumulates the raw e4m3 codes — the artifact's weight codes and the A8
quantizer's per-token activation codes, both consumed as they are — into an
fp32 staging, and a finish kernel applies the weight's per-row bf16 scale and
the activation's per-token fp32 scale exactly once, adding the residual for
`linear_add`: the in-house epilogue's arithmetic with cuBLASLt's
accumulation. `Fp8A8Workspace` carries the staging (sized by the largest
output segment; the four plans reserve it when the route applies), and the
four A8 launchers (`linear`, `attn_input_proj` with its four 16-aligned row
segments written straight into q/k/gate/v, `gdn_input_proj` with qkv and z,
`linear_add` accumulating into the residual) take it from
`kFp8CublasLtDefaultMinTokens` (128) up. `SUROGATE_SERVE_FP8_CUBLASLT=0`
disables the route, `SUROGATE_SERVE_FP8_CUBLASLT_MIN_TOKENS` moves the
threshold.

**Verification.** The FP8 suites (`ninfer_linear_fp8_a8_test`,
`ninfer_linear_fp8_a16_test`, `ninfer_linear_add_fp8_test`, and the FP8 cases
of `ninfer_attn_input_proj_test` / `ninfer_gdn_input_proj_test`) gained
ragged 300- and 1,077-token cases and pass with the route on and with
`SUROGATE_SERVE_FP8_CUBLASLT=0`.

27B, 64 lanes, `--max-num-batched-tokens 4096`, 100 users, same card per
shape, one run each:

| shape | route off | route on | delta |
|---|---:|---:|---:|
| prefill-heavy 2048/16, GPU6 (prompt tok/s) | 6,619 | 7,339 | +10.9 % |
| balanced 512/128, GPU5 (decode / prompt tok/s) | 949 / 3,797 | 960 / 3,841 | noise (decode batches stay below the threshold) |

Less than the kernel ratio promises, and the route-on profile says why: the
finish pass is only 4.7 % of the chunk (a bf16 staging is not worth the
rounding), while the in-house FP8 kernel still holds 10.6 % on the tails
below the threshold. The threshold is 65 — one above the concurrency cap, so
a decode round never takes the route: at 64 the decode rounds did, and since
the workspace plans size the staging from `max_tokens`, every engine died at
startup with "workspace arena exhausted". Per-window laps then showed the
remaining 27B deficit is not kernel time at all (see BENCHMARKS.md): single
stream the engine is within 12 % of vLLM, and the 1.6× gap at 100 users is
vLLM batching several prompts per prefill step.

## 83

**The 4B artifact carried 8-bit weights where vLLM's carried 4-bit (2026-08-27).**

**Symptom.** The 4B was the one model the engine lost on throughput: 3,218
decode tok/s against vLLM's 4,246 on the same card and shape, while winning
TTFT 70 ms to 239 ms. Nsight put the Marlin W8 GEMMs at 52 % of decode time
— our artifact was 5.26 GiB of W8G32, vLLM's an NVFP4 export.

**Fix.** A converter for `AxionML/Qwen3.5-4B-NVFP4`, a ModelOpt export whose
one checkpoint supplies the whole artifact: NVFP4 blocks pass through
untouched (fused q,k,gate,v and qkv,z the way the W8 recipe fuses them),
`in_proj_a`/`in_proj_b` are decoded back to BF16, the tied embedding is
re-encoded W8 for the byte-wide head. 3.56 GiB, and a new
`Qwen35Nvfp4Mixed` weights profile keyed on `weights_id == "nvfp4-mixed"`.

Two traps, neither of which announces itself in the served text — the model
answers, it just answers wrongly, which reads exactly like a kernel bug:

  - ModelOpt writes `weight_scale_2` and `input_scale` as **multipliers**
    (`amax/(448*6)`). The runtime's `weight_scale_divisor` /
    `input_scale_divisor` are the compressed-tensors convention the 27B
    recipe reads: block scale is `divisor * max_abs / 6` and the GEMM undoes
    it with `alpha = 1/(input_div * weight_div)`. Passed through unchanged,
    every GEMM was off by the square of the scale.
  - the convolution ships channel-major `(8192,1,4)`; the artifact stores it
    tap-major `(4,8192)`. The direct-object path reshapes, and a reshape
    reinterprets those bytes instead of permuting them. The W8 recipe has
    the transpose; the NVFP4 one had dropped it.

Both were found by decoding the written artifact back and diffing it against
the checkpoint — weights, block scales and divisors are bit-exact now. Do
that before reading anything into what a converted model says.

**Result.** 4,942 decode / 19,767 prefill tok/s, TTFT p50 45 ms: **+54 %**
over our own W8 artifact and **+16.4 %** over vLLM, at 5.3× its TTFT.

## 84

**Every fused NVFP4 op was gated to the 27B's geometry (2026-08-27).**

**Symptom.** The new 4B NVFP4 artifact would not load: `attn_input_proj
workspace: unsupported NVFP4 profile`, then the same for `gdn_input_proj`,
`linear_add` and `linear_swiglu` in turn. Each op checked its weight against
one registered shape (14336/5120 attention, 16384/5120 GDN, 34816/5120 MLP,
5120/6144 and 5120/17408 residual) because that is where its in-house W4A4
ladder is instantiated.

**Fix.** Keep the ladders registered-only and send everything else through
cuBLASLt, which is generic in n and k (#76 already routes W4A4 from 64
tokens up). `is_nvfp4_generic_problem` (n % 128 == 0, k in {2560, 4096,
9216}) admits a shape; then:

  - the attention and GDN input projections quantise once and issue one
    row-sliced GEMM per output segment, with the split taken from the output
    views rather than baked constants — the 128-row alignment the tiled
    scale plane needs holds for 4096|1024|4096|1024 and 8192|4096
  - `linear_add` and the plain linear resolve generic shapes to W4A4 at
    every T: there is no A16 ladder for them to fall back to
  - `linear_swiglu` GEMMs into a BF16 plane and folds it with `silu_mul`
  - the GDN conv snapshot/record paths project-then-conv

The trap is in the plan, not the kernels: the conv snapshot capacity for W8
returns **zero** below 17 columns because W8 has a fused conv kernel there.
NVFP4 has none, so its generic path always materialises the projected plane
and its capacity has to carry it — otherwise the arena is short by exactly
one plane (`request 20480 bytes at offset 17664 exceeds capacity 21760`)
the first time a narrow snapshot runs.

The 27B keeps every fused kernel it had; its registered paths were
re-verified unchanged after the change.

## 85

**Speculation was capped at eight lanes, and two plan bugs sat behind it (2026-08-27).**

**Symptom.** `--spec mtp` refused any serving concurrency: at 96 lanes the
engine died at startup with `GDN replay record capacity exceeds eight rows`.
Lifting that cap exposed two more failures, both at startup — a
`cudaErrorStreamCaptureUnsupported` from `cudaMalloc`, then
`workspace arena exhausted: request 2703360 bytes at offset 338432 exceeds
capacity 338184`.

**Fixes.**

  - The replay row table was `GdnReplayFoldKernelRow row[8]`, and the two
    validation constants mirrored it. Nothing in the fold kernel needs the
    bound — it indexes rows with `blockIdx.y` — so the table is
    `kMaximumBatchColumns` wide now: 1 KiB of the 32 KiB a launch may carry
    as parameters.
  - Both cuBLASLt routes build their handle and 32 MiB workspace on first
    use, and a first use inside a graph capture cannot `cudaMalloc`. The
    ordinary families happen to touch the routes eagerly first; the MTP
    verify family's first NVFP4 GEMM is inside its own capture. Prewarm both
    in the program constructor, before `prepare_graphs`.
  - `snapshot_capacity` adds the FP8 route's fp32 staging to the plan;
    `record_capacity` did not. A record round wide enough to take the route
    (65 columns, and a verify batch is `lanes x (1 + draft tokens)`) then
    asked for staging nobody had planned. Unreachable before, because every
    caller of the record path ran below the threshold.

**What it bought, and what it did not.** Speculation is real on this model:
76.8 % of drafts accepted, 1.77 tokens per round at one draft token, and at
eight lanes +33 % (d=1), +48 % (d=2), +55 % (d=3). It still loses the
100-user board, for a reason that is memory rather than acceptance — it
reserves a second GDN state slot per lane (171 MB against 99), so the 27B
fits 48 lanes with it instead of 96. 48 lanes + d=1 measured 885 tok/s
against the 96-lane control's 996, which is what the round-cost model in
BENCHMARKS.md predicts. Until the shadow slot goes, `--spec mtp` belongs to
low-concurrency serving.

Also measured and reverted: rounding the prefill chunk ladder to 64 instead
of 128. A 552-token prompt runs a 640-column graph, and those 88 pad columns
are 7.5 % of the second at 114 us each — but the finer ladder measured
+2.8 % once and −1.2 % with the cards rotated, and cost the 4B 3.6 %.

## 87

**The 27B lost on weight format, and the fix needed the GDN pair unfused (2026-08-28).**

**Symptom.** The 27B was the one model behind vLLM (976 against 1,039), and
every scheduling lever had been measured and rejected: prompt batching is
algebraically a no-op under the round-cost model, lane sweeps 72-104 moved
nothing, MTP speculation costs more lanes than it earns, a finer chunk ladder
was noise. What remained was the 114 us column — and Nsight had already said
where it goes: the in-house FP8 GEMMs are 52 % of a prefill chunk at 651-750
TFLOP/s where the NVFP4 ones reach 827.

**Root cause.** Our artifact kept the attention and GDN projections FP8-row
only because `unsloth/Qwen3.8-27B-NVFP4` exports them that way.
`sakamakismile/Qwen3.8-27B-MTP-NVFP4` — the checkpoint vLLM itself is served
from on this board — quantises every language linear, ignore list the vision
tower alone, and carries the bf16 embedding, lm_head, MTP block and vision
tower besides. One checkpoint, whole artifact.

**The obstacle, and why it was not worked around.** The GDN input projection
fuses `in_proj_qkv` and `in_proj_z` into a 16384-row object, and an NVFP4
object carries one weight divisor. This export gives the two sources different
weight global scales (layer 0: 6176 against 11264). Restating one half onto the
other's divisor measures ~2 % mean relative error with 93 % of its values
moving — a second quantisation of every GDN gate weight. That is a quality
trade, so the halves stay apart instead:

  - `gdn_input_proj_split` and its `_conv_snapshot_split` / `_conv_record_split`
    twins run the projection as two GEMMs. The cuBLASLt route already issues
    two row-sliced GEMMs for the fused weight, so nothing is lost; snapshot
    projects into the shared plane, record into the caller's, and both take the
    existing projected convolution.
  - `SplitQkvZGdnInputProjectionPayload` carries the pair — a third
    arrangement, distinct from the Q4/Q5 `qk|value_z` split.
  - `is_nvfp4_generic_problem` admits k=5120 for the halves. **It now excludes
    registered shapes explicitly**, and that guard is the point: without it,
    admitting 5120 would have pulled the 27B's own 34816x5120 MLP off its
    in-house small-T ladder onto cuBLASLt at every token count, which is slower
    below the route's threshold.
  - the converter's `--resources-from` borrows the frontend resources from an
    existing artifact: this export is the MTP+vision variant and its
    `tokenizer_config.json` does not satisfy the target's Qwen3.6
    prefix-semantics check, while its weights are the same model.

**Result.** Weights 18.98 -> 15.16 GiB, so KV holds 1,471 pages instead of 931
and 99 sequences run instead of 84. Two passes, cards rotated: **1,330 tok/s
against vLLM's 1,039 (+28 %), and +37 % over our own mixed artifact**, at
170 ms TTFT against 8.26 s. Every object decodes bit-exact against the
checkpoint. 128 lanes is the configuration — decode ties 96 lanes, TTFT is
2.4x better.

The lesson at two scales now: on this hardware the weight format is worth more
than every scheduling lever put together. The 4B gained 54 % from it (#83), the
27B 37 %, and in both cases the levers ranked above it moved nothing.

## 88

**Finishing #54: one geometry registry, and the "unregistered shape fails the
build" claim made true (2026-08-31).**

**Symptom.** The header comment in `ops/kernel/gqa_attention_geometry.cuh` stated
the invariant #54 set out to establish — *an unregistered shape is a build error
at the dispatcher, never a silent fallback to a slower path* — and none of it
held. #54 parameterised the geometries but left every dispatcher a hand-written
if-chain, each ending in an unconditional `Gqa35Geometry` arm. Nothing was a
build error, nothing was checked at the dispatcher, and the fallback was not to
a slower path: the kernels bake the head counts into their addressing, so a
shape that reached the last arm would have been served by the 16q2 kernel's
strides — wrong numbers and out-of-bounds loads.

**Cause.** The shape list existed in four hand-maintained copies that had to
agree: the geometry header, the decode if-chain, the prefill if-chain, and
`kv_heads_for_q_heads` / `kv_heads_for_pair` in the wrapper. Only the wrapper's
copy actually gated anything, so the launchers' fallback was masked as long as
the copies agreed — and keeping them agreeing is what patches #13 and #18 were
each doing, one site at a time. `gqa_attention_split_capacity` was a fifth copy
keyed on the query count alone, which is not a shape: it sizes the split buffers
the launcher writes, and two shapes sharing a query count need not share
`DecodeSplitScale`.

**Fix.** One registry, `SINFER_GQA_FOR_EACH_GEOMETRY`, next to the registrations.
Everything else is generated from it: `gqa_dispatch_geometry` (exact
head-dim/query/KV match), `gqa_dispatch_kv_geometry` for the append kernels that
read only the head dimension and KV count, the wrapper's shape resolution, and
the `extern template` block in the decode dispatcher. No arm falls through — an
unregistered shape throws naming all three counts and pointing at the header.
`split_capacity` takes the KV count and resolves through the same registry as
the launcher. A `static_assert` holds the property the head-count-only dispatch
depends on: registered shapes are distinct in (query heads, KV heads).

The two failure modes the header now promises are both real. A shape registered
without its translation unit is an undefined reference at link, which is why the
per-shape decode files are now named for the shape they instantiate
(`gqa_attention_decode_gqa256_24q4.cu` and friends) and the model-named
compatibility typedefs — `Gqa27Geometry`, `Gqa35Geometry`, `Gqa08Geometry`,
`Gqa4BGeometry` — are gone, as #54 said they would be once the last dispatcher
converted. A shape nobody registered throws at the dispatcher; it cannot be
a build error, because the shape arrives in tensor dimensions at runtime, and
the header now says so rather than claiming otherwise.

**Result.** Behaviour-neutral by construction: every dispatch arm resolves to the
shape the old chains resolved to, checked arm by arm. `sinfer_gqa_attention_test`
passes, with a new registry-driven case asserting that all five registered shapes
are admitted and that unregistered ones (32q8, 12q4, 8q4, 16q8) are refused —
driven off the macro, so registering a shape extends the coverage by itself.

Still hand-maintained, and worth the next pass: `kHeadDim = 256` is a file-scope
constant in the wrapper (with `kExpectedScale` its 1/sqrt(256) shadow) and
`kGqaPrefillHeadDim` its prefill twin, so the head dimension is a registry
parameter that only the kernels honour; the numerical geometry table in
`test_gqa_attention.cpp` still lists four shapes by hand and does not cover
Gqa256_16q4; and `gqa_attention_resolve_route` picks the chunked route on
`q_heads == 16`, a policy keyed on half a shape.

## 89

**The plain prefill path had #55's page overflow too, and the entitlement assumed 128-aligned chunk starts (2026-09-01).**

#55 called its KV-page overflow "mixed-only, because only the mixed path
pairs a 128-rounded window with an un-mapped tail". The plain prefill graph
pairs them identically: `try_prefill_graph_chunk` replays a body that writes
its whole 128-rounded bucket, pad columns included, and admission maps pages
only to the prompt. Whenever `bucket > ceil(L/64)*64` the pad tail wrote
past the mapped pages. Measured on gemma-3-270m at ten prompt lengths, the
rule predicted every one: 20, 60, 130, 259, 400, 520 and 799 tokens wrong,
100, 200 and 984 right. On a cold engine this is the "first request is
fluent nonsense" symptom every bring-up on the branch had been verifying
against with a single request. #55's own claim stands corrected here rather
than rewritten there.

Mapping the rounded window before the chunk (as `advance_prefill_mixed` has
done since #55) exposed the second half. The entitlement #77 reserves is
`max(prompt + out - 1, roundup128(prompt))`, rounded from cursor zero — it
assumes every chunk starts 128-aligned. A prefix-reuse follow-up or a
rewrite-checkpoint restore starts at an arbitrary frontier, and a chunk at
cursor c reaches `c + roundup128(prompt - c)`, up to `prompt + 127`. With a
short output budget the mapping then fell outside the entitlement, and that
throw is deliberately fatal (#77 keeps it as the invariant check), so a
multi-turn chat with `max_tokens` under about 120 took the engine down.
Reproduced on qwen3.5-0.8b: base 569, prompt 603, out 16 → pages=11
mapped=10 entitled=10, worker loop fatal, every later request 503.

Fixed in three places, and the invariant now lives where the write is:

- `PrefillGraphFamily::graph_prefill_reach(prompt) = prompt + 127` is what a
  request is entitled to, and `test_prefill_graph_reach` pins the lemma
  exhaustively (every cursor of every prompt up to 4096, unaligned
  capacities included) and the two recipes that killed the engine.
- `try_prefill_graph_chunk` and `try_mixed_graph_chunk` refuse a bucket
  that would run past capacity and fall back to the eager body, which writes
  exactly the real tokens. The caller's mapping
  (`materialize_graph_chunk_window`, now one helper for both drivers) is a
  hit-rate optimisation, never a correctness gate, and never maps past
  capacity.
- The block-table row is exactly `page_count(capacity)` wide with no bound in
  the append kernel, so a bucket past capacity would otherwise have written
  into the next lane's page ids (explicit `--max-model-len` need not be a
  multiple of 128). The refusal above closes that on both paths.

Same day, tinyllama's mlp down {2048, 5632} fell through the W8 linear_add
plan's catch-all into the k=4096 route table, whose exact-T and medium
split-K schedules bake (rows, k) and selected the bake with a bare
`if (k == 4096) else 6144`: eager T=21 silently ran the 4096 bake over 5632
input rows; graph capture at T=128 threw and was fatal behind a message
blaming memory. An unbaked (rows, k) now takes the extent-agnostic table,
and both launchers refuse rather than borrow, naming rows and k.

Verification discipline changed with it: one request against a cold engine
is not evidence. Repeat it, cross the threshold the change is about, and
diff against HF over the same artifact.

## 90

**tinyllama's mlp down {2048, 5632} gets its exact-T bake, and the W8 linear_add stack closes two latent gaps (2026-09-01).**

#89 moved the shape off the 4096 bake and onto the extent-agnostic table,
which sends every T from 2 up to the runtime-tiled `MmaR32C128`. Every other
registered geometry has an exact-T table over the C=32 batch band (#28/#29),
and the exact-T launcher is `Hidden`/`Rows`-parameterised, so the shape
lacked a bake for no reason but history. `make_launchers<5632, 2048, 32>`
adds it: 11 groups of 512 at `KWarps=8`, the same schedule the 2048x2048 and
1024x3584 tables use, and no new shared-memory shape (storage is
`Hidden`-independent).

Measured on an idle RTX 5090 with `sinfer_w8_linear_add_bench --k 5632`
(cold cache, 5 warmup, 30 repeats, medians; the timer quantises at 2.048 us):

| T  | splitk_mma_exact_t | mma_r32_c128 | ratio | simt_r8_c4 |
|----|-------------------:|-------------:|------:|-----------:|
| 2  | 20.5 us (600 GB/s) | 86.0 us (143 GB/s) | 4.2x | 36.9 us |
| 3  | 20.5 | 86.0 | 4.2x | 43.0 |
| 4  | 20.5 | 86.0 | 4.2x | 32.8 |
| 6  | 20.5 | 86.0 | 4.2x | 47.1 |
| 8  | 22.5 (551 GB/s) | 86.0 | 3.8x | 34.8 |
| 12 | 24.6 | 86.0 | 3.5x | 45.1 |
| 16 | 24.6 (511 GB/s) | 86.0 | 3.5x | 53.2 |
| 17 | 24.6 | 86.0 | 3.5x | 86.0 |
| 24 | 26.6 | 86.0 | 3.2x | 67.6 |
| 32 | 30.7 (419 GB/s) | 86.0 (150 GB/s) | 2.8x | 77.8 |
| 33 | -- | 86.0 | | 127.0 |
| 48 | -- | 88.1 | | 108.5 |

Decision rule: keep the bake where it beats the runtime tile at every T of
the band, trim the band to the crossover otherwise. It wins everywhere, so
the route is `{1 SimtR8C4} {2..32 SplitKMmaExactT} {33..1024 MmaR32C128}
{1025.. MmaR48C128}` (`kR2048K5632Routes`). Which alternative each half of
the band is judged against differs, and the bench cannot see the difference
because it links with Marlin disabled: T=2..16 is batch decode, where the
plan route is what the engine runs and r32c128 is the incumbent; T=17..32
belongs to the Marlin band in the engine whenever a plane exists (5632 % 64
== 0, so one does; warm-cache `sinfer_marlin_w8_bench` on the same shape:
T=16 10.3 us, T=24/32 12.3 us, T=48 16.4 us), and the bake there is only the
fallback for the plane-budget and capture refusals -- where it beats the
r32c128 it replaces by 2.8-3.5x. Same shape of band as the q08/q2b/q4b
tables, for the same reason.

Two latent defects surfaced while wiring it, both closed the same day:

- `ops/linear`'s MMA route refused `k % 256 != 0` (the 16-byte cp.async of
  each `k/16`-byte scale row is aligned only then), but `linear_add`'s MMA
  launcher launched the identical kernel with no check, and the plan comment
  claimed the ops/linear rule covered it. The constant now lives in
  `w8_launch.h` (`kW8MmaScaleRowAlignmentK`), both launchers test it per
  launch, and the plan is keyed on the table the shape takes: a registered
  shape whose table has an MMA band fails to compile with a misaligned k,
  and an unregistered one is refused by name from `resolve_plan`. The rule
  is per-table, not per-k, so a SIMT-only table for an odd-k shape (ops/linear
  serves EmbeddingGemma's 1152 that way) stays possible. The test drives
  `mma_r32_c128` and `mma_r48_c128` directly with a k=1152 fixture: without
  the guard both launched silently (no fault at T=8 -- the failure mode is
  wrong scales, not a trap).
- The wrapper's W8 shape gate restated the plan's list and had drifted:
  gemma-3-270m's {640, 1024|2048} were admitted by the plan (and validated
  at load through `linear_add_workspace_capacity_bytes`) and refused by the
  wrapper at every T. Nothing noticed because gemma3's leaf runs
  `linear` + `rmsnorm` + `residual_add`, so the fused op it validates is a
  path it never runs. The plan exports the one list
  (`w8_linear_add_registered_shapes`), the wrapper consults
  `w8_linear_add_admits`, and the conformance test iterates the list; the
  {640, *} cases are the first numeric exercise of the fused op at 640 rows,
  and with the {1024, *} cases past T=1024 the first of `MmaR48C128` with
  `rows % 48 == 16` (the q08/q2b starts also move from {5, 129} to the live
  band edges, so T=32/33 of the #28/#29 bakes is finally sampled).

The exact-T launcher's `(rows, k) -> table` selection is a table too now
(`kExactTables`, one entry per baked geometry, asserted unique), exported as
`w8_linear_add_exact_t_last_cols/covers`. `sinfer_linear_add_w8_a16_test`
checks both directions for every registered shape and every T to 1100: a
`SplitKMmaExactT` band is covered by a table (the #89 fall-through), and
every baked T is routed to its bake (no dead bakes); the medium split-K and
decode bakes stay the 35B's. The bench's `--k` accepts anything registered at
2048 rows and its exact-T candidate row exists only where a table does.

Queued, out of this pass: `w8_linear_swiglu_gemm_mma.cu` launches the same
MMA kernel with no alignment guard and its plan has no per-table rule; the
two-list drift is likely repeated in `wrapper/linear_swiglu.cpp` and
`wrapper/attn_input_proj.cpp`; the bench wants `--rows` before gemma3's
640-row shapes can be measured for a bake of their own.

## 91

**The lone prefill wrote its KV through the last-bound lane's block table
(2026-09-02).**

**Symptom.** Two short prompts submitted together; the one prefilled alone
answered the other's question in 7 of 8 rounds, its own reasoning preamble
first, the other prompt's content from about the tenth token. The late prompt
was always right. Independent of KV dtype, graphs, PDL, burst length, prefix
reuse, cuBLASLt and the pool kind. This is the "concurrent identical requests
diverge" item the elastic-KV pass recorded as open.

**Cause.** `bind_sequence_kv` staged the single-sequence scalars
`io.text_kv_table_row` / `io.backend_kv_table_row` at admission; the lone
prefill consumed them at launch. An admission in between — the second prompt
binding its lane — restaged them, and the first prompt's prefill wrote its
whole prompt's KV through the second lane's table. The first lane's page kept
its previous occupant's KV, and the request decoded against that. With the
same prompt in the page before (every solo run, soak and sleep/wake cycle)
that KV is identical, so nothing showed; with another prompt there, its
question. The GDN state is computed from the real tokens and carries the
real context through 48 of 64 layers, hence the in-character preamble. The
hazard class is #27's scratch-slot seeding — state staged once at begin,
consumed per unit while other lanes' units interleave — on the KV side.

**Fix.** `advance_prefill` stages the lane's text and backend table rows at
launch, before the MTP bridge and the chunk, as the mixed round does per
segment.

**Method, kept as knobs.** `SUROGATE_SERVE_ROUND_TRACE` prints every round's
rows, sampled tokens per lane, staged prompts, state-slot copies and resets,
and a hash of each lane's layer-0 recurrent state per launch and resolve; it
put the divergence at the first burst starting inside the request's second
page — the page the other prompt's mixed-graph window had just used.
`SUROGATE_SERVE_KV_ZERO_TAKE=<byte>` fills every page as it is taken; at 126
(0x7E) any read of an unwritten cell turns the output into garbage instead of
a plausible answer, which is what a page-reuse leak needs to be visible at
all. A differential probe of the batched attention (row 0 alone against its
batched output: identical, both exactly the fill value) cleared the kernel;
a scan of the visible cells showed the lone-prefilled request's own page
entirely unwritten. `surogate/serve/tools/probe/pairleak.py` is the
reproducer and counts garbage as a leak.

**Validation.** Arena pool, graphs on: 12/12 canonical. Under the fill: 8/8,
the paired request's tokens equal to the solo run's. Elastic pool: 12/12.
`sinfer_kv_cache_test`, `sinfer_elastic_kv_region_test`,
`sinfer_gqa_attention_test` pass.

## 92

**Elastic KV overcommit: the cap becomes a floor, growth past it is gated
on the device's free memory (2026-09-02).**

`--elastic-kv-overcommit`. The ledger keeps each region's guaranteed cap,
its entitlement and what it has mapped; `ElasticKvRegion::try_entitle`
admits growth past the floor when every region's outstanding bytes plus
the growth plus a headroom (`SUROGATE_SERVE_ELASTIC_KV_HEADROOM_MIB`,
default 1024, for lazily captured graphs) fit what is free. Automatic
sizing under overcommit resolves the floor to one full-context request.

Three crashes on the way, each a rule now: a reservation must never ask the
gate a second time (the pool carries the approval from `can_admit_lane` to
`reserve`, or the round's ledger resync turns a refusal into `bad_alloc`);
only the engine's own thread may fence its stream (the worker-side reserve
release invalidated a graph capture in flight — it is now a flag the
executor flushes at its round boundary, capture-checked); and the admission
policy must be told when the device, not the incumbents, blocked a head
(`kv_under_pressure`), or `make_admission_protection` throws on a head that
"fits". A refusal marks the device for two seconds: reserves trim to zero,
retained lanes go back, other regions release their reserves, and an
engine whose whole queue waits paces its retries.

Measured: 27B+4B both-hot parity (312 + 624 tok/s); contention between two
4B engines with 4 GB of demand into 2.4 GB of room: 298 + 326 requests, 0
errors, free memory pinned at the headroom, reserves back afterwards.

## 93

**Elastic KV is the default (2026-09-02).**

`--no-elastic-kv` puts the Main pool's planes back in the arena; `--elastic-kv`
stays accepted as a no-op so older launch lines parse. With the elastic pool
the default, an extra model's `kv-tokens=` is optional (its cap commits
against the ledger) and required only under `--no-elastic-kv`; overcommit
with `--no-elastic-kv` is refused. Decided on the numbers in #92 and the
design log: throughput parity with the arena pool at every load tried, the
cross-request leak closed, 105/105 in the suite, and the default-flag smoke
(27B + 4B, no elastic flags, 8+8 users): 322 + 612 tok/s, 0 errors,
0.62 + 0.31 GiB mapped, pair-leak 0/8.

## 94

**cpp-httplib: switch protocols (2026-09-24).**

`Response::switch_protocols(session)` answers 101 with the handler's headers and hands the
connection to `session` on the same thread; the connection is closed when it returns and is
never reused. An exception escaping the session only ends that connection (the session runs
after routing, outside its try/catch). The STT server's realtime WebSocket
(`serve/websocket.h`, SUROGATE-CHANGES #9) is built on it. Nothing else changes for handlers
that do not call it. A session holds its pool thread until it returns, so `Server::stop()`
waits for open sessions; the STT server never calls it (it ends on its signal).

## 95

**Prefill across requests (2026-09-24, SUROGATE-CHANGES #14).**

With nothing decoding, the executor prefilled one staged prompt per step, so a burst of short
prompts (Rune's one-question decisions) ran one after another at the single-request rate. Three
things stood in the way, and each is changed:

- `Engine::submit_batch` paused execution to hand its rows over whole. A busy worker takes the
  execution lock again at once, so the submitter waited until the engine went idle: decisions
  reached the executor one at a time. Its rows now join the queue together when its submission
  group closes (`open_group`), which waits for nothing.
- Admission reported a deferred first chunk (#30) as a GPU unit, so `top_up_prefill_lanes` and
  continuous admission (#41) staged one prompt per loop. It now reports control progress, and
  every waiting prompt with a free lane is staged at once.
- With no lane decoding, the first staged prompt and the staged prompts of its kind (plain, or
  GPU-prefix readouts) now run as one zero-decode mixed round (#80), up to
  `--max-num-batched-tokens`; before, only multi-question decisions did (`field_batch`). A first
  prompt a packed round cannot take (at its end, waiting for its first-token step, or an
  unsupported shape) takes a step of its own; a prompt with no company keeps the single-lane path
  and its prefill graphs. Speculative (MTP, DFlash) and pipelined engines keep their old
  behaviour, one prompt staged per pass and no zero-decode packing: it is not validated there.

A decision also takes the queue places its rows will need, min(questions, `--max-num-seqs`, 64),
before its shared prefix runs (`Engine::reserve_submissions`), waiting for them in arrival order
within its deadline; the places the oldest waiting reservation needs are spoken for, so single
requests cannot starve it (they may get 429 sooner while it waits), and each finished row hands
its place to the next. It used to prefill the prefix and then have its rows refused for a full
queue. A chat request with `parallel_decoding` reserves its readouts' places the same way. The
engine's reservation keeps the engine alive while its caller holds it; requests hold only the
executor's places, so no request keeps its own engine alive. `packed_prefill_rounds_total` and
`packed_prefill_prompts_total` count the packing, `surogate_requests{state="reserving"}` the
callers waiting for places; `SUROGATE_SERVE_PACK_TRACE=1` traces each decision to pack.

Measured on an RTX 5090, Rune Q4_K_M (`gateway/spike/capacity/loadgen.py`, 15 s per level, after
both reviews' fixes): short one-question decisions 23.3 req/s at 1 client (unchanged), 48.6
at 16 (was 25.8); four-question decisions 11.8 at 16 and 13.0 at 64 (were 8.0 and 3.6 with 2,353
refusals). A packed round of about 2,048 prompt tokens runs at about 10,300 tokens/s, against
5,400 for a lone 200-token prompt. On Rune (GGUF, attention only), answers are bit-identical packed or alone (the decisions v1
golden set under 8-client load, and chat first-token logprobs), and the golden set reproduces its
recording at tolerance 0. A recurrent model's prompt that shares a round is split into chunks by
what is left of the window, as in #80's rounds with decode rows, so its last bits may differ.

## 96

**Wider token tiles for wide K-quant prefill GEMMs (2026-09-24, latency after #14).**

Q4_K/Q5_K/Q6_K projections of a wide prefill step (#14's packed rounds reach 2,048 tokens) ran in
32-token tiles, so every block unpacked and rescaled its 64-row weight tile once per 32 columns.
Steps of 128 or more tokens now take 64-column tiles, and 256 or more 128-column tiles, while the
grid still fills the device (`kquant_tile_multiprocessors`: a 128-column block runs alone on its
SM, a 64-column one about two to an SM). Q6_K stays at 64 columns: its 128-column tile needs 56 KB
of static shared memory, over the 48 KiB sm_89 allows, and `dense_i8_kernel` now asserts the
limit. Every column is still one warp's with the same K loop, so a token's result does not depend
on the tile it lands in; the K-quant test checks every width bit for bit against the decode kernel
(it plans tiles for one multiprocessor, so its small fixtures take them all).

Measured on an RTX 5090, Rune, 15 s per level: short decisions at 8 clients 43.4 -> 46.2 req/s on
Q4_K_M (p50 184 -> 173 ms) and 31.7 -> 34.1 on Q6_K (252 -> 235 ms); 1,000-token decisions at 8
clients 9.8 -> 10.8 req/s (Q4_K_M) and 7.4 -> 8.4 (Q6_K). Answers are bit-identical: the decisions
v1 golden set at tolerance 0, and the same answers as before alone and under 8-client load.

## 97

**A decision's first token from its candidates' head rows alone (2026-09-24, latency after #14).**

A one-question decision is a plain prompt with 2-4 `next_token_candidates` and one output token.
When its prompt finished in a packed round, the zero-suffix step projected the whole
262,144-row LM head and sampled the whole vocabulary, about 0.8 ms of GPU per decision, only for
the observer to read the candidates' logits. When the request asks for nothing else (no
log-probabilities, constraint, logit bias, LoRA or speculative head, at most 16 candidates) and the
head is an unsegmented GGML weight, `sample_from_hidden` now projects the candidate rows alone
(`ops::linear_rows`, one row each, then the logit scale and softcap) and hands their values to the
request; the first candidate stands for the token, with no log-probability, as for a readout
(`finish_readout_prefills`). Every kernel the GGML route may choose computes a row with the same
arithmetic whatever the row count, so the values are the whole head's, bit for bit
(`linear_rows_match_linear`; the K-quant test checks rows against the whole projection, the big
fixture included). `SUROGATE_SERVE_CANDIDATE_HEAD=0` keeps the whole head, for comparison.

Measured on an RTX 5090, Rune: the head's GEMV and sampling kernels (about 4% of GPU kernel time at
8 clients) are gone; answers are identical with the switch on and off and to main (the decisions v1
golden set alone and under 8-client load, and at tolerance 0). Throughput moves little (Q4_K_M
short decisions at 16 clients 52.1 -> 53.1 req/s, p50 326 -> 300 ms; Q6_K flat): the first-token
steps are now bound by their host-side synchronization, which batching them would remove.

## 98

**Packed prompt attention launches (2026-09-24, latency after #14).**

In a packed prefill round (#14) each prompt ran its own attention: the decode-style small-T
kernels, a few launches per prompt per layer of 16-64 CTAs each on Rune's shapes, about 19% of
GPU time at 8 clients with the GPU mostly idle. `ops::gqa_attention_packed_prompts` now serves every
prompt of the round that takes the plain prompt route: it appends each prompt's keys and values as
its own call does, cuts each prompt into exactly the query tiles its own call uses, and launches
the tiles of one width from all prompts together, as many as the workspace's free room holds (up
to 64 MiB of partials). The small-T partial and reduce kernels take per-lane column offsets for
this (`LaneColumns`, a compile-time flag: every other instantiation is unchanged). Key partitions
are anchored to absolute positions and each lane derives its active partitions from its own
positions, so a tile computes the same bits whatever it shares a launch with. Prompts with an int8
cache, a QSA selection or an image block, and rounds under graph capture, keep their own calls;
`SUROGATE_SERVE_PACKED_ATTENTION=0` turns it off, for comparison.

Measured on an RTX 5090, Rune, 15 s per level, same binary off -> on: short decisions at 8 clients
46.1 -> 49.5 req/s on Q4_K_M (p50 174 -> 161 ms) and 36.4 -> 38.6 on Q6_K (219 -> 208 ms); at 16
clients 52.9 -> 57.4 and 44.3 -> 48.4. Answers are bit-identical off and on and to main (the
decisions v1 golden set alone and under 8-client load, and at tolerance 0); the op test compares
packed prompts with each prompt's own call bit for bit, output and cache, across Gemma-4 and other
shapes, BF16 and FP8 caches, sliding windows and key-partition boundaries.

**HTTP admission resources (2026-09-27).** `cpp-httplib::Response::hold_resource` retains
multiple guards until response destruction. HTTP admission and model request lifetimes both
use it; replacing the first guard would prematurely release a streaming admission slot.
`test_http_admission.cpp` exercises composition and stream completion without a GPU.

**Concurrent Gemma images (2026-09-27).** RequestMemory now suballocates disjoint, stable
per-lane regions from its frozen startup allocation. Gemma 4 reserves at most eight times
its single-image envelope, included in automatic KV sizing. Per-request text residuals are
bounded by the actual prompt length. Admission checks free pool space, and all completion,
cancellation, failed admission, OOM recovery and shutdown paths release lane ownership.
Pipeline stages mirror the allocations. Image encoding/layer slices rotate among staged
lanes so multiple images reach text prefill; ready image chunks may pack when no decode
lanes need latency protection. A partially executed image text block must finish its sliced
path before it can pack. The packed path already carries per-image attention boundaries.

**Prefill attention reduction (2026-09-27).** Cached BF16/FP8 prompt tiles with at least
64 query columns per launch now reduce up to 256 output values per block. The old
256-thread block produced only 64 values and repeated the same maximum and ordered
normalization sum for each 64-value chunk. Wider chunks give the remaining threads
output work and reduce redundant blocks. Narrow decode/verification rounds and int8
attention retain their existing route. Key partitions, FP32 partials, normalization
order and workspace sizing are unchanged.

The attention op tests compare independent queries, full prompts and differently packed
launches bit for bit, including BF16/FP8 caches, both Rune head geometries, sliding windows
and partition boundaries. Added 63- and 65-token chunks beside the existing 64-token case
exercise both sides of the dispatch threshold; the full attention and bidirectional
attention suites pass on sm_120a.

**Wide-head cached prompt attention (2026-09-27).** Dense BF16/FP8 cached prompt
calls with 512-wide heads and token tiles of at least eight use two output groups
across eight warps. Each warp accumulates 256 dimensions while both groups share
one staged K/V tile. This reduces per-thread register spills and doubles the
active warps sharing a block's shared memory. Query/softmax arithmetic and absolute
key partitions remain unchanged; one output group owns the common partial maximum
and normalization writes. Narrow decode, append, sparse and int8 routes are unchanged.

**OpenRouter decisions compatibility (2026-09-27).** Direct requests accept omitted noul
criteria and null choice descriptions with the same defaults as the SDK. Choice and score
questions accept one option; their existing probability/confidence formulas produce the
degenerate distribution without an artificial alternative. Empty criteria remain invalid.
An optional operator-supplied catalog adds authenticated provider discovery and decisions
routes under `/openrouter`, while ordinary model discovery retains its OpenAI shape.
Catalog loading is bounded and rejects malformed envelopes and unserved model IDs. Provider
metadata and credentials stay outside the source tree. System One aliases share the same
handler and admission policy. CPU contract/HTTP tests cover normalization, single-option
arithmetic, catalog loading, route authentication and disabled catalog behavior.

## 99

**Batch-invariant numerics, `--batch-invariant` (2026-09-29, on v1.5.7).**

Qwen3.5-0.8B served from its safetensors (BF16, GDN hybrid) returned different prompt
log-probabilities for the same sentence depending on what it was batched with: 120 sentences
scored sixteen at a time differed from the same sentences scored one at a time in 113-120 cases,
by up to 1.0 nat on one token and 4 nats over a sentence, and greedy chat answers changed. One
request at a time was bit-reproducible. Three causes, each sufficient on its own:

- Every BF16 projection of a checkpoint outside the registered 27B shapes runs cuBLASLt
  (`ops/linear/bf16/bf16_dispatch.cpp`, `bf16_cublaslt.cpp`), whose plan is cached per
  `(rows, k, tokens)` and whose heuristic picks tile and split-K by the token count. A token's
  bits therefore follow the width of the round it lands in. The narrow-output projections
  (GDN/attention output, MLP down: 1024 rows, k 2048/3584) differ between widths; the K-quant
  and GGML routes were already width-invariant by construction (#96, #97), BF16 was not.
- The fused GDN norm + gating projection (`ops/gdn_gating_proj`, the 0.8B rides the 3.5-35B
  routes, #13) splits k 16 ways below 128 tokens, 8 ways to 1024, and so on.
- A prompt that shares a round is cut where the round's window runs out (#80), which for a
  recurrent layer moves the GDN chunking and the BF16 state hand-off. The prompt log-probability
  head also slices by the workspace that is left.

None of it was a correctness bug: with the three removed, packed and mixed rounds reproduce the
sequential results bit for bit (short and long prompts, decode rows beside prompt chunks), so no
state, position, page or mask leaks between requests. Against an FP32 transformers forward of the
same snapshot, sequential and batched results were equally close (mean |error| 0.054 and
0.055-0.058 nats a token; HF's own BF16 forward 0.052), and cutting a prompt at an arbitrary
position did not raise the error after the cut.

`--batch-invariant` (`api/ops/batch_invariant.h`, process-wide, set before the model loads):

- BF16 projections run `bf16_invariant_gemm` (new): each output is one FP32 accumulator over
  m16n8k16 MMAs in increasing k, k zero-padded to 64, no split-K. Three tiles (16x8, 32x32,
  64x64) are picked by width for speed; none changes that chain. Linear, Linear-add, the
  registered 27B kernels and the raw cuBLASLt entry all take it.
- The GDN gating projection takes its generic kernel (one warp per head and token).
- Prompts are cut only at multiples of `prefill_chunk - round_up(decode rows, 128)` from position
  zero (`invariant_prefill_piece`), in single-lane and mixed rounds alike; a piece that does not
  fit what a round has left waits for a later round instead of being cut.
- It implies `--enforce-eager` (graph buckets pad a prompt chunk) and `--no-prefix-reuse` (a hit
  continues from state another request left), and refuses `--spec`.

`sinfer_batch_invariant_test` compares every token of launches 1-300 wide, at several offsets,
with the same token alone, for each BF16 entry point and the gating projection, plus FP64
oracles; with the switch off it fails on cuBLASLt and on the gating routes.
`tests/serve/test_batch_invariance.py` (GPU, opt-in) serves short and long prompts and chat
answers alone and sixteen at a time and requires identical bits.

Measured on an RTX 5090, Qwen3.5-0.8B, eager and without prefix reuse in both: repro sets of 120
sentences, 16 long documents (340-2900 tokens) and a staggered mixed workload are bit-identical at
concurrency 1, 4, 8 and 16 (were 62-120 of 120, 9-12 of 16 and 25-29 of 32 differing). Throughput
against the same server without the flag: short scoring 133.7 -> 126.8 req/s alone and 374.7 ->
341.5 at 16 clients, long-document scoring 42.4k -> 37.3k tok/s, 16 concurrent generations 4465 ->
4465 tok/s, one generation stream 443 -> 328 tok/s (the decode GEMMs cannot split k).


## 100

**Base rounds: `--enable-lora` no longer slows the requests that select no adapter (#262, 2026-10-03, on v1.5.7 + 2).**

Qwen3.6-35B-A3B (`qwen3_5_moe`, groupwise-int artifact, FP8 KV, MTP 2) served for GRPO rollouts ran 2-4x slower
with `--enable-lora` than without it, before any adapter was loaded. Arming an engine for adapters is cheap on the
device and expensive on the host:

- The delta kernels read a slot id and exit for a base token: one launch per site. That part was fine.
- The *routes* are chosen at launch. `finish_lora_bind` marks the store active and preallocates a bank for every
  module, so from then on `lora_bound()` is true everywhere and `sparse_moe` sees a bank table: a sparse-MoE round
  takes the per-token decode kernels at every width instead of the small-T and prefill families
  (`ops/wrapper/sparse_moe.cpp`), a GDN layer leaves `gdn_input_proj_conv_snapshot` and `gdn_norm_gating_proj` for
  the un-fused sequences, and the dense targets leave `linear_swiglu`.
- Those choices are frozen into every decode graph at startup, which is captured with the round published. No slot
  id read on the device can undo a choice of kernel.

So the cost was on prefill above all -- a whole prompt chunk through per-token expert kernels -- and the rollouts
felt it as decode, because a prompt chunk shares its round with the decode rows (a mixed round): while a slow
chunk runs, the decoders advance one token.

The host knows which rows of a round select an adapter. A round in which none does is now a **base round**
(`ops::ScopedLoraBaseRound`, `api/ops/lora_store.h`): `lora_active()` answers false on the launching thread, so every
hook, `lora_bound` and round publication stands down together and the round runs as an engine without adapters
runs it. It is a property of the launch, so:

- every decode graph family is captured in both flavors on an engine that carries adapters (`DecodeGraphFlavors`,
  `prepare_graphs`), each flavor warmed eagerly before anything is captured (a warmup derives planes and settles
  scratch that captures bake), and a round replays the family of its own flavor;
- prefill graph keys carry the flavor; the base flavor's buckets are captured on first use inside the budget for
  graphs captured while serving (issue #228), so startup graph memory grows only by the decode twins;
- `launch_ordinary_round`, `launch_mtp_round`, `launch_dflash_round`, `launch_mixed_round` and `advance_prefill`
  open the scope from their rows' slots. One adapter row anywhere keeps the round on the adapter-capable routes,
  where its base rows contribute no delta, as before.

Not under `--batch-invariant` (the two flavors are one model through different kernels, so a base request's bits
would follow its company), not on a pipeline stage (not proven there), and not with `SUROGATE_SERVE_MARLIN_FP8=1`
(a base round's fused MLP would adopt a weight the adapter route cannot then read). The dense-MLP workspace plan
holds both routes when adapters are enabled (`family/impl/ggml_mlp_workspace.h`, qwen3_5), since both now run.

Separately, the sparse-MoE adapter kernels launched `kMoeLoraMaxRank` (256) rank rows per path and token whatever
the store's rank; they now launch the store's (`SparseMoeDecodeWorkspace::lora_rank`). At rank 16 that removes
fifteen blocks in sixteen from the two widest adapter launches of every layer.

Measured on one RTX PRO 6000 Blackwell, 16 concurrent tool-use conversations over ~29k-token contexts (465k prompt
tokens, prefix reuse between turns, 768 generated tokens a turn), `--max-num-seqs 32`:

| build | `--enable-lora` | requests | prefill tok/s | decode tok/s, 16 wide | per-request decode tok/s | startup graphs |
|---|---|---|---|---|---|---|
| before | off | base | 8958 | 662 | 43.0 | 146 MiB |
| before | on | base | 1976 | 554-560 | 35.9 | 304 MiB |
| before | on | adapter, rank 16 | 1324 | 424-429 | 28.1 | |
| after | off | base | 8958 | 666 | 43.3 | 146 MiB |
| after | on | base | 8935 | 664-669 | 43.4 | 446 MiB |
| after | on | adapter, rank 16 | 1592 | 448-458 | 28.9 | |

A base request on the armed engine is now bit-identical to the engine without adapters (greedy tokens, generated
and prompt log-probabilities); before, it differed from it by what two kernel families differ by (same tokens,
up to 0.13 nats on a generated token). Adapter requests are bit-identical before and after, zero and non-zero
adapters alike.

**What this does not fix.** A round with an adapter row still runs every column on the per-token expert kernels
and the un-fused GDN routes: adapter requests prefill at 0.18x and decode at 0.68x of the base model. That is the
rollout path once a trainer has published its first adapter, and it needs the wide expert family to take a
low-rank delta -- a kernel change, not a scheduling one.

Tests: `sinfer_lora_coverage_test` runs the expert adapters' call as a base round, eagerly and through a graph
captured as one, with the adapters resident and the round published (no token carries a delta; the adapter graph
is unchanged beside it). `sinfer_lora_base_rounds_test` (opt-in, real weights) serves a base request alone, beside
an adapter request in both orders, and alone again, against the same engine without adapters; on the engine before
this change its first comparison fails by 0.018 nats.

**Graph allowance for the twins (2026-10-22).** The plan never counted them: an engine without a draft head is
allowed 12 MiB of decode graphs a lane, one flavor's worth, and the armed engine captured two. Surogate3.7-35B-A3B
NVFP4 with `--enable-lora` and no `--spec` refused to start (43 lanes: 701 MiB against 516 MiB, 9.9 MiB a lane
for the adapter-capable families and 6.3 for the base twins, which are the 6.3 an engine without adapters holds;
32 lanes: 513 MiB against 384); with MTP the per-class bound (82 MiB a lane past 4k context) had held both. The
sequence plan now decides base rounds (`SequencePlanImpl::base_rounds`, the predicate above) and counts the
ordinary bound once per flavor; the program takes the plan's answer, so the graphs it captures are the graphs the
plan paid for. Engines without adapters, and armed engines with MTP or DFlash, plan exactly what they did
(`sinfer_lora_graph_plan_test`).


## 101

**Hopper: the engine builds for and serves on sm_90a (H100, H200, GH200) (2026-10-05, on v1.5.8).**

The serve arch set was `89;120a`, chosen for PCIe RTX machines. An H100 had no cubin of its own and
fell back on JIT-compiling the sm_89 PTX. The default is now `89;90a;120a` (`SUROGATE_SERVE_CUDA_ARCHS`,
`make SERVE_CUDA_ARCHS`, the wheel workflow's cuobjdump check), and these changes make it work:

- **Block-scaled FP8 GEMM from vLLM** (`ops/linear/fp8_block/fp8_block_sm90_gemm.{h,cu}`, archive
  `sinfer_fp8_block_sm90`, pinned to 90a; other arch sets link `fp8_block_sm90_stub.cpp`). It is
  vLLM's CUTLASS 3.x warp-specialized wgmma/TMA kernel for fine-grained FP8 checkpoints
  (`csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8_dispatch.cuh`, Apache-2.0,
  provenance in the file header), with vLLM's two configurations: cooperative 128x128x128 tiles in a
  1x2 cluster, and swapped A/B with ping-pong 128x16x128 tiles. vLLM swaps when the token count is not
  a multiple of 4, because the activation scales' TMA rows must start 16-byte aligned. Here those rows
  are padded to a multiple of four tokens (`sm90_scale_stride`; the kernel's scale layout takes the
  padded count, the problem the real one), so only rounds of 64 tokens or fewer swap, where a
  128-token tile would mostly be padding. Serving's mixed rounds (a prompt chunk plus the decode rows)
  rarely hold a multiple of four, and before the padding they all took the 16-token tile, which reads
  the weight again for every 16 tokens: Qwen3.6-27B-FP8 on one H100 decoded 925 tok/s for 64 users
  (512-token prompts, 128 out) and 614 for 16, against 1,434 and 755 with it (vLLM: 1,626 and 640),
  and the 64-user TTFT fell from 222 to 130 ms. Linear-add runs it with an in-place residual epilogue
  (C = D = out, beta 1).
  `fp8_block::run` takes it for 128x128 weight blocks on an sm_90 device. On Hopper the activation
  quantizer writes the per-token scales k-block-major (`act_scale_index`), the layout the kernel's
  TMA reads; the engine's tile kernel reads either layout and still runs per-channel weights and any
  launch the CUTLASS kernel declines (alignment, or a workspace it would need).
  `SUROGATE_SERVE_FP8_BLOCK_SM90=0` keeps Hopper on the tile kernel. Qwen3.6-27B-FP8 on one H100,
  through the CLI with a 1,499-token prompt: prefill 7,964 tok/s with this kernel and 2,152 tok/s on the
  tile kernel (3.7x). Decode was 52.9 against 52.8 tok/s, because decode rows take the warp-per-row
  BF16 path, not the GEMM. Both produced the same 57 greedy tokens.
- **GDN gating projection, cooperative grids** (`ops/gdn_gating_proj/bf16`). The 27B and 35B route
  tables size their split-K cooperative grids for an RTX 5090 (170 SMs, two or four CTAs each). On an
  H100 (132 SMs) the 27B prefill's split-4 grid at 2048-4096 tokens (192 CTAs of 512 threads) did not
  fit, and `cudaLaunchCooperativeKernel` failed with `cudaErrorCooperativeLaunchTooLarge`.
  `launch_bf16_prefill_mma` now compares the grid with the device's co-resident capacity
  (`cooperative_capacity_per_device`, `ops/kernel/func_attribute.cuh`, occupancy x SMs, cached per
  device and kernel) and halves the split until it fits. The fused-norm variant stops at split 2,
  since it reduces its slices after the grid barrier. Each smaller split needs less of the workspace
  the plan reserved, and the choice is fixed per device, so captured graphs agree with eager launches.
- **CPU expert pool, SIGILL** (`ops/cpu_expert_compute/cpu_expert_compute.cpp`, `CMakeLists.txt`). The
  file was compiled with file-wide `-mavx512*` flags. GCC then used AVX-512 in the scalar fallbacks
  and in the pool's constructor, so any process that built a pool died with SIGILL on a host without
  AVX-512 (one of Modal's H100 machines; five serve tests). The flags are gone: the AVX-512 and VNNI
  functions already carried target attributes and are chosen at run time, so the file now compiles
  them on every x86-64 build and nothing else changes. objdump shows no zmm instruction outside them.
- **Fatbin compression** (`sinfer_internal_includes`): every serve CUDA target builds with
  `--compress-mode=size` (CUDA 12.8+). A third architecture adds a full cubin of every kernel. Without
  compression the 90a-only `libsinfer.so` was 856 MB (575 MB deflated, as a wheel stores it), which
  would have pushed the wheel (1.50 GB for v1.5.8) to GitHub's 2 GiB release-asset cap. With it, that
  library is 339 MB (235 MB deflated). An engine serving Qwen3.5-0.8B Q8_0 became ready in 15.7 s
  instead of 31.6 s on a cold volume and 3.1 s instead of 3.5 s warm, so loading compressed modules
  costs nothing measurable. The release set, `89;90a;120a`, builds clean: its `libsinfer.so` is 781 MB
  (669 MB deflated, with 200/201/219 sm_89/sm_90a/sm_120a cubins). v1.5.8's two-architecture library was
  1,565 MB (1,096 MB in its wheel), so the wheel gets about 430 MB smaller while gaining Hopper.
- **Qwen's own FP8 checkpoints** (`surogate/serve/convert/qwen3_5/exports/quantized.py`). Qwen's FP8
  exports (Qwen3.6-27B-FP8) store `weight_scale_inv` in BF16, while DeepSeek-style exports use FP32.
  The converter refused BF16 ("invalid FP8 block geometry"); both now widen exactly to the artifact's
  FP32 scale plane (`test_fp8_block_scales_widen_to_fp32`). Their MTP block is FP8 too and still has
  no conversion, so these checkpoints convert with `no_mtp`.
- **Chat template from Hugging Face** (`surogate/serve/ingest.py`). `resolve_hf_repo` downloaded
  `*.json`, `tokenizer*` and `*.txt` but not `chat_template.jinja`. Qwen3.5 and 3.6 ship their template
  only in that file, so `surogate serve Qwen/Qwen3.5-0.8B` refused every chat request ("this model
  publishes no chat template"). It is now downloaded. The source fingerprint already hashed `*.jinja`,
  so cached artifacts converted without it are rebuilt.

NVFP4 stays refused on Hopper. The runtime gates (`validate_nvfp4_weight`,
`weights_profile_needs_sm120`, the TRT-LLM MoE runner, `w4fp4_plane`, `SUROGATE_SERVE_PREFILL_QUANT=fp4`)
are unchanged, and sm_90a's W4A4 bodies trap like sm_89's. The NVFP4 op tests now skip off sm_120
(`testing/serve/ops/nvfp4_device.h`, exit 77) instead of aborting.

Tests. `sinfer_linear_fp8_block_test` gains a linear-add residual check and cases at 66, 96, 256, 573
and 1,027 tokens and a 256-token rows view, which cover both CUTLASS configurations, the swap and the
padded scale rows.
`sinfer_gdn_gating_proj_test` adds 2048 and 4096 tokens to the 27B, 35B and 0.8B width lists. Two
existing tests raced their uploads: a pageable `cudaMemcpy` can return before its DMA lands, and a
non-blocking stream does not wait for the legacy stream. On an H100 that left the last 576 products
of `test_gelu_mul`'s 8064-wide case zero, and the fp8_block residual at 256 tokens stale. Both now
synchronize before the launch.

On one H100 80GB HBM3, with a 90a-only build, `ctest` over every serve test:
175 pass and 36 skip (six NVFP4 tests, plus tests that need real weights, fixtures or several
GPUs). `sinfer_http_nodelay_test` fails on Modal's networking. `speech_cpu_ops` (packed linear
against ATen, bit-exact) passed on one Modal host and failed on two others with the same code. The
two vision tests are not part of `serve-tests`. End to end, greedy through the CLI and eight concurrent chat requests through the server
all pass for Qwen3-0.6B BF16, Qwen3.5-0.8B safetensors, Qwen3.5-0.8B GGUF Q4_K_M and Q8_0, and
Qwen3.6-27B-FP8. One-stream CLI decode speeds were 644, 524, 578, 641 and 55.8 tok/s. The 0.8B models
gave eight identical replies. The 0.6B and 27B replies differed slightly between requests: greedy
batching is not batch-invariant without `--batch-invariant` (#99), and the FP8 route depends on the
round's width.

Not done: NVFP4 on Hopper (vLLM's Marlin FP4, W4A16, would cover the dense layers and its Marlin MoE
the routed experts); the route tables' SM counts and split choices, still the RTX 5090's; conversion of
quantized MTP blocks.

## 102

**Hopper: Qwen3.5/3.6 MoE serves Qwen's own FP8 export, routed experts on a CUTLASS sm90 grouped
GEMM (2026-10-05, after #101).**

Qwen3.6-35B-A3B on an H100 decoded 278 tok/s for one stream (vLLM 251) but only tied vLLM at 16
users (883) and fell behind at 64 (1,238 against 1,923), and it prefilled 2,048-token prompts at
12.0k tok/s against vLLM's 39.5k. Our 4/5-bit experts ran kernels tuned for the RTX 5090, and vLLM
served Qwen's 8-bit export, so the comparison was not like for like either. Changes:

- **Converter** (`surogate/serve/convert/qwen3_5_moe/exports/fp8_block_source.py`, `convert.py`).
  It reads `Qwen/Qwen3.6-35B-A3B-FP8` as stored: E4M3 codes with BF16 `weight_scale_inv` per
  128 x 128 block (widened exactly to FP32, as in #101). Routed experts and the attention and GDN
  input projections keep the codes; the shared expert, GDN gating and MTP projections are
  requantised to W8 and the head to Q6, as for the other exports. New weights profile `fp8-block`.
- **Wide rounds** (`ops/sparse_moe/fp8_sm90/fp8_moe_sm90.{h,cu}`, archive `sinfer_fp8_block_sm90`).
  Two CUTLASS 3.x ptr-array grouped GEMMs with blockwise FP8 scaling (CUTLASS example 68's kernel),
  activations quantised per row per 128 values, vLLM's FP8 MoE recipe. The expert boundaries are read
  from device memory, so a round is capture-safe. The tile family follows the round's width (swapped
  16/32/64-column tiles for few rows per expert, 128 x 128 otherwise; `SUROGATE_SERVE_MOE_FP8_TILE`
  forces one), and up to 128 assignments take a GEMV per packed column instead.
- **Narrow rounds** (`ops/sparse_moe/decode/sparse_moe_decode_body.inc`, `Fp8BlockCodecFor`). Below
  20 tokens (`SUROGATE_SERVE_MOE_FP8_PREFILL_MIN`, 1..47) the decode and small-T kernels read the
  E4M3 codes directly, eight a lane, with the cell's FP32 scale. The first version sent one-token
  rounds through the whole grouped-GEMM chain and decoded one stream at 145 tok/s.
- **Workspace for fused projections** (`targets/qwen3_5_moe/impl/variant.cpp`). A block-FP8 input
  projection quantises its activation into scratch; without the arena it used the engine scratch,
  which cannot grow inside a graph capture, and the server failed to capture its decode graphs.

One H100, closed loop, both engines on the 8-bit export (vLLM 0.31): one stream 268 tok/s (vLLM 251);
16 users 1,126 (883); 64 users 2,115 (1,923); 2,048-token prompts from 32 users 28.5k prompt tok/s
(39.5k). Moving the crossover to 2 lost 25 % at 4 users; moving it to 47 lost 14 % at 32 users.

Tests. `sinfer_sparse_moe_fp8_sm90_test` checks both GEMM families and the GEMV against a dequantised
reference; the MoE correctness suite gains a block-FP8 profile at 1, 2, 3, 5, 16 and 19 tokens with
graph replay on sm_90; `tests/serve/test_qwen3_5_moe_checkpoint_config.py` covers the converter's
block-FP8 reading.

## 103

**Hopper: prompt attention runs FlashAttention-3 (2026-10-05, after #102).**

With #102 the 35B-A3B's experts stopped being its largest prefill cost: attention was, 7.6 ms of GPU
time per 1,000 prompt tokens against vLLM's 0.3. Our prompt route cuts a prompt into eight-column
tiles over split-KV partials (`mma.sync`, about 22 TFLOP/s); vLLM runs FlashAttention-3.

- **Vendored kernel** (`src/third_party/flash_attn3`, BSD-3-Clause, NOTICE there): FA3's sm90 forward
  headers and varlen scheduler from flash-attention 3451a2a, built against our CUTLASS 4.6.1 into
  archive `sinfer_gqa_sm90` (pinned to 90a, hidden visibility; a stub elsewhere). One local change:
  its error macros throw instead of calling `exit(1)`.
- **Launcher** (`ops/gqa_sm90/gqa_fa3.{h,cu}`). One instantiation: BF16, head dim 256, causal, varlen,
  paged without TMA, query group packed into the tile, no split. The paged cache's layout (a page is
  64 slots of one KV head) is passed as strides, the block-table row through `kv_batch_idx`, and the
  segment lengths through device arrays filled on the stream, so it captures in prefill graphs.
- **Routes** (`ops/wrapper/gqa_attention.cpp`). A prompt of 32 columns or more
  (`SUROGATE_SERVE_GQA_FA3_MIN_COLUMNS`) over a BF16 cache with no window takes FA3 on an sm_90 device;
  `SUROGATE_SERVE_GQA_FA3=0` turns it off. Narrower prompts keep the tiles: FA3 runs one CTA per 128
  packed query rows, which at an 8K history took 0.18 ms for 32 or for 64 columns. Packed rounds
  (#14) send all such segments to one varlen launch, which computes each segment exactly as its own
  launch does, so the packed-equals-alone check still holds bit for bit. FA3's arithmetic is not the
  decode kernels', so `--batch-invariant` keeps every width on the tiles.
- **KV cache default** (`family/impl/runtime/layouts_impl.h`, `KvCacheStorage::Auto`). Hybrids defaulted
  to an e4m3 cache, which FA3 cannot read. On sm_90 `auto` is now BF16 for every stack.

FA3 alone, on an H100: a fresh 2,048-token prompt in 0.064 ms per layer (535 TFLOP/s), a 2,048-token
chunk after 6,144 keys at 719 TFLOP/s, four packed 2,048-token segments at 709; every case within
3e-3 of an FP32 reference, graph replay bit-identical to eager. The 35B-A3B server, 2,048-token prompts
from 32 users: 35.7k prompt tok/s and 968 ms median TTFT, against 28.6k and 1,203 ms before (28.9k with a
BF16 cache and FA3 off, so FA3 is the gain). Decode: one stream 282 tok/s, 16 users 1,184, 64 users
2,291 (vLLM 251, 883, 1,923). vLLM still prefills faster (39.5k, 275 ms TTFT).

Tests. `sinfer_gqa_attention_test` adds wide prompts over scattered pages (130 and 300 columns after
200 and 1,500 keys, 32 after 1,000) against its oracle; its width-invariance check now runs under
`--batch-invariant`, the contract it states.

**FP8 KV cache, as vLLM runs it (2026-10-06).** vLLM's `--kv-cache-dtype fp8` stores e4m3 keys and
values (per-layer scale, 1.0 by default), casts the query to e4m3 at a static scale of 1.0, and runs
FA3's FP8 kernel, which also rounds the softmax probabilities to e4m3 for the second product. Ours
now does the same over our e4m3 cache (a plain saturating cast, so every descale is 1):
`gqa_fa3_e4m3.cu` holds the FP8 instantiation (its own translation unit, so the two compile in
parallel), `run` casts the queries into the workspace first (`workspace_bytes(..., fp8_cache)`), and
the route takes e4m3 caches as it takes BF16 ones. Over random inputs the e4m3 queries and
probabilities cost 3.7 % relative L2 against a BF16-query oracle (the tiles: 0.19 %), but not the
model: Qwen3.6-35B-A3B-FP8's wikitext-2 perplexity (16 windows of 2,048 tokens) is 6.371 with a BF16
cache, 6.367 with e4m3 through FA3, 6.369 with e4m3 through the tiles. With FA3 on both, an e4m3
cache prefills as fast as a BF16 one (38.3k against 38.6k prompt tok/s, 32 users, 2,048-token
prompts) and decodes 2-7 % slower (263 against 283 tok/s for one stream, 2,506 against 2,563 for
64), so `auto` stays BF16 on Hopper; `fp8` halves the cache when capacity is what is short.

**Every head dim FA3 has, windows, any query group (2026-10-06).** The route above served head dim 256
without a window, i.e. Qwen3.5/3.6 only. FA3 now runs at head dims 64, 128 and 256 (TinyLlama and
LFM2; Qwen3, Qwen3-MoE and Llama 3; Qwen3.5/3.6 and Gemma's sliding layers), BF16 or e4m3, causal or
under a sliding window through FA3's local mask (`window_size_left = window - 1`, which is the
engine's `i - j < window`): twelve instantiations, one translation unit each
(`gqa_fa3_hdim{64,128,256}_{bf16,e4m3}{,_local}.cu` over `gqa_fa3_launch_impl.cuh`). Gemma 4's
512-wide global layers stay on the tiles; FA3 has no such head. Shapes whose query group has no tuned
kernels (Qwen3-8B's 32 query heads over 8, Llama 3 8B's) ran their prompts through the generic
one-warp-per-query kernel; they now take FA3 like any other shape, and the workspace plan books its
scratch for them. Qwen3-8B on one H100, one 2,048-token prompt: 9.35 s to the first token before,
0.23 s after with #104's MLP route (attention was 70 % of the 9.35 s, the MLP 28 %); Gemma 4 E4B (head dim 256, windows of 512), 32 users with 2,048-token prompts: 12.2k
prompt tok/s against 11.5k with FA3 off. Tests: FP8 wide prompts at head dims 128 and 64, under
windows of 512 and 128, and for Qwen3-8B's shape (FA3 2.9-3.7 % relative L2 against the BF16-query
oracle, the tiles about 0.2 %); BF16 wide prompts of three unregistered shapes.

## 104

**Models outside the tuned shapes (2026-10-06, after #103).** Benchmarking two models nothing had been
tuned for, Qwen3-8B (W8; 32 query heads over 8 at head dim 128, a pairing the GQA registry does not
carry) and Gemma 4 E4B, on an H100 showed three engine-wide gaps.

- **Attention for unregistered query groups** (`ops/launcher/gqa_attention_generic.cu`). A shape whose
  (head dim, KV heads) pair is registered but whose query count is not was served by one warp per
  query head and column walking the history a key at a time, each batch row its own launch, its
  append too: ~3.5 ms per layer for a Qwen3-8B decode step, about 8 tokens/s. Such shapes now take a
  split-KV route for every width FA3 does not take (decode and verify rows on any GPU; prompts off
  Hopper): one launch for every row and column, four warps per CTA on interleaved keys with a group of
  lanes per key (several keys in flight per warp), each query's history split across CTAs while the
  columns alone leave the device idle (two CTAs per SM; never under `--batch-invariant`), partials
  merged in split order by a reduce kernel; the BF16/e4m3 append is one launch as well (int8 keeps the
  tuned fill). Head dims 64-512, BF16, e4m3 and int8 caches, sliding windows; QSA selections and image
  blocks stay on the prompt kernel. The workspace plan books the partials per width, exactly as the
  launch takes them.
- **W8 SwiGLU for unaligned plans** (98055e3). A fused gate/up projection with no registered plan ran
  the per-output kernel, 28 % of a Qwen3-8B prompt; any shape the MMA tiles' alignment admits now
  takes them.
- **Mixed-round samplers** (ad21cbb). A mixed round samples its finishing prompts and its decode rows
  while the prompt chunk's roots are live, and the plan had booked one sampler row there. Gemma 4
  E4B's 262K vocabulary made the sampler the arena's largest user, and 64 users ran it out by
  960,000 bytes in the first mixed round with 63 decode rows; the prompt plans now book
  max(batch, finishing prompts) rows. The same load: no errors, 1,510 decode tok/s.

Qwen3-8B, one H100, with #103's FA3 for its prompts: one 2,048-token prompt 9.35 s to the first token
before, 0.23 s after; one stream decodes at ~83 tok/s (was ~8); 32 users with 2,048-token prompts
finish in 9.8 s (68 s before); 64 users at 512/128 decode 1,610 tok/s. Its prompts are now W8-GEMM
bound (93 % of prefill GPU time on the `mma.sync` tiles): vLLM serves the FP8 checkpoint through
DeepGEMM at 54.5k prompt tok/s against our 8.5k, and only the Qwen3.5/3.6 converters read FP8
checkpoints so far.

Tests. `sinfer_gqa_attention_test`: Qwen3-8B decode rows (one row over 2,000 keys, four rows with a
masked one, width 4, int8), one- and three-column queries with and without a 300-key window, and e4m3
decode for three unregistered shapes, all against the oracle at the BF16 bound (~0.17 % relative L2).

## 105

**FP8 checkpoints for every dense family (2026-10-06, after #104).** Only the Qwen3.5/3.6 converters
read FP8 checkpoints, so every other family's FP8 release was refused at preflight (source dtype
F8_E4M3) and its users served the BF16 release as W8, whose prompts run on `mma.sync` tiles. The
engine side was never the obstacle: the binder takes whatever format an object declares
(`bind_linear`), and every projection op dispatches block-FP8 on the stored type, on Hopper through
vLLM's sm90 block GEMM (#101).

- **One FP8 reader for every converter** (`surogate/serve/convert/common/fp8_block_source.py`, moved
  out of the Qwen3.5 MoE converter). A block-scaled export (`quant_method: fp8`, 128 x 128 blocks, Qwen's
  and DeepSeek's) keeps its codes and block multipliers wherever the object is an attention,
  linear-attention, short-convolution or dense-MLP projection whose recipe is a row program over whole
  128-row blocks: a fused parent is its constituents' blocks in recipe order. Anything else that reads
  FP8 sources (off the block grid, a draft head, a shared expert, the vision tower) and every
  compressed-tensors per-channel or per-tensor export is dequantised through the stored words and
  encoded in the converter's own format. Wired into the Qwen3, Qwen3-VL, Llama (and Granite), Gemma 3,
  dense and E-series Gemma 4 and LFM2 converters; artifacts keep their `groupwise-int` identity, as a
  GGUF's native K-quants do. FP8 routed experts stay the Qwen3.5/3.6 MoE converter's: the others
  refuse them by name.
- **Workspace for the stored format.** Those targets planned their projections for W8 and a GGUF's
  K-quants; FP8's activation planes are larger, so the plans now also take the block-FP8 figure when
  the artifact stores it (`stored_role_workspace`, `stored_format_workspace`), which leaves a W8
  artifact's plan exactly as it was.
- **The widest decode round is warmed before capture.** The ungated attention input projection stages
  a K-quant or FP8 parent through the engine-slot scratch, which grows with the round's width and
  may not grow inside a capture; warmup ran one lane (and the Marlin band), so a Qwen3-8B-FP8 server
  died capturing batch 5 ("activation scratch of 21760 bytes was first needed inside a graph
  capture"). Warmup now also runs the widest ordinary round.

Qwen3-8B-FP8 against vLLM 0.31 on one H100 (same client, 4K context, BF16 KV both): greedy output
identical to the W8 artifact's; 32 users with 2,048-token prompts 40.4k prompt tok/s (W8 8.5k; vLLM
55.7k), TTFT p50 0.85 s (vLLM 0.55 s); decode one stream 157 tok/s (W8 ~83 in #104; vLLM 227),
16 users 1,626 (vLLM 2,429), 64 users 3,363 (W8 1,610; vLLM 5,690). The remaining gap is decode at
width, not the GEMMs.

Tests. `tests/serve/test_converter_end_to_end.py`: block-FP8 Qwen3 and Llama keep every projection's
codes and multipliers bit-exact (fused q|k|v and gate|up in recipe order), LFM2 keeps its convolution,
attention and MLP projections, Gemma 3 its seven separate projections; a per-channel Qwen3 export
converts to W8 within 1 % of the stored values. The Qwen3.5 MoE FP8 tests run against the moved
module unchanged.

## 106

**Hopper decode at width and the FP8 GEMV (2026-10-06, after #105).** With FP8 checkpoints on every
dense family, Qwen3-8B-FP8 against vLLM 0.31 on one H100 still trailed at every width: one stream
157 tok/s (vLLM 227), 64 users 3,363 (5,690), 2,048-token prompts 40.4k (55.7k). vLLM runs these
linears through DeepGEMM. Everything below is engine-wide unless it says otherwise.

- **FA3 decode and verify rows** (`ops/wrapper/gqa_attention.cpp`, `gqa_fa3*.cu`). Rows over a BF16
  cache take FlashAttention-3 on sm_90, split over the keys and merged by FA3's own combine kernel
  (`flash_fwd_combine_*`, vendored from flash-attention 3451a2a); the split-KV kernels kept them
  before. An e4m3 cache keeps the split-KV kernels: FA3's FP8 kernel also rounds the probabilities
  to e4m3 for P.V, which over a long history loses most of it. `SUROGATE_SERVE_GQA_FA3_ROWS=0`
  turns the rows off; `--batch-invariant` keeps them off. The workspace plan books the largest of
  the routes a width can take plus FA3's row metadata.
- **Five tiles for Hopper's block-FP8 GEMM** (`fp8_block_sm90_gemm{,_mid,_wide}.cu`). vLLM's kernel
  carried two (a swapped 128x16 ping-pong to 64 tokens, else 128x128). The picker now takes the
  swapped 128x16 tile to 32 tokens, swapped cooperative 128x32 or 128x64 to 128, and cooperative
  128x128 or 256x128 (cluster 1x2) above, by the persistent grid's wave count; past 128 tokens the
  64-token tile stays a candidate, each tile costing its waves times 10 : 14 : 26 for 64, 128 and
  256 tokens, so narrow outputs (o, down) keep SMs busy: 20-25 % faster at 160-256 tokens on an
  8B/27B probe. `SUROGATE_SERVE_FP8_BLOCK_SM90_TILES=0` restores vLLM's pair.
- **Fused FP8 projections** (`fp8_block.cu`, `linear_projections`). Consecutive row ranges of one
  block-FP8 parent (q/k/v, q/k/gate/v, qkv/z) run as one launch: the GEMV and the tile kernel write
  each range to its own output; Hopper's CUTLASS kernel writes one packed plane, so up to 128
  tokens it runs once into a staging plane and a split kernel scatters the ranges. A block-FP8
  gate/up parent runs as one GEMM.
- **Fused SwiGLU into the down projection's quantise** (`linear_swiglu_down_add`, FP8 arm). Past the
  GEMV widths silu(gate) * up is formed, rounded to BF16 and quantised per token per 128 in one
  kernel, so the BF16 [I, T] activation is never written; codes and scales are bit-identical to
  silu_mul followed by the quantiser. Qwen3, Llama, LFM2 and dense Qwen3.5 take it (their MLPs call
  `swiglu_mlp_down_add`); Gemma 3 and 4 (GeGLU, separate gate and up) do not yet. The FP8 MoE already
  fused its gate. `SUROGATE_SERVE_FP8_BLOCK_FUSED_SWIGLU=0` vetoes it.
- **RoPE for the generic shapes** (`ops/kernel/rope.cuh`). A CTA per token walked every head; a
  decode round of one token ran on one SM. The kernel is now a warp per head, eight heads a CTA,
  grid (tokens, heads / 8), values loaded before the angles are formed and stored as bf16x2 where
  aligned: 6.7 -> 2.6 us per Qwen3-8B decode layer. Every model whose geometry has no tuned RoPE
  kernel takes it.
- **The decode GEMV** (`gemv_kernel`, every GPU). It kept a warp per row and divided by the scale
  cell's runtime size on every load. A CTA of two warps now takes two rows and splits their K
  (each warp every other 512-code chunk, two chunks in flight, partials summed in warp order), and
  the block cell's indices are shifts (a per-channel weight has its own instantiation): one token
  over the q/k/v, o, gate/up and down shapes of 8B and 27B models takes 24 % less time on an H100
  (gate/up 24576 x 4096: 47.1 -> 34.2 us, 2.9 TB/s), two tokens 13 % less.
- **Three and four tokens on Hopper** (`gemv_serves`). The GEMV's sums grow with its columns while
  the narrow CUTLASS tile reads the weight once for up to 16 tokens. On an H100 the GEMV stays the
  faster at two tokens on every shape, at three below 64 row blocks of 128 and at four below 40,
  so the o and down projections of 8B to 27B models keep it while q/k/v and gate/up take the tile
  (gate/up 24576 x 4096 at four tokens: 76.7 us on the GEMV, 45.4 quantised on the tile). Those
  rounds now quantise their activations per token per 128, as every wider round does; a parent's
  ranges run apart follow the parent's route, so their bits stay the whole linear's.
  `SUROGATE_SERVE_FP8_BLOCK_GEMV_TOKENS=4` keeps every round to four tokens on the GEMV; other
  GPUs and per-channel weights keep it to four as before.
- **Probed and dropped.** CUTLASS's stream-K scheduler for the 33-128-token tiles: slower on most
  shapes, faster only for down-shaped ones (k >= 3n), and not bit-identical once it splits K.

Qwen3-8B-FP8 against vLLM 0.31 (DeepGEMM linears; BF16 KV both), one Nebius H100, the same VM and
client for both: one stream 208 tok/s (vLLM 221), four users 602 (800), 16 users 2,298 (2,432), 64
users 4,922 (5,590), 32 users with 2,048-token prompts 50.7k prompt tok/s (53.5k). On the same VM,
`SUROGATE_SERVE_FP8_BLOCK_GEMV_TOKENS=4` gives four users 486 and every other row within 1 %. On one
Modal H100 before the GEMV rewrite and the three-and-four-token route, the same client measured one
stream 186 (vLLM 218), 16 users 2,259 (2,464), 64 users 4,397 (5,642), 2,048-token prompts 48.9k
(52.2k); Modal served an earlier run on an H200 when asked for an H100, so its harness now pins the
H100. What remains: decode at three and four tokens a round (153 tok/s a stream against vLLM's 207),
and TTFT while 32 users send 2,048-token prompts (682 ms against 264), where prefill throughput is
within 5 %, so the difference is in how prompts are admitted, not in compute.

Tests. `sinfer_linear_fp8_block_test`: the fused SwiGLU route against the unfused pair bit for bit
(eager and from a graph, five widths, a clamped case) and declined at GEMV widths; chained
projections across the tiles' widths, including a 48-block parent at four tokens whose ranges run
apart and follow its tile route; three- and four-token rounds on tall, short and per-channel weights
against the reference their route implies (quantised activations on the tile, BF16 on the GEMV).
`sinfer_gqa_attention_test`: decode rows over BF16 caches through FA3 with the plan's high-water. On
one H100 (Modal, then Nebius) the 38 RoPE, linear, SwiGLU, projection, attention and MLP tests pass
(five NVFP4 tests skip). End to end on a Nebius H100, greedy through the CLI and eight concurrent
chat requests through the server pass for Qwen3-8B-FP8, Qwen3.6-27B-FP8, Qwen3-0.6B, Qwen3.5-0.8B and
Gemma 4 E4B (one-stream CLI decode 217, 81, 661, 556 and 101 tok/s); as in #101, the 0.6B and the FP8
replies differ slightly between concurrent requests, whose rounds differ in width.

## 107

**Hopper decode at two to sixteen tokens, and admission between bursts (2026-10-06, after #106).**
After #106, Qwen3-8B-FP8 on one H100 decoded 153-158 tok/s a stream at three and four users against
vLLM's 207: those rounds ran the GEMV, whose work grows with its columns, or quantised their
activations for the narrow CUTLASS tile, whose grid has no K split. Two users decoded 181 a stream
(vLLM 222) and waited 53 ms for a first token (vLLM 27). Everything below is
engine-wide unless it says otherwise.

- **A tensor-core kernel for narrow rounds** (`fp8_block.cu`, `mma_kernel`). Two to sixteen tokens
  now take a kernel that turns each E4M3 code into a BF16 in registers (exactly: every E4M3 value is
  one) and runs m16n8k16 MMAs against the BF16 activations as they are, so nothing quantises them
  first and a round's error is the GEMV's, not the quantised tile's (sampled against a double
  reference on an H100: 1.5e-3, the BF16 output's own rounding, against 2.4e-2). A CTA takes 16 rows
  and splits K over four or eight warps by 128-blocks, two blocks in flight; each lane loads 16
  contiguous codes of two rows and the matching 32 activations (the MMA's k order permuted alike on
  both sides), a block's MMAs sum unscaled and fold in at the block's scale, and the CTA sums its
  warps in warp order. Eight warps when one wave holds every CTA, four when even four make two
  waves, else the split whose last wave idles fewer SMs (occupancy from the runtime). At four tokens
  over an 8B model's q/k/v, o, gate/up and down on an H100 (us): 11.5 / 8.6 / 37.8 / 21.1, against
  the GEMV's 14.4 / 11.1 / 48.7 / 28.6 and the tile's 18.2 / 17.7 / 43.0 / 42.7 with its quantise;
  flat from one to eight tokens, 5-10 % slower at sixteen. In the engine at four users the four
  projections of a layer take 82 us against 122. Alone the GEMV reads one and two tokens faster
  (34.0 against 37.5 us at 24576 x 4096), but inside a decode round its kernels ran slower than
  alone (two tokens: 26.1 us on average over the 8B's four shapes against 18.5; one token: 21.5
  against 17.9; the SM clock held 1,980 MHz, so the cause is not yet known) while the tensor-core
  kernel ran within 5 % of its own. Two tokens therefore take the tensor cores (Qwen3-8B-FP8: 212
  tok/s a stream at two users against 184; Qwen3.6-27B-FP8: 75 against 74); one token stays on the
  GEMV, where the trade depends on the shapes (the 8B decodes 217 on the tensor cores against 210,
  the 27B 78 against 80). Either scale cell, chained row ranges and residual accumulation are
  covered. On by default on sm_90 only, where it was measured (other GPUs keep their routes);
  `SUROGATE_SERVE_FP8_BLOCK_MMA=0` turns it off, `=1` on, on any GPU, and
  `SUROGATE_SERVE_FP8_BLOCK_GEMV_TOKENS=N` (0 to 4) keeps rounds up to N tokens on the GEMV.
- **Single rounds while a lane is free** (`runtime/engine/concurrent_executor.h`). Round chaining
  (#32) ran eight decode rounds a burst whenever no request waited, and admission waits for a burst
  to end. A closed-loop client's next turn arrives just after the burst that finished its last turn
  began, so it waited out nearly the whole burst. A free lane now takes single rounds whether or
  not a request waits yet; full lanes keep the eight-round burst (`SUROGATE_SERVE_BURST_CAP`), and
  `SUROGATE_SERVE_FREE_LANE_BURST` sets the free-lane length. Qwen3-8B-FP8: TTFT p50 52 -> 19 ms at
  two users, 30 -> 19-20 ms at three to sixteen, 36 -> 27 ms at 64, with the same decode tok/s in
  total (each stream's share of the round time moves from waiting to decoding, so a stream's decode
  rate dips 1-2 % from three users up); one stream decodes as fast (210 tok/s; Qwen3-0.6B 690 ->
  685, Qwen3.5-0.8B 565 -> 563). The host's per-round work overlaps the GPU, which is why bursts no
  longer pay for themselves at these widths.
- **The decode GEMV past one token** (`gemv_kernel`, every GPU). Each code was converted once per
  (row, token) pair and each activation once per row. They are now converted once a row and once a
  chunk (shared by the CTA's rows), with the same sums in the same order: on an H100 four tokens take
  31-47 % less time over the 8B/27B shapes (down 4096 x 12288: 42.6 -> 28.8 us), two tokens 15-26 %
  less. Without the tensor-core kernel the GEMV now keeps three tokens on every weight and four below
  96 row blocks.
- **RMSNorm's gain and operand loads** (`ops/kernel/rmsnorm.cuh`, every kernel shape). They went out
  after the row's reduction and its barriers, a second memory round trip; they now go with x's.
  Bit-identical; the 4096-wide CTA kernel at four users 3.7 -> 2.5 us (73 launches a round).

Qwen3-8B-FP8 against vLLM 0.31 (DeepGEMM linears, BF16 KV both) on the same Nebius H100, 512-token
prompts and 128 new tokens, decode tok/s a stream and TTFT p50: 1 user 210 / 229 (13 / 24 ms), 2
users 212 / 222 (19 / 26), 3 users 206 / 215 (19 / 25), 4 users 201 / 211 (19 / 23), 8 users 181 /
194 (20 / 23), 16 users 155 / 169 (20 / 31), 64 users 78 / 94 (27 / 44); 32 users with 2,048-token
prompts 51.0k / 53.9k prompt tok/s, TTFT 679 / 257 ms. vLLM varies between VMs (16 users 156 on
another H100 the same day, where our build measured 153-157), ours within 2 %. Qwen3.6-27B-FP8 (no
MTP), ours alone: 1 user 80 tok/s a stream (TTFT 41 ms), 2 users 75 (59 ms; 74 and 86 ms before), 4
users 72 (59 ms; 72 and 149 ms before). What remains: 64 users (83 % of vLLM's decode), one to
sixteen users (92-96 %), and TTFT under long prompts, where prompts wait behind running streams by
design.

Tests. `sinfer_linear_fp8_block_test` runs three times: by default, with the tensor-core kernel off
(`sinfer_linear_fp8_block_mma0_test`) and forced on (`..._mma1_test`, the route other GPUs can
opt into). New cases: 2, 6, 7, 9, 12, 13 and 16 tokens (one and two 8-token groups, block and
per-channel cells, row ranges, K over four and eight warps), four tokens at 96+ row blocks, a
two-token chain, a chain whose ranges are each under 96 blocks while the parent is not, and the
fused SwiGLU pair at a 12288 output. On one Nebius H100 the 47 RoPE, linear, SwiGLU, projection,
attention, MLP, norm, SiLU and batch-invariance tests pass (five NVFP4 tests skip). End to end,
greedy through the CLI and eight concurrent chat requests through the server pass for
Qwen3-8B-FP8, Qwen3.6-27B-FP8, Qwen3-0.6B, Qwen3.5-0.8B and Gemma 4 E4B (one-stream CLI decode
217, 81, 673, 573 and 104 tok/s).

## 108

**Sampling, the W8 LM head and staged projections at 64 users (2026-10-07, after #107).** After
#107 Qwen3-8B-FP8 on one H100 decoded 78 tok/s a stream at 64 users against vLLM's 94. Of the
round's time past vLLM's, the FP8 GEMMs were about half, the LM head and sampling about a third.
Everything below is engine-wide.

- **A greedy route through the sampler** (`ops/kernel/sampling.cuh`, `sampling_greedy_kernel`). A
  greedy column needs only the argmax over its allowed tokens, but went through the candidate
  route: one CTA per 512-token tile, 19,008 CTAs and 81 us for the 19 MB of 64 columns of a
  151,936-token vocabulary, bound by scheduling and 2-byte loads. A greedy CTA now reads one
  8,192-token chunk of one row with 16-byte loads (a row with a bias or a barred token a token at a
  time) and the last to finish reduces the chunk maxima: 12 us. One key per token, ties to the lower
  id, so the result is the old route's bits however the row is split.
- **Only the rows that need them walk the candidate passes** (`sampling_sorted.cuh`,
  `sampling_for_each_unit`). The candidate tiles, the sorted tiles and their merge passes launched a
  CTA per (tile, row) and returned early on rows that skip them, greedy rows included, or walked the
  rows from each CTA. A resident grid now counts each chunk of 256 rows' units in shared memory (a
  prefix sum) and strides over the admitted ones only: the top-k tiles 81 -> 15 us at 64 greedy
  columns, and a round's eight merge passes cost nothing when no row samples.
- **`sampled_logprob` reads 16 bytes at a time** (`ops/launcher/sampled_logprob.cu`), four loads in
  flight a thread: one block per column read a whole row twice with one 2-byte load in flight, 33 us
  whatever the batch; 16 us at 64 columns.
- **32-row CTAs for wide W8 heads** (`ops/linear/w8/w8_rowsplit_gemm_splitk.cu`). Every CTA stages
  its columns' activations for the whole K, so 16-row CTAs over a vocabulary head read them from L2
  eight times over the weight's own bytes. When the weight still gives two 32-row CTAs an SM, a CTA
  takes two 16-row tiles (bit-identical: each output's K order is the kernel's). Qwen3-8B's head
  (151936 x 4096) alone: 376 -> 331 us at one token, 659 -> 520 us at 64. Narrower weights keep one
  tile (6144 x 4096 would go 17 -> 20 us).
- **Hopper's staged projections to 1,024 tokens** (`ops/linear/fp8_block/fp8_block.cu`). q/k/v
  ranges of one parent ran as one GEMM into a staging plane only up to 128 tokens; past that they ran
  apart, where a 1024-row k or v range at 576 tokens (a 512-token prompt beside 64 decode rows) is 40
  tiles on 132 SMs: Qwen3-8B's q, k and v took 26.8 + 12.6 + 13.0 us, against 31.1 for vLLM's one
  GEMM. The plane is rows x tokens BF16 (12 MiB for 6,144 rows at the cap);
  `SUROGATE_SERVE_FP8_BLOCK_STAGED_TOKENS` lowers the cap.

Qwen3-8B-FP8 on one Nebius H100, 512-token prompts and 128 new tokens, decode tok/s a stream: 64
users 78.5 -> 81.8, 16 users 155.7 -> 160.0, one user 212.6 either way; 32 users with 2,048-token
prompts 50.9k prompt tok/s (50.7k before).

Tests. `sinfer_sampling_test` runs its greedy contract (penalties and filters that a greedy row
ignores, ties, padding past the vocabulary) on a 16-byte-aligned row stride and on an odd one, and
gains a `sampled_logprob` contract against a host log-softmax (three vocabularies, padded and not,
greedy and tempered columns). The FP8 chain test adds 576 and 1,100 tokens (staged, and past
the cap). On one Nebius H100 the 44 sampling, speculative, argmax, batch-invariance, MTP, DFlash,
linear, W8 and head tests pass; end to end, the CLI and eight concurrent server requests pass for
Qwen3-8B-FP8, Qwen3.6-27B-FP8, Qwen3-0.6B, Qwen3.5-0.8B and Gemma 4 E4B.

## 109

**DeepGEMM's Hopper FP8 GEMM for 33-token and wider rounds (2026-10-07, after #108).** vLLM runs
fine-grained (128 x 128 block) FP8 linears on H100/H200 through DeepGEMM; in-engine profiles at 64
users put our CUTLASS tiles (#105, #107) at about 1.26x its time per token. Everything below is
engine-wide: it applies to every block-FP8 linear on sm_90, whatever the model.

- **The kernel** (`src/third_party/deep_gemm`, MIT; its `NOTICE` lists the local changes). DeepGEMM
  2.8.1's sm90 1D2D kernel: wgmma with the per-128 activation and weight scales applied per K
  block in registers, TMA loads and stores, persistent warp-specialised CTAs, optional 2-CTA TMA
  multicast. DeepGEMM JIT-compiles a kernel per shape; here 30 tiles are compiled ahead of time
  (`ops/linear/fp8_block/fp8_block_sm90_deepgemm_tiles*.cu`) and DeepGEMM's own cost model picks
  one per call (`fp8_block_sm90_deepgemm.cu`). The residual add of `linear_add` seeds the FP32
  accumulators from the output, so outputs without a residual are the CUTLASS tiles' bits and with
  one are within one BF16 ulp (summed before rounding instead of after).
- **Five tiles run as their 2-CTA twins** (`fp8_block_sm90_deepgemm_tiles.h`,
  `SINFER_DG_STAND_INS`). With N as a run-time value (DeepGEMM compiles N and K in), the
  single-CTA 128 x 144, 128 x 160, 128 x 192, 256 x 112 and 256 x 128 tiles spill 80 to 520 bytes
  of registers in the K loop (`cuobjdump --dump-resource-usage`) and ran 1.2 to 3.2x slower than
  the CUTLASS tiles. Compiling N in removes the spill; K alone, a larger math register budget
  (setmaxnreg 240) or less unrolling do not. Their 2-CTA twins don't spill, so those five are not
  compiled: the cost model still scores them, and a round that picks one launches its twin, 0.67
  to 0.99x of the CUTLASS tiles' time on those rounds as routed (Qwen3-8B's o projection at 576
  tokens 26.7 -> 19.5 us, vLLM's DeepGEMM 17.2).
- **Routing** (`fp8_block_sm90_gemm.cu`). Rounds from 33 tokens take DeepGEMM (narrower ones take
  the tensor-core kernel or the GEMV of #107/#108), except two picks that measured slower than the
  CUTLASS tiles, which those keep (`DeepGemmOperands::where_faster`): a 64-row tile past 64 tokens
  (1.0 to 1.5x; its single math warpgroup waits on its MMAs before promoting each K block) and a
  256-row tile with a residual (each thread seeds twice the accumulators before its first MMA; up
  to 1.2x). `SUROGATE_SERVE_FP8_BLOCK_DEEPGEMM=0` turns the route off, `=N` starts it at N tokens,
  `=N-M` keeps it to N..M.

GEMM time, one Nebius H100, 16 q/k/v, o, gate/up and down shapes of 0.6B to 70B dense models at
33 to 2,048 tokens, each timed from a CUDA graph of 200 launches (`sinfer_fp8_block_gemm_bench`, a
serve-tests binary, not a ctest): DeepGEMM as it picks 0.973x the CUTLASS tiles' total, as routed
0.959x; on the eight Qwen3-8B and Qwen3.6-27B shapes at 33 to 2,048 tokens the routed total is
about 1.06x vLLM 0.31's JIT-compiled DeepGEMM (another H100).

Qwen3-8B-FP8 on one Nebius H100, 512-token prompts and 128 new tokens, decode tok/s a stream, with
vLLM 0.31 on the same VM: 64 users 81.6 -> 85.2 (vLLM 92.7), 16 users 159.9 -> 162.3 (160.5), one
user 213.5 -> 213.2 (230.7); 32 users with 2,048-token prompts 51.7k -> 52.4k prompt tok/s
(55.1k). The 64-user TTFT p50 read 24.9 to 31.9 ms over four runs with the route on, 25.6 to 26.3
off (vLLM 57.3). Qwen3.6-27B-FP8 moves within run-to-run noise: 16 users 52.5 -> 53.0, 64 users
28.4 -> 28.2, 32 x 2k prefill 14.95k -> 15.10k.

Tests. `sinfer_linear_fp8_block_deepgemm0_test` runs the FP8 block suite with the route off, so
both routes stay covered; the GEMM bench compares DeepGEMM's output with the CUTLASS tiles' on
every shape it times (bit-identical on all 160 shape and token points without a residual). On one
Nebius H100 every serve test the serve-tests target builds passes (210; the speech, TTS and two
vision tests it doesn't build report Not Run), and the CLI and eight concurrent server requests
pass for Qwen3-8B-FP8, Qwen3.6-27B-FP8, Qwen3-0.6B, Qwen3.5-0.8B and Gemma 4 E4B.

## 110

**Attention metadata once per round (2026-10-07, after #109).** In-engine profiles of Qwen3-8B-FP8
on an H100 put two small kernels in front of every attention layer's FA3 decode launch: the rows'
segment arrays (`rows_metadata`, 1.2 us) and FA3's scheduler metadata (`prepare_varlen_num_blocks`,
2.8 us at one user, 3.8 at 64), against vLLM's per-layer forward and combine alone (it computes the
scheduler metadata once per step). Both depend only on the round's positions, valid columns,
block-table rows and the launch geometry, which every layer of a stack shares. Engine-wide: any
model whose decode or verify rows take FA3 (#106).

- **`ops::GqaRoundMetadata`** (`api/ops/gqa_attention.h`). A round's attention layers pass one to
  the batched `gqa_attention` / `gqa_attention_cached`; its storage is a slice of the round state
  (`api/family/round_state.h`, `round attention metadata`, a few KiB at the batch capacity). The
  first FA3 rows launch over a given input set (the arrays' addresses, width, batch, head geometry,
  window and split bound; up to four sets, so alternating windows each get theirs) derives the
  segment arrays and the scheduler metadata into it; the rest of the round's layers read them and
  skip both kernels. The text runtime begins a round before each layer loop (`run_layers` and both
  mixed loops); MTP layers and anything without a round compute their own as before. Captured
  graphs replay it as they capture it: the first layer's launches recompute from the new positions.
- **A tile counter per layer** (`ops/gqa_sm90/gqa_fa3.{h,cu}`). FA3's dynamic tile scheduler
  counts tiles with a semaphore that its prepare kernel zeroes and a split launch's combine resets;
  launches that skip the prepare get one counter each (`PagedLaunch::tile_counter`), all zeroed by
  the round's `rows_metadata` launch, so no layer reads another's leftover count.
  `PagedLaunch::scheduler` / `prepare` select the shared metadata, as FA3's
  `skip_scheduler_metadata_computation` does for vLLM.
- **The split combine launches with programmatic dependent launch** (`gqa_fa3_combine.cu`), as
  FA3's own API does; its last CTA waits on the forward before resetting the counter.
  `SUROGATE_SERVE_GQA_FA3_PDL=0` turns that off, `SUROGATE_SERVE_GQA_ROUND_METADATA=0` the sharing.

Qwen3-8B-FP8 on one Nebius H100, 512-token prompts and 128 new tokens, decode tok/s a stream, with
the sharing off -> on and vLLM 0.31 on the same VM: one user 213.5 -> 221.1 (vLLM 228.8), 16 users
163.2 -> 167.0 (153.6), 64 users 85.7 -> 86.7 (92.4); 32 users with 2,048-token prompts 52.2k ->
52.5k prompt tok/s (55.1k). The combine's PDL is a small part of that (220.3 / 166.2 / 86.3 without
it). Qwen3.6-27B-FP8: one user 80.3 -> 82.6, 64 users 28.2 -> 28.3.

Tests. `sinfer_gqa_attention_test` adds a four-layer round (alternating 256-token windows, widths
1 and 4, histories of 40 and 2,600 keys so long rows split): every layer's output with the shared
metadata is bitwise the output without it, eagerly, after the positions move, and from a captured
graph replayed at two further positions; on Hopper the round holds two input sets of two launches
each. On one Nebius H100 every serve test the serve-tests target builds passes (210), and the CLI
and eight concurrent server requests pass for Qwen3-8B-FP8, Qwen3.6-27B-FP8, Qwen3-0.6B,
Qwen3.5-0.8B and Gemma 4 E4B.

## 111

**Query/key norm and RoPE in one kernel (2026-10-07, after #110).** Every attention layer of a
model with per-head query/key RMSNorm (Qwen3, Qwen3.5/3.6, Gemma) ran three launches between its
QKV projection and attention: the query norm, the key norm and the rope over both. vLLM fuses
them. Engine-wide: any family with `attention_qk_norm` and a rotary layer, on every GPU.

- **`ops::qk_norm_rope`** (`api/ops/qk_norm_rope.h`, `ops/kernel/qk_norm_rope.cuh`). A warp a
  head and a block a (token, eight heads), the rope kernel's grid: the warp loads its head,
  reduces it the way the rmsnorm kernel the separate op would dispatch reduces it
  (`rmsnorm_d128_bf16x2_kernel` for a plain gain at 128, `rmsnorm_warp_bf16x2_kernel` for 64 to
  256), rounds the normalised head to BF16 as that op writes it, and rotates it with the angles
  the rope kernel the separate op would dispatch computes (the generic kernel's double-precision
  phases, or the fixed Text1D / TextMrope / DFlash tables for the shapes `rope.cu` sends there;
  `rope_interleaved`'s sections too). The partner channel is in the same lane when `rotary_dim / 4`
  is a multiple of 32 and a shuffle away when it is a power of two below 32; anything else (and
  head dims outside 64..256) declines, and the layer runs the separate ops. A layer without keys
  of its own normalises and rotates only its queries.
- **The runtime** (`text_context_impl.h`): `attn_mix`, `mixed_chunk_multi` and
  `mixed_graph_window` try the fused launch first and fall back to the separate ops. The rope
  positions are derived before the norm now. Debug probes (`SUROGATE_SERVE_DUMP_RESIDUAL`) keep
  the separate ops, so the post-norm probe still sees the unrotated plane.
  `SUROGATE_SERVE_QK_NORM_ROPE=0` turns the fusion off.
- **A rotated pair's roundings are spelled out** (`rope.cuh`, `rope_rotated_first/second`):
  `__fmaf_rn(first, c, -__fmul_rn(second, s))` and `__fmaf_rn(second, c, __fmul_rn(first, s))`,
  in the generic kernel, the fixed kernels and the fused one. Left to the compiler, the fixed
  kernels contracted `first * c - second * s` the other way from the generic kernel, so a few
  values in a million differed by one BF16 step between kernels that must agree. The fixed
  kernels' outputs move by that much on those values.
- `rmsnorm_fp32_kernel` moved from `rmsnorm.cuh` into its launcher: the header now has a second
  includer, and a non-template kernel defined in it was a duplicate symbol at link.

Qwen3-8B-FP8 on one Nebius H100, 512-token prompts and 128 new tokens, decode tok/s a stream,
fusion off -> on: one user 223.6 -> 228.6, 64 users 87.1 -> 87.4; 32 users with 2,048-token
prompts 52.3k -> 52.1k prompt tok/s (noise).

Tests. `sinfer_qk_norm_rope_test`: 15 geometries (Qwen3 / Llama heads, the DFlash shape,
Qwen3.6's fixed-table and interleaved heads, Gemma's full and partial rotations, narrow heads,
queries only) at 1, 3, 64 and 333 tokens from positions 0, 9,000 and 250,000, each bitwise the
separate rmsnorm + rope; two geometries outside the domain decline without writing. On one
Nebius H100 it and every rope, rmsnorm and linear test pass, and Qwen3-8B-FP8's CLI and eight
concurrent server requests pass.

## 112

**A pipelined W8 kernel for small rounds (2026-10-07, after #111).** On an H100 the
batch-consistent W8G32 route (`launch_w8_consistent`) read Qwen3-8B's W8 vocabulary head
(151936 x 4096) at 2.0 TB/s at one token, 330 us against a 197 us streaming read of its codes:
the medium-T kernel stages one 256-wide K group at a time and loads that group's scales inside
its MMA loop, so a CTA has about 8 KiB in flight and stalls twice a group.

- **`w8_rowsplit_pipelined_kernel`** (`ops/linear/w8/w8_rowsplit_gemm_pipelined.cuh`). The
  medium-T kernel's arithmetic -- four K-split warps, each weight rounded once to BF16 from its
  FP16 group scale, each warp's K slices in the same mma order, the same split combine -- with a
  `Stages`-deep cp.async pipeline over codes, activations and scales (a row's scales over one
  group are 16 contiguous bytes), in dynamic shared memory. Every output is the medium-T kernel's
  bits, so the route stays batch-consistent. `RowGroups = 2` gives a CTA two sets of four warps
  over one staging of the activations, each set over its own 32 rows; each K step dequantises
  the weight fragments of every row tile before the activation fragment that feeds them all is
  loaded.
- **The schedule** (`w8_rowsplit_gemm_splitk.cu`, from the variants' sweep): up to 8 columns,
  four groups in flight (the head 330 -> 229 us, 12288 x 4096 30 -> 23 us); 9 to 32 columns, two
  warp sets a CTA where the rows give each SM four or more 64-row CTAs (the head 311 -> 274 us at
  16 columns, 380 -> 333 at 32); past 32 columns, or 17 to 32 on 16-row weights, the medium-T
  kernel as before. On sm_90 by default; `SUROGATE_SERVE_W8_PIPELINED=0` turns it off, `=1` on any
  device, `SUROGATE_SERVE_W8_ROW_GROUPS=1` drops the shared staging.

Qwen3-8B-FP8 (W8 head) on one Nebius H100, decode tok/s a stream, pipelined off -> on: one user
226.2 -> 231.3, 16 users 168.6 -> 170.1, 64 users unchanged (the medium-T kernel). vLLM 0.31 on
the same VM type: 228.8, 153.6, 92.4. With #111, one user 221.1 -> 231.3 since #110.

Tests. `sinfer_w8_pipelined_test` checks every row tiling, row grouping and pipeline depth
against the medium-T kernel bitwise at widths 1 to 129 on a head-like shape, two narrow ones
(one with K a group short of the deepest pipeline) and rows only 16-row CTAs tile; `bench`
times them all beside a streaming read. Passes on one Nebius H100 with the linear and W8 tests.

## 113

**FA3 decode on one MMA warpgroup (2026-10-07, after #112).** vLLM's FlashAttention fork runs a
launch whose segments pack at most 64 query rows (`seqlen_q x heads per KV head <= 64`: decode)
with a 64-row M tile on one MMA warpgroup, at head dim 64 or 128 without a window (its
`heuristics.h`, `use_one_mma_wg`; a 1x1x1 64x128 tile in its H100 profiles at 64 users). The
engine's FA3 decode rows ran the 128-row two-warpgroup tile, which pads a decode row's packed
query group (4 rows for Qwen3-8B) to 128 and keeps fewer CTAs on the keys at once.

- **`tile_size_fwd_sm90`** (`src/third_party/flash_attn3/tile_size.h`) takes vLLM's
  `use_one_mma_wg` and returns its BF16 decode tiles (`{64, 192}` at head dim 64, `{64, 128}`
  causal at 128); `run_flash_fwd` passes it through. The kernel itself already handles one MMA
  warpgroup (its register split and scheduler barrier have that case upstream).
- **`gqa_fa3::launch<..., OneMmaWg>`**: four new instantiations (head dim 64 and 128, BF16,
  causal, split and not), `gqa_fa3_hdim{64,128}_bf16_onewg[_split].cu`. `gqa_fa3.cu` takes them
  where vLLM would (max_q x query group <= 64, head dim 64 or 128, no window, BF16 cache) for
  decode and verify rows and narrow prompt segments alike, and `row_splits` sizes the split with
  the same tile. Windowed layers, head dim 256 and the e4m3 cache keep the 128-row tile.
  `SUROGATE_SERVE_GQA_FA3_ONE_WG=0` turns it off.

Qwen3-8B-FP8 on one Nebius H100, decode tok/s a stream, in-job A/B off -> on: one user 231.3 ->
232.8, 16 users 170.5 -> 171.3, 64 users 87.2 -> 88.6 (vLLM 0.31 on the same VM type: 228.8,
153.6, 92.4).

Tests. Every GQA attention test passes on the H100 (the FA3 rows cases at head dims 64, 128 and
256, and the round-metadata test, whose global and windowed layers now take different tiles in
one round); Qwen3-8B-FP8's CLI and eight concurrent server requests pass.

## 114

**W8 batch-consistent GEMM on Hopper's wgmma, and a dequantisation off the conversion unit
(2026-10-07, after #113).** At 64 users Qwen3-8B-FP8's W8 LM head (151936 x 4096) was the
largest gap to vLLM in an nsys profile: the consistent route's medium-T kernel took 515 us a
64-token round, where vLLM's BF16 head takes 432.

- **The dequantisation** (`w8_small_t_bf16_pair_from_s8(values, scale)` in
  `w8_small_t_mma.cuh`, shared by the medium-T, pipelined, small-T and GDN input-projection
  kernels) converted each code with I2F, which issues 16 results a clock an SM and bounded the
  kernels. A code with its sign bit flipped is now the low byte of the float 2^23 + (code + 128),
  and subtracting 2^23 + 128 leaves it exactly (PRMT and FADD), so the FP32 products and their
  BF16 roundings are unchanged; `sinfer_w8_pipelined_test` checks every code pair against every
  finite FP16 scale. On the H100 head: the pipelined kernel at one token 227 -> 216 us (a plain
  read of the codes takes 197), the medium-T kernel 327 -> 270.
- **`w8_rowsplit_wgmma_sm90.cu`** (in the 90a archive; a stub elsewhere): the medium-T kernel's
  arithmetic with a warpgroup in each K-split warp's place and each k16 step one wgmma m64nNk16,
  A (the dequantised weights) from registers and B (the activations) from shared memory. A
  probe on the H100 found a chained wgmma k16 step rounds exactly like mma.sync m16n8k16 (0 of
  16.8M outputs differ), so every output keeps the medium-T kernel's bits. One producer warp
  loads codes, scales and activations with TMA (128-byte swizzle, which is the activations'
  K-major wgmma layout) into four stages behind full/empty mbarriers, and each group is
  dequantised into one of two register sets while the previous group's wgmmas run. 64 rows a
  CTA: a 544-thread CTA leaves 96 registers a thread, and two row tiles at 64 columns spilled.
  Head at 64 tokens 507 -> 365 us, at 40 and 48 460/500 -> 384/368; a 12288 x 4096 projection
  at 64 tokens 44.8 -> 42.1, 4096 x 12288 81 -> 64. Up to 32 tokens the pipelined kernel stays
  faster, so `launch_w8_consistent` sends a 64-token slice here from 33 columns
  (`SUROGATE_SERVE_W8_WGMMA_MIN_COLUMNS`; `SUROGATE_SERVE_W8_WGMMA=0` turns it off).

Qwen3-8B-FP8 on one Nebius H100, decode tok/s a stream, in-job A/B with the wgmma route off ->
on: one user 233.3 -> 233.4, 16 users 171.7 -> 171.6, 64 users 88.9 -> 90.1 (vLLM 0.31 on the
same VM type: 228.8, 153.6, 92.4).

Tests. `sinfer_w8_pipelined_test` (pipelined and wgmma kernels bit-identical to the medium-T
kernel at 1-129 columns over four shapes, plus the exhaustive dequantisation check) and every
W8 and linear op test pass on the H100; Qwen3-8B-FP8's CLI and eight concurrent server
requests (identical outputs) pass.

## 115

**One turn checkpoint per lane (2026-10-08, after #114).** A retained conversation on a model with
recurrent state (Qwen3.5/3.6, Qwen3-Next, LFM2) resumes from its turn checkpoint whenever the next
prompt does not extend it token for token: the template drops the turn's thinking once a new user
message arrives, re-renders a tool call, or trims a reply's whitespace. A lane without one prefills
the whole conversation again. The checkpoint store was sized at an eighth of one context's KV,
which gave the 35B Qwen3.5-MoE (surogate/Surogate3.7-35B-A3B-NVFP4, 32 MiB of recurrent state a
lane) seven checkpoints for sixteen lanes at a 204,800-token context with FP8 KV, and one at 32k.
When more conversations than checkpoints were active, capturing a turn's checkpoint took the
least recently used one from an idle lane, and that conversation's next turn, if it could not
append, fell back to the shared system prompt.

- **`persistent_layout`** (`family/impl/runtime/layouts_impl.h`) sizes the store at one checkpoint
  per lane. Each costs what the lane's live recurrent state does and is mapped only while a lane
  holds one; the count does not depend on the KV capacity, so automatic KV sizing stays affine.
  `SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=N` keeps fewer (at least one) where memory is short.
- The startup `KV capacity` line ends with `turn-checkpoints=N x size` for models that have them
  (`MemorySummary::conversation_checkpoints`, `conversation_checkpoint_bytes`).

DGX Spark, the 35B NVFP4 with FP8 KV, `--max-num-seqs 16 --max-model-len 204800`, eight agents
each running a conversation from about 100k to 160k tokens (`agentic_long_bench.py --agents 8
--max 160000`), one build with the count set to 7 -> the new default of 16: turns that recomputed
their conversation 4 -> 0 (warm turns' computed tokens at most 122,437 -> 4,186), output 25.9 ->
30.0 tok/s across the agents, warm-turn time to first token p50 5.3 -> 3.8 s and p90 14.0 -> 7.9 s,
wall time 1,307 -> 1,119 s. Checkpoint restores 21 -> 26, appends 132 -> 134. Startup reservation
+288 MiB.

Tests. The A/B above, both runs without errors or warnings in the server log. The store's own
test, `sinfer_conversation_checkpoints_test`, sets its count directly and is unaffected.

## 116

**Shorter prompts prefill first (2026-10-08, after #115).** Staged prompts share each round's
prefill window in staging order (`launch_mixed_round` fills it from the front), so the prompt at
the front takes all of it until it finishes. In arrival order a follow-up turn of a few thousand
tokens waited behind every new conversation's 100k-token prompt staged before it: eight agents on
the 35B on a DGX Spark, conversations started 5 s apart, gave the first follow-up turns 141, 100,
65 and 25 s to their first token, the prompts ahead of them ~35 s each.

- **`ConcurrentExecutor::stage_prefill`** (`runtime/engine/concurrent_executor.h`) stages an
  admitted prompt ahead of the staged prompts in a larger size class, a class being a factor of four
  in tokens still to compute (`bit_width(prefill_remaining) / 2`), and behind the rest. Prompts of
  similar size keep their arrival order, so a long prompt waits only while much shorter ones are
  staged, and a prompt's class is fixed when it is staged. Pipeline stages keep arrival order
  (every stage must run the same rounds). `PrefillLaneSet::insert` keeps the set's order.
- `SUROGATE_SERVE_PREFILL_ORDER=arrival` keeps arrival order.

DGX Spark, the 35B NVFP4 with FP8 KV, `--max-num-seqs 16 --max-model-len 204800`, eight agents
from about 100k to 130k tokens (`agentic_long_bench.py --agents 8 --max 130000`), one build with
arrival order -> the new order: the four follow-up turns sent while new conversations prefilled
141.2 / 100.5 / 65.3 / 25.4 -> 3.6 / 2.3 / 3.5 / 2.2 s to their first token, warm-turn time to first
token p50 3.8 -> 2.4 s and p90 25.4 -> 4.2 s. Output 23.0 -> 22.9 tok/s, wall time 705 -> 715 s,
slowest cold start 287.5 -> 295.7 s to its first token. Those early turns then decode at 1.4-2.2
tok/s instead of 6-8, because while a long prompt prefills a decode row gets one token a mixed
round (~0.75 s at 100k context), so they finish about when they did before; the first token is
what this change moves.

Tests. The A/B above, both runs without errors or warnings in the server log, and a one-word chat
answered correctly.

## 117

**Replies keep decoding while long prompts prefill (2026-10-08, after #116).** A mixed round gives
each decoding sequence one token, and a round that carries a chunk of a 100k-token prompt at that
context takes ~0.75 s on the 35B on a DGX Spark, so while new conversations' prompts prefilled,
the replies of the conversations already running crawled at 1.4-2.2 tok/s. With #116 such a turn
got its first token in 2-4 s and then took up to 151 s to finish its 200 tokens.

- **`ConcurrentExecutor::decode_share`** (`runtime/engine/concurrent_executor.h`): after each mixed
  round that carried decode rows and took longer than 0.25 s (`kDecodeShareMinMixedRound`; a
  shorter round already decodes at 4 tok/s or more), decode-only rounds run for share / (1 - share)
  of its time, so the decoding sequences get that share of the time while long prompts prefill and
  the prompts keep the rest. The owed time is capped at 2 s and dropped once nothing prefills.
  Default 0.25; `SUROGATE_SERVE_DECODE_SHARE` sets it in [0, 0.9], 0 turns it off.

DGX Spark, the 35B NVFP4 with FP8 KV, `--max-num-seqs 16 --max-model-len 204800`, eight agents
starting 5 s apart, each from about 100k to 130k tokens (`agentic_long_bench.py --agents 8 --max
130000`), with #116's ordering, share 0 / 0.25 / 0.5 (before the 0.25 s threshold, which these
rounds all exceed):

| | 0 | 0.25 | 0.5 |
|---|---|---|---|
| Warm turn, send to last token, p50 / p90 / worst | 37.6 / 69.6 / 151.3 s | 27.6 / 50.6 / 58.3 s | 15.6 / 18.9 / 23.1 s |
| Warm-turn time to first token, p50 / p90 | 2.4 / 4.2 s | 3.1 / 4.3 s | 3.5 / 5.2 s |
| New conversation's first token, p50 / worst | 180 / 296 s | 271 / 480 s | 401 / 679 s |
| Output tok/s, all agents | 22.9 | 23.1 | 20.1 |

The share moves time from new conversations' prompts to the turns of conversations already
running: at 0.5 those turns were 2.4x faster, the new conversations started 2.3x later and output
fell 12%; 0.25 kept the output.

Tests. The runs above, each without errors or warnings in the server log.

## 118

**Prompt attention over an FP8 cache lands its codes with cp.async and keeps a running maximum
(2026-10-08, after #117).** On a DGX Spark a cold 108,173-token prompt to the 35B NVFP4 with FP8 KV
took 42.2 s to its first token, against vLLM 0.31's 32.4 s (on BF16 KV: its FP8 KV does not start on
GB10), and the prompt kernel `gqa_attention_prefill_bf16_kernel` was 59% of the GPU time. Over an
e4m3 cache it widened every K and V block to bf16 with plain loads between its barriers, so the
cache reads did not overlap the tensor cores, and it rescaled the output against each block's own
maximum.

- **`gqa_prefill_stage_raw_fp8`** (`ops/kernel/gqa_attention_prefill_bf16.cuh`) lands a block's e4m3
  codes with cp.async in an arena behind the bf16 tiles (`kGqaPrefillFp8SmemBytes`, 96 KiB at head
  dim 256), two slots each for K and V, a block ahead; **`gqa_prefill_widen_fp8_slice`** widens them
  in shared memory in slices between the QK and PV MMAs, with the codec of the old path. A 512-wide
  head has no room and keeps widening from global memory.
- The kernel's softmax is FlashAttention-2's: P = exp2(S - m) against the running maximum feeds the
  tensor cores straight into the output, which is rescaled only when a row's maximum moved (a
  warp vote), and each thread's share of the row sum is added across the quad once, at the end.
  The prompt bits are no longer the split-KV kernels'; `--batch-invariant` keeps prompts on those.

DGX Spark, the 35B NVFP4 with FP8 KV, one cold 108,173-token prompt (`agentic_long_bench.py
--agents 1 --start 100000 --max 100500`):

| | main | codes by cp.async | + running maximum | vLLM 0.31 |
|---|---|---|---|---|
| Time to first token | 42.2 s | 35.4 s | 33.4 s | 32.4 s |
| Prefill rate | 2,576 tok/s | 3,076 tok/s | 3,261 tok/s | |
| Prompt attention, nsys | 28.0 s | 21.1 s | 19.0 s | 14.1 s |
| GPU kernel time, nsys | 47.5 s | 40.8 s | 38.7 s | 35.1 s |

`sinfer_causal_softmax_attention_bench --entry cached --kv-dtype fp8 --execution graph --cache
cold`, 2,048-token chunks, head dim 256 (16 query heads over 2): 35.2 -> 47.5 -> 52.7 TFLOP/s at
98k context, 1.10x then 1.09x with no context. Head dim 128 (32 over 8) gains 1.08-1.59x from the
first change and 1.08-1.11x more from the second (72.2 TFLOP/s at 32k).

Tests. `sinfer_gqa_attention_test`, `sinfer_gqa_long_context_test`, `sinfer_sparse_gqa_batch_test`
and `sinfer_mixed_attention_workspace_test` pass on the Spark. A 9,277-token summary at temperature
0 is identical through the cp.async change and differs in one word after the running maximum.

## 119

**Prompt attention over an FP8 cache takes its query-key product in FP8 (2026-10-08, after #118).**
After #118 the cold 108,173-token prompt to the 35B NVFP4 on a DGX Spark took 33.5 s to its first
token, against vLLM 0.31's 32.4 s, and the prompt kernel still ran its Q Kᵀ on bf16 tensor cores
over K codes it first widened to bf16.

- **`gqa_prefill_quantize_q_fp8`** (`ops/kernel/gqa_attention_prefill_bf16.cuh`) rounds each query
  row of the tile to e4m3 against its own absolute maximum, and the kernel's `QkFp8` variant
  multiplies those codes with the cache's K codes straight from their cp.async slot, m16n8k32 on the
  e4m3 tensor cores (twice the bf16 rate), scaling each score row by its query scale. Only V is still
  widened. The arena (`kGqaPrefillFp8QkSmemBytes`, 49,408 bytes at head dim 256) holds one block of
  codes, so two CTAs share an SM; a two-slot variant that lands codes a full block ahead, one CTA to
  an SM, was slower (27.6 s) and is gone.
- Head dims 128 and 256, dense prompts, every GPU the tensor-core prompt kernel serves (all but
  Hopper, whose FlashAttention-3 FP8 kernel already rounds queries and probabilities to e4m3).
  **`ops::prompt_attention_fp8_query`** is on by default; `SUROGATE_SERVE_PROMPT_ATTENTION_FP8_QK=0`
  starts the process with the bf16 product. `--batch-invariant` keeps prompts off this kernel.
- `sinfer_gqa_attention_test` runs the wide FP8 prompts through the kernel both ways, the FP8 one
  against an oracle whose queries are rounded the same way, under the bf16 bound.

DGX Spark, the 35B NVFP4 with FP8 KV. Cold prompt as in #118; NLL is the mean of
`prompt_logprobs` over the first 140,000 and 440,000 characters of wikitext-2's test set (33,633
and 103,310 tokens); "vs bf16 Q Kᵀ" is the per-token mean |difference| and top-1 agreement. The
split-KV route (`SUROGATE_SERVE_GQA_PROMPT_KERNEL_MIN_COLUMNS=0`) is a second exact route, for
scale.

| | bf16 Q Kᵀ | FP8 Q Kᵀ | split-KV route |
|---|---|---|---|
| Time to first token | 33.5 s | 24.0 s | |
| Mean NLL, 32k / 100k | 1.73544 / 1.75340 | 1.73777 / 1.75472 | 1.73571 / – |
| vs bf16 Q Kᵀ, 32k | | 0.161, 92.2% | 0.156, 92.3% |

With #120 as well, FP8 Q Kᵀ scores 1.73415 / 1.75337 and the exact route 1.73529 / 1.75298: the
NLL moves between routes by about as much as FP8 moves it. `sinfer_causal_softmax_attention_bench
--entry cached --kv-dtype fp8`, 2,048-token chunks: head dim 256 (16 over 2) 1.83x with no context
up to 2.09x at 98k (52.5 -> 109.6 TFLOP/s); its 256-key chunks 1.33-2.08x; head dim 128 (32 over
8) 1.05-1.39x.

## 120

**One-kernel Gated DeltaNet prefill (2026-10-08, after #119).** The chunked prefill ran three
kernels: prepare_wy_wu wrote W and U, state_passing walked the chunks writing v_new and every
chunk's state, and output read them all back. On a DGX Spark that workspace traffic is most of
the time: 11.9 ms for 16,384 tokens of the 35B's 32 value heads, about 2.3 s of a cold 108k prompt,
where vLLM's fused FlashInfer kernel spends about 0.44 s.

- **`chunked/fused.cuh`** walks one value head's whole prompt in one CTA of eight warps, 64 tokens
  a chunk, with the head's 128x128 FP32 state in registers (sixteen value rows a warp). Only Q, K,
  V, the gates, the output and the end state cross memory. Four warps build T with
  prepare_wy_wu's own triangular solve while the other four take the decayed causal Q Kᵀ; every
  product is taken transposed, value rows first, so the register state is the A operand; the
  next chunk's tiles land by cp.async a phase ahead. 88,576 bytes of shared memory.
- Precision: the state is rounded to bf16 at every chunk boundary, as state_passing rounds it, so
  a prompt split across prefill calls keeps its bits; delta enters the state update as bf16, as
  FLA's chunked kernels take it (state_passing keeps it TF32).
- It is the default where one CTA a value head at least half fills the GPU (`2 * value heads >=
  SMs`: the Spark, for the 35B and the 27B); larger GPUs keep the staged kernels, unmeasured against
  it. `SUROGATE_SERVE_GDN_PREFILL=fused` or `=staged` overrides.
- `sinfer_gated_delta_net_bench` allocated FP32 states the Op no longer takes and did not compile;
  it passes BF16 ones.

`sinfer_gated_delta_net_bench --chunked-only --qk-heads 16`, DGX Spark, cold L2, median:

| Value heads, tokens | staged | fused | |
|---|---|---|---|
| 32, 4,096 | 2,822.9 µs | 724.7 µs | 3.90x |
| 32, 16,384 | 11,855.6 µs | 2,769.6 µs | 4.28x |
| 32, 65,536 | 48,872.1 µs | 10,943.1 µs | 4.47x |
| 48, 16,384 | 15,531.6 µs | 2,853.5 µs | 5.44x |

Cold 108,173-token prompt to the 35B NVFP4: 33.5 -> 31.7 s with the bf16 Q Kᵀ, 24.0 -> 22.3 s with
#119's FP8 one (vLLM 0.31: 32.4 s). Wikitext NLL 1.73529 / 1.75298 against the staged path's
1.73544 / 1.75340 (#119's table). `sinfer_gated_delta_net_test` passes either way.

## 121

**Gemma 4 tool calls come back as `tool_calls` (2026-10-11).** Gemma 4 writes a call in its chat
template's own notation, `<|tool_call>call:NAME{key:<|"|>text<|"|>,count:2}<tool_call|>`, and every
Gemma 4 artifact was served with the default Qwen parser, which never finds it. On a DGX Spark the
Gemma 4 26B-A4B answered a two-city weather request with both calls as plain content and
`tool_calls` empty, thinking on or off, so no agent loop could take its second turn.

- **`parse_gemma4_tool_call_output`** (`serve/tool_call_parser.cpp`) reads the notation back into
  JSON arguments: strings between the `<|"|>` marks (commas, braces and the closing marker inside
  them included), bare or quoted keys, nested objects and lists, `true`, `false`, `None` and
  numbers; a bare top-level value is typed by the tool's schema, as the XML parsers type theirs.
  A malformed call stays visible as text. The stream filter holds back from `<|tool_call>`.
- **`--tool-call-parser gemma4`**, and the default for a vocabulary that spells the three markers
  as special tokens (`PromptCapabilities::gemma4_tool_calls`) unless `--tool-call-parser` names
  one. A request with tools already decodes special tokens, so the markers reach the parser.
- The notation has no grammar here yet: a strict tool is called unconstrained, as under
  `tool_choice: "auto"`, and `tool_choice: "required"` or a named function is refused.

Two-turn tool loop on the 26B-A4B (`gemma/gtool.py`): turn 1 now finishes `tool_calls` with both
calls parsed (`{"city":"Paris","unit":"celsius"}`, Tokyo likewise), thinking off and on; turn 2
answers from the results and reuses turn 1's prompt from the cache.

## 122

**512-wide heads take #119's FP8 query-key product in prompt attention (2026-10-11).** #119 served
128- and 256-wide heads. A 512-wide head (the global layers of every Gemma 4) kept the bf16 product
with K and V widened straight from global memory, and its two output-split CTAs each paid it: on a
DGX Spark 2,048 new tokens over 131,072 cached ones took 499 ms a layer (17.8 TFLOP/s) where a
256-wide head took 41 ms (109 TFLOP/s). In a long-context agent turn on the Gemma 4 26B-A4B that
was most of the time to the first token.

- The `QkFp8` variant now serves the output split: each CTA holds the whole e4m3 Q tile and K block
  and lands and widens only its own half of V (`kGqaPrefillFp8QkSmemBytes<512>`, 53,504 bytes, one
  CTA to an SM). Query quantization takes two 8-value chunks a lane at that width. ptxas: 249-255
  registers, at most 24 bytes of stack on two variants.
- `SUROGATE_SERVE_PROMPT_ATTENTION_FP8_QK_WIDE=0` keeps 512-wide heads on the bf16 product.

`sinfer_causal_softmax_attention_bench --entry cached --kv-dtype fp8 --geometry d512-h16-kv2`,
2,048 new tokens: 54.3 -> 24.7 ms at 16k context, 248.8 -> 99.9 ms at 64k, 498.6 -> 199.6 ms at
131k (44 TFLOP/s); 256-wide unchanged. Accuracy, Gemma 4 12B: the tokens of a 900-token answer
(written by vLLM at temperature 0) scored given its 24k-token document move by +0.004 ± 0.013 nats
against the bf16 product (0.1661 against 0.1623; up to 256 wide 0.1625). Wikitext NLL is no guide
on Gemma 4's instruction-tuned checkpoints: they score it at 6-11 nats a token in every engine.

`agentic_long_bench.py` (100k -> 200k context, 1-4k-token tool results), Gemma 4 26B-A4B FP8-text
artifact, FP8 KV, DGX Spark:

| | before | after | vLLM 0.31 (BF16 KV) |
|---|---|---|---|
| 1 agent, warm turn TTFT p50 / p90 | 4.56 / 6.87 s | 2.38 / 3.46 s | 7.20 / 13.70 s |
| 1 agent, cold 110k prompt | 69.6 s | 37.5 s | 117.6 s |
| 1 agent, turns a minute | 4.6 | 6.1 | 3.0 |
| 4 agents, warm turn TTFT p50 / p90 | 6.97 / 10.81 s | 3.47 / 5.07 s | 8.35 / 12.81 s |
| 4 agents, decode per agent | 8.2 tok/s | 11.6 tok/s | 5.4 tok/s |
| 4 agents, turns a minute | 6.1 | 9.5 | 4.3 |

## 123

**YaRN for the Qwen3.5/3.6 MoE target: a million-token context (2026-10-11).** Surogate3.7
35B-A3B is trained to 262,144 positions and the engine refused any longer context; Qwen's own
recipe for this family extends it with YaRN (rope_type "yarn", factor 4), which no serving target
implemented.

- **`--rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144}'`**
  (Hugging Face's rope_scaling object, as vLLM takes it; the family's own rope keys may ride along)
  lays YaRN over the checkpoint's rotation at load and extends the served context to original *
  factor (`api/family/rope_scaling.h`, applied to the registry's planning geometry and to the
  target's bound geometry). Only `qwen3_5_moe` takes it; any other target refuses the flag rather
  than run past its native context unscaled. Off by default: no artifact changes.
- **`ops::rope_yarn`** derives the coefficients the way transformers' `_compute_yarn_parameters`
  and vLLM's YaRN embedding do (correction dims floor/ceil of beta_fast 32 / beta_slow 1 over the
  original context: pairs 0-13 kept, 22-31 divided by the factor, a ramp between;
  attention_factor 0.1 ln(factor) + 1 on cos and sin of the rotated channels). The fixed text
  rope kernels (head dim 256, rotary dim 64) take the 32 frequencies and the factor as a kernel
  parameter, the angle in double reduced before sincosf; the fused QK-norm + rope kernel takes the
  same (`QkRopeAngles::Text1DYarn` / `TextMropeYarn`), bit for bit the separate ops. Every rotation
  of the model takes it: the layers' (eager, graph, mixed rounds) and the MTP head's.
- Tests: the coefficient table against the formula; the YaRN rotation against the FP64 oracle at
  positions to 1,048,000 (1-D and MRoPE, the 35B's and 27B's heads, single-tensor form); the fused
  kernel bit-identical to the ops to position 1,000,000.

DGX Spark, the 35B NVFP4, FP8 KV, no speculation; three passphrases at 10/50/90% of a haystack of
this repository's sources (`gemma/needle.py`):

| | 200k | 400k | 1M |
|---|---|---|---|
| Without YaRN | 3/3, 59 s | refused | refused |
| YaRN, factor 4 | 3/3, 59 s | 3/3, 183 s | 3/3, 946 s |
| Decode after the prompt | 42.3 tok/s | 30.6 tok/s | 15.6 tok/s |

Below the native context YaRN costs a little, as Qwen documents for static YaRN: the tokens of a
900-token answer scored given its 94,631-token document, +0.021 ± 0.008 nats against the native
rotation (top-1 97.0% -> 96.6%). Serve it where contexts past 262,144 are wanted.

## 124

**NVFP4 on the dense Gemma 4, the E-series and Gemma 3; Gemma 4's thought kept out of the answer
(2026-10-10).** Of the Gemma targets only the 26B-A4B mixture took NVFP4 linears: the dense Gemma
4, E-series and Gemma 3 targets bound none, and the NVFP4 activation quantizer was built for no
other Gemma width. Every quantised Gemma 4 export so far drops `response_template` and keeps only
its channel tokens, which are special, so an answer decoded with specials skipped published
`thought\n` and the whole thought as content.

- **NVFP4 bindings** (63fcd46) on `gemma4`, `gemma4_e` and `gemma3`: each matrix's divisors come
  through `materialized_linear` (`WeightPlan::linear`); an NVFP4 export's gate and up are one
  `mlp/gate_up` matrix, one matmul whose two halves `gelu_mul_fused` reads in place; the workspace
  is sized from the artifact's stored formats; LoRA is refused on a fused feed-forward.
- **Gemma widths and a one-token GEMV** (`ops/linear/nvfp4/nvfp4_config.h`).
  `SINFER_NVFP4_FOR_EACH_ACTIVATION_K` gains the Gemma widths (256, and 1536 up to 21504). At one
  token every generic shape whose K is instantiated and whole 256s takes `Nvfp4GemvKGeometry`, one
  instantiation per K for any row count (16 values a lane where K is whole 512s, else 8), where
  cuBLASLt ran a 128-row MMA tile on a single row; 2112 stays on cuBLASLt.
  `SUROGATE_NVFP4_GENERIC_GEMV=0` keeps cuBLASLt. `sinfer_linear_nvfp4_a16_test` runs ten generic
  shapes through the GEMV (da23fad), and `sinfer_linear_nvfp4_a4_test` sets the switch to 0 so its
  one-token cases stay on the W4A4 route (b4a51e8).
- **Converters.** `gemma_vl`: ModelOpt and compressed-tensors NVFP4 exports of the dense and
  E-series models keep their attention and feed-forward codes; modules the export left BF16 go to
  W8; other quantised modules are read through their values; FP8 exports go through
  `fp8_block_source`; the encoder-free embedder accepts patch_size x pooling_kernel_size and the
  `vision_embedder` spelling. The Gemma 3 text converter drops tokenizer ids past the embedding
  table (`<image_soft_token>` at 262144 on the 270M and 1B), which made the artifact refuse to
  load. Red Hat's Gemma 3 FP8 exports state their chat template only in `tokenizer_config.json` and
  `chat_template.json`; the vision converter skipped the missing `chat_template.jinja`, the artifact
  served as a base model and chat requests were refused. It now takes the template from either, as
  the Gemma 3 text converter already did (ae30de7).
- **Reasoning split** (`family/impl/frontend/frontend.cpp`). A Gemma 4 checkpoint without
  `response_template` takes its reasoning pair from `soc_token`/`eoc_token`
  (`channel_token_syntax`), and the markers' special tokens (`ReasoningSyntax::marker_tokens`) are
  decoded even when specials are skipped, so the stream splits on them and drops them.
  `sinfer_family_frontend_test` sends a thought between the channel tokens to reasoning. The marker
  lookup encoded the markers with the served vocabulary and threw at construction on one that
  cannot spell them (the frontend test's tiny vocabulary); such a marker now simply has no special
  token to keep (ae30de7).
- **Gemma 3 27B and mixed-format exports** (8b4a21c). `Gqa128_32q16` (128 wide, 32 query heads over
  16) is registered with its small-T decode translation unit; the 27B refused to start with
  "gqa_attention workspace: unsupported head geometry". Gemma 3, Gemma 4 and the E-series plan
  NVFP4 and block-FP8 workspace only for the roles the artifact stores in that format
  (`stored_roles_format_workspace`, `family/impl/storage_workspace.h`): NVIDIA's Gemma 4 31B keeps
  attention BF16 (served W8) and its feed-forward NVFP4, and planning its global attention widths
  (K 16384) as NVFP4 refused startup with "linear workspace: unsupported NVFP4 profile".

## 125

**W8 shapes without a measured entry take the MMA tiles for prompt chunks (2026-10-10).** A W8 shape
with no entry in the dispatcher's table ran the batch-consistent kernel at every width, and SIMT at
every width when its rows were not whole 128s or its K not whole 256s. On a DGX Spark
(`sinfer_w8_route_bench`, 21 Gemma shapes) that cost 1.4-2.7x at 96 to 2,048 columns on Gemma 3 4B
and Gemma 4 31B projections, 12-18x on Gemma 3 1B's k = 1,152, and 26x on Gemma 3's 262,208-row
head. Every route matched SIMT on those shapes.

- **`generic_w8_a16_launch`** (`ops/linear/w8/w8_dispatch.cpp`, 37d42b5) keeps a generic shape's
  batch-independent route through 64 columns (decode) and takes the MMA bands above it, `r32_c128`
  to 128 columns and `r64_c128` beyond. Hopper, whose consistent kernel runs on wgmma from 33
  columns, keeps it at every width. Rows in whole 64s qualify. A k that only the row-split MMA
  routes stage (k % 128) takes them from five columns, since SIMT was its only consistent route.
- `SUROGATE_SERVE_W8_GENERIC_MMA=0` restores the old routes. The Marlin band still serves measured
  shapes only.
- **`sinfer_w8_route_bench`** (1cf02cd) checks every W8G32 launcher against SIMT and, with
  `bench n k ...`, times each at the token widths the dispatch bands cover beside the dispatcher's
  own pick, so Gemma's W8 shapes on GB10 get entries from a measurement.

## 126

**A request that names no thinking mode gets the chat template's default (2026-10-10).** The server
turned thinking on unless asked not to, so Gemma 4 12B, 26B-A4B and 31B spent 42-51 tokens
thinking before "Paris" where vLLM, following Gemma 4's template, answers in two.

- **`PromptCapabilities::thinking_by_default`**: the Jinja probe (`probe_jinja_capabilities`) reads
  the template's own default, its render with `enable_thinking` undefined, and
  `resolve_prompt_semantics` uses it when neither the request nor a flag sets one. Qwen and Granite
  templates default to thinking, so they are unchanged; the hand-written templates keep thinking
  on.
- **`--thinking`** joins `--no-thinking` to fix a default for every request
  (`ServeOptions::enable_thinking` is now optional); without either, the server-start record
  reports `default_thinking` as `"template"`.
- `sinfer_family_frontend_test` probes a template that thinks unless told not to and one that
  thinks only when asked; `sinfer_serve_options_test` checks that a request overrides the flag and
  the flag the template.

## 127

**512-wide heads take the tensor-core prompt kernel, two CTAs a query tile (2026-10-10).** A
512-wide head (Gemma 4's global layers, GLM's absorbed latent) kept its prompts on the split-KV
tiles: on a DGX Spark the Gemma 4 31B's ten global layers took 172 ms of a 1.55 s prompt round of
2,017 tokens there. The prompt kernel's whole-row output would be 256 FP32 accumulators a thread
at that width, past the register file.

- **`kGqaPrefillOutSplit`** (`ops/kernel/gqa_attention_prefill_common.cuh`): two CTAs now share
  each query tile (grid z). Both compute the whole Q Kᵀ; each stages V and accumulates P V for half
  the output columns. The query-key product is paid twice; nothing spills (ptxas: 244-255
  registers, no spill on the dense variants), and the 512-wide arena drops from 96 to 88 KiB
  (`kGqaPrefillSmemBytes<512>`, 90,112 bytes). Narrower heads are unchanged.
- `SUROGATE_SERVE_GQA_PROMPT_KERNEL_WIDE=0` keeps 512-wide heads on the tiles
  (`prompt_kernel_takes`).
- `sinfer_gqa_attention_test` gains FP8-cache prompt cases at the Gemma 4 31B and 12B global
  geometries and wide-prompt cases for the registered 512-wide geometry.

#122 gives this split #119's FP8 query-key product.

## 128

**Gemma artifacts can store their projections for the FP8 tensor cores (2026-10-10).** On a DGX
Spark the FP8 tensor-core linear (`fp8_block::linear`) runs a 2,048-token prompt chunk 1.5 to 4.1
times faster than our W8 kernels on every Gemma shape measured (96-169 against 37-64 TFLOP/s), and
reads the same bytes at decode. The W8 prompt GEMMs were 51% of Gemma 4 31B's prompt round and why
Gemma 3 4B's long prompts ran at half vLLM's rate.

- **`--text-format fp8`** (`gemma_vl` and the Gemma 3 text converter) stores the attention and
  feed-forward projections as E4M3 with a multiplier per 128 x 128 block, or per row where only K
  is whole 128s; anything else keeps its format (W8 on a dense model, BF16 on the mixture, whose
  2,112-wide down projection the FP8 kernels do not contract). The converters quantise BF16 values
  to either layout (`quantize_fp8_blocks` / `quantize_fp8_rows`).
- A per-channel FP8 export (Red Hat's Gemma 3) now defaults to it and keeps its own codes and row
  multipliers (`FP8_E4M3FN_ROW_F32S`) instead of re-encoding them to W8: the weights it shipped,
  run as the W8A8 FP8 it was made for. `--text-format w8` keeps the old artifact. Block exports and
  BF16 checkpoints keep their defaults.
- Workspace planning counts row-scaled FP8 with the block format, one kernel family
  (`stored_as_workspace_format`), and the Gemma 4 mixture plans FP8 attention and gate/up.
  `storage_workspace.h` now includes `core/tensor.h` itself: the Qwen 3 and Llama variants include
  it before anything that defines QType's values, so their builds failed at the FP8 workspace check
  (a62088a).
- `tests/serve/test_gemma_fp8_text.py` covers the quantizers and both export paths;
  `docs/inference/serving-models.md` documents the option (be795ea).

Measured since (DGX Spark, build 7ab0f19): the 31B's FP8-text artifact costs +0.26 to +0.31 ± 0.05
nats on the fixed-text loss against its W8 artifact, so the 31B keeps W8 text by default; the
build itself matches vLLM there (10.258 vs 10.250).

## 129

**DFlash 2 drafters for every DFlash target; the Qwen 3.5 quantized exports take a drafter
(2026-10-11).** The Qwen 3.5 NVFP4 and FP8 exports (the 27B's nvfp4-all among them) refused
`--dflash-model`. DFlash 2 adds two things to a first-generation drafter: a two-tap dynamic
convolution before and after each sublayer of the draft block, its weights made per row from the
normed hidden state, and a candidate selector that walks each position's top logits with a
low-rank pair score instead of taking the argmax.

- **Exports** (7b70400, 555886f; `convert/qwen3_5/exports/quantized.py`): the NVFP4 and FP8 exports
  write the drafter's `dflash/*` objects as the groupwise conversion does, the export verifier
  leaves them to the drafter's own checkpoint, and the report carries the same `dflash` block
  (model, geometry, target layers) as the Gemma and mixture converters' reports.
- **DFlash 2** (e35cc50) lives in the shared draft code, so every family that takes a DFlash
  drafter (Qwen 3.5/3.6/3.8 dense and mixture, Gemma 4, Muse Glimmer) and every Qwen 3.5 quantized
  export can carry one. The converters read `conv_kernel_size`, `conv_group_size`, `selector_rank`
  and `selector_top_k` from the drafter config and store the conv base kernels, kernel
  projections, selector projection and codebooks. New ops **`dflash_conv`**,
  **`dflash_select_top_k`** and **`dflash_select_walk`** (`api/ops/dflash2.h`), with a GPU test
  (`sinfer_dflash2_test`). The draft forward applies the convolutions and the selector when the
  geometry states them; first-generation drafters run as before.
- Verification is unchanged: a draft is accepted only when it equals the target's token.
- `SUROGATE_SERVE_DFLASH_SELECTOR=0` drafts each position's best token without the selector, so
  acceptance can be measured with and without the candidate walk (be463c1).

## 130

**DFlash rounds verify every active lane, fold GDN transitions late, and read the output head once
(2026-10-11).** On a DGX Spark a DFlash round stopped at eight lanes and left the other active
requests for later rounds: a 32-user Gemma 4 26B-A4B with its DFlash drafter verified 8 lanes a
round and got 18.4 tokens/s a user against vLLM's 34.0 with the same drafter, at the same
per-round cost as 8 users. On Qwen3.8-27B at eight lanes a 140 ms round spent 5.5 ms folding its
accepted columns into every lane's recurrent state after the verify, and read the 1.27 GB FP8
output head in two passes of about 5.5 ms each both to score its 56 draft rows and to verify its
64 columns.

- **Every active lane** (32178e4). The draft attention ops refused wider batches only by a check;
  their grids already take the batch on z. `bidirectional_gqa_attention` and `swa` accept up to
  `kMaximumBatchColumns` lanes, like the other ops of the draft round, and `decode_batch_capacity`
  no longer caps DFlash at eight; `SUROGATE_SERVE_DFLASH_MAX_LANES=N` restores a cap. The batch
  tests of both ops run 32 and 12 lanes against each lane alone, besides the two-lane case.
- **Deferred GDN fold** (f2b8ce6). MTP already deferred that fold into the lane's next verify;
  DFlash now does the same. A round drafting nothing (adaptive window 0) updates the state
  in place, so it settles the pending transitions first (`settle_deferred_folds`), and a mixed
  round settles them for lanes that ride it without verifying. Finishing and cancelled lanes still
  fold at once; pipeline stages keep folding every round. The fused path is bit-exact with folding
  every round; `SUROGATE_SERVE_DEFER_GDN_FOLD=0` restores the old behaviour for both backends.
- **64 columns in one pass** (2cc7d5d). The registered FP8 vocabulary kernel took at most 48
  columns per call, so a round verifying 64 (eight DFlash lanes of eight, or sixteen MTP lanes of
  four) read the head twice. Tiles of 56 and 64 columns (`kFp8VocabularyLastA16MmaT` 64) let one
  pass cover it: 94 registers and 36 KB of shared memory per CTA at 64, no spills.
  `sinfer_linear_fp8_a16_test` also checks 56, 64 and 65 columns.
- **Shortlist head for drafts** (ca48738, `with_resolved_proposal_head`). When the artifact carries
  a shortlist head (131,072 rows at 4 bits on Qwen3.5-family NVFP4 exports), DFlash now drafts
  through it unless `--full-head-draft` or `--lm-head-draft` was given, the same default MTP has.
  The target still verifies every draft against the full head, so greedy output does not change
  and sampled output keeps the target's distribution.

## 131

**A staged prompt whose last chunk has run samples its first token at once (2026-10-11).** When no
mixed round could take the front staged prompt, the scheduler alternated one decode round with one
lone prefill step. A prompt whose last chunk had already run in a mixed round lands there: all it
needs is its first token sampled off the tail hidden (the head over one column, no trunk), yet it
waited behind a decode round, and only once it reached the front, which also kept every staged
prompt behind it out of the mixed rounds. With 32 users, 512-token prompts and the Gemma 4 26B-A4B
DFlash drafter on a DGX Spark, each mixed round finished 3.5 prompts that then took a decode round
each, so only 1.6 rounds a second carried prompts, 13 of 32 lanes sat staged for 2.0 s and the
total trailed vLLM's (726 vs 890 tokens/s, first token 2.5 s vs 0.84 s).

- **`staged_prompt_at_end`** (`runtime/engine/concurrent_executor.h`): any staged prompt with
  nothing left to compute takes that step as soon as the scheduler sees it.
  `SUROGATE_SERVE_EAGER_FINISH=0` restores the alternation.
- `SUROGATE_SERVE_ROUND_TIMING` now also times the alternation's decode rounds and prefill steps
  and the finishing steps, which it did not count before.

Measured since (DGX Spark, build 7ab0f19), on the Gemma 3 4B W8 artifact at 32 users (512/128):
eager finish gives 21.4 tok/s per user and 614 total with first token p50 358 ms, against 20.1,
624 and 226 ms with `SUROGATE_SERVE_EAGER_FINISH=0`. The request logs show eager finish makes the
closed-loop benchmark's requests arrive in bursts of ~3 (requests ending together), so prompts
share bigger mixed rounds, an artifact of fixed-length replies; it stays on.

## 132

**256- and 512-wide small-T attention keeps its query tile in shared memory (2026-10-11).** The
small-T tensor-core attention kernel (decode, speculative verify and short cached chunks) held
each warp's query fragments and its whole output accumulator in registers. On a 512-wide head (the
Gemma 4 global layers) that spilled about 1.4 KB a thread on every key tile; on 256-wide heads 150
to 250 bytes (ptxas, sm_121a). In Gemma 4 26B-A4B DFlash rounds on a DGX Spark attention took
12-13% of GPU time, against 5.6-9.3% in vLLM's.

- **Resident-query variant** (`QResident` on `gqa_attention_small_t_tc_partial_bf16_kernel`, layout
  `GqaSmallTTcResidentSmem`, `ops/kernel/gqa_attention_decode_bf16.cuh`): the query tile stays in
  shared memory and each k-step's fragment is read with ldmatrix. Each warp accumulates 128 output
  dimensions of 16 query rows, at most eight warps a CTA; a 512-wide tile of more than 32 rows
  spans two CTAs. P stays in registers, and the e4m3 cache path loads four chunks' codes before
  widening any. ptxas reports at most 8 bytes of spill on the 512-wide units and none on the
  256-wide ones.
- Every output value is the same arithmetic on the same operands: `sinfer_gqa_attention_test`
  checks the two routes bit for bit over BF16 and E4M3 caches, eight head shapes (query groups 2 to
  64, sliding windows included), widths 1 to 16, batch 1 and 3, masked and unmasked lanes.
- `SUROGATE_SERVE_GQA_RESIDENT_Q=0` keeps the old kernel; `256` or `512` limits the new one to that
  width (`gqa_resident_query_enabled`). The causal attention bench gains a `d512-h16-kv2` geometry
  and takes batches up to 32.

The commit was not timed on the GPU. Measured since (DGX Spark, build 7ab0f19): the attention
microbench at `d512-h16-kv2` is faster in all 18 cells (1 new token 2.75-3.19x); at head dim 256, 1
token 1.30-1.82x, and 6-16 tokens at batch 8-32 between 6% slower and level. Gemma 4 12B at 32
users gets 13.9 against 11.8 tok/s per user (on against `SUROGATE_SERVE_GQA_RESIDENT_Q=0`), the 31B
4.5 against 3.8; Qwen3.8-27B with MTP at 8 users is unchanged (26.0 against 26.0) and its greedy
replies are byte-identical.

## 133

**A DFlash mixed round takes a chat prompt's last few tokens with the rest (2026-10-11).** A chat
prompt is cut at its rewrite checkpoint, a few tokens before its end. Mixed rounds already ran both
pieces in one round (the second segment starting from the state the first leaves), except under
DFlash, whose drafter must save its own window at the checkpoint. So under DFlash every such prompt
took a second mixed round, decode lanes' verify included, for those few tokens: with the Gemma 4
26B-A4B and its DFlash drafter on a DGX Spark (32 users, ~515-token prompts) DFlash ran 6.5 mixed
rounds for 3.9 prompts where MTP ran 3.5.

- **`consume_mixed_round`** (`family/impl/runtime/program_impl.h`): the drafter takes the two
  segments' features in turn (`dflash_append_context` per segment) and saves its checkpoint between
  them (`save_rewrite_checkpoint`), as a round ending at the checkpoint would; `launch_mixed_round`
  no longer leaves DFlash out of the split.
- `SUROGATE_SERVE_MIXED_SPLIT=0` keeps a round per segment.

The commit was not timed on the GPU. Measured since (DGX Spark, build 7ab0f19), Qwen3.8-27B with
DFlash 2 at 8 users on real text: first token p50 357 ms against 518 ms with
`SUROGATE_SERVE_MIXED_SPLIT=0` (514 ms on the previous build), total 200.8 tok/s against 179.9 on
the previous build.

## 134

**A GB10 picks its NVFP4 GEMM tile by problem size, not by output rows (2026-10-11).** The wide
W4A4 route took the CUTLASS 256 tile for every projection with 4096 or more output rows and
cuBLASLt below that, whatever the token count, a policy measured on prompt rounds only. NVFP4
shapes with no in-house kernels (dense Gemma 4, Gemma 3, the E-series; #124) run this route from
two tokens up, so their decode and verify rounds took it too. `sinfer_nvfp4_route_bench` on a DGX
Spark, over the 13 projection shapes of Gemma 4 E2B, E4B, 12B and 31B at widths 2 to 2048: below
64 tokens the 256 tile averaged 1.9x cuBLASLt's time on those projections (up to 3.5x the best
tile's), and cuBLASLt itself fell to 1.75-3.7x the best tile on the large MLP projections at prompt
widths. Summed over all 208 cells the rule came to 28% over the best tile per cell.

- **`gb10_tile`** (`ops/linear/nvfp4/nvfp4_cublaslt.cpp`, through
  `nvfp4_cutlass_tile_for(rows, k, tokens)`, 7ab0f19): cuBLASLt for small problems, the 256 swap
  tile for mid-size weights below 64 tokens (n >= 3840, n x k < 5.5e7), the 128 swap tile from 3e10
  multiply-adds (n x k x T) and the 256 tile from 1e11: 3.5% over the best tile per cell on the
  same data. Other GPUs keep the rows rule; `SUROGATE_SERVE_NVFP4_CUTLASS=rows` gives a GB10 the
  rows rule back.
- **`sinfer_nvfp4_route_bench`** (d78cff3) quantises one activation per width and times cuBLASLt
  and the six CUTLASS SM120 tiles `nvfp4_cutlass_gemm` offers on the shapes given, after checking
  each tile against cuBLASLt.

The commit was not timed in the engine. Measured since (DGX Spark, build 7ab0f19), new rule
against `SUROGATE_SERVE_NVFP4_CUTLASS=rows`: Gemma 4 12B 172.8 against 131.2 tok/s total at 8
users, 483.2 against 409.6 at 32, 4,659 against 3,994 tok/s on 2,048-token prompts; Gemma 3 12B
480.0 against 409.6 at 32 users; Gemma 4 E4B 972.8 against 905.6 at 32 users. Greedy replies on the
12B are identical to the old rule's (4 of 4, 64 tokens).

## 135

**Decode attention over an e4m3 cache loads each key tile one tile ahead (2026-10-11).** The
resident-query small-T kernel (#132) loaded a cached e4m3 tile only when its turn came, four chunks
at a time, and widened it before any arithmetic on it: nothing overlapped a tile's loads with the
scoring and accumulation of the tile before. On a DGX Spark a decode call at head dim 256
(Surogate3.7-35B-A3B: 16 query heads, 2 KV heads) read the cache at about 251 GB/s at the margin,
but spent a fixed ~220 us a call besides. That was a long context's last wave of 2048-key
partitions (1 MB of codes a CTA): a few CTAs streaming alone at a few GB/s each. Ten full-attention
layers made it ~2 ms of every decode step.

- **One tile ahead** (`gqa_small_t_load_fp8_tile`, `gqa_small_t_widen_fp8_tile`,
  `ops/kernel/gqa_attention_decode_bf16.cuh`): each thread holds its share of the next tile's codes
  in registers (16 pairs of 8 codes at two warps) while the current tile is scored, and widens them
  into shared memory at the next tile's turn.
- **Widest partitions first**: a CTA takes partition `active - 1 - blockIdx.y`, so the 2048-key
  partitions start in the first wave and the 128- and 512-key ones fill the end. Each partition
  still writes its own split's partials, so the reduction is unchanged.
- **No QSA block list in the resident layout** (`GqaSmallTTcResidentSmem`). The resident kernel is
  never sparse, and with the 1 KB list a four-token tile of two row warps (an MTP 3 verify of a
  group of eight) took 50,432 bytes. Two of those plus the 1 KB a block reserves overran a GB10
  SM's 100 KB, so verify ran one CTA an SM; it now runs two.
- The widened values and every operation on them are unchanged: `sinfer_gqa_attention_test`'s
  resident-against-legacy check passes bit for bit, and MTP draft acceptance in the engine is
  identical before and after.
- The causal attention bench takes contexts up to the op's 1,048,576 visible keys.

Measured on a DGX Spark against 5110824. Kernel (`sinfer_causal_softmax_attention_bench`,
`d256-h16-kv2`, e4m3, graph, cold cache):

| B | W | 32K | 131K | 262K |
|---|---|---|---|---|
| 1 | 1 | 367 -> 306 us | 756 -> 658 us | 1289 -> 1161 us |
| 1 | 4 | 323 -> 268 us | 837 -> 693 us | 1418 -> 1244 us |
| 4 | 1 | 783 -> 673 us | 2497 -> 2329 us | 4816 -> 4538 us |
| 4 | 4 | 902 -> 784 us | 2893 -> 2549 us | 5524 -> 4902 us |

Most of it is the one-tile-ahead load and the layout; widest-first adds 1-5%. At 1,040,000 keys a
batch-1 call takes 4.9 ms (217 GB/s).

Engine: Surogate3.7-35B-A3B NVFP4 with FP8 KV, 1,024 tokens after a cached prompt, the same build
with 5110824's kernel file for the "before" runs. No speculation: 46.1-47.3 -> 49.1-49.3 tok/s at
123K prompt tokens, 42.7-43.5 -> 43.8-43.9 at 197K. MTP 3: 89.2-89.4 -> 93.9-94.2 and 79.2-79.4 ->
84.1-84.2, acceptance 67.6% and 67.2% both times. Agent turns with real tool calls
(`agentic_long_bench.py --tools`, 1 agent, 100K-200K): decode p50 96.2 -> 99.2 tok/s with MTP 3,
46.7 -> 47.5 without; first token unchanged (1.11-1.12 s).

## 136

**A prompt reuses the token ids of a recent prompt it opens with (2026-10-11).** An agent sends its
whole conversation every turn, and the server rendered and tokenized all of it each time: on a
DGX Spark a Surogate3.7-35B-A3B turn at ~147K prompt tokens, of which ~2,200 new, spent 0.26 s
before its prefill began (18% of the turn with MTP 3), almost all of it in the BPE encode.

- **`Tokenizer::encode_reusing_prefix`** (`family/impl/frontend/tokenizer.cpp`, used by
  `encode_rendered_chat` for the rendered chat and its rewrite-checkpoint prefix): the tokenizer
  keeps the ids of its 32 most recent prompts of 16 KB or more (256 MB of text at most) with the
  byte offset and id index of each added token. A new prompt takes the ids of the one sharing the
  most opening bytes, up to the last added token that starts at least the longest added token's
  length inside the shared bytes, and encodes the rest. A prompt holding nearly all of the one it
  reused (the same conversation's previous turn) replaces it.
- The ids are exactly `encode()`'s: an ordinary span between added tokens is encoded on its own,
  and the added-token scan reads no further ahead than the longest added token, so up to that
  token both encodes make the same decisions on the same bytes. SentencePiece checkpoints (encoded
  by the project tokenizer) and shorter texts take `encode()`.
- `SUROGATE_SERVE_PROMPT_TOKEN_REUSE=0` encodes every prompt whole; `verify` also encodes it whole
  and fails the request if the ids differ. `sinfer_added_token_matching_test` checks reuse against
  `encode()` on growing, cut and branching prompts over overlapping added tokens, six
  conversations at once.

Measured on a DGX Spark (`agentic_long_bench.py --tools`, MTP 3, 100K-200K, same build otherwise):
at 1 agent prepare p50 0.262 -> 0.026 s, first token p50 1.117 -> 0.874 s, turn p50 1.421 -> 1.186 s,
35.7 against 31.3 turns a minute, draft acceptance identical (81.5%); at 4 agents prepare 0.305 ->
0.025 s, first token p50 2.00 -> 1.79 s, turn p50 4.82 -> 4.34 s. A session run with `verify`
(42 turns of real tool calls) found no difference.

## 137

**Prompt attention over an e4m3 cache takes P V on the e4m3 tensor cores too, on sm_12x (2026-10-12).**
After #119 the prompt kernel took Q Kᵀ in e4m3 but still widened every block's V codes to bf16 in
shared memory and multiplied P V in bf16. On a DGX Spark it ran at ~110 TFLOP/s at head dim 256,
under half the GB10's e4m3 rate. Skipping its parts one at a time showed it waiting, not
tensor-bound: its non-tensor work alone took about as long as the whole kernel (the staging,
widening, softmax and two barriers a block), and the tensor work alone ran at 135 TFLOP/s. Each
block's codes landed only behind the P V of the block before, since one slot of each was all the
arena held beside the 16 KB bf16 V tile at two CTAs an SM; #119's two-slot variant at one CTA an
SM was slower.

- **V's codes straight into the tensor cores** (`PvFp8`, `ops/kernel/gqa_attention_prefill_bf16.cuh`):
  `ldmatrix.m16n16.x2.trans.b8` (an sm_12x instruction) reads two 16x16 tiles of a block's V codes as
  the cache holds them and hands each lane the m16n8k32 e4m3 B operand of two 8-column n-tiles. P,
  scaled by 448 so a block's largest probability lands on e4m3's largest finite value, is rounded
  to e4m3 from the score registers. Nothing is widened, and P V takes half the tensor time.
- **K in a fixed key order** (`gqa_prefill_pv8_row`, `gqa_prefill_pv8_column_key`): an m16n8 score
  fragment gives a thread columns 2l, 2l+1 of each 8-column n-tile, and the k32 A operand wants keys
  4l..4l+3 of each 16, so K's rows land permuted (score column 16h + 8t + 2l + i holds key
  16h + 4l + 2t + i; SageAttention2's trick, the sum over keys being order-free). P packs straight
  from the scores, and the mask reads each column's key through the same map.
- **Two slots, one barrier** a block: the bf16 V tile's 16 KB holds a second block of K and V codes
  (`kGqaPrefillFp8QkSmemBytes` unchanged, 49,408 bytes at head dim 256, two CTAs an SM). Block kb+1's
  codes go in flight right after block kb's only barrier, a whole block ahead.
- Head dims 128 and 256 on the e4m3 Q Kᵀ path's 32-key blocks, dense, QSA and gathered prompts, in
  layers without a sliding window, on devices of compute capability 12.x (the instruction is gated
  by `__CUDA_ARCH_FAMILY_SPECIFIC__` and the launcher by the device). A windowed layer reads at most
  its window of keys, so its prompt attention is cheap, and its few keys average P's rounding the
  least: with Gemma 4 12B's 1,024-key sliding layers on the path, the model's own 900-token answer
  given a 93,832-token document scored +0.017 +- 0.011 nats (paired), top-1 agreement 94.3%. Its
  512-wide global layers are not on the path, so that model is unchanged. **`ops::prompt_attention_fp8_pv`** is on by default;
  `SUROGATE_SERVE_PROMPT_ATTENTION_FP8_PV=0` keeps P V in bf16 over widened V. `sinfer_gqa_attention_test`
  holds the path to FlashAttention-3's FP8 bound and passes with the switch on and off;
  `sinfer_gqa_long_context_test`, `sinfer_sparse_gqa_batch_test` and
  `sinfer_mixed_attention_workspace_test` pass with it on.

Measured on a DGX Spark, the same build with the switch off and on. Kernel
(`sinfer_causal_softmax_attention_bench`, `d256-h16-kv2`, e4m3, 2,048 new tokens, graph, cold cache):
109.7 -> 147.4 TFLOP/s over 32K cached keys, 110.5 -> 146.7 over 131K. Surogate3.7-35B-A3B NVFP4
with FP8 KV: the 900 tokens of a reference answer scored given its 94,631-token document,
-0.0013 +- 0.0050 nats (paired), top-1 agreement 95.9%; the three-passphrase needle 3/3 at every
length. Cold prompts: 203,377 tokens 59 -> 51 s, 403,459 with YaRN 183 -> 150 s (183 s measured
on 5110824), 1,000,667 with YaRN 946 -> 741 s (946 s on 5110824). Agent turns with real tool calls
(`agentic_long_bench.py --tools`, MTP 3, 100K-200K): 1 agent first token p50 0.862 -> 0.721 s, turn
p50 1.190 -> 1.055 s, 35.8 -> 40.0 turns a minute; 4 agents first token p50 1.79 -> 1.15 s, turn
p50 4.34 -> 3.92 s, 35.2 -> 41.5 turns a minute (the 4-agent "before" from #136's build).

## 138

**Prompt attention's e4m3 P V loop, software-pipelined** (sm_12x; `ops/kernel/gqa_attention_prefill_bf16.cuh`,
`PvFp8`). #137's loop ran each key block's Q Kᵀ, softmax and P V in turn, so a warp's tensor-core work stood
still through its softmax (the row maxima's shuffles, 16 exp2s, P's e4m3 packing) and only the other CTA's warp
on the SM sub-partition could fill it. The loop now issues block kb + 1's Q Kᵀ first and runs block kb's softmax
between its contraction steps, as FlashAttention-3 overlaps a warpgroup's softmax with its next GEMM:

- K's codes land two blocks ahead and V's one, in #137's two slots each: at block kb's barrier the K slot block
  kb's Q Kᵀ read (a block earlier) and the V slot block kb - 1's P V read are both free, so the arena stays
  49,408 bytes at head dim 256, two CTAs an SM, 238 registers, no local memory.
- The softmax runs in stages (scale and mask, row maxima and rescale factors, then each n-tile's exp2s and
  packing) placed after the Q Kᵀ's steps. The same arithmetic in the same order as #137: Surogate3.7-35B-A3B's
  reference answer scores the same to the last printed digit (mean NLL 0.11539, top-1 0.9678).
- Placing the row maxima and the rescale ahead of the Q Kᵀ instead (so its branch came first) was slower
  (150 TFLOP/s): the maxima's shuffles then stood alone before the MMAs.
- A lambda parameter whose type names the kernel's own constexpr n-tile count crashes cudafe++ (CUDA 13.0,
  segfault in the front end); the loop's lambdas spell their score arrays' bound out (#139: under the alias
  `GqaPrefillPv8Scores`).

Measured on a DGX Spark (`sinfer_causal_softmax_attention_bench`, `d256-h16-kv2`, e4m3, 2,048 new tokens,
graph, cold cache; two runs each, same session): 32K cached keys 146.9 / 148.3 -> 151.5 / 154.3 TFLOP/s, 131K
146.7 / 150.1 -> 155.8 / 156.1. `sinfer_gqa_attention_test` (switch on and off), `sinfer_gqa_long_context_test`,
`sinfer_sparse_gqa_batch_test` and `sinfer_mixed_attention_workspace_test` pass. Compile-time ablations of the
pipelined loop (timing only, wrong results): no K/V codes landed in the loop 192-196 TFLOP/s, no softmax
arithmetic 204-211, so the codes' landing and the softmax are still about a fifth and a quarter of the kernel.

## 139

**Prompt attention's e4m3 P V loop lands whole key blocks from precomputed offsets** (sm_12x;
`ops/kernel/gqa_attention_prefill_bf16.cuh`, `PvFp8`). #138's ablation without the codes' landing ran ~25% faster,
and the loop's SASS showed why most of that was not memory: each block's 8 cp.async a thread (4 chunks each of K
and V) came wrapped in ~100 integer and predicate instructions, a range check, a constant-bank pointer load and
64-bit address arithmetic per chunk, rebuilt every block. A thread's chunks are the same keys and bytes of every
block (keys `tid / (D / 16) + i * KeysPerStep8`, bytes `(tid % (D / 16)) * 16`), so their places in a slot (K's
rows permuted by `gqa_prefill_pv8_row`, both swizzled by `gqa_prefill_swz8`) and in the cache's page are worked
out once, before the loop. A block whose keys are all visible (every block but the diagonal's, a 32-key block never
crossing a 64-key page) lands from one base pointer a tensor; diagonal and gathered blocks keep `stage_raw`'s
checked path. The score arrays of #138's lambdas take the alias `GqaPrefillPv8Scores`.

Bit-exact with #138: Surogate3.7-35B-A3B's reference answer scores mean NLL 0.11539, top-1 0.9678, paired
difference 0 on all 900 tokens. Measured on a DGX Spark (`sinfer_causal_softmax_attention_bench`,
`d256-h16-kv2`, e4m3, 2,048 new tokens, graph, cold cache; same session, two runs): 32K cached keys 155.2 ->
168.8 / 168.8 TFLOP/s, 131K 154.0 -> 167.4 / 171.1. The four attention tests pass.

Tried and dropped: folding the score scale and P's 448 into the exponent's one FMA (32 fewer multiplies a block a
thread) left the kernel at 154 TFLOP/s and failed `sinfer_gqa_attention_test`'s split-numerator precision case
(QSA, width 131) on its changed rounding; the softmax's cost is not its multiplies.

## 140

**YaRN for Qwen3.8-Flash-Next, and its MTP head on image prompts (2026-10-12).** Flash-Next is trained to 262,144
positions and `--rope-scaling` was refused for it: only the `qwen3_5_moe` target took the flag. Its attention uses
the same text rotation as the 35B (head dim 256, rotary dim 64, theta 1e7). It has 24 query heads and 2 key heads,
and no fixed rope kernel is compiled for that geometry. Its QSA indexer rotates 128-wide query heads and pooled
block keys in kernels of its own.

- `ops::rope`'s YaRN form falls back to the generic kernel for any even head width and head count instead of
  refusing. The coefficients are derived the same way (`rope_yarn_sincos`): the angle is computed in double and
  reduced before `sincosf`, and both coefficients are multiplied by the attention factor.
- `RopeYarn` carries the model's interleaved MRoPE sections for [T,3] positions. The fixed kernels hard-wire
  `i % 3` (the same as 11/11/10), so they keep only cyclic sections; any other layout takes the generic kernel.
- The QSA indexer rotates its queries with that form, and folds its block keys with the same arithmetic
  (`QsaIndexerGeometry::yarn`). `test_qsa_indexer`'s absolute floor scales with the attention factor on the
  rotated dimensions: YaRN multiplies the rounding there by 1.139 at factor 4. The test names its worst block-key
  element on every run.
- The `qwen4exp` target lays the scaling over its bound geometry, and the registry admits it next to
  `qwen3_5_moe`.
- Image prompts no longer stop the engine. The trunk-layer MTP head rotated an image prompt's [T,3] positions
  through a strided slice, which `ops::rope` refuses, so the first decode round after any image request failed
  with "rope: positions must be contiguous". `TextContext::contiguous_positions` now copies the strided view into
  the workspace first.

`test_rope` covers Flash-Next's 24/2 heads (decode, and prefill past 1M), the MTP head's 24-head tensor, the
indexer's four 128-wide heads (1-D and MRoPE), and non-cyclic sections on both models' geometries.

## 141

**Flash-Next's speculative decode lanes in mixed rounds.** A round that carried one sequence's prompt chunk next
to other sequences' speculative decode lanes threw "mixed speculative prologue is unavailable" for any target
with a layer prologue (Flash-Next's n-gram PLE), and the engine stopped. With `--spec mtp` this happened the first
time an agent's turn was admitted while another agent was decoding: within seconds with 4 tool-calling agents.
The mixed round now stages a decode lane's `width` columns as one segment on the lane's slot, the layout a verify
round gives them (`prologue_staging::verify_columns`). The PLE state after each column lands in the slot's
snapshots, and the speculative fold commits the last accepted one, as it does after a verify round.

## 142

**i-quant routed experts on the int8 prompt route.** The GSQ-RCO Flash-Next GGUFs (ISTA-DASLab's, and UkisAI's
Swift-1.5 built from them) store their routed experts in i-quants:

- Swift-1.5 IQ3_S: IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS gate/up over IQ4_NL or Q2_0 down.
- Swift-1.5 IQ2_XS: IQ2_S, IQ2_XXS and IQ1_M gate/up over Q2_0 down.

None of these types had a K multiple in the prefill plan, so each prompt ran on the small-T decode kernels in
slices: about 200 tokens a second on a DGX Spark, against ~1,100 for the Q2_0 build. All seven types are
`w = scale * code`, a small signed integer code per value with a scale per 32 (or 16) values, which is the form
the int8 tensor-core tile takes. Each type now has an int8 codec that decodes its codes the way the decode-path
dot products (from llama.cpp) do:

- **IQ4_NL:** two 18-byte blocks to a 64-wide tile, staged in 4-byte units.
- **IQ4_XS:** the same 16-level table under a six-bit scale per 32.
- **IQ3_XXS, IQ3_S, IQ2_S, IQ2_XXS, IQ1_M:** superblocks staged whole and covered once per four tiles, as Q3_K
  is. Codes are grid levels with their signs applied. IQ1_M's ±1/8 row offset is exact as `8 g - 7` or
  `8 g - 9`, with the eighth moved to the scale.

The switches:

- `SUROGATE_SERVE_MOE_GGML_IQ=0` sends these types to the BF16-activation prefill route.
- `SUROGATE_SERVE_MOE_GGML_IQ_PREFILL=0` sends them back to the small-T slices.
- `SUROGATE_SERVE_MOE_GGML_PREFILL_MIN` (1..47, default 47) moves the width from which a GGML pair leaves small-T.
  Real-text decode per user at 1/4 users: IQ2_XS 54.4/21.5 tok/s at 47, 46.4/18.4 at 2; IQ3_S 36.0/18.8 at 47,
  36.1/18.1 at 8. The default stays 47.

`test_sparse_moe_ggml_prefill` runs every pair those builds hold, on Flash-Next's geometry, against the small-T
kernels. `SINFER_TEST_MOE_BENCH=<tokens>` times one wide call per mixture instead.

## 143

**The int8 tile, tuned for the Flash-Next expert pairs** (`ops/linear/ggml/ggml_i8_tile.cuh`; the routed int8
experts, and the dense Q4_K/Q5_K/Q6_K prompt GEMMs, share it). Measured with `SINFER_TEST_MOE_BENCH=4096` on
GB10. An ablation of the IQ3_S layer (24.1 ms) showed each K step waiting on memory, about 1.4 µs a step.

- **Pipeline depth per codec** (`i8_stages<Codec>()`): four stages for IQ4_NL, three for the covered i-quants,
  two for the rest as before. The header slots serve a loop up to four deep. The covered codecs' header stride is
  cut so that three stages fit under the 48 KiB static limit.
- **Persistent grid capped by occupancy:** the grid is now the smaller of `kPrefillBlocksPerSm` and what
  co-resides (`cooperative_capacity_per_device`). Three CTAs an SM ran a third as a tail. Results:
  - Q2_0 pair: 38.1 → 28.3 ms;
  - IQ3_S/IQ4_NL: 24.1 → 22.9 ms.
- **Activation rows looked up once per work item,** outside the K loop.
- **IQ4_XS stages through eight-byte `cp_async`** (`header_unit<Codec>()`): its 136-byte superblocks are 8-byte
  aligned. It was the slowest pair at 31.4 ms, against 22–25 ms for the other i-quants.
- **Q2_0 stages through `cp_async`:** each tile is the 20-byte, four-byte-aligned window around its 18-byte block,
  read at `tile_shift`. Ablated, staging was more than half of the pair (37.9 → 16.6 ms).
- **Two barriers per K step, not three:** tile kt + Stages − 1 is staged right after the barrier that opens step
  kt, into the stage that step kt − 1 used.
- **128-column tiles on dynamic shared memory** (`i8_tile_smem<Smem>()`). These kernels are bound by instruction
  issue: the IQ2_S gate/up issues ~550 instructions per warp per step for 16 IMMAs, ~115 of them unpack. Wider
  tiles amortize the unpack:
  - Dense Q6_K takes 64 × 128 (`SUROGATE_SERVE_GGML_WIDE_DYNAMIC=0` keeps 64).
  - Routed experts take 128 columns from `kSparseMoePrefillI8Wide128Min = 4096` tokens: faster at a full slice,
    slower at half of one.
- **IQ2_S and IQ2_XXS unpack a grid row's two quads from one lookup** (`kUnpackRows`).

Arithmetic and summation order are unchanged; the prefill tests pass bit for bit.

## 144

**Dense GGML prompt GEMMs: L2-sized bands, and 32 weight rows for the generic formats.**

- **L2-sized bands.** The tile GEMMs (`dense_i8_kernel`, `dense_affine_mma`, `dense_f16_mma`) mapped `blockIdx.x`
  to the row tile, so a 4,096-column chunk in 64-wide tiles read each weight 64 times, from DRAM once the weight
  outgrew L2. Swift-1.5 IQ3_S's ~21 MB Q6_K GDN projections made that tile GEMM 24% of a cold prompt.
  `grouped_tile<Group>()` runs bands of 512 weight rows across every column tile before the next band starts.
  Output tiles and their arithmetic are unchanged.
- **32 weight rows for the generic formats.** `dense_affine_mma_kernel` is the prompt GEMM of every format
  without a hand int8 codec (IQ4_XS and IQ3_S hold most of the Swift-1.5 IQ2_XS dense projections). It takes
  `Rows` = 32 by default, two m16 tiles a warp, which halves the activation re-reads. 10240 × 2560 IQ4_XS at
  4,096 tokens: 9.1 → 7.4 ms. `SUROGATE_GGML_AFFINE_ROWS=16` restores 16 rows; the bits are the same at either
  height.
- **Tried and removed: a group-major 64 × 128 GEMM.** It summed one accumulator class at a time, to keep the
  formats' eight-accumulator tree within the register budget at a wider tile. Every variant was slower than the
  32-row tile:

  | Variant | 10240 × 2560 IQ4_XS, 4,096 tokens |
  |---|---|
  | 128 columns | 8.3 ms |
  | 64 columns | 7.8 ms |
  | 4 producer warps | 13.5 ms |
  | 32-column decode tile | slower than the 16-row tile at 16 tokens |

`test_ggml_k` gains `SINFER_GGML_BENCH="TYPE:rows:k:tokens[,...]"`, which times `linear_launch` on the device's
own plan and prints ms, TOPS and weight GB/s.

## 145

**A shortlist draft head for qwen4exp GGUFs** (`surogate/serve/convert/qwen4exp/convert.py`, `--lm-head-draft`).
The safetensors converter wrote `text/draft_head` for Flash-Next: the output head's rows for the bundled
ranking's 131,072 most frequent tokens. The GGUF converter wrote none, so every MTP draft step on a GGUF ran the
full 248,320-row head: 1.8 ms a step for Swift-1.5's IQ4_XS head on GB10.

- Whenever the NextN head is converted, the GGUF path now copies the output head's own blocks for those rows (no
  requantisation). `--no-draft-head` leaves the shortlist out.
- A GGUF carries no tokenizer.json sha256, so `draft_shortlist` checks the vocabulary itself. The ranking's size
  must be the model's, and each top token in the manifest must decode, at its id, to the same text.
- `RECIPE_ID` moves to v6.

Real-text decode per user, IQ2_XS at 1/4/8 users: 57.0/23.8/14.1 → 57.3/23.8/14.5 tok/s.

## 146

**The wide hyper-connection mixer fuses its up projection with the finish.** This applies to prompt rounds of
128 tokens and up, with BF16 up rows and four streams. `up_finish_kernel` computes a block's gate logits (BF16
MMAs over the low rank, double-buffered `cp_async`) and finishes them from registers. The [T, streams × hidden]
gate plane is no longer written by cuBLASLt and read back: 84 MB each way at 4,096 Flash-Next tokens, twice a
layer.

The logits now sum in the MMA's order instead of cuBLASLt's. `SUROGATE_SERVE_HC_UP_FINISH=0` keeps the old pair.
Swift-1.5 IQ2_XS, one tool-calling agent: cold 100k prompt 65.7 → 64.1 s, warm turn p50 2.22 → 2.18 s.

## 147

**An expert-major small-T MoE round for GGML experts.** The small-T decode kernels read a routed expert's rows,
and decode its weights, once per (token, path). A verify round's tokens are consecutive positions of a few
sequences and mostly share experts. Measured with `SUROGATE_SERVE_MOE_ROUTE_STATS=<s>`, which counts distinct
experts per round into static device memory, graph replays included:

| Sequences × tokens | Distinct experts | Paths |
|---|---|---|
| 4 × 4 | 82 | 160 |
| 8 × 4 | 129 | 320 |

The round applies to a GGML routed pair with no expert slot pool, once the shared expert is computed:

- One block groups the paths by expert.
- Gate/up blocks per (row tile, distinct expert) run `dot_two_rows_tokens`. It decodes a lane's eight weights of
  each row once per group step for up to four of the expert's entries. Each entry's sums are taken in exactly the
  order `dot_two_rows` takes them alone, so the bits per path are unchanged.
- The down projection stays `sparse_moe_d4_token_kernel`, reading the gate/up's per-path layout.

Four sequences, 16-token rounds (nsys): gate/up 793 → 537 µs a layer. On by default;
`SUROGATE_SERVE_MOE_EXPERT_MAJOR=0` keeps the per-path gate/up. `test_sparse_moe_ggml_prefill` checks it bit for
bit against the per-path kernels.

**Tried and removed:** an expert-major down kernel and its combine, 468 µs against the per-token down's 426.

## 148

**A `cp_async`-staged 32-column dense tile for decode rounds** (`dense_affine_staged_kernel<Type, Cols, Rows>`,
`ops/linear/ggml/ggml_dense_generic.cuh`). In a decode round of 9 to 32 tokens, the generic formats'
`dense_affine_mma_kernel` decoded each 256-value chunk from synchronous global loads. At 16 tokens it streamed the
IQ4_XS projections at ~100–120 GB/s.

The staged kernel loads each chunk one step ahead into a two-stage ring (`StagedAffine<Type>`):

- every row's weight blocks as a 16-byte-aligned window, decoded by `dense_codes_eight` from shared memory at the
  same offset modulo 16;
- the int8 activations and their half2 scales.

It keeps the same K order and accumulator tree, so the bits are the same: the `test_ggml_k` fixtures (20,724
cases) pass at 16 and 32 rows.

- **Default height:** 32 rows. Below 2,048 weight rows it takes 16, which fits the shared expert's 640 × 2560
  gate/up: 22 µs plain, 16 at 16 rows, 22 at 32.
- **Switches:** `SUROGATE_GGML_AFFINE_STAGED=0` restores the plain tile; `=16` forces 16 rows.
- **DRAM-bound IQ4_XS 131072 × 2560 at 32 tokens:** 148 → 163 GB/s.

Swift-1.5 IQ2_XS at 1M (YaRN), MTP 3, real-text decode per user at 1/2/4 users (4264d13 → 5cc6043, the 16-row
step): 57.1/39.6/26.0 → 57.1/39.8/27.0 tok/s.

## 149

**Fused q/k-norm + rope under YaRN for any geometry** (`QkRopeAngles::GenericYarn`,
`ops/kernel/qk_norm_rope.cuh`). Under YaRN, `qk_norm_rope` took only the fixed kernels' geometries (24/4 and 16/2
heads). Flash-Next's 24/2 heads at 1M therefore ran two rmsnorms and the generic YaRN rope in each full-attention
layer and MTP step.

The GenericYarn angles are `generic_pair_sincos` with the YaRN coefficients and sections, which is what
`rope_generic_kernel` computes, so the fused launch leaves the same bits. The launcher picks as `rope_yarn_launch`
does. `test_qk_norm_rope` gains Flash-Next's heads (1-D, MRoPE, queries alone) and a 128-wide head under YaRN.

Swift-1.5 IQ2_XS at 262k, 1 user: 58.3 → 58.4 tok/s. The unfused path cost almost nothing.

## 150

**Shared prompt prefixes under MTP (2026-10-13).** The shared-prefix cache keeps a page-aligned prompt prefix that
several conversations share, such as a system prompt or tool definitions. It captures the prefix once, mid-prefill,
and later requests on any lane fork it. It was enabled only without speculation, because a draft head's KV and the
boundary's hidden were not copied. With `--spec mtp`, every new conversation therefore prefilled the shared preamble
again: an agent framework's 22k-token preamble (system prompt and 38 tools) took ~13 s before the first token on a
DGX Spark serving Swift-1.5 IQ3_S.

- **Capture.** `capture_shared_prefix` also shares the MTP head's KV pages through the boundary
  (`share_prefix` on the backend pool). It keeps the trunk's hidden at the prefix's last token in the entry's slot.
  That hidden is the last column of the chunk that ends at the boundary, still in `prefill_hidden` at both capture
  sites. On the lone-chunk path the capture now follows the head's `mtp_kv_valid` update.
- **Fork.** The head's column at token `tokens - 1` was paired with the capturing prompt's next token, which a fork's
  prompt need not share. A fork therefore borrows the head's pages through `tokens - 1` only: `fork_prefix` copies
  the boundary page. It restores the kept hidden as its tail, so its MTP bridge pairs that hidden with its own next
  token, as an append to a retained conversation does. Admission counts the head's borrowed pages.
- **Borrowed-page guard.** The guard rounded the reuse base up to whole pages, which let a rewind land inside a
  fork's last borrowed page and overwrite KV other forks read. It now requires the suffix's first write, and an MTP
  bridge's column, to land in an owned page.
- DFlash stays excluded: its drafter keeps context the entry does not copy.

Measured on a DGX Spark, Swift-1.5 IQ3_S at the service's settings (1M + YaRN, MTP 3, 2,048-token chunks), with
`shared_prefix_check.py`. Five prompts share exactly their first 10,240 tokens and differ at token 10,240, so each
fork's bridge pairs the kept hidden with a different next token than the capture's.

- **Exactness.** With the cache on and off (`SUROGATE_SERVE_SHARED_PREFIX_SLOTS=0`), every forked answer matches
  the no-fork one: identical first-token top-5 log-probabilities and identical tokens (49, 52, 136 and 114).
- **Latency.** The forks' first token comes in 149–167 ms, against 5.86–5.90 s for the full prompt.
- **Four concurrent agents.** Four agents in two waves, three turns each over a 10.6k-token preamble, ran without
  errors. The second wave's first-turn TTFT was 0.30–0.56 s, against 6.5–29.9 s for the first wave, which computed
  the preamble. Later turns of forked conversations restored their turn checkpoints as usual.
- **Tests.** `sinfer_kv_cache_test` passes.

## 151

**Prompt-render parity with vLLM's OpenAI server (2026-10-18).** The same Chat Completions request rendered to a
different prompt here than on vLLM, and the model scored lower on it: BFCL dev 74.2 vs 77.5, EnterpriseOps-Gym 32.8
vs 37.9 with the same weights. `scripts/serve_prompt_parity.py` compares the engine's `/tokenize` ids with vLLM's own
preprocessing (ChatCompletionRequest, `tool.model_dump()`, parse_chat_messages, safe_apply_chat_template) on 728
requests: BFCL dev (132 live_simple, 323 multi_turn_base prompts rebuilt from a vLLM run's log, 54 of them without
preserve_thinking), 180 EnterpriseOps-Gym requests logged from a vLLM-served run, 39 edge cases. Before: 8 identical
(the requests without tools), 701 differing, 19 refused. After: 725 identical with Surogate3.7's template and with
the stock Qwen3.5 one; the other 3 are Thai prompts the reference's transformers 5.17 tokenizes with Qwen2's
pre-tokenizer regex instead of the checkpoint's (5.18 agrees with the engine on all 728).

- **Tool definitions.** Request bodies were parsed into `nlohmann::json`, a sorted map, and each tool was re-dumped
  from it: the prompt listed `{"function": {"description", "name", "parameters": {"properties": {alphabetical},
  "required", "type"}, "strict": false}, "type"}`. vLLM renders `{"type", "function": {"name", "description",
  "parameters"[, "strict"]}}` with the schema in the client's order, null for an absent description or schema, and
  `strict` only when sent. Bodies are now parsed as `ordered_json` (chat completions, completions, tokenize,
  Responses, Messages) and every adapter renders through `template_tool_json` (`serve/tool_definition.h`). `strict`
  still drives constrained decoding as before.
- **tool_choice.** `none` removed every tool from the prompt and a named choice all but one; vLLM lists them all.
  The prompt now lists every tool; the parser and the constraints enforce the choice.
- **Past reasoning.** For a template rendered from the artifact's own Jinja the frontend dropped completed turns'
  reasoning (and the content up to `</think>`) unless `preserve_thinking`. The template now decides, as under vLLM:
  Surogate3.7's keeps every turn's, Qwen3.5's drops those before the last user message. `reasoning` is read as
  vLLM's name for `reasoning_content` (it wins when both are sent), and an empty one is passed on, so the template
  does not split the content on `</think>`.
- **Arguments in responses** keep the order the model wrote them (`tool_call_parser.cpp`, `output_parsers.cpp` on
  `ordered_json`); a sorted map returned them alphabetically and the client sent that order back in the history.
  Tool-call grammars list properties in the schema's order (`tool_constraints.cpp`).
- **Content.** Text parts were joined with a newline; vLLM hands Qwen's templates the parts, which write them back
  to back (`PromptCapabilities::concatenates_text_parts`, probed for an artifact's own template; the Gemma and LFM2
  processors keep the newline). A tool result sent as text parts is accepted and joined with newlines, as vLLM does.
  A developer message for a template without that role becomes a system message, merged with the others at the
  front when it is not first or not alone (vLLM's `_consolidate_system_messages`). The hand-written path merges
  only the instruction messages the conversation opens with: it has always rendered a later system or developer
  turn in place, which vLLM would move to the front (developer) or refuse (system).
- **minja** (`cmake/patch_minja.sh` 5 and 6): `trim` / `strip()` remove Python's whitespace (U+00A0, U+3000, \v,
  ...), and floats print as Python's repr (1e15 is `1000000000000000.0`; correctly rounded shortest digits).
- **Hand-written templates.** They trim and print floats the same way. For the Qwen3.5 digests they write scalar
  arguments as `| string` does (`True`, `None`), ignore `preserve_thinking` (the template has no such switch), and
  the 0.8B template's default is its own: no thinking unless asked.
- **Tests.** `sinfer_prompt_parity_test`: 46 requests against the prompts vLLM 0.31 renders for them, with
  Surogate3.7's template and the stock Qwen3.5 one (`fixtures/frontend/prompt_parity`, `make_golden.py`); schema,
  parser, frontend and Jinja-compat tests updated; `tests/serve/test_prompt_parity.py`.

## 152

**No presence penalty by default (2026-10-18).** The Qwen families' built-in sampling defaults (`qwen3`, `qwen3_5`,
`qwen3_5_moe`, `qwen3_moe`, `qwen4exp`) carried the model cards' `presence_penalty` 1.5, so every request that did
not send its own was sampled with one. vLLM's default is 0 and these models' generation configs set none: the same
request was sampled differently here. Every family default is now 0. A request's `presence_penalty`, `--presence-penalty`
and a generation config's value still apply, in that order (`test_sampling_defaults`).

## 153

**An automatic KV capacity counts the adapter banks (2026-10-22).** `--enable-lora` allocates every `--max-loras` slot
at `--max-lora-rank` on every adaptable module when the frontend is built (2.7 GiB for one rank-16 slot on the experts
of Surogate3.7-35B-A3B). That happened after the automatic capacity had been sized against free memory, so the pool
spent the banks a second time: without a draft head the 1 GiB of headroom could not hold them, and the engine refused to
start where the shortfall surfaced (43 lanes: the conversation checkpoints' elastic region, 1,376 MiB against 900 free).
The frontend is now built before the final resolution and free memory is read on both sides of it;
`runtime::kv_sizing_free_bytes` sizes an automatic capacity without a draft head after the banks (43 lanes: refused ->
315,328 tokens) and everything else before them, as it always was. An explicit capacity is the operator's own; a
speculative plan's graph allowance (MTP: 82 MiB a lane per topology class, 2.56 GiB at 32 lanes against 289-301 MiB of
graphs on the 35B) has held the banks, and counting them on top refused plans that serve (explicit 300k with MTP 2).
`SUROGATE_SERVE_MEM_TRACE` prints the banks and whether they were counted (`test_kv_capacity`, opt-in
`test_lora_kv_auto`).

## 154

**A host KV tier: conversations the KV cache gives back go to host RAM (2026-10-23).** Under KV pressure the executor
took retained lanes back with `evict_retained_lane`, which dropped the conversation and also cleared the whole 512 MiB
host archive, so the next turn of an agent conversation prefilled its whole context again. On 72 recorded agent
conversations (Surogate3.7-35B-A3B NVFP4, 262,144 context, FP8 KV of 300k tokens on each of 4 replicas, MTP 2, 24
agents) 64 % of the calls over 50k tokens re-prefilled more than 20k tokens the engine had already seen.
`--prefix-cache-host-gb N` keeps them in N GiB per GPU of page-locked host RAM, one pool for the process: a finished turn
is copied there in the background on a copy stream of its own (only the 1,024-token KV chunks the pool lacks, then the
recurrent state and the pages past the last chunk at the turn's frontiers), an eviction then costs nothing, and a later
turn restores with host-to-device copies the compute stream waits for by event. Chunks are keyed by a chained SHA-256
over their tokens in a namespace of weights, KV layout, draft head, stage and the adapter's content digest, and shared
across conversations and turns; the pool drops whole snapshots, least recently used first, across replicas
(`api/kv_tier.h`, `family/impl/kv_tier/`, `family/impl/runtime/host_tier_impl.h`, DESIGN-host-kv-tier.md). At 8 GiB per
GPU the replay's re-prefills went from 64 % of the long calls to 0.2 % and their TTFT p50/p90 from 6.8/19.6 s to
1.3/6.1 s; with 10 agents from 5 % to none (p90 0.58 -> 0.41 s). A host copy of a conversation still on its lane is a
restore like any other (`RequestPlanSummary::host_restore`), and the executor resumes in place first at equal reuse. A restored
turn is bit-identical to the same turn resumed from the GPU lane (`test_host_kv_tier`). Without the flag nothing
changes except that an eviction no longer clears the archive. `/metrics` gains the pool, reuse by tier, copy times and
request TTFT and queue-wait histograms.

## 155

**Inkling-2-Mini serves a DFlash 2 drafter beside DSpark (2026-11-26).** The `inkling2` target ran only its own DSpark
drafter: `Variant::dspark_drafter` was a compile-time switch, so every DFlash round of the target took DSpark's leaves.
[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), a 5-layer DFlash 2 drafter
trained on Inkling's DSpark features (visits 5 / 23 / 41 and the final-norm output, "48"), needed the family's DFlash
bodies instead.

- **Converter** (`convert/inkling2/dflash.py`, `--dflash-model`): the shared `dflash/*` objects beside the release's
  `mtp/*` DSpark drafter. The drafter's features run one past the 48 visits, so `dflash_geometry` gains the optional
  `feature_extent` (49 here; absent elsewhere, where the target's layers bound the feature ids as before), which the
  Python and C++ readers check the target layers against.
- **Runtime**: `family::dspark_capable<V>()` is the compile-time capability (the Variant declares DSpark's leaves);
  `family::dspark_drafter<V>(geometry)` is the per-model choice, `DFlashGeometry::dspark`, set by the target's own
  `dspark_dflash_geometry` and never read from an artifact. Every DSpark branch of the DFlash round, the layouts, the
  request plan and the verify asks the geometry; a target that serves a DFlash checkpoint runs the family's bodies.
  Other targets compile as before (no `dspark_drafter` member: both are false).
- **inkling2**: the served drafter is the checkpoint when the artifact carries one (`SUROGATE_SERVE_INKLING_DRAFTER=dspark`
  keeps DSpark); its features are relabelled to the visit labels the forward captures them under (`kFeatureLabels`),
  DSpark's text-pool draft planes are planned only for DSpark, and the unused drafter's objects are validated only.
  The block rows are `embed_norm(embed[ids])` (`Variant::dflash_block_embedding`): 6.8 tokens a round with the norm,
  1.02 with the bare table rows (`SUROGATE_SERVE_INKLING_DFLASH_EMBED=raw`, A/B only).
- Measured on a DGX Spark, Surogate3.8-26B-A3B (Inkling-2-Mini + a writing LoRA), one artifact, eight prompts x 2:
  greedy 54.9 tokens/s (DFlash 2, k 7) against 44.0 (DSpark, `--spec-adaptive`, the served setting) and 38.9 (DSpark,
  k 7); at temperature 1, 46.3 against 42.7; four streams at temperature 1, 101.5 against 91.7 tokens/s in total.
  Greedy outputs equal the served DSpark setting's on 16 of 16 requests. The DSpark path on the old artifact is
  unchanged (44.0 tokens/s, the same as before). `test_inkling2_artifact` covers the conversion and the refusal of a
  drafter that reads other features.

## 156

**Inkling-2: a decision adapter's converter and runner (System 1.5), first half (2026-11-26).** A System 1.5 decision
model ([eltokh7/inkling-2-mini-decision](https://huggingface.co/eltokh7/inkling-2-mini-decision)) is the base
Inkling-2-Mini with its experts unchanged (within one BF16 ulp of the release's), a merged rank-128 attention LoRA,
full-rank retrains of the routers, loop controllers and AttnRes / cross-pass queries, a per-loop shared expert and
heads, and a core that loops 1-5 times under a halting head. It is served as an ADAPTER over the base, beside chat
adapters.

- **Converter** (`convert/inkling2/decision.py`): decision checkpoint + base checkpoint -> `decision_adapter.json` +
  `decision.safetensors`. It refuses any difference from the base outside the known replacements, and checks the
  experts against the base release. The attention is carried merged (BF16): the merge's rounding is ~11% of the delta,
  and this mixture's top-8 routing amplifies rounding-level differences.
- **Schedules** (`visits.h`): the visit table is a function of the pass count. `decision_schedule(1..5)` and its final
  stacks are compile-time checked against the reference's stack replay. The 3-pass table is asserted equal to the chat
  table, and every table's prelude and core visits to be a prefix of the 5-pass one.
- **Forward** (`forward.cpp`): `run_visit_on(rd, v, vi, L, plane)`, which the chat path calls with its old arguments.
  Optional KV-plane and conv-slot overrides let a whole-prompt decision round run every visit on one private plane and
  slot (exact: a visit reads only its own keys, and the convs read nothing before position 0).
- **Runner** (`decision/`): the adapter's weights bound over a copy of the base layers; the question loop (prelude,
  passes with the layer-17 halting readout, the stopping pass's coda, final mix); the heads on the host in fp32; the
  shared expert's elementwise steps with torch's BF16 roundings.
- Not yet served: the `/v1/decisions` wiring and the end-to-end parity run come next. The engine still rounds the
  FP32 routers and gain / forget to its BF16 layouts, and runs the experts W4A4 / W8A8 (the reference uses BF16
  activations).

## 157

**Inkling-2: decision adapters are served on `/v1/decisions` (2026-11-26).** `--decision-adapter name=path` (repeatable)
loads a decision adapter (#156) over the served Inkling-2 base. A decisions request whose `model` names it gets the
adapter's own prompt protocol (`serve/decisions_system15.cpp`, a port of the System 1.5 `_render` / `_encode_question`)
and is answered by its heads. The answer is v1's answer object, computed from the adapter's calibrated distribution
(`resolve_decision_answer` with the stopping pass's exit temperature), plus a `system15` object: `loops_used`,
`confidence`, `halt_score`, `escalate_prob`, `state_drift`, `flipped_from_l1`, `aux_probes`. `mode` (fast / balanced /
strict / full) and `max_loops` are its request extensions.

- **Engine side.** `api/targets/inkling2/decision.h` is the registry of runners the inkling2 package builds when it
  makes its frontend. Each question runs as one whole-prompt round under `Engine::with_execution_paused`. A
  `--decision-adapter` that no target takes is refused at startup. The adapters are listed under `/v1/models`.
- **Numerics** (`SUROGATE_SERVE_INKLING_DECISION_NUMERICS`). `fast`, the default, uses the engine's ops (W4A4 / W8A8
  experts, FP8 keys, BF16 routers). `reference` reproduces the training code's numerics with the naive kernels (BF16
  expert activations: a W4A16 mode of the naive MoE; FP32 routers; BF16 keys).
- **Measured** on LocalLLaMA/typed-decisions against the BF16 System 1.5 reference
  (eltokh7/inkling-2-mini-decision @dc334283), balanced mode:
  - `fast`, 1,495 questions: accuracy 59.13% vs 59.60%, ECE 0.111 vs 0.109, the same answer on 94.4%.
  - `reference`, 300 questions: accuracy 46.0% vs 46.0%, ECE 0.211 vs 0.221, the same answer on 96.7%.
  - Speed (`fast`): about 0.28 s a question on a DGX Spark.
- **Checked.** `/v1/decisions` answers equal the runner's, bit for bit, over 100 questions: the protocol and the
  engine's tokenizer reproduce the reference's token ids. Chat on the base and on a chat adapter is bit-identical with
  or without concurrent decision traffic. The v1 golden set is unchanged.
- `sinfer_decisions_test` now builds with `-ffp-contract=off`, like the library source it checks: on aarch64 its copy
  of the pre-temperature readout was contracted into FMAs and failed bit-identity on a DGX Spark. The failure predates
  this change.

## 158

**Qwen4-35B-A3B: its NVFP4 release on the qwen4exp target, and routed-expert adapters beside a native shared
expert (2026-12-04).** Qwen4-35B-A3B (`qwen4_moe`) is the Qwen3.8-Flash-Next architecture (GDN, gated QSA attention
with an indexer, 4-stream hyper-connections, the PLE n-gram memory, a shared-expert mixture, NextN) under its own
names. Its ModelOpt release (NVFP4 W4A4 routed experts, an FP8 n-gram table, BF16 everything else) is served by the
`qwen4exp` target.

- **Converter** (`convert/qwen4exp/checkpoint.py`). Accepts `qwen4_moe` configs. `--dense bf16` keeps the release's
  BF16 dense projections and hyper-connection mixers byte for byte; `--ple-table fp8` keeps the n-gram table's FP8
  codes with the release's scale, rounded to BF16, as a per-row multiplier (`FP8_E4M3FN_ROW_BF16S`). NextN experts
  stored fused (`experts.gate_up_proj` / `experts.down_proj`) are read. The defaults (W8 dense, IQ4_NL table) are
  unchanged. For `qwen4_moe` the artifact declares `geometry.kv_fp4_round_trip` (`--kv-fp4-round-trip auto|0|1`).
- **K/V FP4 round trip** (`ops/kv_fp4_round_trip`). Qwen4 is trained to read its full-attention K and V after an FP4
  round trip: E2M1 with one E4M3 scale per 16 values, after the key norm and RoPE (SGLang and vLLM compute it the
  same way). An artifact that declares the flag applies it on every full-attention path (prompt, packed prompts,
  mixed rounds, decode, the NextN head) before attending or caching. `SUROGATE_SERVE_KV_FP4_ROUND_TRIP=0/1`
  overrides the artifact for A/B reads. Artifacts without the flag are unchanged.
- **FP8 n-gram rows** (`ops/ngram_ple`). A lookup in an FP8 table computes `bf16(fp8 * bf16(scale))`, the
  reference runtimes' arithmetic. IQ4_NL tables are unchanged.
- **BF16 shared expert** (`ops/wrapper/sparse_moe.cpp`). A release's BF16 shared expert runs on the native shared
  route with cuBLASLt projections, validated as contiguous BF16. W8 and GGML shared experts are unchanged.
- **QSA indexer query norm.** Both converters store the indexer RMS-norm gains folded (`1 + w`); the query side
  added the unit offset again (`2 + w`). The fix changes block selection past the 2,048-cell budget, for every
  qwen4exp checkpoint (Flash-Next included). On Qwen4, positions before 2,048 are bit-identical to the old binary;
  past it the paired NLL is -0.041 [-0.062, -0.020] nats per token (99,013 positions of 20 multi-turn agent prompts).
- **Reasoning closer.** Qwen4's `</think>` is a special token; decoding with special tokens skipped dropped it and
  the whole reply stayed in `reasoning_content`. A closer made of special tokens is now decoded like a stated pair's
  markers. Vocabularies whose closer is an ordinary added token keep the old behaviour.
- **minja** (`cmake/patch_minja.sh`). Jinja2's `sort` filter (stable, `attribute`, `reverse`, `case_sensitive`);
  Qwen4's template orders tool results with it.
- **Adapters.** qwen4exp layers read hyper-connection mixes and have no input norm, so the hybrid binder skipped every
  layer; it now binds them. A mixture whose shared expert runs on the native route accepts routed-expert LoRA (each
  routed expert's `gate_proj`, `up_proj`, `down_proj`). An adapter round runs the base round's kernels and adds the
  deltas: on the W4A4 route (rounds of two or more tokens) through a hook between the vendored TRT-LLM runner's GEMMs
  (`MoeAdapterHook`, `ops/sparse_moe/trtllm/trtllm_moe_lora.cu`; the runner's NOTICE records the change), on the
  decode kernels by adding the routing-weighted delta to the base product. The adapter's inputs are BF16; an adapter
  round keeps the base round's width. Router, shared-gate and shared-expert modules are refused by name, and so,
  at bind time, are ranks the W4A4 route does not serve (multiples of 8 up to 32) and the fused finalize. A zero
  adapter gives a base round bit for bit on the default route at every width; on `--moe-route w4a16` rounds of two or
  more tokens it differs at rounding level (decode vs small-T kernels). Mixtures whose shared expert is not native keep
  their decode kernels' adapter arithmetic, so their adapter rounds are unchanged bit for bit
  (`sinfer_lora_coverage_test`).
- `lora_auto_bias` skips a registered bias that has no bank, as `lora_auto_linear` does (an engine whose
  `SUROGATE_SERVE_LORA_MODULES` left the GDN `dt_bias` unserved crashed at its first adapter-round capture).
- **Folded norm gains in FP32.** The converter stores Qwen4's 22 indexer query / key gains and the NextN embedding-norm
  gain as FP32 `1 + w`, like the model's other folded norms (they were `bf16(1 + w)`, up to 0.38 % off). The loader
  binds either width, so older artifacts keep loading; the rmsnorm kernels (every route, the FP32-input and
  accumulating forms) and the indexer's block-key fold read FP32 or BF16 gains. An FP32 gain holding BF16 values gives
  the BF16 gain's bits (`sinfer_rmsnorm_test`, `sinfer_qsa_indexer_test`). Artifacts with FP32 gains need this engine.
  The GGUF converter shares the inventory, so new Qwen3.8-Flash-Next artifacts store these gains FP32 too. The fused
  `rmsnorm_add_rmsnorm` keeps requiring BF16 gains.
- **NextN hidden-state norm.** `pre_fc_norm_hidden` is one gain over the flattened streams in the references; the
  NextN head now normalises the 4-stream residual with one mean square over all streams instead of per stream. Drafts
  only: the served tokens are the target's either way. Qwen3.8-Flash-Next's draft head takes the same form.
  `SUROGATE_SERVE_QWEN4_MTP_STREAM_NORM=1` restores the per-stream form for measurement.
- **One host copy of the n-gram table per host (opt-in, `SUROGATE_SERVE_SHARED_HOST_FILES=1`).** Each engine pins its
  own 20.5 GB copy, which holds a host to four engines. With the switch the host bank maps one shared tmpfs copy of the table's stretch of the artifact (or of an external
  `--ple-table` file) per host and registers that mapping: the first engine makes the copy under a creation lock,
  every engine holds a shared `flock` while it maps it, and the last one out removes it. A copy is used only if it is
  the same user's regular file that no other user can write, with the artifact's bytes at both ends, under this user's
  own lock file (waited for at most ten minutes); the copy is allocated before it is filled; any refusal falls back to
  the private copy. `SUROGATE_SERVE_SHARED_HOST_DIR` moves it from `/dev/shm`. Qwen3.8-Flash-Next's n-gram tables
  take the same path. The last engine that stops cleanly removes the copy; a killed engine can leave it (and a partial
  `.tmp` copy) in the directory, which then holds RAM until removed by hand: `rm /dev/shm/surogate-host-*` with no
  engine running. Shared and private copies give identical outputs (40 prompts, top-5 log-probs and 256
  greedy tokens); eight engines start on one host.
- **Parity dumps** (qwen4exp, debug only, off unless `SUROGATE_SERVE_DUMP_RESIDUAL` names a directory):
  `SUROGATE_SERVE_DUMP_SKIP=N` skips the first N forwards, `SUROGATE_SERVE_DUMP_ALL_BLOCKS=1` dumps every layer's
  blocks, `SUROGATE_SERVE_DUMP_MIN_COLUMNS=N` skips forwards narrower than N columns and forwards under graph capture.
- **Checked** on RTX 5090 cards. Artifact: every object equals the release's bytes (BF16) or codes and scales (NVFP4,
  FP8), and the 23 folded indexer / NextN norm gains equal `fp32(1 + w)` of the release exactly. Rendering:
  token-exact against the release's reference encoder (Qwen4's compatibility chat template through minja) on 300
  Romanian prompts and 570 of 574 multi-turn agent requests (tools, several turns, reasoning sent back); the other 4 carry
  an empty tool result, whose `\n\n` the template's string tokenizes as one token where the encoder splits it.
  The parity and Romanian reads below were taken with the earlier BF16-gain artifact (identical below position 2,048).
  Prompt log-probs against SGLang's Qwen4 support (W4A4 experts, BF16 indexer, FP4 K/V round trip): inside SGLang's
  band against itself (only its prefill chunk changed: paired NLL +0.030 [+0.013, +0.051], top-1 0.665). Ours vs
  SGLang: short prompts +0.012 [-0.012, +0.034], top-1 0.661; 20k-87k-token transcripts +0.027 [-0.006, +0.054],
  top-1 0.765; model-written text +0.006 [-0.006, +0.016], top-1 0.895. Sampled Romanian replies (200 prompts) show
  the same error rates as SGLang's. `sinfer_sparse_moe_routed_lora_test` (synthetic and real layers): zero adapter
  bit-identical at widths 1 to 1,024; a random adapter against an FP64 `W + 2BA` reference 0.24-0.34 % relative
  (W4A16), the W4A4 route within the base round's own error against the reference; mixed rounds and graph replay
  bit-exact. Model: a zero adapter is identical to the base on 64,584 prompt log-probs and 1,093 greedy tokens; an
  adapter trained on 64 rows reproduces its 64 targets.

## 159

**Qwen4-35B-A3B: packed FP4 K/V cache, its own prompt encoder, images, more adapter modules, and MTP prefill
graphs (2026-12-05).** Follow-ups of #158 for the `qwen4exp` target; other targets keep their behaviour unless noted.

- **Packed FP4 K/V cache** (`--kv-cache-dtype fp4`). A checkpoint that reads its full-attention K/V through the FP4
  round trip hands the cache E2M1 codes times one E4M3 scale per 16 values; the cache now stores them packed (a row of
  a head's D values is D/2 code bytes then D/16 scale bytes: 144 B instead of 512 for a 256-wide head) in the same
  two planes a layer as BF16 / FP8. The encoder recovers each block's (codes, scale) exactly, so decoding gives back
  the appended BF16 bits; every attention route (decode, verify, prompt tiles, dense and QSA-sparse prompt kernel,
  packed prompts, draft head) is bit-identical to BF16 storage of the same values. Refused without the round trip,
  with FA3, the generic kernel and DFlash caches, on Hopper, and (at planning) for any attention geometry other
  than 16 query heads over 2 KV heads of 256. The prompt kernel stages the packed rows by cp.async a
  block ahead and widens them in shared memory with the hardware E2M1 conversion (`cvt.rn.f16x2.e2m1x2`), so prompt
  attention over FP4 costs 1.05-1.23x BF16 storage at 8k-252k tokens (`SUROGATE_SERVE_PROMPT_ATTENTION_FP4_STAGED=0`
  keeps the earlier global widening). A block holding a NaN round-trips to an all-NaN block, as the reference's amax
  propagates it, and the packed encoder keeps it (E4M3 NaN scale).
- **`--moe-route hybrid`**: the W4A4 runner only from 47 columns; decode, MTP verify and multi-request decode rounds
  run the W4A16 small-T kernels. Speed and quality: `docs/inference/cli.md`. On
  `qwen4exp`, `--moe-route marlin` (not implemented for this target) is refused instead of serving `auto`.
- **Adapters.** Adapter rounds below the W4A4 runner's crossover of a native-shared NVFP4 mixture run the base
  round's small-T kernels with the routed deltas added in the decode kernels' exact form, so a zero adapter is the
  base round bit for bit on every route and width. The BF16 shared expert takes adapters
  (`mlp.shared_expert.{gate,up,down}_proj`; a fused `gate_up_proj`, the router and the shared-expert gate are
  refused). Attention and GDN projections were already bound; a new op test checks them against an FP64 reference
  of the PEFT modules. Automatic KV sizing with MTP counts the adapter banks beyond the plan's graph allowance
  (an armed MTP engine with 8 lanes refused to start at 131,072 / 262,144 tokens); plans whose banks fit the
  allowance, and engines without adapters, size as before. This applies to every MTP engine: an armed 35B-A3B
  engine at 32 lanes (2.7 GiB of rank-16 banks against a 2.56 GiB allowance) now plans about 140 MiB less KV.
  The graphs' own use of the allowance is still not counted. Shared-expert adapters are accepted wherever a
  mixture's BF16 shared expert runs on the native route (checked on Qwen4-35B-A3B).
- **Prompt encoder.** A Qwen4 artifact renders chat prompts with a port of the release's `encoding_qwen4.py`
  (`family/impl/frontend/qwen4_render.{h,cpp}`): segments tokenized one by one, special tokens recognised only in
  protocol scaffolding, so an empty tool result is two `\n` tokens and control-token spellings in data stay text.
  The body is read with `json.loads` semantics; what the strict OpenAI checks refuse but the encoder renders is not
  refused for these artifacts, except a body with media parts, which must pass them;
  `chat_template_kwargs.reasoning_effort` (`xhigh`, `high`, `low`, `off`) is accepted and wins over the top-level
  field; `preserve_thinking` defaults to true, the encoder's default (a request can turn it off; `--preserve-thinking`
  cannot). The Anthropic and Responses endpoints render text for these artifacts and refuse media parts.
  `SUROGATE_SERVE_QWEN4_NATIVE_CHAT=0` or `--chat-template` keeps the template path. Reply parsing is unchanged.
- **Images.** The converter's `--vision` writes the release's Qwen3-VL tower and processor configs (text objects
  byte-identical to the text-only artifact); the renderer expands each image pad as the release's processor does,
  with mRoPE positions. Audio parts are refused; video is wired but not checked against a reference. The vision
  workspace of a Qwen4 tower (`qwen4exp` with the K/V FP4 round trip) is planned for the largest image its processor makes (16,384 merged tokens for the
  release) instead of the request's 32,768, so a vision engine starts at 262,144 tokens with MTP and 8 sequences;
  a larger video item is refused at request time. Other towers keep the 32,768 plan.
- **MTP prefill graphs and packing** (where a target declares `mtp_prompt_graphs` for the checkpoint: `qwen4exp`
  artifacts with the K/V FP4 round trip, i.e. Qwen4-35B-A3B; Qwen3.8-Flash-Next and other targets unchanged). MTP engines replay the
  trunk's prefill graphs (the draft head's prompt pass runs eagerly after each chunk) and pack staged prompts into
  the zero-verify-row mixed round; MTP prefill speed is then 0.95-0.99x the same engine without MTP (it was 0.58-0.81x
  on short prompts). `SUROGATE_SERVE_MTP_PREFILL_GRAPH` and `SUROGATE_SERVE_MTP_PACKED_PREFILL` = `0` / `1`
  override the target default.
- **Shared host copy** (`SUROGATE_SERVE_SHARED_HOST_FILES=1`, review follow-ups of #158). The protocol moves to
  `family/impl/load/shared_host_copy.{h,cpp}` (no CUDA): copies live in `<dir>/surogate-host-<euid>/` (mode 0700,
  refused unless the user's own real directory nobody else can enter or write); a copy's identity is `fstat` of the
  descriptor the artifact reader maps; a published copy carries a trailer (magic, version, identity, completion word)
  written before the rename, and an attacher checks size, owner, mode and trailer, else it takes a private copy.
  The directory above must not be writable by other users unless it has the sticky bit (as `/dev/shm`), and an
  engine that cannot take the creation lock at exit leaves the copy in place rather than unlink it under an
  engine that may be attaching it.
  A copy a killed engine left is removed by hand with no engine running: `rm -r /dev/shm/surogate-host-$(id -u)`.
- **NextN fold test.** `sinfer_qwen4exp_mtp_fold_test` checks the joint norm over the four residual streams against
  an FP64 reference.
- **Debug switches** (off unless set; nothing is read from a request unless the server opted in):
  `SUROGATE_SERVE_DEBUG_FORCED_TOKENS=1` lets a request's `debug_forced_token_ids` force the continuation (drafts
  masked the same way; refused with any other output constraint), for comparing decode / verify arithmetic with a
  prefill of the same text; `SUROGATE_SERVE_DEBUG_ADMIT_GATE=N` (N >= 2) makes admission wait, while no lane is busy,
  until N requests are pending (at most 20 s a wait), for batch-composition tests.
- **Tests.** `sinfer_gqa_attention_kv_fp4_test` (codec on ~10^7 blocks, every route FP4 vs BF16 bit for bit,
  `--bench`), `sinfer_kv_fp4_round_trip_test` (NaN block), `sinfer_sparse_moe_routed_lora_test` (small-T adapter
  rounds, shared-expert deltas), `sinfer_qwen4exp_lora_projection_test`, `sinfer_speculative_sampling_exact_test`
  (verify sampling against the exact target distribution, ~10^5 rounds a case), `sinfer_qwen4exp_mtp_fold_test`,
  `sinfer_shared_host_copy_test`, `sinfer_qwen4_frontend_test` (CPU; token-exact against the reference encoder's
  ids on 1,198 recorded requests, skipped without the vectors), KV-capacity cases.
- **Checked** on RTX 5090 cards with Qwen4-35B-A3B: FP4 storage identical to BF16 storage on 40 prompts, 8 agent
  transcripts of 20k-87k tokens and 8 prompts of 108k-252k; at 262,144 tokens with MTP 2 an engine starts on one
  card (automatic KV 482,624 tokens) and a 205k-token prompt decodes; the native renderer is token-exact over
  `POST /tokenize` on all 1,198 recorded requests; image prompts match SGLang's prompt ids at every text position,
  with continuation NLL inside SGLang's own prefill-vs-decode band; a zero adapter on every module family equals
  the base on 40 / 40 prompts.

## 160

**Qwen4-35B-A3B: chat replies report their reasoning tokens (2026-12-05).** A Qwen4 reply's usage carried no
`completion_tokens_details.reasoning_tokens`, although its `reasoning_content` was split: outside Inkling-2, which its
own parser counts, the field was written only for a request with a `thinking_token_budget`. vLLM's reasoning parsers
report it on every reply, so a client that reads its thinking-token count from there (a cost record, for example) saw
0 for every Qwen4 call.

- **Count.** `OutputSession::thought_tokens()` (and `GenerationResult::thought_tokens`) counts the tokens read inside a
  thought, except the token that completes its close marker and a stop token: for Qwen4, whose `</think>` is one
  special token, the thought's own tokens (vLLM's reasoning parsers also leave the markers out of their count).
  `reasoning_tokens()` keeps its count (every token read while a thought was open, the closing one included), which
  the thinking budget and the thinking guard use. After a thinking-guard close, the inserted note counts as thought
  and its close token does not.
- **Reported** (`reports_thought_tokens`) for a Qwen4 chat whose prompt the server renders natively, under a reasoning
  parser; not for `/v1/completions`, a token-id prompt (`/v1/chat/completions/tokens`: its output session does not
  know the prompt opened a thought), parallel field decoding, `--reasoning-parser none` or the
  template path (a `--chat-template` override or `SUROGATE_SERVE_QWEN4_NATIVE_CHAT=0`). Chat completions, streamed or not, report the thought count,
  with or without a `thinking_token_budget`; the Responses API's `output_tokens_details.reasoning_tokens` is the same
  number (it was the thought plus its close). Every other model's usage is unchanged.
- **Tests.** `sinfer_family_frontend_test`: a stream whose prompt opens the thought and whose special `</think>` closes
  it, in rounds of 1, 2, 3 and 8 tokens, counts the thought's own tokens; a stop token inside a thought is not
  counted; the existing reasoning counts are unchanged. `sinfer_openai_schema_test`: `reasoning_usage` puts the
  thought count in the response and the streamed usage chunk when the request reports it, nothing for another model
  without a budget and the budget's count with one; `reports_thought_tokens` is true for a Qwen4 chat only (not
  another model, no parser, raw prompt, token-id prompt, parallel decoding). The thinking-guard continuation's
  count has no unit test (it needs an engine).

## 161

**A cancelled generation is answered with an error; /tokenize token strings never fail (2026-12-06).**

- **Cancelled generations.** A generation the server cancelled while its client was still connected (a shutdown, or
  the server's own cancel such as `SUROGATE_SERVE_SURVIVE_CORRUPTION`) was answered like a finished one: HTTP 200 with
  finish_reason `stop` (`end_turn` on Messages, status `cancelled` on Responses) and the text cut wherever the cancel
  landed, often mid-word and inside an unclosed thought. A client could not tell it from the model's reply. Chat
  Completions, Completions, Messages and Responses now answer it with an error (`cancelled_generation_error`,
  `serve/translate.h`): a non-streaming request gets 503 `service_unavailable` at shutdown and 500
  `generation_cancelled` for any other server-side cancel; a stream that has started ends with an error event instead
  of its normal ending (no final chunk and no `[DONE]`; no `message_delta` or `message_stop`; `response.failed` in
  place of `response.cancelled`). The `request_done` record still carries `finish_reason: "cancelled"` and the tokens
  generated. A client that disconnects still cancels its request; nobody reads the answer it is given (499 as before
  for a cancel during preparation). Parallel decoding and decisions already refused a cancelled request with an error
  and are unchanged.
- **/tokenize.** With `with_token_strings`, a token holding part of a multi-byte UTF-8 character failed the request
  with HTTP 400 (`type_error.316`, the strict JSON dump). `token_strs` now substitutes U+FFFD for such bytes, as
  logprobs token strings do, and the new `token_bytes` carries each token's exact bytes (`make_tokenize_response`).
- **Tests.** `sinfer_openai_schema_test`: the three cancel errors and their body; a tokenize body with a character
  split over two tokens and a lone continuation byte. `sinfer_shutdown_http_test` (GPU, opt-in): shutdown during
  decode on all four endpoints, streaming and not, answers with the error and never with a normal ending; on a running
  server a client that leaves mid-generation (streaming, or non-streaming by closing its socket mid-decode) cancels
  its request at once, and short requests afterwards finish normally.

## 162

**Qwen4: `None` / `null` tool arguments are null where the schema admits null (2026-12-07).**

- **Fault.** Qwen4 writes `None` (Python's spelling, sometimes `null`) as the text of a tool-call parameter it means
  to leave empty, e.g. `<parameter=template_id>\nNone\n</parameter>` for a parameter declared
  `{"type": "string", "nullable": true}`. The `qwen3_coder` reading follows vLLM 0.31, which returns `None` as the
  string `"None"` for every schema; `null` is null only where the schema declares a `null` type or where the type
  falls back to JSON (a nullable integer, say), so for a string-typed parameter with OpenAPI's `"nullable": true`
  (a keyword vLLM 0.31 does not read) `null` stayed a string as well. Tools received `"None"` as an id, a date or a
  number and rejected the call.
- **Choice.** The references differ. vLLM's own Qwen4 parser (its Rust `qwen3_coder` parser,
  `rust/src/parser/src/tool/parameters.rs`) reads a null literal (`null` or `none` in any case, trimmed) as null for
  any parameter whose schema is not exactly `string`, and counts `"nullable": true` as admitting null. The detector
  that ships with the release keeps `None` as text for every schema, and SGLang's where the schema also admits a
  string. The engine follows vLLM, and only where the schema states null.
- **Fix.** For Qwen4 artifacts (`PromptCapabilities::qwen4_tool_arguments`: the release's compatibility template and
  protocol tokens, whatever renders the prompt) a declared parameter whose schema admits null -- `"nullable": true`,
  or null named as vLLM's Rust parser reads a schema (a null `const` or `enum` member, which take precedence over
  `type`; a null `type`; an `anyOf` / `oneOf` branch or a one-schema `allOf` naming null; `$ref` not followed) -- is
  null when its text is
  such a literal (`vllm_args::ArgumentReading::nullable_literals`), unless the schema lists that text as a string
  value (`enum: ["None", ...]`). Every value this turns into null, vLLM's Qwen4 parser returns as null for the same
  property schema. Everything
  else keeps the vLLM 0.31 reading: a parameter typed only `string` (a value `NONE` stays text), other types without
  null, undeclared parameters, values inside an object or array, calls written as a JSON body, calls the tool
  grammar wrote (`tool_choice` required / named, strict tools: their arguments are checked against the schema, which
  knows no `nullable`), and the text-only reading used when the server runs without the `<think>` reasoning parser.
  Other model families are unchanged. `SUROGATE_SERVE_TOOL_PARSE_TRACE` lines carry `nullable_literals`.
- **Note.** A client that sends the call back renders `null` where the model wrote `None` (the release's encoder
  writes a null argument as `null`), so the prefix cache misses from that call on, once.
- **Tests.** `sinfer_vllm_tool_arguments_test`: nullable string / integer / object, a type list, `anyOf` / `oneOf`
  branches, a null enum member, a null `const`, `null` and `None` in several cases and with ASCII and no-break-space
  padding, with and without the reading; string-only, `"nullable": false` and `"nullable": "true"`, integer,
  undeclared and schema-less parameters, an enum without null over a nullable type, an enum listing `"None"`, a
  `$ref`, `nullable` only inside a branch, a U+001C before `None`, other values of nullable parameters and nested
  values unchanged; the vLLM 0.31 parity corpus unchanged. `sinfer_vllm_qwen3_parser_test`: the reading reaches the
  parser's `<parameter=...>` values and leaves reasoning, content and a JSON-body call as they were.
  `sinfer_family_frontend_test`: the capability for a Qwen4-style release, also with the native renderer switched
  off, and not for another template.

## 163

**Opt-in debug dumps: the head's input, the QSA indexer's inputs and selections, DSpark draft ids (2026-12-08).**

- **What.** Three environment-gated dumps for measurement work, all off unless their variable is set:
  - `SUROGATE_SERVE_HIDDEN_DUMP=<path>`: after every eager prefill chunk, one record appended to the file with the
    normalized final hidden state of every prompt column (what the lm_head multiplies) and the chunk's token ids
    (`debug_dump::append_hidden_record`: int32 {magic, rows, columns, dtype}, int32 ids, column-major states; `dtype` =
    the engine's DType code, BF16 = 0, FP32 = 1). A mixed eager round writes one record holding the prompt columns of
    all its sequences in round order. Same conditions as `SUROGATE_SERVE_NLL_DUMP` (eager prefill:
    `SUROGATE_SERVE_PREFILL_GRAPH=0`, `SUROGATE_SERVE_NO_MIXED_GRAPH=1`).
  - `SUROGATE_SERVE_QSA_DUMP=<dir>` (same eager-prefill conditions): for every eager prompt segment of
    `SUROGATE_SERVE_QSA_DUMP_WIDTH` columns (default 2,048; a one-sequence chunk, or one sequence's segment of a mixed
    round), each full-attention layer with a QSA indexer appends its raw indexer keys, cache positions and rope
    positions (`L<ordinal>_p<first>_{keys,pos,rope}.bin`, packed; the ordinal counts full-attention layers only) and a
    line of shapes, ending with the files written, to `L<ordinal>_p<first>_meta.txt`. In a sparse round (keys past the
    indexer budget), segments whose first position is listed in `SUROGATE_SERVE_QSA_DUMP_FULL` (comma-separated) also
    append the indexer input, the normalized and roped indexer queries and the block mask (`_{h,q,mask}.bin`). Segments
    with the same layer and first position append to the same files, one meta line each. A segment is read back whole
    before any of its files is written, and skipped whole when a tensor has a layout the dump cannot read. Decode and
    verify rounds are never dumped. Nothing is written when the engine's maximum context is below the indexer budget
    (the indexer never runs there).
  - `SUROGATE_SERVE_DSPARK_DRAFT_DUMP=1` (Inkling-2 DSpark): every draft id of every eager proposal round, one
    `dspark-drafts: round=R b=B k=K ids=...` line per draft column of the round on stderr. A round run inside a
    graph capture prints one `CAPTURED` line at capture and nothing at its replays: turn decode graphs off to see
    every round. The round counter is the process's: several engines in one process interleave their lines.
- **Cost.** Each call site reads its variable once into a function-local static: unset, a dump is one branch. Set,
  it reads device memory back with a stream synchronisation, so it is for measurement only; nothing is read inside a
  CUDA graph capture. Writes hold one process-wide mutex (across all files of one QSA segment), so engines on
  threads of one process can share a path; engines in separate processes need separate paths. A failed write or an
  unsupported tensor layout warns once on stderr.
- **Tests.** `sinfer_debug_dump_test` (`core/debug_dump.h`): an empty variable counts as unset; the position list and
  width parsers; hidden records and dump files appended and read back field by field; meta lines; the draft line format;
  the capture check outside and inside a capture; contiguous and strided device read-backs and the packed read of Tensor
  views, including refused layouts (GPU; exit 77 without one). `sinfer_debug_dump_host_test` runs the host part alone.

## 164

**`--system-prompt-append PATH`: an operator text in every chat request's system prompt (2026-12-08).**

- **What.** Off by default. The file (a regular UTF-8 file of at most 64 KiB, without a byte order mark) is read
  once at startup; its text has leading and trailing ASCII whitespace removed and must not be blank. A chat request
  with a system or developer message gets `"\n\n" + text` appended to the first such message's content (a part list:
  its last text part, or a new one); a request with neither gets a system message holding the text, first.
- **Where.** `to_prompt_input` takes the text (empty = off) and `GenerationService` passes it in `prepare`,
  `count_prompt_tokens` and `tokenize`: every chat route (chat completions and their `/tokens` requests sent as
  messages, `/tokenize`, Responses, Messages and their token counts, parallel decoding's classification prompt) and
  every model. The turn that takes the text is translated from a changed copy of that turn only (or a new system turn
  goes first), so its parts are joined as a client's own change would be. A renderer that reads the chat-completions
  body (Qwen4's encoder, Inkling-2) gets the text in `PromptOptions::system_prompt_append` and makes the same change
  on the body's messages as it parses them (`inkling_render.h` `append_system_prompt`), so values stay exactly as
  json.loads reads them. In a part list the text goes into the last part these renderers read as text (a string, or a
  mapping typed "text", "input_text" or untyped with a string "text"). A first system or developer content of another
  type is refused (HTTP 400) instead of rendered without the text (Qwen4; Inkling-2 refuses it anyway). With a system
  turn inserted, `render_with_retention` adds `restored_turn_shift` to the `--thinking-retention` restored-turn
  indices. Neither the request (logs, routing, retention keys) nor its body is changed or copied. Token-id prompts,
  `/v1/completions` raw text and the decision routes' prompts are not changed.
- **Tests.** `sinfer_system_prompt_append_test` (no model or GPU): file loading and refusals (blank, not UTF-8, byte
  order mark also after leading whitespace, too large, missing, a directory); the helpers (target turn, changed
  copy, insertion rule, restored-turn shift); the prompt input with the text against the prompt input of a request
  the client changed itself, compared on every message field, under both text-part joining rules (empty last text
  part, a system turn without text, a later or mid-conversation system turn, tool calls and reasoning); a body passed
  as sent with the text beside it; the body-side change (string, part list, null and absent content, developer,
  multi-turn, mid-conversation system, string / "input_text" / untyped parts, refused content types, other values
  kept exactly, the Inkling-2 request parse); the option. The Qwen4 encoder's call is covered end to end: a served
  model's prompt with the option equals the prompt of the client-changed request, token for token, on every chat
  route.

**Sparse prompt attention over BF16 and packed FP4 K/V caches reads only the selected blocks (2026-12-10).**

- **Before.** A QSA prompt chunk computes, per 64-row query tile, the union of the blocks its rows selected
  (`qsa_tile_union`), but only the FP8 cache's kernels used the lists. Over a BF16 or FP4 cache the kernel staged and
  multiplied every key of the history and masked the rest, so a sparse chunk cost a dense one plus its selection.
- **Now.** Both caches launch the prompt kernel's `Gather` form when the lists are there. FP4 gathers on the raw pipeline
  only (`kRawFp4`): each selected key's packed row lands from its own page, back to back as a contiguous block's rows do,
  and the widening is unchanged. `SUROGATE_SERVE_PROMPT_ATTENTION_GATHER=0` keeps the earlier path. The attended keys
  are the same; they fall into other key blocks, so the running sums round differently.
- **Measured (DGX Spark).** One 2,048-column FP4 chunk, 512 blocks a row out of a 1,024-block pool per tile (synthetic):
  8.9 -> 3.4 ms at 8k, 62.5 -> 4.9 ms at 65k, 124 -> 5.7 ms at 131k. Surogate3.9-35B-A3B, fresh prompts, FP4
  cache, 262,144 context limit, GPU clock capped at 2,100 MHz, time to first token with the switch off and on:
  13k tokens 3.4 / 3.3 s, 62k 25.0 / 19.6 s, 84k 39.6 / 28.3 s, 114k 64.2 / 40.3 s. (The first version of this entry gave
  ratios from runs a temperature guard had paused; they were wrong.)
- **Tests.** `sinfer_gqa_attention_kv_fp4_test`: gathered FP4 gives gathered BF16's bits at every sparse prompt call of 16
  or more columns and at 8k-131k depth (`--bench`), within 1 BF16 step of the whole-history path (limit 4).
  `sinfer_gqa_attention_test` covers the BF16 cache's gathered form against its exact expected values.

**QSA targets above a 262,144 context limit prefill without CUDA graphs by default (2026-12-10).**

- **Why.** A captured prefill body takes the context limit as its number of visible keys, so a QSA layer scores blocks,
  writes masks and lists tiles for the whole limit on every chunk, at any prompt length. The eager body passes the keys
  it has.
- **Now.** `PrefillGraphFamily::enabled`: a target with the QSA indexer builds no prefill (or mixed) graphs when the
  context limit is above 262,144. Every other target and every smaller limit is unchanged.
  `SUROGATE_SERVE_PREFILL_GRAPH=0` / `1` overrides in either direction.
- **Measured (DGX Spark, Surogate3.9-35B-A3B, FP4 cache, MTP 2, GPU clock capped at 2,100 MHz), graphs / eager.** Limit
  1,048,576: 114k-token prompt 56.5 / 37.7 s to the first token, 4k 1.00 / 0.82 s, 60 tokens 89 / 82 ms, a 6,000-token
  turn at about 60k of context 2.8 / 1.8 s; 16 requests at once 347 / 346 tok/s and 8 parallel agents 91 / 88 s (two
  rounds each). Limit 262,144: within -7% and +3%, and -21% for that 6,000-token turn, so the default stays there; not
  measured on other GPUs.
- **Numerics.** The two bodies do not give the same bits (entry 27). On 36 short prompts (Surogate3.9) the first token's
  top-5 log-probs differ on 30, the top token on 1, and one log-prob by 6.8 nats, which is more than rounding alone
  suggests; which body is closer to a reference is not established. The eager body's bits do not depend on the limit.
- **Tests.** `sinfer_prefill_graph_reach_test` covers the rule and the override. On the engine, the default's first-token
  log-probs equal `SUROGATE_SERVE_PREFILL_GRAPH=0`'s at a 1,048,576 limit and `=1`'s at 262,144, 36/36 exact.
