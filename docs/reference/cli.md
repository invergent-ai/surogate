# CLI reference

Surogate has a small CLI, with one subcommand per workflow.

## Synopsis

```bash
surogate <command> config.yaml [--hub_token <token>]
```

If the YAML config file is missing, the CLI prints help and exits with a non-zero status.

Not every command takes a config file. `grpo` and `grpo-colocate` take `--train`/`--infer`/`--orch`,
`vf-init` and `vf-eval` take an environment id, `merge`, `quantize` and `transplant-tokenizer` take flags,
and `debug` takes a subcommand before the config. `surogate --help` lists every command.
`serve` and `jackalope` are handled before the rest of the CLI starts, so they print no system
diagnostics and pass their own options straight through.

## Commands

### `sft`

Supervised fine-tuning. New to it? Start with [Quickstart: SFT](../getting-started/quickstart-sft.md).

```bash
surogate sft examples/sft/qwen3/qwen3-lora-bf16.yaml
```

Options:

- `--hub_token <token>`: optional, Hugging Face token for private model access

### `dpo`

Offline Direct Preference Optimization on `{prompt, chosen, rejected}` pairs. See [Quickstart: DPO](../getting-started/quickstart-dpo.md) and the [DPO settings](config.md#dpo-settings).

```bash
surogate dpo path/to/config.yaml
```

Options:

- `--hub_token <token>`: optional, Hugging Face token for private model access

### `grpo`

GRPO RL training with the inference server and the trainer on separate (disjoint) GPU sets. They
communicate over the filesystem. The [RL Training guide](../guides/rl-training.md#split-gpu-mode) explains the setup.

```bash
surogate grpo --train examples/grpo/train.yaml --infer examples/grpo/infer.yaml --orch examples/grpo/orch.yaml \
    --infer-gpus 0,1 --trainer-gpus 2,3
```

Options:

- `--train <path>`: required, trainer config YAML
- `--infer <path>`: required, inference server config YAML
- `--orch <path>`: required, orchestrator config YAML
- `--infer-gpus <ids>`: required, comma-separated GPU ids for the inference server. Count must equal `infer.dp * infer.tp`
- `--trainer-gpus <ids>`: required, comma-separated GPU ids for the trainer. Count must equal `train.gpus`, which
  therefore becomes optional in the YAML
- `--judge-infer <path>`: optional, inference config for a RULER judge server. With `--judge-gpus` and
  `ruler.enabled: true` in `orch.yaml`, a second server subprocess is spawned for the judge
- `--judge-gpus <ids>`: optional, GPU ids for the judge. Must be disjoint from `--infer-gpus` and `--trainer-gpus`

### `grpo-colocate`

Same three configs, but serving and training alternate on one GPU with a single
resident copy of the base weights, shared between them. See [Single-GPU GRPO](../guides/rl-colocate.md).

```bash
surogate grpo-colocate --train examples/grpo/train.yaml --infer examples/grpo/infer.yaml --orch examples/grpo/orch.yaml
```

Options: `--train`, `--infer`, `--orch` (all required). There are no GPU-assignment flags:
the components share the visible GPU.

### `grpo-infer`

Runs only the inference server. Use it for multi-node setups, or whenever you want each
component in its own process. This is `surogate serve` with the LoRA hot-load admin routes the trainer broadcasts into.

```bash
CUDA_VISIBLE_DEVICES=0 surogate grpo-infer infer.yaml
```

### `grpo-orch`

Runs only the orchestrator. It samples rollouts against the environments, scores them and
writes batches to the transport.

```bash
surogate grpo-orch orch.yaml
```

### `grpo-train`

Runs only the trainer. It consumes batches, applies GRPO updates and broadcasts weights.
It resumes from the latest checkpoint in `checkpoint_dir` automatically; see
[GRPO (RL) Settings](config.md#grpo-rl-settings).

```bash
CUDA_VISIBLE_DEVICES=1 surogate grpo-train train.yaml
```

### `pt`

Pretraining. See [Quickstart: Pretraining](../getting-started/quickstart-pretraining.md).

```bash
surogate pt examples/pt/qwen3.yaml
```

Options:

- `--hub_token <token>`: optional, Hugging Face token for private model access

### `vf-init`

Create a new RL environment project from a template. It writes `<path>/<env_id>/` (dashes become
underscores) with the environment module, a `pyproject.toml` and a README to fill in.
See [Developing Environments](../guides/rl-environments.md#developing-environments).

```bash
surogate vf-init my-env
```

Options:

- `<env>`: required, the environment id
- `--path`, `-p <dir>`: environments directory (default `./environments`)

### `vf-eval`

Evaluate a model on an RL environment with the environment's own rubric, without the orchestrator.
It calls an OpenAI- or Anthropic-compatible endpoint, so point it at a model you serve with
`surogate serve`, or at a hosted API. See
[Evaluating a RULER-trained model](../guides/rl-training.md#evaluating-a-ruler-trained-model).

```bash
surogate vf-eval my-env -m my-model -b http://localhost:8080/v1 -k OPENAI_API_KEY -n 20 -r 3
```

The first argument is required: an environment module name, or the path to a `.toml` file that
lists several evaluations.

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--model`, `-m <name>` | `openai/gpt-4.1-mini` | Model name sent to the endpoint |
| `--api-base-url`, `-b <url>` | from the endpoints registry, else `https://api.pinference.ai/api/v1` | Base URL of the inference API |
| `--api-key-var`, `-k <name>` | from the registry, else `PRIME_API_KEY` | Environment variable that holds the API key |
| `--api-client-type <type>` | unset | `openai_completions`, `openai_chat_completions`, `openai_chat_completions_token` or `anthropic_messages` |
| `--endpoints-path`, `-e <path>` | `./configs/endpoints.toml` | API endpoints registry (`.toml`, or `.py`) |
| `--header <"Name: Value">` | none | Extra HTTP header for the inference API. Repeatable |
| `--env-args`, `-a <json>` | `{}` | Arguments for the environment's `load_environment`, as a JSON object |
| `--extra-env-kwargs`, `-x <json>` | `{}` | Extra keyword arguments for the environment constructor, as a JSON object |
| `--env-dir-path`, `-p <dir>` | `./environments` | Environments directory, used for output and results lookups, not for import |
| `--env-path <dir>` | unset | Directory put on `sys.path` before importing the environment, for an environment that is checked out but not installed |
| `--num-examples`, `-n <int>` | the environment's `[tool.verifiers.eval]` value, else `5` | Examples to evaluate |
| `--rollouts-per-example`, `-r <int>` | the environment's `[tool.verifiers.eval]` value, else `3` | Rollouts per example |
| `--max-concurrent`, `-c <int>` | `32` | Concurrent requests |
| `--max-tokens`, `-t <int>` | model default | Tokens to generate |
| `--temperature`, `-T <float>` | unset | Sampling temperature |
| `--sampling-args`, `-S <json>` | unset | Sampling arguments as a JSON object; its keys override `--max-tokens` and `--temperature` |
| `--independent-scoring`, `-i` | off | Score each rollout on its own instead of by group |
| `--no-interleave-scoring`, `-N` | off | Score after generation instead of interleaving the two |
| `--state-columns`, `-C <list>` | none | Comma-separated state columns to save (e.g. `turn,timing`) |
| `--save-results`, `-s` | off | Save results to disk |
| `--resume`, `-R [path]` | off | Resume a previous run; without a path, the latest incomplete matching run |
| `--save-to-hf-hub`, `-H` | off | Push the results dataset to the Hugging Face Hub |
| `--hf-hub-dataset-name`, `-D <name>` | empty | Dataset name for `--save-to-hf-hub` |
| `--max-retries <int>` | `0` | Retries for transient infrastructure errors |
| `--heartbeat-url <url>` | unset | URL pinged for uptime monitoring |
| `--tui`, `-u` | off | Full-screen live display |
| `--debug`, `-d` | off | Plain logging and tqdm progress instead of the live display |
| `--verbose`, `-v` | off | Verbose output |

### `tokenize`

Tokenize datasets for training.

```bash
surogate tokenize <path/to/config.yaml>
```

Options:

- `--debug`: print tokens with labels to confirm masking/ignores
- `--hub_token <token>`: optional, Hugging Face token for private model access

### `distill-capture`

Capture teacher top-K logprobs for offline knowledge distillation. Writes a `.kd` sidecar next to each tokenized `train-*.bin` shard; a following `surogate sft` run with the same config trains against them. See the [Knowledge Distillation guide](../guides/distillation.md).

```bash
surogate distill-capture examples/distillation/qwen3-kd.yaml
```

Options:

- `--api-base <url>`: OpenAI-compatible base URL of a served teacher, e.g. `http://localhost:8000/v1` (overrides `distillation.teacher_api_base`). Requires a vLLM-compatible server started with `--max-logprobs >= distillation.top_k`
- `--device <device>`: device to run the local teacher model on (default `cuda:0`); ignored with a warning in API mode
- `--hub_token <token>`: optional, Hugging Face token for private model access

### `transplant-tokenizer`

Transplant a teacher's tokenizer onto a student model for cross-tokenizer distillation (wraps `mergekit-tokensurgeon` as an external subprocess; requires `pip install mergekit`). The output model uses the teacher's tokenizer, so the standard KD pipeline runs unchanged against it. See [Cross-tokenizer distillation](../guides/distillation.md#cross-tokenizer-distillation).

```bash
surogate transplant-tokenizer --student Qwen/Qwen3-8B --teacher deepseek-ai/DeepSeek-V3 \
    --output ./qwen3-8b-dsv3-vocab
```

Options:

- `--student <model>`: student model directory or HuggingFace ID (the model to be trained). Required unless `--restore` (where it is the KD-trained model to convert back)
- `--teacher <model>`: teacher model directory or HuggingFace ID (tokenizer donor). Required unless `--restore`
- `--output <dir>`: required, output directory for the transplanted model
- `--method <name>`: approximation method for new vocabulary rows (default `omp`, recommended)
- `--k <int>`: sparsity level / neighbor count for the approximation (default `64`)
- `--device <device>`: device for the approximation solve (e.g. `cuda`)
- `--trust-remote-code`: pass `--trust-remote-code` to `mergekit-tokensurgeon`
- `--restore <manifest>`: reverse mode, path to a `transplant_manifest.json`; transplants the distilled model (given via `--student`) back to the original student tokenizer

### `merge`

Merge a LoRA checkpoint into the base model, producing a ready-to-serve model directory.

```bash
surogate merge \
    --base-model Qwen/Qwen3.5-0.8B \
    --checkpoint-dir ./output_q35/step_00000002 \
    --output ./merged_q35
```

Options:

- `--base-model <path>`: required, path to base model directory or HuggingFace model ID
- `--checkpoint-dir <path>`: required, path to a LoRA checkpoint directory (e.g. `output/step_00000050`)
- `--output <path>`: required, output directory for the merged model

Every LoRA pair of the adapter must land on a tensor of the base model. Per-expert adapters merge into
checkpoints that store their routed experts fused per layer (`experts.gate_up_proj` / `experts.down_proj`,
as Qwen3.5/3.6-MoE and GPT-OSS ship them), and the adapter's `model.layers.*` / `mlp.shared_experts.*`
names are matched to the checkpoint's own (`model.language_model.layers.*`, `mlp.shared_expert.*`). If any
pair has no target, or does not fit the tensor it names, the merge exits non-zero and writes nothing:
the output is assembled next to `--output` and moved into place only when complete. Tensors no pair
targets keep their exact bytes. An adapter with a PEFT `rank_pattern` (from
[`lora_expert_rank`](../guides/moe.md#routed-experts-at-their-own-rank)) merges each pair at `lora_alpha` over
its own rank; an adapter with an `alpha_pattern` is refused.

### `quantize`

Quantize a checkpoint into a GGUF the engine can serve. A downloaded GGUF model needs
nothing; this command is for a model you trained here, which has no GGUF yet. Run it after `merge`. [Serving models](../inference/serving-models.md) shows how to serve the result.

```bash
surogate quantize \
    --model ./merged_q35 \
    --output ./merged_q35-Q4_K_M.gguf \
    --type q4_k_m
```

The quantisation arithmetic is llama.cpp's, in two passes: the checkpoint becomes a BF16 GGUF,
which is then quantised to the requested type. The intermediate is deleted unless you keep it. It
takes two bytes per parameter, so the command first checks there is room beside `--output`.

Options:

- `--model <path>`: required, a Hugging Face checkpoint directory or an unquantised `.gguf`
- `--output <path>`: required, output `.gguf` path
- `--type <name>`: quantization type, default `q4_k_m`
- `--threads <int>`: quantizer threads, default the CPU count
- `--imatrix <file>`: importance matrix passed to the quantizer; the IQ types require one
- `--keep-intermediate`: keep the BF16 GGUF the first pass writes
- `--llama-cpp <dir>`: llama.cpp checkout to drive (default `$SUROGATE_LLAMA_CPP`, else vendored)
- `--build`: build the quantizer if it is missing, instead of failing with the command to run

### `debug`

Introspection and diagnostics for the DSL model definitions. Each subcommand takes a training
config (the same YAML as `surogate sft`), runs one check, and writes a JSONL file plus a
`.header.json` sidecar. Use it when a new model or checkpoint loads wrong or trains wrong. Records are
one per line and tagged, so `grep` works on them.

```bash
surogate debug <subcommand> config.yaml [options]
surogate debug weights examples/sft/qwen3/qwen3-lora-bf16.yaml
surogate debug diff examples/sft/qwen3/qwen3-lora-bf16.yaml --packed
```

Subcommands:

| Subcommand | What it does |
|---|---|
| `weights` | Static audit: the checkpoint's safetensors keys against the parameters the DSL model expects. No forward pass |
| `registry` | Static audit: tensor names in the IR that have no DSL declaration |
| `activations` | Per-layer forward activation statistics from one step |
| `gradients` | Per-parameter and per-intermediate backward gradient statistics |
| `diff` | Layer-by-layer numerical diff against the Hugging Face transformers implementation |
| `tensor-layout` | Per-tensor layout and region assignment across the forward and backward graphs |
| `tensor-arena` | Arena sizes, per-graph coverage and per-region tensor counts |
| `tensor-aliasing` | Overlapping byte ranges (static) or op input/output aliasing events at runtime |
| `tensor-resolve` | Provenance of one tensor: region, offset, phase path, first write and last use |

Options every subcommand takes:

- `--output <path>`: output JSONL path (default `./debug/debug_<sub>_<model>_<ts>.jsonl`)
- `--hub_token <token>`: optional, Hugging Face token for private model access

Subcommand options:

- `gradients --steps <int>`: forward, backward and optimizer cycles to run, capturing gradients at each (default `1`). Use more than one to see degradation after N steps
- `diff --reference <path>`: Hugging Face reference model (default the config's `model`)
- `diff --max-tokens <int>`: length of the synthetic input sequence (default `64`)
- `diff --seed <int>`: seed for the synthetic tokens (default `0`)
- `diff --rtol <float>` / `--atol <float>`: tolerances for flagging a divergence (default `1e-2` / `1e-3`)
- `diff --ref-device-map <map>`: placement of the reference model. Default `cuda:0` when its BF16 weights fit, otherwise `auto` (sharded across visible GPUs). Other values go to `from_pretrained` as is
- `diff --packed`: pack two documents into every row and compare each against its own reference, to catch state or attention leaking across a document boundary. Not for models with Mamba2 layers (Nemotron-H): the trainer refuses such a row there
- `diff --pack-split <int>`: with `--packed`, tokens in the first document (default half of `--max-tokens`)
- `tensor-aliasing --mode static|runtime`: `static` (default) scans the compiled graphs; `runtime` runs one step with op I/O aliasing checks on
- `tensor-resolve --name <name>` or `--tid <int>`: the tensor to resolve (e.g. `blocks[3].ln1`)
- `tensor-resolve --graph forward|backward`: limit the lookup to one graph (default both)

### `jackalope`

Launch jackalope, a terminal dashboard for training runs. It tails the JSON-lines metrics feed a
run writes with `report_to: [surogate]` (see [`surogate_metrics_path`](config.md#logging--reporting)),
and can start SFT, GRPO and RULER runs on local GPUs, on a remote machine over SSH, on Modal or
on dstack. The dashboard needs no GPU, so you can run it on a laptop and drive training elsewhere.

```bash
surogate jackalope                     # latest feed
surogate jackalope /path/to/metrics.jsonl --from-start
surogate jackalope --update            # fetch the newest dashboard build
```

jackalope is a separate binary. `surogate jackalope` looks for it in `SUROGATE_JACKALOPE_BIN`, beside the
`surogate` executable, in `$XDG_DATA_HOME/surogate/` (default `~/.local/share/surogate/`) and on `PATH`.
If none is found, it downloads the build for your OS from the `jackalope-latest` GitHub release
(Linux, macOS and Windows; x64 and arm64), unless `SUROGATE_NO_DOWNLOAD` is set.
`SUROGATE_JACKALOPE_VERSION=<tag>` pins another release. Every other argument is passed to the dashboard.

Options:

- `[path]`: metrics feed to read. Default `$SUROGATE_METRICS_PATH`, else the most recently written of `/tmp/surogate_metrics.jsonl` and the run feeds under `~/.surogate-watch/runs/`
- `--from-start`: replay the feed from the beginning
- `--surogate-bin <path>`: `surogate` executable the Launch tab runs (default `surogate`)
- `--repo-root <dir>`: surogate repository root, where the Launch tab finds example configs (default the current directory)
- `--graphics auto|braille|image|sixel`: chart renderer (default `auto`: braille, or inline images on Kitty and iTerm2). `--braille` and `--sixel` force one
- `--no-sync`: turn off synchronized terminal output
- `--update` (also `update`, `upgrade`): download the newest build and exit

Keys: `q` quit, arrows move, Enter selects, `p` pauses, `x` stops a run, `c` compares runs.

### `serve`

Serve a model over OpenAI- and Anthropic-compatible HTTP with the native engine, run a one-shot
generation, or serve embeddings, speech-to-text or text-to-speech. Every option is on the
[Inference CLI](../inference/cli.md) page.

```bash
surogate serve Qwen/Qwen3.6-27B --port 8080
```

## Notes

- The top-level CLI prints system diagnostics at startup (GPU, CUDA, etc.).

---

## See also

- [Config reference](config.md): every option the YAML configs above accept
- [Python API](python-api.md): drive the trainer from Python instead
- [Back to docs index](../index.md)
