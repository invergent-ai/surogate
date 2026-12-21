# Fine-tuning NemoChonk-Nano

This guide trains a LoRA adapter on NemoChonk-Nano-95B-A7B-Preview-NVFP4A16 with RTX 5090-class GPUs (32 GB, sm120), and serves the adapter with `surogate-engine`.

The release keeps its routed experts in NVFP4 and every other weight in BF16. Training leaves those weights frozen and adapts every projection that LoRA can reach:

| Part of the model | Adapted modules (the release's names) |
|---|---|
| GDP mixer (32 blocks) | `attention.wqkv` (one adapter over the q / k / v rows), `attention.wo_gate`, `attention.w_decay`, `attention.w_beta`, `attention.wo` |
| MQA mixer (8 blocks) | `attention.wq`, `attention.wk`, `attention.wv`, `attention.wo` |
| Dense FFN | `ffn.ffn.w1`, `ffn.ffn.w2` |
| MoE FFN | `routed_expert_down_proj`, `routed_expert_up_proj` (the latent projections), `shared_experts.w1`, `shared_experts.w2`, and every routed expert's `experts.<e>.w1` / `experts.<e>.w2` |

These parts stay frozen: the router, the DSA indexer, the norms and wide-residual mixing vectors, the embedding, the LM head and the MTP head. The indexer still runs in training, because the MQA layers attend to the positions it selects (see **Sequence length** below).

## Prepare the release

The release ships in Mistral's layout (`params.json`, `consolidated-*.safetensors`, `tekken.json`), which has no Hugging Face config. Write a training view once. The view is a small directory with a `config.json`, a tokenizer and symlinks to the release's shards:

```bash
python scripts/nemochonk_training_view.py --release /path/to/NemoChonk-Nano --out /path/to/nemochonk-view
```

The script checks that every tensor the trainer maps is in the shards, with the expected shape and dtype. `--layers N` writes a view of the first N blocks, for quick tests.

## Train

[`examples/sft/nemochonk/nemochonk-nano-lora-dpp.yaml`](../../examples/sft/nemochonk/nemochonk-nano-lora-dpp.yaml) trains on six 32 GB cards with [dispatch pipeline parallelism](dispatch-pp.md). Each card keeps its own blocks resident, experts included. Set these variables before you run it:

```bash
export SUROGATE_DISPATCH_STAGE_PLAN=8,6,6,7,6,7      # at most 5 MoE blocks per card
export SUROGATE_DISPATCH_STAGE_RESIDENCY=1           # each card holds only its own blocks
export SUROGATE_DISPATCH_PREFETCH_BLOCKS=2
export SUROGATE_QLORA_DEQUANT_SLOTS=1                # one dequantized expert stack at a time
surogate sft examples/sft/nemochonk/nemochonk-nano-lora-dpp.yaml
```

What fits on 32 GB cards:

- **Expert adapter rank.** At rank 16, every routed expert's adapter adds about 80 M parameters per MoE block. On six cards, set `lora_expert_rank: 4` (measured: 28.4 to 28.8 GB per card at 1,024 tokens per row) or 8. The other modules keep `lora_rank`. Rank 16 on the experts needs eight cards, with at most 4 MoE blocks on each.
- **Sequence length.** The MQA layers attend as the served model does. Once a query sees more than 2,048 positions, it attends only to the 2,048 that its frozen DSA indexer selects. The trainer computes that selection with the serving engine's indexer kernels, and the attention forward and backward run over the selected positions only. Rows of up to 2,048 tokens run the dense kernels unchanged, because the selection is then every position. For longer rows, set `sequence_len` to cover them and split each row into windows of 1,024 tokens with `sequence_chunks` (see [Long sequences](dispatch-pp.md#long-sequences-chunked-up-to-131k)). The indexer keys of earlier windows are carried with the other chunk state. See [NemoChonk-Nano: DSA sparse attention as served](dispatch-pp.md#nemochonk-nano-dsa-sparse-attention-as-served).

  Long rows are checked against the serving engine, with the base model. On two texts, 30,000 tokens of documentation and 5,000 tokens of prose, the trainer's and the engine's log-probs differ by 0.07 on average past position 2,048 (0.06 and 0.19 per text) and by 0.15 at or below it (0.18 and 0.13). The mean signed difference past position 2,048 is -0.003. When only one side runs the sparse attention, the average past position 2,048 rises to 0.09 to 0.10. Rows longer than 30,000 tokens have not been compared. Avoid rows that repeat one long passage: on a 14,000-token row that repeats a passage of about 4,600 tokens, trainer and engine differ by 0.7 past position 2,048, with sparse or with dense attention on both sides.
- **Router losses.** Set `router_aux_loss_coef: 0` and `router_z_loss_coef: 0`. The router is frozen.
- **Data.** Use chat data (`type: conversation`, see [Datasets](datasets.md#conversation)). The release has no chat
  template. Its prompt is mistral_common's token-level encoding, which the serving engine ports. The trainer renders
  conversations with that same renderer, so a trained turn is token for token what the engine serves. The prompt has
  `<s>`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]` with the row's reasoning effort (its `reasoning_effort` column: `low`, `high` or `max`; `high`, the served default, without one) and
  `[INST]`. The trained turn has `[THINK]`…`[/THINK]` from `reasoning_content`, the answer or
  `[TOOL_CALLS]name[ARGS]{…}`, and `</s>`. `loss_scale` selects the trained tokens as for other models:
  `thinking_only` and `final_only` split a turn at `[/THINK]`, and train nothing on a turn without a thought. A
  conversation with two assistant messages in a row is dropped, because the renderer merges them.
- **Packing.** `sample_packing: true` packs several conversations into a row. Each stage keeps them apart (see [Packed documents](dispatch-pp.md#packed-documents)): a conversation in a packed row trains as it would alone. Packing at tokenization splits a conversation that does not fit the rest of a row, so pack conversations that are short against `sequence_len`. Rows split with `sequence_chunks` must hold one conversation each, and a conversation past 2,048 tokens in a packed row trains dense attention.

## Serve the adapter

The trainer exports the adapter under the release's module names (`layers.<n>.attention.wqkv`, `layers.<n>.experts.<e>.w1`, and so on). `adapter_config.json` gives the experts their own rank through `rank_pattern`. The engine loads it as it is:

```bash
surogate-engine nemochonk-nano.sinfer --devices 0,1,2,3 --enable-lora \
  --lora-modules my-adapter=/path/to/adapter --max-lora-rank 16
```

See [NemoChonk-Nano in NVFP4](../inference/serving-models.md#nemochonk-nano-in-nvfp4) for serving the base model.

## How it was checked

- **Forward.** Per-token log-probs agree with an independent PyTorch reference of the engine's arithmetic, read straight from the release: 0.013 nats mean absolute difference over the first 5 blocks, and 0.067 over the whole model. On the whole model, the reference itself moves by 0.062 when only its expert outputs are rounded to BF16.
- **Backward.** On a reduced random model (32 experts, top 10), the LoRA gradients of every target group agree with autograd through that reference. The cosine is 0.992 to 0.999, and the norm ratio is the same for every tensor.
