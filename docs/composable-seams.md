# Composable seams and artifact contracts

A composition is valid only at its boundaries. Component names establish candidate
roles; the contracts below establish whether artifacts can actually move between
stages. Catalog entries are decision metadata, not bundled integrations.

## Layer boundaries

| Layer | Boundary question |
|---|---|
| Data | Are schema, provenance, rights, and document-level split explicit? |
| Tokenization | Do vocabulary, ordered token definitions, and special-token IDs match exactly? |
| Model | Does the checkpoint match every shape- or numerics-affecting configuration field? |
| Training | Are seed, optimizer, scheduler, RNG, and next unconsumed document recorded? |
| Adaptation | Is the exact compatible base checkpoint identified? |
| Preference | Is there a valid SFT parent and chosen/rejected supervision? |
| Evaluation | Are held-out data, prompts, settings, checkpoint, and environment recorded? |
| Artifacts | Are writes atomic and loads strict? |
| Serving | Are model, tokenizer, hardware, and output terms compatible with the deployment? |

## Data and template seam

Pretraining JSONL contains one object per line with a nonempty `text` string:

```json
{"text":"The sky is blue."}
```

Conversation JSONL contains ordered role/content turns:

```json
{"conversations":[{"role":"user","content":"What color is the sky?"},{"role":"assistant","content":"The sky is blue."}]}
```

Readers reject malformed JSON, unknown roles, empty content, and invalid turn order
with source path and line context. Splitting is document-level and stable under the
recorded validation fraction and SHA-256 partition rule; token-level random splits
are not permitted.

The reference's `toy-chat-v1` template is shared by training and evaluation. Padding,
prompt tokens, and non-assistant spans have label `-100`; only assistant response
tokens contribute to SFT loss. Truncation and special-token behavior are tested.

## Tokenizer and model seam

The original byte tokenizer defines 256 ordered byte tokens followed by `<unk>`,
`<pad>`, `<bos>`, and `<eos>`. Its fingerprint is SHA-256 over canonical UTF-8 JSON
containing the tokenizer schema, ordered byte definitions, and ordered special-token
strings and IDs. It is not interchangeable with another tokenizer merely because
both are byte-level.

The model configuration is canonical JSON of all shape- or numerics-affecting fields.
The reference model is a dense decoder with pre-normalization, RMSNorm, causal
scaled-dot-product attention, RoPE, SwiGLU, and tied input/output embeddings.
Generation is greedy; `max_new_tokens` excludes prompt tokens.

## Canonical encoding and digests

Digest-covered JSON is encoded with sorted keys, separators `(",", ":")`, UTF-8,
and no NaN. File SHA-256 covers exact bytes; object SHA-256 covers canonical JSON
bytes. A matching filename or shape is not a substitute for a matching digest.

## Checkpoint lineage

Checkpoint metadata requires:

- `schema_version`, `artifact_kind: checkpoint`, and `stage` (`pretrain` or `sft`);
- full `model_config`, `tokenizer_fingerprint`, and `template_version`;
- `parent_sha256`, null only for initial pretraining;
- logical dataset names mapped to exact input-file SHA-256 values;
- integer `seed` and UTC `created_at` timestamp.

Optional metadata is limited to `run_id`, `notes`, and `environment`. SFT rejects a
missing, null, or incompatible parent before optimization. Checkpoint writes use a
same-directory temporary file and atomic replacement; loads are strict.

A training checkpoint exists only at an optimizer-step boundary after gradient
synchronization. It includes model and optimizer tensors, scheduler state, global
step, epoch, next document cursor, zero microbatch cursor, accumulation count,
seeded data-order digest, and Python/PyTorch/CUDA RNG state when applicable. Resume
restores this state and continues at the next unconsumed document.

## Evaluation seam

Evaluation loads a compatible checkpoint strictly and reuses the recorded data
split and conversation template. Its report binds checkpoint SHA-256, data SHA-256,
tokenizer fingerprint, model configuration, seed, parameter count, held-out metrics,
fixed generations, elapsed time, environment, and optional peak memory.

The resulting flow is:

```text
validated JSONL → tokenizer/fingerprint → pretrain checkpoint
                → compatible SFT parent → assistant-masked SFT checkpoint
                → held-out evaluation + fixed greedy generations
```

No stage silently repairs a mismatch. Data, base-model, component, and generated
output licenses remain separate decisions.
