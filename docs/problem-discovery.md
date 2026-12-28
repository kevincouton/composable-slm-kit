# Problem discovery and decision guidance

The smallest valid solution is often an existing model, not a training run. Use the
questions in this order before selecting components.

## 1. Is training necessary?

Adopt an existing SLM when a suitable model already meets held-out task, latency,
memory, safety, and license requirements. Prompting or retrieval can also remove the
need for adaptation. Do not train merely to obtain a project artifact.

Train only for a measured gap that training can address: learning mechanics,
conversation behavior, domain adaptation, preference alignment, representation learning,
or a specifically provisioned distillation objective. Record the baseline and acceptance
criteria first.

## 2. Which stage is actually required?

| Situation | Smallest candidate | Required evidence |
|---|---|---|
| No base, original toy corpus, learning goal | `scratch-toy-dialog` | Tokenizer-to-chat mechanics and artifact lineage |
| Compatible base plus conversations | `sft-existing-slm` | Held-out comparison with the base |
| Compatible base plus domain data | `domain-lora` | Domain gain and relevant regression checks |
| SFT checkpoint plus chosen/rejected pairs | `preference-dpo` | Preference and task evaluation against the SFT parent |
| Teacher logits aligned to student tokens | `logit-distillation` | Token alignment and student comparison with its start |
| Text spans/views plus a representation-learning goal | `jepa-encoder` | Embedding variance/collapse diagnostics and downstream linear-probe or retrieval evaluation |

Only the scratch workflow is implemented. The remaining recipes are planned decision
blueprints; recommending one does not make an implementation available.

Preference optimization requires a completed SFT parent and preference pairs. DPO is
offline preference optimization, not reinforcement learning. Logit distillation
requires teacher logits for the exact student inputs and an explicit tokenizer
compatibility mapping. Teacher-generated text alone describes sequence-level
distillation. Reasoning-formatted SFT remains SFT, not reinforcement learning.

The planned `jepa-encoder` recipe predicts target embeddings from context to learn latent
representations. It is not an autoregressive text generator and does not replace the
native `scratch-toy-dialog` flagship. A later generation goal needs a decoder or separate
generative objective. Judge any experiment by collapse diagnostics and held-out downstream
utility, not latent loss alone; parameter/compute budgets remain unmeasured design targets.

## 3. What are the binding constraints?

- **Data:** schema, rights, provenance, quality, deduplication, and a document-level
  held-out split. More records do not repair unclear rights or poor supervision.
- **Base and tokenizer:** exact checkpoint identity, architecture, vocabulary,
  special tokens, and conversation-template compatibility.
- **Compute:** memory for weights, activations, optimizer state, and any reference
  model. LoRA reduces trainable state but not base-model activation requirements.
- **Evaluation:** fixed task data, decoding settings, parent comparison, and relevant
  safety/regression checks. A generic benchmark cannot replace task acceptance tests.
- **Operations:** artifact storage, rollback, reproducibility, serving constraints,
  and responsibility for generated outputs.

The `compute` diagnostic input is captured as a constraint but does not currently
alter recommendations. It does not assert a performance or hardware guarantee.
Consult each blueprint's hardware assumptions.

## 4. What is the smallest valid composition?

Choose only the layers required by the selected blueprint. The
[component catalog](../catalog/components.json) records candidates and limitations;
it is not a claim that every listed package is installed or integrated. The scratch
reference uses its own original tokenizer and model rather than copying catalog
packages into a stack.

Use the [seam contracts](composable-seams.md) to establish compatibility before
training. If those contracts cannot be satisfied, stop and change the composition.
If adoption or a smaller intervention meets the requirement, use that instead.

## CLI examples

From the repository root:

```sh
python cli/slmcompose.py diagnose --objective chat --base-model yes --data conversations --compute gpu
python cli/slmcompose.py diagnose --objective preference --base-model sft --data preferences --compute cpu
python cli/slmcompose.py diagnose --objective distill --base-model yes --data teacher-logits --compute gpu --tokenizer-compatible yes
```

These commands return decisions and current implementation status. They do not
install packages, fetch weights, or start training.
