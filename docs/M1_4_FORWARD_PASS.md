# M1.4 — Forward pass and tensor dimensions

## Owner Learning Summary

A forward pass takes a sequence of token IDs and computes scores for possible next tokens. The embedding layer looks up each ID and gives it a vector of 768 numbers. Each Transformer block updates those vectors. Attention lets a position draw on the sequence so far. The feed-forward layer processes each position's vector, and residual connections carry information across both updates.

After eight blocks, the output layer turns each position's vector into 6,400 **logits**, one raw score per vocabulary entry. Softmax can turn the scores at one position into probabilities. Here the model starts from random weights, so the ranking shows how to read the output. It carries no evidence of language knowledge.

One sentence with 10 tokens has input shape `[1,10]`. The embedding and blocks use `[1,10,768]`. The output has shape `[1,10,6400]`.

A forward pass uses the current weights. Training would also need a learning objective, gradients, and an update step. This run used evaluation and inference modes and verified that all parameters stayed the same.

### Review questions

1. What does an embedding lookup return for one token ID?
2. Why does the output have 6,400 scores at each position?
3. What additional steps would be needed to learn from a forward pass?

### Answers

1. It selects a row of the embedding matrix, giving a vector of 768 numbers.
2. The output projection assigns one score to every token in the 6,400-entry vocabulary.
3. A training step needs a loss that measures prediction error, backward computation to get gradients, and an optimizer update that uses those gradients.

## Technical record

**Date** 5 December 2026 (Singapore)  
**Provenance** Upstream `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`. Accepted M1.3 `bf91206d9216d2bd46bf75064e104eda0f0139ba`. The owner accepted M1.3, completed its learning review, and authorized M1.4.

### First native forward

The Lab used the M1.3 constructor with seed 42 and the original dense configuration. The M1.2 helper loaded the bundled tokenizer locally with offline flags, `local_files_only=True` and `trust_remote_code=False`. The model used randomly initialized weights, CPU FP32, `.eval()`, and `torch.inference_mode()`. The native call supplied `input_ids` and `use_cache=False`, leaving `labels` and `attention_mask` at their default `None` values and `logits_to_keep` at its default 0 for all positions.

| Field | Observed result |
| --- | --- |
| Input text | `Rain taps the glass.` |
| Token IDs | `[85,740,297,1175,118,309,492,111,1388,49]`, matching M1.2 |
| Input tensor | `[1,10]`, CPU `torch.int64`. The outer dimension holds the batch. |
| Output type | `MoeCausalLMOutputWithPast`, the upstream output container also used by the dense configuration |
| `logits` | `[1,10,6400]`, CPU `torch.float32`, all finite, no gradient tracking |
| `hidden_states` | Final normalized tensor `[1,10,768]`, all finite |
| `loss`, `aux_loss` | `None`, scalar `0.0` for the dense path |
| `past_key_values` | Eight `None` entries, one per block. The structure is returned with caching off. |
| First traced call | 0.05655 s, one PyTorch intra-op thread. Wall time includes shape callbacks and excludes imports, construction, tokenization, and hook registration. |

### Runtime-measured dimensions

The hooks recorded output shape metadata and kept no intermediate tensor references. All handles were removed on exit, including on errors. The per-block rows held for all eight blocks in the ten-token run.

| Hook output | Observed shape | Meaning of last dimension |
| --- | --- | --- |
| Token embedding | `[1,10,768]` | Model hidden width |
| Query projection | `[1,10,768]` | 8 query heads × 96 |
| Key projection | `[1,10,384]` | 4 key heads × 96 |
| Value projection | `[1,10,384]` | 4 value heads × 96 |
| Query RMSNorm | `[1,10,8,96]` | Features per query head |
| Key RMSNorm | `[1,10,4,96]` | Features per key head |
| Attention output projection | `[1,10,768]` | Return to the model hidden width |
| Feed-forward gate projection | `[1,10,2432]` | Intermediate width |
| Feed-forward up projection | `[1,10,2432]` | Intermediate width |
| Feed-forward down projection | `[1,10,768]` | Return to the model hidden width |
| Every Transformer block output | `[1,10,768]` | Representation passed to the next stage |
| Final RMSNorm | `[1,10,768]` | Final hidden width |
| Vocabulary projection | `[1,10,6400]` | One score per vocabulary entry |

### Internal dimensions derived from source

The implementation applies input RMSNorm before attention. The flat projections reshape to query `[B,T,8,96]` and key/value `[B,T,4,96]`. The query and key norm outputs above directly show two of those shapes. The value reshape is derived from `view`. With no prior cache, the model slices its cosine and sine tables from position zero. Each slice is `[T,96]` and broadcasts as `[T,1,96]` across the batch and head axes during RoPE. RoPE rotates query and key coordinates without changing their shapes. The value path skips RoPE.

`repeat_kv` expands each of four key/value heads to serve two query heads. Transposing yields query, keys, and values of shape `[B,8,T,96]` for the attention computation. The result transposes and reshapes to `[B,T,768]` before the output projection. These repeat, rotation, transpose, and attention-kernel tensors are source deductions. For the inputs here, the source selects the SDPA call at lengths above one and the explicit attention path at length one. The experiments did not identify the dispatched SDPA kernel or test causal-mask correctness.

After the attention residual add, the second RMSNorm feeds the gate and up projections. SiLU gates the elementwise product at width 2,432, then the down projection restores width 768 for the second residual add. The final RMSNorm and tied vocabulary projection apply over the last dimension for every batch row and token position. `B` counts independent sequences, `T` counts positions per sequence, and the hidden and vocabulary widths stay fixed across all cases.

### Final-position scores from random weights

The final position is index 9, which holds the period. `logits[0,-1]` gives a vector of 6,400 raw scores for the next token after that period. Softmax was applied separately over the vocabulary axis. All 6,400 probabilities were finite and summed to 1.00000012, within the test tolerance of `1e-6` from one.

| Rank | Vocabulary ID | Token representation | Logit | Probability |
| ---: | ---: | --- | ---: | ---: |
| 1 | 3314 | `Ġwrite` | 2.08348274 | 0.0010703378 |
| 2 | 2321 | `ÑĤ` | 2.02121663 | 0.0010057245 |
| 3 | 3250 | `Ġhappy` | 1.90949345 | 0.0008994112 |
| 4 | 6134 | `çļĦçĬ¶` | 1.82231236 | 0.0008243204 |
| 5 | 2961 | `Ġbook` | 1.77932048 | 0.0007896322 |

The token column shows the tokenizer's internal representation, which can include byte-level symbols or leading-space markers. These are untrained model scores. The inspector selected no continuation and ran no autoregressive loop.

### Controlled input sizes

The experiments used sequential valid IDs starting at 10, reshaped into each requested input. They supplied no padding or labels. Both logits and final hidden representations were finite in all four cases.

| Input IDs | Final hidden | Full logits | Finite |
| --- | --- | --- | --- |
| `[1,1]` | `[1,1,768]` | `[1,1,6400]` | Yes |
| `[1,4]` | `[1,4,768]` | `[1,4,6400]` | Yes |
| `[1,10]` | `[1,10,768]` | `[1,10,6400]` | Yes |
| `[2,4]` | `[2,4,768]` | `[2,4,6400]` | Yes |

### Local repeatability and parameter integrity

The traced pass and its repeat were exactly equal across the full logits tensor, with maximum absolute difference `0.0`. The tests also compared two unhooked calls and checked exact equality of logits and final hidden states. These checks apply to this fixed seed, CPU environment, and evaluation setup.

The inspector computed a SHA-256 digest from the entire raw contents of every uniquely named parameter before the first pass and after all forwards. All **90 tensor digests** matched, covering **63,912,192 elements** with the tied matrix counted once. Zero parameters had a gradient. No checkpoint was written.

### Reproduction and validation

Run from the repository root in PowerShell using the accepted CPython 3.10.22 environment with PyTorch 2.12.1+cpu and Transformers 4.57.6:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& .\lab\env\windows-cpu\.venv\Scripts\python.exe -X utf8 -B -m lab.inspect_forward
& .\lab\env\windows-cpu\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests/lab -p 'test_*.py' -v
```

The inspector printed JSON to stdout and exited successfully. **26 tests passed in 50.092 s** (7 forward, 8 model-structure, 11 tokenizer).

Scoped Git diffs compared `model/`, `trainer/` and `dataset/` with the upstream pin, and the environment directory and existing tests with accepted M1.3. The tokenizer matched its pinned blobs after normalizing CRLF for comparison. The dependency lock retained its SHA-256 `3a7aee1241806dd58931e999a44776422df71d0d81630ca8c36a2002f1b3f1f7`. The index contains no staged changes and the artifact check found no tracked datasets, weights, checkpoints, or runtime caches.

**Files inspected**  
`AGENTS.md`, `docs/PROJECT_PLAN.md`, `docs/M0_AUDIT.md`, `docs/M1_1_ENVIRONMENT.md`, `docs/M1_2_TOKENIZER.md`, `docs/M1_3_MODEL_STRUCTURE.md`, `docs/README.md`, the architecture section of `README_en.md`, `model/model_minimind.py`, `lab/inspect_model.py`, and `lab/inspect_tokenizer.py`. The tokenizer assets and environment configuration and lock were checked for integrity. The existing `tests/lab/test_tokenizer.py` and `tests/lab/test_model_structure.py` ran as regressions.

**Files changed and Git status**  
Added `lab/inspect_forward.py`, `tests/lab/test_forward.py`, and this handover. Updated `docs/PROJECT_PLAN.md` and `docs/README.md`. The checkout began clean on `master` at accepted M1.3 and ends at the same HEAD with two modified and three new untracked files. Nothing was staged, committed, or pushed.

**Limits and next decision**  
The evidence covers short CPU forwards with dense random weights, including the tensor dimensions, finite values, and local repeatability. Causal-mask correctness, loss, SFT masking, gradients from backward, optimizer steps, generation, and checkpoint behavior remain outside this stage. The owner learning review and explicit approval are the next gates for M1.5.
