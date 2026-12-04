# M1.3 — Model instantiation and parameter verification

**Date** 4 December 2026 (Singapore)  
**Outcome** The native dense MiniMind model constructed on CPU with **63,912,192 unique parameters, all trainable**. This matches the M0 source calculation. The tokenizer learning review was accepted before this stage.

## 1. What was constructed

An architecture specifies the layers, their dimensions, and how data moves through them. Instantiation builds those layers and allocates concrete tensors. The weights are the numerical values in the tensors. Here the matrices begin with random values, and some parameters, such as normalization gains, start with constants.

- **Parameters** are stored model tensors that an optimizer can learn when they require gradients.
- **Buffers** are tensors attached to the model for use during computation. MiniMind stores precomputed rotary position values as two buffers and explicitly excludes them from the state dictionary.
- **Activations** are intermediate results created when an input travels through the model. Their shapes depend on batch and sequence dimensions. This milestone observed parameter and buffer shapes. The activation shapes below are source deductions.

The inspector used the accepted CPython 3.10.22 Windows environment with PyTorch 2.12.1+cpu and Transformers 4.57.6. It set offline flags before importing the model, seeded only PyTorch's CPU generator, selected the CPU device during construction, and called `MiniMindForCausalLM(MiniMindConfig(...))` directly. This construction has no weight-loading or asset-fetching step and needs no tokenizer instance. The M1.2 regression tests separately loaded only the bundled tokenizer.

| Item | Observed configuration | Origin |
| --- | --- | --- |
| Width, depth, dense path | 768, 8, `use_moe=False` | Both trainers pass width, depth, and a Boolean derived from CLI `--use_moe`. The inspector passed their default values explicitly. |
| Vocabulary and message IDs | 6,400, BOS 1, EOS 2 | Config defaults |
| Query heads, KV heads, head width | 8, 4, 96 | Head counts are defaults. Head width is `768 // 8`. |
| Dense FFN width and activation | 2,432, SiLU | Width is `ceil(768 × π / 64) × 64`. Activation defaults to `silu`. |
| Norm, dropout, attention option | RMSNorm epsilon `1e-6`, dropout 0, `flash_attn=True` | Config defaults. The attention flag allows the SDPA code path under its runtime conditions. Kernel selection was untested. |
| Rotary position settings | 32,768 positions, base `1e6`, `inference_rope_scaling=False`, `rope_scaling=None` | Config defaults |
| Output weight tying | `tie_word_embeddings=True` | Config default and explicit alias in the model constructor |

The trainer code calls its shared seed helper with CLI seed 42 plus the distributed rank where applicable. Its `init_model` creates the same native class, loads a local tokenizer first, optionally applies a state dict, and moves the model to the target device. Pretraining defaults to `--from_weight none --from_resume 0`. Full SFT defaults to `--from_weight pretrain --from_resume 0`, which normally applies the pretraining stage weights. Neither trainer entry point was executed. All eight instantiated blocks contained the dense `FeedForward`, and the module tree contained zero `MOEFeedForward` modules.

## 2. How the source connects the layers

| Implemented class or helper | Responsibility |
| --- | --- |
| `MiniMindConfig` | Carries the sizes and switches that drive layer construction. |
| `MiniMindForCausalLM` | Owns the decoder and vocabulary projection, explicitly aliases the embedding and output weights, and defines the language-model and generation entry points. |
| `MiniMindModel` | Owns the token embedding, dropout, eight decoder blocks, final RMSNorm, and shared positional buffers. It selects the position-table slice for the current sequence. |
| `MiniMindBlock` | Runs pre-normalized attention with a residual add, then pre-normalized feed-forward with another residual add. |
| `RMSNorm` | Scales by the inverse root mean square over the last dimension and applies a learned gain. The source computes normalization in FP32 and casts the result back to the input dtype. |
| `Attention`, `repeat_kv` | Project Q, K and V, reshape into heads, normalize Q and K, apply rotary positions, align KV heads with query heads, and implement causal attention followed by the output projection. Four KV heads serve eight query heads, so each KV head is repeated twice. |
| `precompute_freqs_cis`, `apply_rotary_pos_emb` | Build cosine and sine tables at construction and use their selected rows to rotate query and key head coordinates during attention. Values are not rotated. |
| `FeedForward`, `MOEFeedForward` | The dense implementation computes `down(SiLU(gate(x)) × up(x))` with elementwise multiplication, a SwiGLU-style layer. The optional MoE class would route tokens to experts when enabled. |

The source path is **token IDs → embedding and dropout → eight decoder blocks → final RMSNorm → vocabulary projection**. Within each block, the original representation (x) is added back to the attention result, giving `a = x + attention(RMSNorm(x))`. The block returns `a + feed_forward(RMSNorm(a))`. Those additions let information pass along the skip path and require the result of each branch to have the same width as its input. Causal attention is configured so each position can use its own and earlier positions.

For batch size `B` and joint sequence length `T` in a source-derived no-cache example, token IDs have shape `[B,T]`, hidden activations `[B,T,768]`, queries before head transposition `[B,T,8,96]`, and keys and values before replication `[B,T,4,96]`. The gated FFN intermediate is `[B,T,2432]`. Projecting every position gives logits `[B,T,6400]`. These are activation dimensions derived from the implementation. The constructor did not compute them.

## 3. Observed tensors and counts

PyTorch linear weights list the output dimension first and input dimension second. The embedding instead lists vocabulary rows and features. A norm vector has one gain per feature of its normalized dimension.

| Component | Actual shape per tensor | Elements per block | Unique contribution over model |
| --- | --- | ---: | ---: |
| Token embedding | `[6400,768]` vocabulary × hidden | — | 4,915,200 |
| Query projection | `[768,768]` packed Q × hidden | 589,824 | 4,718,592 |
| Key projection | `[384,768]` packed K × hidden | 294,912 | 2,359,296 |
| Value projection | `[384,768]` packed V × hidden | 294,912 | 2,359,296 |
| Attention output projection | `[768,768]` hidden × packed Q | 589,824 | 4,718,592 |
| Q and K RMSNorm | Two `[96]` head-width gains | 192 | 1,536 |
| Feed-forward gate | `[2432,768]` intermediate × hidden | 1,867,776 | 14,942,208 |
| Feed-forward up | `[2432,768]` intermediate × hidden | 1,867,776 | 14,942,208 |
| Feed-forward down | `[768,2432]` hidden × intermediate | 1,867,776 | 14,942,208 |
| Block RMSNorm | Two `[768]` hidden-width gains | 1,536 | 12,288 |
| Final RMSNorm | `[768]` hidden-width gain | — | 768 |
| Output projection | `[6400,768]` vocabulary × hidden, shared with embedding | — | 0 additional |
| **Total** | **90 unique parameter tensors** | **7,374,528** | **63,912,192** |

M0 predicted `6400 × 768 + 8 × 7,374,528 + 768 = 63,912,192`. All eight observed blocks had the same count. Unique enumeration returned 90 tensors with **63,912,192 trainable elements and 0 non-trainable elements**. All parameters were FP32 on CPU, and the tests checked finiteness of every initialized parameter tensor.

### Weight tying

The input embedding and bias-free output layer refer to the **same Python parameter**, and their underlying storage addresses agreed. Each has logical shape `[6400,768]`. PyTorch's default `named_parameters()` yielded the shared object once under `model.embed_tokens.weight`. The in-memory `state_dict()` exposed both `model.embed_tokens.weight` and `lm_head.weight` with the same data pointer. An embedding lookup reads a row as a token vector. The output projection uses that same matrix to score vocabulary entries. Both uses therefore contribute one set of trainable numbers. No weights were mutated for the check, and no state dictionary was saved.

## 4. Initialization and seed check

The installed PyTorch constructors initially apply standard normal initialization to the embedding and Kaiming uniform initialization to linear weights. The upstream constructor aliases the embedding to the output matrix and calls inherited `post_init()`. MiniMind has no `_init_weights` override. In the installed Transformers 4.57.6 implementation, `post_init() → init_weights() → initialize_weights()` visits the modules, applies a normal distribution with mean 0 and the fallback standard deviation 0.02 to linear and embedding weights, and fills RMSNorm gains with ones. As the two module objects are visited, both initialization calls target the aliased matrix. The final draw is the one on the output-layer visit. The two RoPE buffers are computed separately from deterministic position, frequency, cosine and sine operations.

Measured selected tensor statistics for seed 42, with population standard deviation:

| Tensor | Shape | Dtype | Mean | Std. dev. | Min | Max | Finite |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Tied embedding / LM head | `6400 × 768` | FP32 | -0.00000209733 | 0.0200061 | -0.0995569 | 0.0996654 | Yes |
| Block 0 query projection | `768 × 768` | FP32 | -0.0000127482 | 0.0200307 | -0.105611 | 0.0922706 | Yes |
| Block 0 FFN gate | `2432 × 768` | FP32 | -0.0000102317 | 0.0200176 | -0.100708 | 0.101539 | Yes |
| Block 0 FFN down | `768 × 2432` | FP32 | 0.0000141520 | 0.0199827 | -0.0960425 | 0.108011 | Yes |
| Block 0 query RMSNorm | `96` | FP32 | 1 | 0 | 1.00000 | 1.00000 | Yes |
| Block 0 input RMSNorm | `768` | FP32 | 1 | 0 | 1.00000 | 1.00000 | Yes |
| Final RMSNorm | `768` | FP32 | 1 | 0 | 1.00000 | 1.00000 | Yes |
| RoPE cosine | `32768 × 96` | FP32 | 0.268667 | 0.732540 | -1.00000 | 1.00000 | Yes |
| RoPE sine | `32768 × 96` | FP32 | 0.110329 | 0.615655 | -1.00000 | 1.00000 | Yes |

The inspector hashed the complete bytes of nine selected tensors, released the first model, then constructed seed 42 and seed 43 models one at a time. The nine seed-42 fingerprints matched across both constructions. At seed 43 the four sampled matrix hashes changed, while the three sampled norm gains and both rotary buffers matched. For example, the seed-42 shared embedding/output fingerprint was `dd3d21b19bcdd2b1ba36baba525f55caf928fadc63cd51178fcbcf01c58c3164`. The inspector prints all nine hashes. This is a reproducibility check for selected tensors in the same runtime, platform, and thread settings.

## 5. Storage and constructor measurements

| Storage item | Bytes | MiB |
| --- | ---: | ---: |
| Actual distinct FP32 parameter storage, also the theoretical raw FP32 weight size | 255,648,768 | 243.81 |
| Actual registered buffers, two FP32 tensors of shape `[32768,96]` | 25,165,824 | 24.00 |
| Actual parameters and buffers combined | 280,814,592 | 267.81 |
| Theoretical raw FP16 weights | 127,824,384 | 121.90 |
| Theoretical raw INT8 weights | 63,912,192 | 60.95 |

Each buffer has 3,145,728 elements and occupies 12,582,912 bytes. Its axes are position and head coordinate. Both buffers are on CPU, have no gradients, and are absent from the state dictionary. The weight estimates multiply the 63,912,192 unique elements by 4, 2, or 1 bytes. FP16 and INT8 were calculated only. INT8 scales and any other quantization metadata are outside the raw-size estimate.

One constructor run took **0.685 s** with one PyTorch intra-op thread, timed after imports and before inspection. Windows `GetProcessMemoryInfo` reported a working set of **279.74 MiB** (293,330,944 bytes) before construction and **569.89 MiB** (597,569,536 bytes) immediately after it, a change of **290.14 MiB**. The reported lifetime working-set peak at the second sample was also 569.89 MiB. The process values include imports, allocator state, and temporary or retained pages. They are a single-run CPU observation, independent of the raw tensor-size calculation.

Training generally needs additional memory for parameter gradients, optimizer state such as AdamW moments, saved activations, and temporary tensor workspaces. Batch size, sequence length, dtype, and kernels affect these costs. Training and GPU memory were unmeasured.

## 6. Reproduction and handover

From the repository root in PowerShell:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& .\lab\env\windows-cpu\.venv\Scripts\python.exe -X utf8 -B -m lab.inspect_model
& .\lab\env\windows-cpu\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests/lab -p 'test_*.py' -v
```

The inspector emitted JSON to stdout and exited successfully. **19 tests passed in 33.424 s**, including eight constructor/structure tests and the 11 M1.2 tokenizer regressions.

`git diff --exit-code` against upstream `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98` verified the model and both tokenizer assets, the trainers, and the dataset loader. The same scope plus `lab/env/windows-cpu/` and the existing tokenizer test matched accepted M1.2 commit `7e21b83a22d4f0ec08331833e9dce346a8138244`. The tokenizer files also matched M0's canonical LF hashes, and the dependency lock SHA-256 remained `3a7aee1241806dd58931e999a44776422df71d0d81630ca8c36a2002f1b3f1f7`. Git checks found no tracked dataset, weight, checkpoint, runtime or cache artifacts.

**Files inspected**  
`AGENTS.md`, `docs/PROJECT_PLAN.md`, `docs/M0_AUDIT.md`, `docs/M1_1_ENVIRONMENT.md`, `docs/M1_2_TOKENIZER.md`, `docs/README.md`, the architecture section of `README_en.md`, `model/model_minimind.py`, `trainer/train_pretrain.py`, `trainer/train_full_sft.py`, and `trainer/trainer_utils.py`. The initialization trace also used the installed `transformers/modeling_utils.py`, `torch/nn/modules/linear.py`, and `torch/nn/modules/sparse.py` under the venv's `Lib/site-packages/`.

**Files changed and Git status**  
Added `lab/inspect_model.py`, `tests/lab/test_model_structure.py`, and this handover. Updated `docs/PROJECT_PLAN.md` and `docs/README.md`. The checkout began clean on `master` at the accepted M1.2 commit. It ends at the same HEAD with two modified progress files and three new untracked files. The index is empty of staged changes.

**Limits and next decision**  
The stage covered construction, stored tensors, and initialization. It left full forwards, attention behavior on actual inputs, generation, loss, gradients, optimizer behavior, and checkpoint creation for later. Cross-runtime RNG equivalence and Linux/CUDA behavior are unresolved. The owner learning review and explicit approval are the next gates for M1.4, which was not started.

## 7. Owner learning review

### Questions

1. Which choices come from the architecture, and which values change when the random seed changes?
2. Why does MiniMind's key projection have 384 output rows while its query projection has 768?
3. How can the model use the embedding matrix twice and still count its parameters once?
4. What distinguishes the trained RMSNorm gain, the rotary cosine cache, and a hidden activation?
5. Why is the raw FP32 parameter size smaller than the observed process working set and the memory needed during training?

### Answers

1. Architecture fixes layer types, dimensions, and connections. The seed changes the sampled starting matrix values. Constant gains and formula-based positional buffers are independent of that seed.
2. Each head has 96 features. Four KV heads produce `4 × 96 = 384` outputs, while eight query heads produce `8 × 96 = 768`.
3. The model reuses one parameter object and one storage allocation for both operations. The two names in the state dictionary describe two logical roles for the same data.
4. The gain is a trainable vector initialized to ones. The cosine cache is a precomputed, non-trainable buffer. The hidden activation is a result produced for the current input.
5. Raw parameter bytes count only the weight values. Process working set includes runtime pages and buffers. Training adds gradients, optimizer state, saved activations, and temporary workspaces.
