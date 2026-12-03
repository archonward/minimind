# M0 technical audit and handover

**Date** 3 December 2026 (Singapore)  
**Status** Repository audit and source freeze complete. M1 awaits explicit owner approval.

## 1. Source baseline and worktree

| Evidence | Observed result |
| --- | --- |
| Canonical upstream | `jingyaogong/minimind`, configured locally as `upstream` |
| Lab repository | `archonward/minimind`, configured as `origin`. GitHub metadata confirms an existing public repository with default branch `master`. The Lab uses this checkout and the project name MiniMind Lab. |
| Pinned commit | `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`, 26 November 2026 at 16:55:11 UTC+08:00, merge of PR #960 aligning warmup with one-based steps |
| Pinned tree | `408851142696db22acda37f779e13784fde9f94d` |
| Remote verification | GitHub commit lookups for `HEAD` returned the same commit for upstream and origin. Direct `git ls-remote` could not reach GitHub from the shell. |
| Local verification | Local `HEAD`, `origin/HEAD`, `origin/master`, `upstream/HEAD`, and `upstream/master` agreed with the planning reference. `HEAD...upstream/master` was 0 ahead and 0 behind. Index and tracked-file diffs were empty before M0. The sole untracked file was `docs/PROJECT_PLAN.md`. |
| Source freeze | The full SHA is the authoritative pin. Check out that object for future baseline reproductions and record the actual working commit and status. No Git refs, remotes, staging, or history were changed in M0. |

[Upstream commit](https://github.com/jingyaogong/minimind/commit/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) · [Origin commit](https://github.com/archonward/minimind/commit/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98)

`LICENSE` contains Apache License 2.0 and the upstream READMEs identify it as the project licence. The tracked inventory contains no separate `NOTICE` file. Retain the existing licence, source notices, attribution, and history. Identify modifications to upstream files in future distributions as applicable. Corpus and artifact permissions have their own review gates. [Upstream licence](../LICENSE)

## 2. Architecture and tokenizer

Both stage entry points construct `MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)` by default. The model is a causal decoder with pre-norm attention and feed-forward residuals. Tokens map through the embedding, eight blocks and final RMSNorm to a tied, bias-free vocabulary projection. Each attention block uses grouped-query attention, separate per-head Q/K RMSNorm, RoPE on Q/K, and bias-free Q/K/V/O projections. The configured SDPA path uses PyTorch kernel dispatch when its conditions are met. The fallback computes explicitly masked attention. KV caching supports autoregressive inference. Each dense MLP is a bias-free SwiGLU-style gate/up/down projection. The dense path contributes zero MoE auxiliary loss.

| Setting | Pinned value |
| --- | --- |
| Width, depth, vocab | 768, 8, 6,400 |
| Query heads, KV heads, head width | 8, 4, 96 (two query heads share each KV head) |
| MLP inner width | 2,432, from `ceil(768 × π / 64) × 64` |
| Norm and regularization | RMSNorm epsilon `1e-6`, dropout 0 |
| Positional settings | RoPE theta `1e6`, 32,768 cached positions, inference YaRN off by default. YaRN config uses factor 16 and an original length of 2,048 when enabled. |
| Sequence lengths | Pretrain CLI 340, SFT CLI 768. The tokenizer advertises 131,072. These values describe different limits and do not establish useful long-context performance. |

The exact **source-derived count is 63,912,192 unique parameters**, all trainable in the dense model as constructed by the baseline trainers. This counts the tied matrix once and excludes the nonpersistent cosine and sine buffers.

| Component | Parameter calculation | Count |
| --- | --- | ---: |
| Tied embedding and LM head | `6400 × 768` | 4,915,200 |
| Attention matrices per block | `2 × 768 × 768 + 2 × 768 × 384` | 1,769,472 |
| Norm weights per block | `2 × 96 + 2 × 768` | 1,728 |
| Dense MLP per block | `3 × 768 × 2432` | 5,603,328 |
| Eight blocks | `8 × (1769472 + 1728 + 5603328)` | 58,996,224 |
| Final RMSNorm | `768` | 768 |

The count was checked with standard-library arithmetic. The native Transformers model was not instantiated in M0 because its required packages were absent from the local interpreter. M1 can verify the shared parameter identity and both `sum(p.numel() for p in model.parameters())` and the equivalent count filtered by `p.requires_grad` on CPU in the approved environment.

The bundled tokenizer is a 6,400-entry byte-level BPE with contiguous IDs and a `PreTrainedTokenizerFast` configuration. All 36 added entries are already in the vocabulary, with 21 marked special. BOS is `<|im_start|>` (1), EOS is `<|im_end|>` (2), and pad and unknown share `<|endoftext|>` (0). Automatic BOS/EOS insertion and prefix-space insertion are disabled. Tool-call and tool-response delimiters occupy IDs 21–24 and thinking delimiters occupy IDs 25–26. Those six delimiters are ordinary added tokens in the assets. The Jinja chat template serializes system, user, assistant, and tool messages, using role markers, reasoning delimiters and optional tool definitions and calls. Generation can request an open thinking span. Keep the source assets as a pair. The tokenizer training script is an optional upstream learning path and writes separately to `model_learn_tokenizer/`.

| Asset at pinned commit | Pinned Git blob SHA-256 (LF) | Local worktree SHA-256 (CRLF) |
| --- | --- | --- |
| `model/tokenizer.json` | `71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668` | `8bf5868abfc7ea919186b57e2b411adefe3b0922b53052c5839937e166b9d395` |
| `model/tokenizer_config.json` | `d7cd6a60c9f191c4f9ffec69b2eb289ad2f960366724f328b681ae1e46e4c110` | `e42b762555734279158ca292431c831fa387c48c35d9b1b205f4fc6c83b79d34` |

The decoded `chat_template` field encoded as UTF-8 hashes to `97c6a9ef3f8d35044f435bb7773f1af160a7328ab6e8d2e9d67702941320a711` in both copies. The worktree files match the Git blobs after CRLF-to-LF normalization.

## 3. Implementation map and training behavior

| Path | Baseline responsibility |
| --- | --- |
| [model/model_minimind.py](../model/model_minimind.py) | Config, RMSNorm, RoPE, attention, dense and MoE blocks, causal forward/loss, cached generation |
| [dataset/lm_dataset.py](../dataset/lm_dataset.py) | Local JSON loading, sequence construction and target masking for both stages. Also contains loaders for other upstream stages. |
| [trainer/train_pretrain.py](../trainer/train_pretrain.py) | Random-init stage with `--from_weight none --from_resume 0`, training loop and checkpoint writes |
| [trainer/train_full_sft.py](../trainer/train_full_sft.py) | Full-parameter SFT with a new optimizer, defaults to the local pretrain export |
| [trainer/trainer_utils.py](../trainer/trainer_utils.py) | Seeding, model/tokenizer initialization, LR, precision resolution, DDP, checkpoint IO and batch skipping |
| [trainer/train_tokenizer.py](../trainer/train_tokenizer.py) | Optional tokenizer construction and sample encoding, outside the baseline |
| [eval_llm.py](../eval_llm.py) | Local generation smoke check |
| [scripts/convert_model.py](../scripts/convert_model.py), [scripts/eval_toolcall.py](../scripts/eval_toolcall.py), [scripts/serve_openai_api.py](../scripts/serve_openai_api.py) | Adjacent conversion, task-specific evaluation, and serving entry points. None are prerequisites for the two-stage baseline. |

### Pretraining and SFT data paths

Pretraining loads one local JSONL file as a `train` split. It casts each `text` value to a string, tokenizes up to `max_seq_len - 2`, explicitly adds BOS and EOS, pads to the configured length, clones the IDs into labels and sets all targets equal to the pad ID to `-100`. There is one row per sequence with no cross-row packing.

SFT loads one local JSONL file with an explicit nested conversation schema. It may insert a system instruction for non-tool chats without a leading system message (20% default). It passes tool definitions and calls through JSON decoding where stored as strings. After rendering, it removes the exact empty-reasoning pattern with an 80% default probability when present, tokenizes, truncates on the right and pads. It initializes labels to `-100`, then unmasks tokens after the tokenized `<|im_start|>assistant\n` through the tokenized `<|im_end|>\n`, inclusive of the closing delimiter if present. Assistant reasoning text and tool calls can be supervised. User, system, and tool-response spans normally remain context only. An assistant span without a complete closing marker is supervised through the sequence limit. The scanner relies on exact token markers and has no independent padding exclusion, so validate malformed or embedded delimiters, missing assistant spans, boundary truncation and fully ignored batches before real SFT.

Both trainers pass `input_ids` and labels without an explicit attention mask. The model compares logits at positions before the last token against labels starting at position one, with `ignore_index=-100`. Right padding is beyond earlier valid positions under causality. The loops accumulate scaled gradients, unscale before clipping, step AdamW, and zero gradients. They compute LR from the one-based microbatch index, optionally warm up, and cosine-decay to 10% of base LR. An optimizer update occurs at each accumulation boundary or the end of the epoch. CUDA uses autocast with BF16 requested and FP16 fallback on devices lacking native BF16, with scaling enabled for FP16. CPU uses no autocast. DDP uses NCCL when launched with rank metadata. Both trainers log training batch loss and LR to stdout. The optional `--use_wandb` flag imports SwanLab under the name `wandb`. Neither stage builds a held-out loader, computes validation loss, or selects a best checkpoint.

| Pinned CLI defaults | Pretraining | Full SFT |
| --- | --- | --- |
| Input file | `../dataset/pretrain_t2t_mini.jsonl` | `../dataset/sft_t2t_mini.jsonl` |
| Parent, resume | `none`, 0 | `pretrain`, 0 |
| Epochs, per-process batch, accumulation | 2, 32, 8 | 2, 16, 1 |
| LR, max sequence length | `5e-4`, 340 | `1e-5`, 768 |
| Output | `../out/pretrain_768.pth` | `../out/full_sft_768.pth` |

Shared defaults are seed 42, warmup ratio 0, gradient clip 1.0, logging every 100 microbatches, saving every 1,000 and at epoch end, and compiled mode and external tracking off. Worker count defaults to 0 on Windows and 8 elsewhere. These are observed defaults and serve as the reproduction reference. Lab run lengths, resource settings and accepted data remain open.

### Checkpoint and resume

- At save points on the main process, the trainer directly overwrites the FP16 CPU export in `../out/` by default. `lm_checkpoint` also writes a FP16 copy and a separate `<stage>_768_resume.pth` in `../checkpoints/`. Those two helper writes each use a temporary file and `os.replace`. The files are replaced independently, and the trainer's direct export has no temporary rename.
- The resume state includes the model state in its current precision on CPU, optimizer, optional scaler, zero-based epoch, one-based completed batch step, world size and optional tracker ID. The scheduler is a formula, with its position inferred from the batch offset and current arguments.
- `--from_resume 1` checks the stage's rolling resume filename. A missing resume file falls back to normal initialization. The trainer constructs the model and loads `--from_weight` before applying the resume state, so the default SFT resume still needs `../out/pretrain_768.pth`. The stage-initialization load uses `strict=False`. Confirm matching lineage and keys before full runs.
- On restart the loop reseeds and reconstructs the epoch ordering, then uses `SkipBatchSampler` to skip completed microbatches. A world-size change rescales the saved step by integer arithmetic. It cannot reconstruct the exact prior sample stream after a topology change.
- Source-level limits include no RNG snapshot, worker RNG replay, saved gradients, configuration/data fingerprints, collision protection, or preemption handler in these entry points. A save between accumulation boundaries can lose pending gradients. Even with aligned saves, SFT's random augmentation can differ after skipping batches. Keep topology, file order, seeds and batch settings fixed for a resume test. Compare interruption and continuation empirically before relying on it.
- Filenames encode stage, width, and optional MoE marker. They can collide across depth, data, or other config changes. `--save_dir` only redirects the trainer export. The helper's resume directory and SFT's default parent lookup remain relative to the trainer working directory. Isolate each run's source working directory and record the parent checkpoint SHA-256.

### Evaluation

Run the native evaluation entry point from the repository root in a later approved stage. With `--load_from model` it uses the local tokenizer and strictly loads `./out/<weight>_768.pth`; another load source selects the Transformers path with `trust_remote_code=True`. The CLI asks for one of eight built-in prompts or interactive input. It uses raw BOS-prefixed text for weight names containing `pretrain` and the chat template otherwise. It samples by default, draws a fresh seed for each prompt, and reports optional decode speed. The weight-dependent prompting and stochastic behavior make it suitable for qualitative smoke checks. A matched Lab evaluation needs frozen prompts and checkpoint IDs, controlled seeds and decoding, and explicitly defined raw versus chat prompt conditions for the comparison. Held-out token-weighted losses and task scoring require separate evaluation work. The README's external `lm-evaluation-harness` path and reported scores are upstream references.

## 4. Required dataset files and provenance

The two native loaders need explicit local files. No raw files are tracked in `dataset/`. The fast reproduction candidate uses the two mini files. The full files are documented alternatives for full-scale pretraining and supervised tuning. Upstream's longer main-branch recipe also includes RL, which is outside the Lab baseline.

| Dataset | Consumer | Pinned README size | Hub listing size |
| --- | --- | ---: | ---: |
| `pretrain_t2t_mini.jsonl` | `PretrainDataset`, CLI default | 1.2 GB | 1.24 GB |
| `sft_t2t_mini.jsonl` | `SFTDataset`, CLI default | 1.6 GB | 1.74 GB |
| `pretrain_t2t.jsonl` | `PretrainDataset`, via `--data_path` | 10 GB | 8.28 GB |
| `sft_t2t.jsonl` | `SFTDataset`, via `--data_path` | 14 GB | 14.1 GB |

The publisher is `jingyaogong` on Hugging Face and `gongjy` on ModelScope. The Hugging Face tree was observed at `312afb4f76391145c6902f765bb51691c09a12f5`. The mutable `main` mini-file pages published the SHA-256 values below. Treat them as publisher metadata. Check their correspondence to the selected dataset revision and verify exact bytes and hashes locally after authorized acquisition. ModelScope returned a file page with no readable listing in this check, so mirror parity remains open. [Pinned dataset tree](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5) · [ModelScope listing](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files)

| Candidate | Publisher SHA-256 |
| --- | --- |
| [Pretraining mini file](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/main/pretrain_t2t_mini.jsonl) | `6dd6716c84ab36897bdbfc7f88e04f4441c48c1ab7ecee88ce0b0e7d4685560c` |
| [SFT mini file](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/main/sft_t2t_mini.jsonl) | `abb1e76b2056e14728beb78db96b7b3c491a0bef1ed3e34a9b381b28f29fa518` |

Use UTF-8 JSON Lines with one object per line. Pretraining expects a `text` field, recommended to contain a nonempty string. SFT expects a nonempty `conversations` list whose entries have string `role` and `content` fields, plus optional nullable string fields `reasoning_content`, `tools` and `tool_calls`. Use `system`, `user`, `assistant`, and `tool` where appropriate. Tool definitions are JSON encoded in the system message's `tools` string and calls in the assistant's `tool_calls` string. Check that chosen files conform to the explicit loader schema, including extra fields, nulls and tool payload types. The Hub's combined preview reports a schema cast error across incompatible file types. This does not establish a failure for either individual mini file.

The publisher describes cleaned and deduplicated mixtures. It lists Craftsman/DeepCtrl and Magpie-Align for pretraining, and additionally R1-Distill-SFT, COIG, Step-3.5-Flash-SFT and Qwen-derived synthetic reasoning and tool-call samples for SFT. These are non-exhaustive source descriptions. The card labels the repository multilingual and mentions Chinese and English. Language proportions, record and token counts, truncation, corpus-level coverage and the processing history of the exact mini files remain unmeasured. [Publisher dataset card](https://huggingface.co/datasets/jingyaogong/minimind_dataset)

The dataset card lists both Apache-2.0 and CC BY-NC 2.0 and describes a mixed-licence pipeline. It does not map those terms to each mini file or component. CC BY-NC 2.0 carries attribution and noncommercial-use conditions where applicable. Record exact source-to-file terms, notices and synthetic-data provenance before accepting an intended use. Review private research use, raw-data redistribution, checkpoint release, and public outputs or serving separately. No permission for those uses has been established in M0. [Publisher dataset card](https://huggingface.co/datasets/jingyaogong/minimind_dataset) · [CC BY-NC 2.0 deed](https://creativecommons.org/licenses/by-nc/2.0/)

After approval, audit malformed and empty rows, PII and secrets, copyright and unsafe material, language mix, document and conversation duplicates, delimiter injection and overlap across training stages and evaluation. Preserve immutable raw inputs and hashed split manifests. Publish aggregate or cleared, redacted examples only. At this pin, `.gitignore` covers `out` and Python caches but leaves dataset JSONL, `checkpoints/` and `.venv/` visible to Git if placed under the checkout. Use separate artifact storage or explicitly check exclusion before those files exist.

## 5. Reproduction plan and environment

1. Use the pinned source and bundled tokenizer. Use `trainer/` as the working directory for both trainers because their defaults resolve relative to the current directory. Prefer a direct single-process invocation for an initial single-device baseline, after cluster and data approvals. Keep `--use_compile 0`, `--use_moe 0`, and tracker off for that reference.
2. For an unchanged-script reference, use the observed stage defaults. The README suggests about 768 tokens for mini pretraining and about 380 for the full pretraining file. Pin 340 as the code-default reference and record any subsequently approved length override. The README also gives separate timing descriptions for a one-epoch SFT headline and a one-epoch mini pretrain-plus-SFT estimate. The trainer defaults are two epochs per stage. These claims supply no Lab throughput or cost evidence.
3. Start pretraining with `--from_weight none --from_resume 0` and record the initialization under the approved environment and seed. Preserve the initial state and final pretrain export with hashes. Start full SFT with `--from_weight pretrain --from_resume 0` and confirm the expected local parent export. Preserve both the training resume state and the stage export. A smoke run, accepted split, resource-bound override or interrupt recovery has its own manifest.
4. Retain the native code paths. Add isolated provenance, evaluation and run orchestration only as approved, and test resume fidelity before relying on it. Reproducing the workflow is feasible from the inspected source. Exact equivalence to original published results remains unverified because the historical run environment, data bytes, ordering, hardware and full run manifest have not been established.

The pinned English README lists Python 3.10.16, Ubuntu 20.04 and CUDA 12.2 as upstream reference settings. `requirements.txt` is a mixed-use dependency list. Baseline execution imports PyTorch, Transformers and NumPy, and the trainer/loader path uses Hugging Face Datasets and PyArrow. Tokenization uses the fast tokenizer backend and Jinja for the template. The file specifies `transformers==4.57.6`, `datasets==3.6.0`, `numpy==1.26.4`, `jinja2==3.1.2`, and `pyarrow>=15.0.0,<26`. The torch 2.6.0 line is commented out, `tokenizers` is transitive, and the repository has no resolved lock for the complete runtime. Web, reporting and other training paths account for extra packages. Select and lock a compatible CPU environment for M1 and verify the CUDA-enabled build separately after cluster authorization.

M0's reproducible no-training inspection uses Git and Python's standard library and requires no dependency installation. Git 2.49.0.windows.1 and Python 3.13.3 were used locally. Installed metadata showed Torch 2.12.1, NumPy 2.3.2, PyArrow 24.0.0 and Jinja2 3.1.6, with Transformers, Tokenizers and Datasets absent. This was an inspection environment. The upstream training dependency set was neither installed nor runtime-tested.

## 6. Validation and handover

| Check | Result |
| --- | --- |
| `git status --porcelain=v1 --untracked-files=all`, `git diff --exit-code upstream/master --`, `git diff --cached --exit-code` | Reviewed local work. Source and index matched the pin. |
| GitHub `HEAD` lookups and origin metadata | Confirmed both remote commit IDs and existing origin repository through read-only metadata. |
| `git ls-files '*.py'` plus Python `ast.parse` on each file | All 22 tracked Python files parsed, without importing project modules. |
| Python `json.loads`, vocabulary and added-token assertions, `hashlib.sha256` | Both tokenizer assets parsed and hashes recorded. Vocabulary IDs are contiguous and all added-token IDs match their corresponding entries. |
| `git show <pin>:<tokenizer-path>` and `git ls-files --eol` | Verified the canonical LF hashes and the Windows CRLF worktree hashes. |
| Local Markdown link and UTF-8 check | Relative file links resolve in all four Lab documents. |
| Dense parameter arithmetic | 63,912,192 with tied weights counted once. Constructor-level validation remains for M1. |
| `git check-ignore --no-index` on representative artifacts | `out/pretrain_768.pth` is ignored. The dataset, resume and venv probes were not ignored. |

**Exact files examined for findings**  
`docs/PROJECT_PLAN.md` (in full), `README_en.md`, `README.md`, `LICENSE`, `.gitignore`, `requirements.txt`, `dataset/dataset.md`, `dataset/lm_dataset.py`, `model/model_minimind.py`, `model/tokenizer.json`, `model/tokenizer_config.json`, `trainer/train_tokenizer.py`, `trainer/train_pretrain.py`, `trainer/train_full_sft.py`, `trainer/trainer_utils.py`, `eval_llm.py`, `scripts/convert_model.py`, `scripts/eval_toolcall.py`, and `scripts/serve_openai_api.py`. README review focused on baseline setup, data, training, evaluation and licence. The ancillary script review used the import and entry-point inventory.

**Additional tracked Python files checked for syntax only**  
`dataset/__init__.py`, `model/__init__.py`, `model/model_lora.py`, `scripts/chat_api.py`, `scripts/web_demo.py`, `trainer/rollout_engine.py`, `trainer/train_agent.py`, `trainer/train_distillation.py`, `trainer/train_dpo.py`, `trainer/train_grpo.py`, `trainer/train_lora.py`, and `trainer/train_ppo.py`.

**Changes**  
Added `AGENTS.md`, `docs/README.md` and this audit. Appended the dated decision record to the owner's previously untracked `docs/PROJECT_PLAN.md`. The upstream files and index are unchanged. No dataset or weights were downloaded and no training, GPU, Slurm, deployment or LedgerLens operations were performed.

**Open decisions and prerequisites**

| When | Outstanding |
| --- | --- |
| Next, only with explicit M1 approval | Choose the isolated CPU runtime and install approved dependencies. Verify the native constructor and tied parameter count, tokenizer/template rendering, loss shifts and masking with synthetic cases. Pay particular attention to truncation and fully ignored SFT labels. |
| Before M2 | Confirm NUS SoC authorization for this independent work, job use and data access. Cluster identity, CUDA stack, quotas, data transfer and egress permissions are unverified. Prior LedgerLens access supplies no authorization for MiniMind Lab. |
| Before corpus use | Approve a specific revision, confirm exact component rights and scope, verify mirror/file identities, audit contents, and freeze training, validation, and test splits. Keep mini files as candidates until these checks pass. |
| Before full training | Measure throughput and memory, settle sequence length and run budget, validate interruption recovery and immutable checkpoint handoff, and freeze evaluation. |
| Before release | Resolve model and output release permissions and hosting independently. Research question selection remains gated on baseline evaluation. |

M0 ends here. M1 was not started.
