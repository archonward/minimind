# MiniMind Lab — Project Grounding Plan (v1.0)

**Date:** 3 December 2026  
**Current status:** M0 and M1.1–M1.4 are complete. M1.5 awaits owner review and approval. The dated records in §16 track milestone results and supersede the initial planning assumptions.

**Purpose:** Authoritative working plan for the project owner and Codex. This document defines the intent, staged implementation, evidence standards, operating constraints, and decision gates; it is **not** a command to execute every stage immediately.

## 0. Executive decision record

| Decision | Status | Rationale / boundary |
|---|---|---|
| Build a separate project based on [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | **Confirmed** | Study model training itself; do not merge with LedgerLens. Retain upstream attribution and Apache 2.0 notices. |
| Model objective: **general-purpose conversational text LLM** | **Confirmed** | Learn foundations of next-token pretraining and instruction tuning, not a narrow finance/coding bot. |
| Begin with **dense ~64M-parameter MiniMind-3** | **Provisional baseline** | Use current upstream architecture without premature modifications. Verify real parameter count from instantiated config. |
| Train **from random initialisation** then perform **full supervised fine-tuning (SFT)** | **Confirmed initial lifecycle** | Save random, pretrained, and SFT stages for comparison; avoid falsely calling SFT alone training from scratch. |
| Start by reproducing upstream baseline **before choosing an original research hypothesis** | **Confirmed** | Option E; make the experiment selection evidence-driven. |
| Primary training infrastructure: **NUS SoC Slurm GPU cluster** | **Confirmed preference, subject to permission** | Laptop has no dedicated CUDA GPU. The existing A100 inference experience does not establish PyTorch training readiness or permission for this project. |
| Windows laptop | **Confirmed** | Code exploration, documentation, editing, light tests, and web work; no assumption of local CUDA. |
| Public outcome | **Confirmed vision, not yet implemented** | Live trained-model playground + pretrained-versus-SFT comparison + authentic training dashboard/research report. |
| Final deployment host, dataset revision, compute budget, experiment hypothesis, public model release | **Open** | Decide after baseline/reproducibility checks and policy/licensing review. |

### Central project statement

> Build, understand, train and evaluate a small, general-purpose Transformer language model from randomly initialised weights using a reproducible PyTorch workflow. Demonstrate exactly what pretraining and supervised fine-tuning changed through preserved checkpoints, controlled evaluations, and a public, transparent research showcase. After the baseline works, select and execute an original research experiment rather than presupposing the outcome.

### Success hierarchy

1. **Understanding:** Explain in one's own words and trace the core computation from token IDs to cross-entropy loss and parameter updates.
2. **Correctness and reproducibility:** Demonstrate a real, logged, reproducible pretraining-to-SFT workflow with recoverable checkpoints and identifiable data/code/hardware.
3. **Scientific integrity:** Compare stages fairly and report improvements *and regressions*, with evaluation-set separation and limitations.
4. **Original contribution:** Choose and complete at least one bounded, controlled study **after** understanding the baseline.
5. **Communication:** Publish an accessible technical case study and interactive or recorded genuine model outputs; public demo is not a substitute for training evidence.

### Non-goals for the initial release

- Competing with frontier LLMs, promising accurate general QA, or claiming human-level reasoning.
- Replacing Qwen inside LedgerLens, importing LedgerLens financial data, or coupling their codebases.
- Training a large MoE model, incorporating RLHF/GRPO/DPO, multimodality, tool-using agents, or complex distributed multi-GPU training before baseline validation.
- Training a production-safe assistant for sensitive decision making.
- Inventing benchmark scores, hours, cost savings, qualitative improvements, or an upstream contribution.
- Running GPU workloads on NUS login nodes, exposing an institutional compute node as a public API, or committing unreviewed datasets/model weights to Git.

---

## 1. Provenance and verified upstream reference

**Upstream:** `https://github.com/jingyaogong/minimind`; documentation `README_en.md` and code paths `model/model_minimind.py`, `trainer/train_tokenizer.py`, `trainer/train_pretrain.py`, `trainer/train_full_sft.py`, `trainer/trainer_utils.py`, `eval_llm.py`, `scripts/serve_openai_api.py`. The upstream documentation describes native PyTorch training, a dense MiniMind-3 model around 64M parameters, MoE alternatives, preprocessing/tokeniser support, pretraining, SFT, LoRA, DPO, distillation, various RL paths, checkpoint resume, and API/demo functionality.

**Repository snapshot inspected during planning:** `master` SHA `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98` (upstream commit dated 26 November 2026). This is a **planning reference**, not a claim that a fork or working tree is pinned to this commit. On actual project initiation, verify upstream HEAD, inspect diffs and choose a documented pinned commit; avoid silently drifting to latest `master` during experiments.

**Critical marketing caveat:** Upstream's “two hours / RMB 3” headline is qualified in its README as a one-epoch SFT demonstration on an RTX 3090, **not a guaranteed end-to-end cost or duration** for training a model from scratch, running repeated experiments, or reproducing full results. No training-time or budget figures are assumed here.

**Licence:** Apache-2.0 for the upstream code per its repository. Preserve `LICENSE`, notices, upstream attribution, and documented modifications. Separately verify licences and permitted redistribution for **datasets, checkpoints, third-party tokenizer assets, and generated training examples**; an Apache source-code licence does not automatically grant rights to all data and artifacts.

**No assumptions of model quality:** 64M is an educational research scale. A low loss or plausible output is not proof of factual competence, reasoning, or safe unrestricted public use.

---

## 2. Distinction from LedgerLens

| Question | LedgerLens | MiniMind Lab |
|---|---|---|
| Primary objective | Ground financial answers in reviewed documents, deterministic calculations, source-specific citations, safe abstention | Understand and train model weights; compare training stages and dynamics |
| LLM relationship | Consumes a pinned Qwen model through Ollama | Creates/changes a small Transformer using PyTorch |
| Data focus | NVIDIA annual reports and reviewed financial facts | Licensed general-text and conversational training corpora |
| Primary evaluation | Numeric correctness, retrieval, citation integrity, grounded generation | Held-out next-token loss/perplexity, instruction/task metrics, capability/robustness, compute efficiency |
| GPU focus | Demonstrated inference | Planned pretraining/SFT/backprop/optimiser runs |
| Public communication | Financial evidence assistant | Training journey + model checkpoint playground |

**Allowed reuse:** operational lessons about Slurm, Python environments, SHA-256 verification, logs, checkpoint/provenance discipline. **Not allowed by default:** cross-project code coupling, model swapping, data reuse, combined repositories, or claims that MiniMind is an improved LedgerLens backend. MiniMind must justify itself independently.

---

## 3. Baseline model scope

### 3.1 Initial model

- **Family:** MiniMind-3 **dense** causal decoder-only Transformer, approximately 64M parameters (verify exact instantiated/trainable parameter counts).
- **Initialization:** random model parameters. A separately pretrained public checkpoint may be used only as a diagnostic reference, **never** passed off as our from-scratch model.
- **Tokenizer:** use the upstream compatible tokenizer for the first reproduction, including the expected chat template/special tokens; record its exact revision/hash and vocabulary size from inspected files, not a guess. Tokenizer retraining is an optional later controlled study.
- **Sequence context, embedding width, depth, heads, attention variants, RoPE, dropout, normalisation:** record actual upstream configuration from code; **do not hardcode unverified settings in this plan**.
- **Model stages to preserve:**
  - `random-init`: saved initialization/configuration or an exactly regenerable state via pin+seed, preferably also immutable weights for showcase.
  - `pretrain-baseline`: final baseline pretraining checkpoint with complete training metadata.
  - `sft-baseline`: final supervised fine-tuning checkpoint derived explicitly from `pretrain-baseline`.
  - Intermediate checkpoints at predeclared step intervals where storage permits.
- **Training objectives:** causal language modelling (next-token cross-entropy) during pretraining, assistant-supervised token loss during SFT; verify masking/padding/assistant-span details from actual code and test them.

### 3.2 What changes between stages

- Pretraining teaches statistical patterns of the training corpus, not guaranteed instruction compliance.
- SFT optimises responses to supervised conversations. It may improve formatting and helpfulness on relevant tasks but may also produce regressions; the comparison must record both.
- The untrained checkpoint is an instructional baseline, not a meaningful public chatbot. Label it clearly.
- Avoid overclaiming “trained from scratch” if any stage loads upstream trained weights. An explicit checkpoint lineage graph is mandatory.

---

## 4. Data acquisition, licence and quality gates

### 4.1 Candidate baseline datasets

Upstream README identifies `pretrain_t2t_mini.jsonl` and `sft_t2t_mini.jsonl` as lightweight starting files, and larger counterparts as available. Treat these **only as candidates**, not approved or already downloaded. On kickoff inspect their documented source, size, licensing, language mix, format and redistribution rules; verify the current upstream links and data card. Do not assume the data are purely English, harmless, deduplicated, or permitted for public model release.

### 4.2 Dataset acceptance checklist

For every dataset or slice:

1. Document URL, provider, licence, allowed use/redistribution, download date, raw hash and file size; do not fabricate a licence if none is documented.
2. Audit schema and examples, blank/malformed records, extreme lengths, duplication, template markers, and tokenizer compatibility.
3. Identify likely PII, secrets, unsafe material, copyright and data-quality concerns; publish only aggregate or appropriately redacted samples.
4. Make a deterministic, hashed train/validation/test split **before** model/experiment tuning. Avoid conversation, paraphrase, near-duplicate or document-family leakage where applicable.
5. Keep raw input immutable; transformations generate versioned derivatives and reports. Never silently replace or re-label data to improve results.
6. Freeze a small, separate prompt/evaluation set; flag overlap concerns. Do not reuse training data as claims of generalisation.
7. Record language and topic coverage. Call the model “general-purpose” by intent, not proof of broad multilingual proficiency.

### 4.3 Dataset scale selection

Do not declare an exact number of examples, tokens or epochs until a real audit and a short GPU throughput benchmark. Start with upstream mini datasets for a reproducible baseline *if legally and technically acceptable*; then choose a larger run only with explicit resource justification. Report **tokens actually seen**, not merely file size or epochs.

---

## 5. Training infrastructure and compute boundaries

### 5.1 Development platform

- Windows laptop without dedicated CUDA GPU. Use for Git, documentation, static inspection, small CPU tensor tests, smoke unit tests, dataset metadata checks, dashboard development and Codex.
- Heavy PyTorch training and full-dataset processing belong in appropriate scheduled compute allocations, not on laptop or NUS login nodes.

### 5.2 NUS SoC cluster: known from separate LedgerLens work, not MiniMind verification

Previously demonstrated: institutional SSH jump host, Slurm CPU jobs, a successful A100-40 GPU allocation, A100 MIG partition in other jobs, Python 3.11 user-managed environment, and permission for tightly scoped in-allocation Ollama inference for LedgerLens. **None of that proves MiniMind training permission, data-download approval, GPU availability, installed CUDA-enabled PyTorch, or identical hardware for new allocations.** Obtain/confirm institutional permission and current policy before real runs.

Useful reference constraints from the LedgerLens handover (must be reconfirmed for this new work):

- NUS SoC cluster access via student jump host; use no credentials in project docs.
- Slurm: `gpu` commonly up to 3 hours; `gpu-long` longer subject to institutional policy, partition access and queueing. Check current authoritative limits.
- An explicit GPU type request, e.g. `--gres=gpu:a100-40:1`, is preferable to untyped GPU requests; **this is a template, not a command already executed for MiniMind**.
- No `sudo`, Docker, Apptainer or Singularity on this cluster per prior supplied policy.
- Do not run model training, heavy dependency installs or bulk data processing on login nodes; use `sbatch`.
- Account home and scratch paths were established for another project, but use a **new isolated MiniMind workspace**, with project-local virtualenv/config/artifacts and versioned data. Avoid modifying LedgerLens's Python environment, Ollama cache, checkpoints, scratch or immutable evidence.
- CPU environments may face login-node address-space limits; install heavy packages via appropriately sized CPU Slurm allocations.
- GPU identity matters: a physical A100 40GB and a 40GB MIG slice on an A100 80GB host are **not equivalent hardware for benchmarking**. Log `nvidia-smi` and device metadata for every run.

### 5.3 Proposed compute development sequence

1. Read-only environment/permissions inspection; validate paths, quotas, current Slurm policy and GPU partition entitlement.
2. Pin repository and Python/dependency versions in a dedicated project environment; test dependency installation in CPU Slurm job.
3. Minimal GPU job: print driver/CUDA/PyTorch versions, `torch.cuda.is_available()`, device and memory; do a tiny forward/backward/optimiser step with synthetic data, not a substantive training run.
4. Small realistic data batch: verify loss finite, expected tensor shapes, gradient nonzero, no out-of-memory, checkpoint write/read, and restart path.
5. Measure short-run step throughput and peak allocated/reserved GPU memory, plus host memory; derive a **measured** training-time/cost estimate.
6. Choose baseline batch size, accumulation, maximum sequence length, mixed precision (if supported), scheduling, timeout slack and checkpoint interval from evidence.
7. Run pretraining and SFT through Slurm batch jobs with explicit resumability and bounded resources.

### 5.4 Training job invariants

- Each job prints UTC/local timestamp, job ID, hostname, allocation/partition, full-vs-MIG GPU identity, code SHA, clean/dirty status, Python/PyTorch/CUDA versions, config ID, dataset hashes, tokenizer hash, seed, starting checkpoint and output folder.
- Stop on nonfinite loss, schema mismatch, wrong checkpoint, missing required files, incorrect model config or unexpected GPU identity where comparability is required.
- Save checkpoints atomically and with collision protection; retain optimizer, scheduler, scaler if applicable, RNG state, data sampler/step state, global step and source config. Test exact/near-exact resume behaviour before full runs.
- Respect Slurm time limits: reserve time for checkpointing and shutdown, handle interruption signal if supported, and resume in a **new** allocation from the verified last good checkpoint. Never pretend exact numerical reproducibility if GPU kernels are nondeterministic.
- GPU monitoring is informative; do not claim formal throughput performance without controlled warmup, repeated runs and correct timing.
- Store model weights, large datasets, raw logs and caches outside Git by default; publish only explicitly cleared and checked artifacts.

---

## 6. Architecture and software structure

### 6.1 Principle

Begin with upstream source and **minimal changes**. Do not refactor MiniMind simply to create novelty. Introduce project-specific utilities under an isolated directory/package if feasible, and keep the original scripts recognisable for educational comparison. Maintain a clear upstream remote and record all local deviations.

### 6.2 Proposed repository layout (aspirational, adapt after inspecting fork)

```text
minimind-lab/
  README.md
  LICENSE                          # preserve upstream licence and notices
  AGENTS.md                        # operational rules for Codex
  docs/
    PROJECT_PLAN.md                # copy of this document; source of truth
    architecture-notes.md
    learning-journal.md
    data-provenance.md
    training-reproduction.md
    evaluation-protocol.md
    research-decision.md            # blank until baseline review
    showcase-plan.md
  configs/lab/                     # versioned experiments, no secrets
  lab/
    data_audit/                    # optional report scripts
    metrics/                       # optional structured event ingestion
    evaluation/                    # fixed comparators, test suites
    reporting/                     # generation of plots/cards/reports
  slurm/                            # safe resource-bounded batch templates
  tests/lab/                       # focused validation and regression tests
  results/                          # *small, non-sensitive* published summaries only
  web/                              # separate showcase package, only later
  trainer/ model/ scripts/          # upstream-maintained paths
  dataset/ out/ checkpoints/       # large/private/generated files ignored or stored externally
```

**Not a mandate:** Codex must inspect existing upstream layouts and avoid needlessly duplicating functionality.

### 6.3 Division of responsibility

- **Project owner:** chooses research questions, authorises GPU usage/downloads/publications, reviews experiment interpretations, conducts guided code walkthroughs and controls commits/pushes.
- **Codex:** inspects source, proposes small changes, writes isolated tests/helpers, reviews diffs, executes permitted lightweight validations, describes limitations; never asserts unobserved results or starts large training jobs without permission.
- **Slurm:** scheduled compute runs; all training outputs have immutable provenance and explicit job IDs.
- **Showcase:** reads only sanctioned export data, never raw training data or credential-bearing logs.

---

## 7. Learning curriculum: what must be understood, not merely executed

For each topic, produce concise written notes plus a small code trace, calculation or diagnostic. Codex can help explain but should not replace hands-on understanding.

1. **Tokens and tokenisers:** text-to-token-ID mapping, BPE concept, special/chat-template tokens, vocabulary size and out-of-distribution tokenisation.
2. **Embedding layers and output logits:** tensor shapes, vocabulary projection, softmax interpretation, top-k sampling and temperature.
3. **Decoder-only causal attention:** Q/K/V projections, causal mask, scaled dot-product attention, attention-head shapes, computational cost and difference between attention weights and explanations.
4. **Transformer blocks:** residual connections, normalisation, feed-forward networks, RoPE/positional encoding; actual MiniMind implementation may have particular variants requiring inspection.
5. **Loss and backpropagation:** shifted next-token targets, cross-entropy, ignored labels, gradient norms and why optimisation changes weights.
6. **Training mechanics:** batch size, accumulation, gradient clipping, optimisers, learning-rate warmup/decay, mixed precision and overfitting.
7. **SFT mechanics:** chat templates, assistant-token supervision, truncation, mask tests, checkpoint lineage, differences from pretraining.
8. **Inference mechanics:** autoregressive decoding, prompt handling, context window, stopping conditions, cache behaviour and per-token generation.
9. **Evaluation:** training vs validation loss, perplexity's limitations, tokens-per-byte if tokenizers differ, qualitative vs structured accuracy, contamination and random seed variability.
10. **ML systems:** CUDA memory, throughput, checkpoint recovery, Slurm scheduling and controlled benchmarking.

**Learning gate:** The owner should be able to explain one complete forward and backward training step (including tensor shapes and loss) before starting a large training allocation. Document questions not yet understood rather than feigning mastery.

---

## 8. Milestone roadmap and explicit acceptance gates

### M0 — Repository audit and baseline freeze (no GPU training)

**Actions:** fork, license/notice check, inspect README/code/config/data links, choose exact commit SHA, inspect current scripts and model configs; record parameter count and tokenizer; create `PROJECT_PLAN.md`, `AGENTS.md`, source inventory and initial provenance policy. Record actual GPU data-access limitations.

**Deliverables:** fork linked to upstream, pinned baseline SHA, implementation map, source/licence audit, initial README and reproducible local no-training environment.

**Exit criteria:** Every intended baseline script and data dependency is identified; no unlicensed dataset assumptions; all decisions and unresolved issues recorded. Do not start M1 without this.

### M1 — Transformer fundamentals and CPU unit checks

**Actions:** trace input-to-loss, inspect tokenizer and chat formatting, add tests for shapes/masks/loss, inspect model instantiation and save random checkpoint, implement tiny deterministic synthetic step and document results.

**Deliverables:** architecture notes, tensor-shape diagram, learning journal, 1–3 small test scripts and lightweight validation outputs.

**Exit criteria:** tests pass and owner explains how token inputs produce gradients. CPU checks do not count as successful GPU training.

### M2 — Cluster readiness and GPU training smoke

**Actions:** seek permission, create separate cluster workspace and isolated env, verify CUDA-enabled PyTorch within a short GPU allocation, perform one short actual forward/backward/update run, capture VRAM/time; test checkpoint/resume with interrupted small job.

**Deliverables:** Slurm templates, exact environment record, smoke logs, resume comparison report, measured short-run resource table.

**Exit criteria:** finite loss, nonzero valid gradients, optimizer update, saved/reloaded checkpoint verified, no login-node overload, hardware/versions recorded. Do not rely on headline runtime estimates.

### M3 — Data audit and frozen evaluation protocol

**Actions:** choose legally usable general-pretraining and instruction datasets; inspect schema/language distribution; hash datasets; produce deterministic splits; prepare pretraining validation loss protocol and SFT instruction/task evaluation prompts with fixed generation settings.

**Deliverables:** data cards, raw/processed hash manifests, audit report, frozen splits and evaluation specification, leakage checks.

**Exit criteria:** provenance/licence questions resolved sufficiently for intended private use, evaluation fixed *before* training, and token counts known.

### M4 — Reproduce baseline pretraining from scratch

**Actions:** pin random initialization, choose hyperparameters after M2 throughput profiling, perform a finite, logged training run in Slurm, checkpoint at declared steps and record training/validation losses and tokens seen.

**Deliverables:** immutable `random-init` and `pretrain-baseline` checkpoints; optional intermediate checkpoints; metrics JSONL, plots and run manifest; failure/recovery report.

**Exit criteria:** genuine training run completed under specified data/compute budget, model loss is finite, validation measured on held-out data, lineage and checkpoint load/restart verified. **No mandatory loss target or quality claim is set in advance.**

### M5 — Reproduce baseline full SFT

**Actions:** inspect and validate SFT formatting/masking; initialise **only** from our M4 pretrained checkpoint; run instruction tuning on accepted dataset under measured resource budget; log steps and validation; preserve post-SFT checkpoint.

**Deliverables:** `sft-baseline`, its full parent/pretraining provenance, training curves and generated responses under identical controlled prompts.

**Exit criteria:** SFT weights load, train and generate; dataset masking verified; no checkpoint mix-up; evaluations recorded even if conversation quality is poor.

### M6 — Baseline evaluation and methodological review

**Actions:** compare `random-init`, `pretrain-baseline` and `sft-baseline` on frozen prompts and suitable independent metrics. Quantify what changed; independently inspect a sample of outputs; disclose weak/failed cases and sample size; compare compute/VRAM based on logs.

**Deliverables:** versioned evaluation report; plots; model cards; model response gallery; limitations and error taxonomy; checkpoint comparison table.

**Exit criteria:** at least one reproducible quantitative comparison and a human-readable qualitative analysis with failures; no leakage or cherry-picked-only showcase claims.

### M7 — Select exactly one original research question (decision gate, not predetermined)

**Actions:** review M0–M6 evidence and available GPU time, then write `docs/research-decision.md` with (a) motivating observation, (b) precise falsifiable hypothesis, (c) controlled baseline, (d) independent variable(s), (e) metrics, (f) compute estimate and stop conditions, (g) data/licensing implications and (h) risk of overclaiming. Approval required before substantive new runs.

**Candidate themes, explicitly NOT commitments:**
- **Dataset quality vs quantity:** matched token budget / compute controls, contamination-aware splits, held-out loss and tasks.
- **SFT data composition:** compare instruction subsets or formats and quantify transfer/regression.
- **Training efficiency:** compare mixed-precision or attention implementation under same model/data/steps with quality checks.
- **Model configuration:** targeted depth/width/context variation with comparable parameter/compute budgets.

**Exit criteria:** one hypothesis is selected with feasible experiment design, and reasons for rejecting alternatives are recorded.

### M8 — Execute and report original experiment

**Actions:** pre-register configurations and metrics, run controls and selected variants, repeat across seeds if feasible, record model/data/compute identity and failures, evaluate against frozen test. Interpret uncertainty and resource limitations.

**Deliverables:** true experimental report, plots, data/config manifests, checkpoint identifiers and optional upstream-ready changes where genuinely generalisable.

**Exit criteria:** experiment supports a measured conclusion or an honest inconclusive finding. No requirement to show an improvement; null results count as research if methodologically sound.

### M9 — Public-facing showcase, separately permissioned

**Actions:** inspect dataset/model-weight redistribution rights and hosting constraints, export only authorised checkpoints or recorded outputs; implement (a) checkpoint comparison, (b) real training charts, (c) research methods/results, (d) optional live inference. Write model card with limitations. Publish project links on portfolio/LinkedIn only after smoke/security checks.

**Deliverables:** accessible demo/case study; provenance links; optional Hugging Face model; transparent recorded-output fallback; short demo video and resume-ready language tied to actual results.

**Exit criteria:** users can see genuine outputs and real results; live features clearly indicate availability and limitations; no fabricated metrics, exposed secrets, or unsupported claims.

---

## 9. Evaluation protocol (minimum credible baseline)

### 9.1 Separate what is measured

| Domain | Measure | Interpretation and caveats |
|---|---|---|
| Pretraining | Validation next-token cross-entropy, perplexity where appropriate | Dataset/tokenizer-specific language modelling fit; not conversational or factual correctness |
| SFT | Held-out assistant-token loss and controlled instruction tasks | Formatting/instruction adaptation; results depend on dataset/prompts |
| Generalisation | Frozen unseen prompts; reproducible scoring on predeclared tasks | Must report sample size, task boundaries, and contamination risks |
| Human qualitative | Matched prompt outputs with fixed decoding config; blinded rating if feasible | Descriptive, not statistically general performance |
| Systems | Tokens/sec, steps/sec, peak GPU memory, wall-clock time, failures | Hardware/precision/sequence-length/batch- and warmup-dependent |
| Lineage | SHA-256 and run/config IDs; parent checkpoint hash | Reproducibility evidence, not proof of correctness |

### 9.2 Evaluation safeguards

- Use the same prompts and comparable decoding settings when comparing model checkpoints; do not pretend random-init is a useful conversational baseline.
- Fix temperature/top-p/top-k/max output tokens/stop tokens, and record whether sampling stochasticity is enabled. Repeat seeds or prompts where variability matters.
- Keep **validation** used for tuning separate from final test data; don't keep selecting hyperparameters on a repeatedly inspected held-out set.
- Compare losses only under the same tokenizer, token masking and dataset/measurement definitions. If tokenizers change, consider token-normalised alternatives such as bits-per-byte.
- For prompt examples, include successes, ambiguous cases and failures; clearly label curated examples vs representative sampling.
- Do not use an LLM judge as the sole ground truth. If LLM-based scoring is added, version judge prompts/model and audit human agreement.
- Never interpret lower training loss alone as improved instruction-following, reasoning, safety or general knowledge.

### 9.3 Run manifest minimum

For every saved run, preserve fields equivalent to:

```yaml
run_id: unique-immutable-id
stage: random-init | pretrain | sft | evaluation | research
status: proposed | executed | failed | interrupted | resumed
code_commit: <exact-sha>
upstream_base_commit: <exact-sha>
model_config_sha256: <hash>
tokenizer_sha256: <hash>
dataset_manifest_sha256: <hash>
training_split_id: <version>
validation_split_id: <version>
parent_checkpoint_sha256: <hash-or-null>
seed: <integer>
precision: <actual-mode>
global_batch_tokens: <measured-or-derived>
optimizer_and_schedule: <versioned-config>
slurm_job_ids: [<actual-ids>]
gpu_device_and_mig: <actual-identification>
framework_cuda_driver: <exact-versions>
training_steps_completed: <actual>
tokens_processed: <actual>
checkpoint_sha256: <hash-or-null>
metrics_artifact_sha256: <hash>
limitations: <truthful-notes>
```

These placeholders must never be published as completed facts. The schema may be implemented in JSON instead of YAML; the fields matter more than representation.

---

## 10. Checkpoint and artifact policy

- Treat `random-init`, `pretrain-baseline`, `sft-baseline`, and research variants as separate immutable identities with SHA-256 digests and readable model cards.
- Model checkpoint files alone may not suffice for exact resume; store complete training-state checkpoints separately from lightweight inference/export checkpoints.
- Saving final weights with `torch.save` does not establish reproducibility without configurations, tokenizer, data lineage and code revision.
- Preserve last-known-good and periodic checkpoints; never overwrite baseline artifacts to make new experiments look better.
- Make clean, safe exports into a separate `public-release/` staging area only after licence/privacy checks; keep raw data and credential-bearing operational logs private.
- Use an artifact index mapping run IDs to files, hashes, sizes, stage, parent and storage locations; back up high-value checkpoints outside ephemeral compute-node storage.
- Evaluate any converted/quantized public format against canonical PyTorch outputs to document numerical/behavioural differences.

---

## 11. Proposed public showcase (planned, after training)

**Working title:** “MiniMind Lab — Train, Compare, Understand.” A separate research project with a clearly attributed MiniMind upstream foundation, linked from the existing portfolio. Do not implement the full web app during early training milestones.

### 11.1 Product components

**A. Model playground (live only when backed by actual inference):** text prompt, checkpoint selection, generation controls with safe limits, output latency, visible model version/limitations; honest loading and unavailable states. Untrained stage primarily educational and may use recorded examples.

**B. Side-by-side checkpoint comparison (centre-piece):** same prompt to `pretrain-baseline` and `sft-baseline`, optionally random-init; identical settings, genuine recorded or live outputs; display exact checkpoint IDs. Include genuine examples where SFT is not better.

**C. Training timeline:** actual loss curves, training/validation, number of tokens, learning rate, checkpoint milestones; charts must derive from run metrics with source identity, not fabricated values.

**D. Research notebook:** hypothesis, methods, variables, controlled results, uncertainties, compute cost and failures; downloadable paper/report only if genuine.

**E. Architecture explorer (optional):** tokeniser, tensor shape and Transformer internals illustrated accurately; attention heatmaps only if implementation actually captures them and caveats are explained.

### 11.2 Hosting boundaries

- NUS institutional GPUs are for approved **training/evaluation**, not assumed available for public serving. Do not expose cluster ports to the internet.
- Investigate independent hosted CPU/GPU inference, eligible demo platforms or browser inference later; verify current costs/quotas/terms rather than promise free hosting.
- **Fallback**: public precomputed, genuine model outputs and static training metrics can remain viewable even when live inference is unavailable. Clearly label recorded vs live modes.
- Public interactive demo must consider rate limiting, maximum tokens, request logging/privacy disclosure, denial-of-service limits, content policy and operating costs. The model is experimental and may produce offensive, inaccurate or unsafe responses; display a clear limitation notice and implement reasonable protective controls.
- Keep the website small and responsive. Never send unredacted prompts or private datasets to analytics without consent.

### 11.3 Evidence for LinkedIn and resume

- Link to repository, demo, methodology, model card and exact checked checkpoint/run artifacts where public.
- A 45–60 second demonstration may show model architecture, training curve, matched checkpoint prompts and honest experimental results.
- Resume bullets must name **implemented work and measured effects only**. A fork, training script run or dashboard is not inherently original research; distinguish upstream code from personal modifications.

---

## 12. Potential technical risks and mitigations

| Risk | Prevention / response |
|---|---|
| SFT “works” but model has poor general chat quality | Scope expectations for 64M; publish qualitative and quantitative limits; avoid fake success claims. |
| GPU allocation is refused or limited | Confirm policy before training; scale down data/context/model; document alternative authorized cloud option rather than bypass rules. |
| Inadequate time or disk on Slurm | Measured microbenchmark, checkpoint intervals, restart test, storage inventory, bounded allocations. |
| Mixed-precision instability | Run finite-loss/gradient checks, monitor nonfinite values; use a stable fallback precision. |
| Silent checkpoint/data mix-up | Hashes, explicit parent IDs, artifact index and resume assertions. |
| Dataset licensing/PII ambiguity | Do not download/use/publish until reviewed; replace dataset if unresolved. |
| Evaluation contamination | Freeze splits, check duplicates, avoid tuning on test data, document unavoidable uncertainty. |
| Training curves look good but output is poor | Track task-based and matched-prompt evaluation; do not infer capability from loss. |
| Public serving becomes costly/unreliable | Static recorded-demo mode, on-demand inference when feasible, explicit uptime status. |
| Public demo misuse or privacy exposure | Token/request caps, sanitised logs, warning copy, limited hosting, no institutional inference service. |
| Upstream changes invalidate tutorials | Pin commit and dependency versions; record migration separately. |
| Codex alters too much at once | Small, reviewable milestones with explicit approval and regression checks. |

---

## 13. Working rules for Codex (`AGENTS.md` seed)

1. Read this entire plan, upstream README, current `AGENTS.md` if any, Git status and active milestone before editing.
2. **Only perform the currently approved milestone.** Do not skip ahead to training, datasets, research or website because later stages appear in the plan.
3. First give a concise implementation proposal and list file changes; use small commits/diffs and preserve upstream behaviour unless a tested deviation is justified.
4. Never invent results, hardware numbers, licences, costs, training duration, benchmark improvements, accepted PRs or deployment state. Separate *planned*, *executed*, *verified*, and *reported*.
5. Keep code/environment/data/checkpoint provenance and write tests for changed behaviour.
6. Do not silently alter official dataset splits, tokenizer, pretrained weights or training configs after baseline freeze; document new experiment variant.
7. Do not run network downloads, GPU batch jobs, expensive jobs, services, public deployments, or material publication without explicit owner approval. Especially **never train on login nodes**.
8. Do not push, open a public PR, upload checkpoints or commit large/private data automatically. The owner approves staging/commit/push/release steps.
9. Preserve upstream licence, attribution, and exact source history; do not represent inherited MiniMind functions as original implementations.
10. Use specific accepted evidence to claim task completion: test commands/results, output files/hashes, logs and actual run status; a successful command return does not automatically imply model quality.
11. If a requirement conflicts with cluster policy, data licensing or reproducibility, stop the risky action, document the issue and propose an allowed alternative.
12. Update progress log/decision register after each milestone so future Codex conversations can resume without repeating failures.

### Standard Codex milestone handoff format

```text
Milestone / objective:
Approved scope:
Relevant code commit and clean/dirty Git status:
Files inspected:
Planned modifications:
Validation executed and outcomes:
Outputs / checkpoints / hashes:
Known limitations / blocked assumptions:
Owner decisions required:
Suggested next milestone (not executed):
```

---

## 14. Decision gates still open

**Do not block writing the plan on these**, but do block the corresponding actions until they are resolved:

| Open question | Decide when | Default until resolved |
|---|---|---|
| Which exact MiniMind commit/config? | M0 | Inspect current upstream; planning reference only |
| Dataset files and exact licensing? | M0/M3 | No downloads or training-data publication |
| Is NUS SoC resource use authorised for this independent work? | Before M2 | No GPU job |
| GPU family, Slurm partition and training duration? | M2 profiling | A100-40 as provisional, not guaranteed |
| How many pretraining/SFT tokens/steps? | After data audit and throughput | Unspecified; do not promise upstream timing |
| Do we change tokenizer, architecture, or scaling? | After M6 | No, reproduce baseline first |
| Which research hypothesis? | M7 | **Intentionally open** (confirmed Option E) |
| Will checkpoints be publicly downloadable? | Before M9 | No until rights/security review |
| Which deployment platform and budget? | M9 planning | Recorded-output fallback; no always-on GPU promise |
| Public demo target date? | Following measured progress | No deadline claimed |

---

## 15. Immediate first session — M0 only

**Objective:** Discover and freeze the upstream baseline without downloading datasets or launching training.

**Sequence:**

1. Confirm the intended new fork/repository name and inspect `git status`; verify whether a fork already exists.
2. Fetch upstream metadata; document exact commit SHA, licence, Python requirements, scripts and dataset links; compare the current code with this planning reference.
3. Inspect `model/model_minimind.py`, tokeniser, `train_pretrain.py`, `train_full_sft.py`, `trainer_utils.py`, `eval_llm.py` and checkpoint/resume paths. Trace input/output and actual config values.
4. Instantiate model **only if lightweight and authorised**, record parameter count and verify whether architecture is 64M under the selected config.
5. Audit documented data sources and mark unresolved licence/privacy points before download.
6. Add or adapt a project-specific `AGENTS.md` and a concise M0 progress handoff, without modifying training behaviour.
7. Run only safe lightweight tests/inspection. Report results and stop for review before M1.

### Initial Codex instruction (copy into a new session when ready)

> Read `docs/PROJECT_PLAN.md` in full. We are starting **Milestone M0 only** of an independent MiniMind Lab fork: general-purpose dense ~64M LLM, from random initialisation through pretraining and SFT, with NUS GPU training later and no research hypothesis yet. Inspect Git status, actual upstream HEAD, licence, model/tokenizer/config code, pretraining/SFT/resume scripts, dependencies and dataset sources. Pin a reproducible upstream base commit and draft an implementation map, attribution/data-risk notes, plus project-specific `AGENTS.md`/M0 handoff. Avoid modifying model/training algorithms; do not download datasets/weights, submit Slurm jobs, run heavy workloads, deploy a demo, or commit/push without approval. Report exact source-derived facts separately from assumptions, list any decisions needed, and stop after M0.

---

## 16. Document governance

- **v1.0 (3 December 2026):** Authorised project direction and boundaries recorded from user decisions: Option A general conversational LLM; NUS cluster primary compute; Option E baseline-first research selection; separate from LedgerLens; public model comparison/research showcase planned.
- **Update rule:** Add dated change-log entries with decision owner, reason, old/new value and impacted milestones. Never silently rewrite old measured results or mark planned tasks completed.
- **Authority hierarchy:** current explicit owner decision + institutional rules + verified repository/file/runtime evidence > assumptions in this document. When facts change, propose a versioned amendment for owner review.
- **Related external references:** upstream [repository](https://github.com/jingyaogong/minimind), [English README](https://github.com/jingyaogong/minimind/blob/master/README_en.md), [pretraining script](https://github.com/jingyaogong/minimind/blob/master/trainer/train_pretrain.py), [SFT script](https://github.com/jingyaogong/minimind/blob/master/trainer/train_full_sft.py). The earlier LedgerLens v9 handover informs *operational context only*, and is not a MiniMind training result.

### M0 decision record — 3 December 2026

Under the owner's M0 kickoff, the planning reference became the Lab's pinned source baseline at `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`. The local checkout and both GitHub HEADs agreed. The dense model and bundled tokenizer are selected for M1 and later baseline stages. See the [M0 audit](M0_AUDIT.md) for verification, the source-derived parameter count, and remaining runtime and dataset gates.

The pinned README's headline note and its mini-run cost table describe different scopes. Treat both as upstream references and estimate Lab timing only after approved profiling.

M0 inspection and documentation are complete. M1 awaits explicit owner approval.

### M1.1 decision record — 3 December 2026

The owner accepted M0 at `8a8e9ec1077c3e7a65dd68c1cdd8b8df48193487` and approved M1.1 only, including the specified runtime and dependency downloads. The Windows CPU environment was set up with CPython 3.10.22 and a resolved, verified uv lock. The upstream source pin remains `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`. See the [M1.1 environment handover](M1_1_ENVIRONMENT.md) for commands and observed results.

M1.1 is complete. The broader M1 learning and runtime checks remain open. M1.2 awaits explicit owner approval.

### M1.2 decision record — 4 December 2026

The owner accepted M1.1 at `48c16a6696e00ff40b95200a853af492f6a7d26e` and approved M1.2. The bundled tokenizer was validated offline using the locked Windows CPU environment. Thirteen synthetic text cases and eight chat-template cases ran, and 11 automated tests passed. The upstream source pin and locked dependencies are unchanged. See the [M1.2 tokenizer handover](M1_2_TOKENIZER.md) for the experiments and owner learning questions.

M1.2 is complete. Owner learning review and M1.3 model instantiation are separate. The broader M1 remains open.

### M1.3 decision record — 4 December 2026

The owner accepted M1.2 at `7e21b83a22d4f0ec08331833e9dce346a8138244`, completed the tokenizer learning review and authorized M1.3. The original native dense model constructed on CPU with 63,912,192 unique trainable parameters, matching the M0 calculation. The local checks confirmed tied weights, rotary buffers and repeatable sampled initialization. Nineteen tests passed, including the tokenizer regression suite. See the [M1.3 model structure handover](M1_3_MODEL_STRUCTURE.md) for measurements and learning questions.

M1.3 is complete. The broader M1 remains open. M1.4 forward-pass checks require separate owner approval after the learning review.

### M1.4 decision record — 5 December 2026

The owner accepted M1.3 at `bf91206d9216d2bd46bf75064e104eda0f0139ba`, completed the learning review and authorized M1.4. The first native CPU forward on the ten-token example produced finite logits of shape `[1,10,6400]`. The eight block outputs preserved width 768, repeated logits matched exactly, and fingerprints of all 90 unique parameter tensors were unchanged. All 26 tests passed. See the [M1.4 forward-pass handover](M1_4_FORWARD_PASS.md) for the trace, measurements and short learning review.

M1.4 is complete. The broader M1 remains open. M1.5 requires separate owner review and approval.

**End of planning document.**
