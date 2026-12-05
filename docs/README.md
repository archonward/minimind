# MiniMind Lab

MiniMind Lab is an independent study of how a small conversational language model learns. The planned baseline uses the dense MiniMind-3 model, starting with randomly initialized weights, followed by next-token pretraining and full supervised fine-tuning. NUS SoC is the intended training environment, subject to institutional permission and owner approval.

The M0 source baseline is `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98` from Jingyao Gong and the MiniMind contributors. Lab documentation lives under `docs/`. The repository's root READMEs and [Apache 2.0 licence](../LICENSE) are the upstream originals. [Pinned upstream source](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98)

- [Project plan](PROJECT_PLAN.md) records the goals, milestone gates, and evidence requirements.
- [M0 technical audit and handover](M0_AUDIT.md) records the commit, configuration, training paths, dataset evidence, and decisions still open.
- [M1.1 Windows CPU environment](M1_1_ENVIRONMENT.md) records the locked setup, recreation commands, and validation results.
- [M1.2 tokenizer fundamentals](M1_2_TOKENIZER.md) records the local tokenizer experiments, regression tests, and owner learning questions.
- [M1.3 model structure](M1_3_MODEL_STRUCTURE.md) records the verified parameter count, weight tying, initialization and CPU storage measurements.
- [M1.4 forward pass](M1_4_FORWARD_PASS.md) records the observed CPU tensor shapes, logits, parameter checks, and a short learning review.
- [AGENTS.md](../AGENTS.md) defines the rules for work in this repository.

M0 and M1.1–M1.4 are complete. M1.5 awaits owner review and explicit approval. Dataset acceptance, training, and the showcase are future work.
