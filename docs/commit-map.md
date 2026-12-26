# Commit map (history rewrite, 2026-12-20)

On 2026-12-20, before the repository was first published, its history was rewritten with `git filter-repo` to remove a private planning note, personal details, and wording that referred to them or to local tool configuration. Nothing else changed: each rewritten commit was compared with the original, file by file, and differs only in those removals; authors, dates and messages are unchanged (hashes in messages were updated).

Commit hashes cited in documents and results written before this date, including the `COMMIT` files of the Kaggle code bundles and the `commit` fields of job results, refer to the original commits. This table gives the matching commit.

| Original | Now | Date | Subject |
|---|---|---|---|
| dbcc9b1 | c9a8d3e | 2026-12-19 | Add literature notes, decisions log and pre-registered protocol v2 |
| 3f73d88 | 41bcafc | 2026-12-19 | Phase 1 data checks: split counts, duplicate check, protocol amendment A1 |
| d29d1ff | f464bb5 | 2026-12-20 | Kaggle setup: environment check job, decision D16 |
| be42a84 | 365903f | 2026-12-20 | Data module piece 1: load splits and scale to [0, 1], with tests |
| a5e5bb2 | 343a871 | 2026-12-20 | Data module piece 2: normalisation, with tests |
| bd2bf48 | e853e89 | 2026-12-20 | Data module piece 3: augmentation (amendment A2) and seeded loaders |
| 2329379 | be9034e | 2026-12-20 | Run the test suite on Kaggle: 41/41 pass on torch 2.11 / torchvision 0.26 |
| 1e4204a | dfe7ac7 | 2026-12-20 | Phase 1 GPU timing on Kaggle, decision D17 |
| b1be74c | 18570f8 | 2026-12-20 | Protocol amendment A3: custom CNN architecture |
| 0ff78ac | e3a3951 | 2026-12-20 | Models: custom CNN (amendment A3), ResNet18 head, Grad-CAM targets |
| 2c9b14b | dad886e | 2026-12-20 | Time the custom CNN and ResNet18 on Kaggle in one session |
| df8e8a2 | 78ba613 | 2026-12-20 | Check the ImageNet weights' SHA-256 before loading; decision D18 |
| 871a0c8 | 75d5a44 | 2026-12-20 | Test the ImageNet weights download on Kaggle (D18) |
| 7e577b9 | 6051b0c | 2026-12-20 | Phase 1 review fixes; protocol amendments A4 and A5 |
| 8a9464a | fd73eeb | 2026-12-20 | Implement A4: mean pooling in both models, seeding and strict mode |
| afba3b6 | 078f601 | 2026-12-20 | A4: Kaggle determinism result, correction, strict-mode self-check |
| 7f53baa | 8531c7b | 2026-12-20 | A4: strict-mode self-check proven on the Kaggle GPU |
| e2810af | 26e9a2d | 2026-12-20 | Protocol amendment A6: training loop details |
| d571a83 | 276e502 | 2026-12-20 | Training loop per amendment A6 |
| 55d39c2 | a4c454f | 2026-12-20 | Kaggle job: A6 resume check on the GPU |
| 9ee25da | c01b013 | 2026-12-20 | A6: GPU resume check passed on Kaggle; driver field fix |
| 70fb843 | 6566f98 | 2026-12-20 | A6: Joseph confirmed the two implementation details |
| ddf6c95 | 215ff41 | 2026-12-20 | Kaggle job script for the 9 learning-rate runs (not yet run on Kaggle) |
| 330676a | 747c205 | 2026-12-20 | Learning-rate choice per protocol Section 4, with tests |
| 5bebb72 | 0d7df65 | 2026-12-20 | Pre-push cleanup: pin requirements, local tool config out of .gitignore, generalise D5/D8 wording |
| a75758b | 077a478 | 2026-12-20 | MIT licence; drop unused dependencies (medmnist, pandas, pyyaml) |
| 5e040e9 | c58a355 | 2026-12-20 | README: aims, status (no results), setup, data credits, licence |
| 6eec547 | ed06af6 | 2026-12-20 | Learning-rate runs: Kaggle results, choice per Section 4, record in protocol |
| 35cbb4d | b428f9f | 2026-12-20 | Seeds settled: 3 per configuration, as in the protocol |
