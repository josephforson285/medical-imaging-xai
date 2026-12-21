# Paper outline (D19: MIDL full-paper template, preprint)

Working title: *A pre-registered comparison of a small CNN and ResNet18 for paediatric pneumonia on PneumoniaMNIST at 224 × 224: discrimination, calibration and Grad-CAM checks.* To settle with Joseph.

Rules: every number, table and figure comes from a committed result file through a script (D2); no result is described beyond what the protocol records; deviations are reported with the results they affect; no clinical claim (Section 1, Scope). Main text about 10 pages; details in appendices. Sources: protocol (P), protocol records (R), reading notes (entry n).

## Front matter
- Title, author (Joseph; affiliation to confirm), abstract (about 200 words; written last, from the generated tables).
- Keywords: chest X-ray, pre-registration, calibration, Grad-CAM, sanity checks, interrater agreement.

## 1. Introduction (about 1 page)
- Problem: small public benchmarks, single runs, unreported test-set reuse and saliency maps read without checks.
- What this study does: a protocol fixed before training (P, D3/D14); five configurations, three seeds; test set used once; calibration; Grad-CAM with a randomisation check and a blinded visual check.
- Contributions, stated as what was done, not as findings.

## 2. Related work (about 0.5 page)
- MedMNIST v2 and MedMNIST+ benchmarks (entries 1, 5); source data (entry 2).
- Calibration and temperature scaling (entry 4).
- Grad-CAM (entry 3); sanity checks (entry 6).
- Agreement statistics and reporting (entries 7–9).
- Shortcut learning in chest X-rays: Zech et al. 2018 (Next to read, 10). **Read before citing.**

## 3. Data (about 0.75 page)
- PneumoniaMNIST, MedMNIST+ 224, official splits, licence CC BY 4.0 (P 2; `results/data_checks/split_counts.json`, `md5.json`).
- Class balance per split; validation 74 % vs test 62.5 % pneumonia (R evaluation).
- Duplicate check (A1; `duplicates.json`): no test leak; 8 validation copies of training images; 3 exact pairs within test.
- Limits: no patient IDs, split not known to be patient-level.

## 4. Methods (about 2 pages)
- 4.1 Models: custom CNN (A3; parameters, MACs), ResNet18 pretrained and from scratch (P 3); input normalisation and the C1–S1 confound.
- 4.2 Training: AdamW, cosine, early stopping, learning-rate choice on validation (P 4, A6; R learning-rate runs); augmentation (A2); determinism (A4).
- 4.3 Evaluation: ROC-AUC primary, thresholds (a) and (b), metrics (P 5, A7); bootstrap and reading rule (P 7, A7).
- 4.4 Calibration: NLL, Brier, ECE, temperature scaling (P 6, A7).
- 4.5 Grad-CAM, border share and cascading randomisation (P 8, A8).
- 4.6 Blinded visual check (A9): items, region R, raters, κ with cluster bootstrap.

## 5. Results (about 3 pages)
- 5.1 Discrimination: table of test metrics per configuration (mean ± SD over seeds); comparison table (estimate, 95 % and 99.17 % intervals, per-seed signs, detectable) (R evaluation). Figure: ROC curves per configuration (`eval_roc`).
- 5.2 Calibration: NLL, Brier, ECE before and after temperature scaling; temperature-effect table (R evaluation). Figure: reliability diagrams with bin counts, before and after temperature scaling (`eval_reliability`, `eval_reliability_ts`).
- 5.3 Cost: parameters, training time per epoch, inference on T4 and laptop CPU (R evaluation; CPU figures rough, stated).
- 5.4 Grad-CAM: cell counts, border share per model and class, randomisation medians (R Grad-CAM). Figures: mean maps, randomisation (`results/figures/`); one displayed-map figure in the main text, the rest in an appendix.
- 5.5 Visual check: agreement table and answer counts (R A9); per model and cell table in an appendix.
- Each subsection closes with "observed, not interpreted" points from the records.

## 6. Discussion and limitations (about 1.5 pages)
- What the comparisons show under the pre-registered reading rule, and what they do not (no equivalence claims; ceiling; validation reuse).
- Sensitivity about 0.99, specificity lower; class-mix shift not tested as a cause.
- Temperature scaling: helped C1 only, detectably.
- Grad-CAM: what passing the randomisation check does and does not show (entry 6, Sec. 6); maps not compared with annotations.
- Visual check: two non-radiologist raters, one a language model; deviations (A9 record, disclosures 1–5).
- Generalisation: one dataset, one source hospital (entry 2), no external test set.

## 7. Reproducibility and deviations (about 0.5 page)
- Code, environment, Kaggle jobs, hashes; every amendment and deviation listed (A1–A9, with which are deviations), and the own errors recorded in the protocol.

## Ethics, AI assistance, acknowledgements
- Public de-identified data, CC BY 4.0 attribution; no new data collected.
- AI assistance: Claude (Anthropic) assisted with code, analysis scripts and writing, and was rater 2 in the visual check; all results were produced by committed code and checked independently.
- Joseph confirms wording.

## Appendices
- A. Learning-rate runs (R learning-rate runs table).
- B. Per-seed results and the balanced-accuracy comparison table (R evaluation).
- C. Custom CNN architecture table (A3; `paper/tables/arch.tex`).
- D. Randomisation table per step (R Grad-CAM).
- E. Displayed Grad-CAM maps, all models (`results/figures/gradcam_displayed_*.png`).
- F. Visual check: full 3 × 3 tables, per model and cell, rater instructions summary (R A9; `docs/a9_rater_instructions.md`).
- G. List of amendments and deviations.

## Open before drafting
1. Title, author line, affiliation (Joseph).
2. Zech et al. 2018 read and cited (2026-12-21). Nixon 2019 for ECE: not read, not cited.
3. Scripts: tables done (`scripts/paper_tables.py`, `scripts/check_paper_tables.py`, 13 tables in `paper/tables/`, 2b7b011 and 1672577; the checker recomputes from the raw files). Architecture table done (e4d1bcc, acdc952). ROC and reliability figures done (`scripts/figures_eval.py`, `scripts/check_figures_eval.py`, bc71630; `results/figures/eval_*.pdf|png`, plotting only from `logits.npz` and `analysis.json`). Tables keep the template's font size; `per_run` and `a9_cells` are `sidewaystable` (needs `\usepackage{rotating}`).
4. Figures contain dataset X-rays: CC BY 4.0 attribution and a note of changes in the captions.
5. ImageNet terms of access (D18) before stating the use of pretrained weights.
6. Number macros done: `scripts/paper_numbers.py` writes `paper/numbers.tex` (`\pn{key}`; an undefined key stops the build); `scripts/check_paper_numbers.py` recomputes every value from primary inputs and refuses any number typed in `main.tex` outside 48 allowed design-setting contexts. After a change to `main.tex` that adds a number: a macro, or an allowed context with its reason. Regenerate with `--force` from a clean tree after any result or script change.
7. Draft status (2026-12-21): Introduction, Related work, Data, Methods, Results, Discussion and Reproducibility drafted (`paper/main.tex`; Results observed, not interpreted; 112 macros, 40 verbal claims tested by `check_paper_numbers.py`; Appendix C adds secondary metrics and confusion counts); abstract drafted (214 words); full draft complete apart from TODOs (affiliation, ImageNet terms, availability, weights hosting, AI statement); Zech et al. 2018 (notes entry 10) and He et al. (entry 11; torchvision ResNet18 uses option-B shortcuts, stated in Methods) read and cited. 34 pages. Compiles without warnings (`latexmk -pdf -outdir=<scratch> main.tex` in `paper/`). Header set to "Preprint, not peer reviewed" (the class default claims PMLR). Template footer states "CC-BY 4.0" for the paper: Joseph to confirm. Vangala et al. bib entry checked against the PDF (2026-12-21). Bib entries marked VERIFY: published versions of MedMNIST v2 and Grad-CAM.
