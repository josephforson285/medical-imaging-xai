# Decisions log

Each entry has an ID, a date, a status (**proposed**, **accepted**, **superseded**) and the reasoning behind it. Proposed entries become accepted only once Joseph agrees. When a decision changes, add a new entry that supersedes the old one; do not edit the old one.

---

## D1. Final write-up is a short paper in a conference template
- **Date:** 2026-12-19 · **Status:** proposed; length and template superseded by D19 (2026-12-21)
- **Decision:** the main deliverable is a 4–6 page LaTeX paper in a medical-imaging conference style (IEEE ISBI or MIDL short-paper template). The README links to the paper.
- **Planned sections:** Abstract, Introduction, Related work, Data (with provenance and known issues), Methods (with the maths), Experimental protocol, Results, Explainability, Calibration, Limitations and ethics, Reproducibility, References.
- **Why:** reads as research, not as a coursework report. The format makes us cite prior work and state limitations and how to reproduce the results, which project reports often leave out.
- **To check:** the current page limits and templates for ISBI and MIDL on their official sites. We pick one template once that is checked.
- **Build:** locally with `pdflatex`/`latexmk` (already installed). No paid service.

## D2. Every number and figure in the paper comes from code
- **Date:** 2026-12-19 · **Status:** proposed
- **Decision:** training and evaluation scripts write results to `results/metrics/*.json`. A script turns those into LaTeX tables and figures. No result is typed into the paper by hand.
- **Why:** numbers copied by hand drift away from the runs, and errors such as percentages that do not sum to 100 go unnoticed.

## D3. The protocol is pre-registered before any training
- **Date:** 2026-12-19 · **Status:** accepted through D14 (status updated 2026-12-20 after the Phase 1 review)
- **Decision:** after the literature review and before the first training run, add a protocol entry here. It fixes the comparisons (custom CNN vs ResNet18; augmentation on vs off), the primary metric, the secondary metrics, the number of seeds and the statistical reporting. If we deviate from it later, we report the deviation openly in the paper.
- **Why:** this stops us choosing analyses after seeing the results.
- **Pending:** the primary metric (candidates: ROC-AUC, balanced accuracy). We decide it after reading the literature.
- **2026-12-19:** draft written in `docs/protocol.md` (proposes ROC-AUC as primary). Frozen by a git commit before the first training run.

## D4. Repeated runs with different seeds; uncertainty is always reported
- **Date:** 2026-12-19 · **Status:** proposed
- **Decision:** run each configuration with several seeds (3–5, depending on Colab time) and report mean ± standard deviation. *(Settled 2026-12-20: 3 seeds, protocol Section 4.)* Add bootstrap confidence intervals for the final test-set metrics.
- **Why:** a single run cannot tell a real difference from run-to-run noise.

## D5. The test set is used once, at the end
- **Date:** 2026-12-19 · **Status:** accepted (project rule; protocol Section 5)
- **Decision:** model selection, early stopping, thresholds, hyperparameters and temperature scaling all use the validation set only. The test set is evaluated once, after every choice is frozen.

## D6. Metric code is tested against a reference implementation
- **Date:** 2026-12-19 · **Status:** proposed
- **Decision:** `pytest` tests check our metrics against scikit-learn on known inputs. Any result that contradicts another result is treated as a bug until shown otherwise.
- **Why:** a bug in evaluation code produces numbers that look plausible on their own. Testing against a reference, and checking results against each other, catches it before it reaches the paper.

## D7. Dataset: PneumoniaMNIST (MedMNIST+)
- **Date:** 2026-12-19 · **Status:** accepted through D14, protocol v2 Section 2 (status updated 2026-12-20 after the Phase 1 review). Split sizes, licence (CC BY 4.0) and source checked in Phase 1 (D15, D16).
- **To check:** the split sizes, the licence and the source dataset, against the MedMNIST v2 paper and https://medmnist.com/.

## D8. Repository presentation
- **Date:** 2026-12-19 · **Status:** accepted
- **Decision:** the public repository contains only project material; local tool configuration stays outside it, and commits carry no co-author lines. *(Wording generalised 2026-12-20, before the first push.)*

## D9. Nothing is "done" until it has been reviewed
- **Date:** 2026-12-19 · **Status:** accepted
- **Decision:** every deliverable passes a review before it counts as finished:
  - **Code:** tests pass; the change is reviewed for bugs and clarity.
  - **Results:** checked for internal consistency (totals, contradictions, matching figures and tables).
  - **Writing:** every claim cited or labelled; read once purely for clarity and length.
  - **Milestones** (end of each phase, final paper): an independent review that has not seen our reasoning, so it isn't biased by it.
- **Why:** the aim is work that holds up as a professional product, not just work that runs.

## D10. Findings from the first two papers (feeds D3 and D7)
- **Date:** 2026-12-19 · **Status:** proposed
- PneumoniaMNIST is imbalanced (about 74 % pneumonia in training, 62.5 % in test; Kermany et al., 2018). Report balanced accuracy, sensitivity, specificity and PR-AUC alongside AUC; test class-weighted loss.
- MedMNIST v2's "224" baselines are upsampled 28×28 images. Our 224 data come from MedMNIST+; compare to baselines only at matching settings.
- Check whether the train/val split is patient-level before trusting validation scores.

## D11. Compute setup: local development, Colab GPU through VS Code
- **Date:** 2026-12-19 · **Status:** accepted (tested 2026-12-19); GPU part superseded by D16 (2026-12-20)
- **Local (laptop, CPU):** write code, run tests and short runs on 28×28 images, use git. Environment: `uv` virtual environment with the CPU-only PyTorch build (PyTorch publishes wheels for the laptop's Python 3.14, checked with `pip index`).
- **GPU:** Colab, through the official Google Colab extension for VS Code (already installed). Same notebook, kernel runs on a Colab GPU.
- **Code reaches Colab** by `git clone`; results and checkpoints go to Google Drive. Training resumes from checkpoints, because free sessions can disconnect.
- **Fallback:** Colab in the browser, then Kaggle.
- **Test result** (`notebooks/00_colab_check.ipynb`): Tesla T4 (15 GB), Python 3.13, torch 2.11 + CUDA; Drive mount and write work; outputs save to the local notebook. Still untested: behaviour on disconnect.
- **Version gap:** local torch 2.16 / Python 3.14 vs Colab torch 2.11 / Python 3.13. Code must run on both; no features newer than torch 2.11.
- **Correction (2026-12-20):** the local `.venv` runs Python 3.13.18, not 3.14 (`.venv/pyvenv.cfg`, created 2026-12-19). Torch 2.16 locally is unchanged.

## D12. Findings from Grad-CAM and Guo et al. (feeds D3)
- **Date:** 2026-12-19 · **Status:** proposed
- Grad-CAM runs on the 224 data only; at 28×28 the last ResNet18 feature map is too small to localise (to confirm in code). The custom CNN keeps a spatial feature map of at least 7×7 before pooling.
- Binary head with one logit z: Grad-CAM uses z for pneumonia and −z for normal. Target layer reported (ResNet18: last block of `layer4`).
- Add a weight-randomisation sanity check for Grad-CAM (Adebayo et al., 2018; to read).
- Calibration: temperature scaling fitted on validation NLL; report ECE, Brier and NLL before and after. Binning (number of bins, max-confidence vs P(pneumonia)) fixed in the protocol.
- The class-mix shift between validation (≈74 %) and test (62.5 %) may limit temperature scaling; reported either way.

## D13. Findings from MedMNIST+ (feeds D3, D7)
- **Date:** 2026-12-19 · **Status:** proposed
- Reference baseline: Doerrich et al. ResNet-18, end-to-end, 224: ACC 91.13 ± 0.96, AUC 98.04 ± 0.30 (3 seeds). Compare only at a matching setup.
- Default training recipe for ResNet18, unless the protocol says otherwise: AdamW, lr 1e-4, cosine schedule, batch 64, ≤100 epochs, early stopping on validation.
- Develop at 64/128; final runs at 224. One preprocessing pipeline for all models.
- Seed variation (ACC sd 1–3 points) confirms D4: at least 3 seeds.
- Patient-level split is not documented; reported as a limitation unless we can verify it.

## D14. Protocol v2 accepted (completes D3)
- **Date:** 2026-12-19 · **Status:** accepted
- **Decision:** `docs/protocol.md` v2 is the study protocol, after an independent review and revision. Settled: ROC-AUC primary; C1 vs R1 the primary comparison; no class weights; configurations C1, C2, R1, R2, S1; learning rate chosen per model on validation; 3 seeds (5 possible by amendment after Phase 1 timing); augmentation as specified.
- **Changes:** amendments before test results, deviations after; both logged in the protocol's Section 10.
- **Pending:** git commit to freeze it; custom CNN architecture added by amendment in Phase 2.
- **Update 2026-12-20:** frozen in commit dbcc9b1; the custom CNN architecture was added in Phase 1 as amendment A3.

## D15. Duplicate check by correlation (protocol amendment A1)
- **Date:** 2026-12-19 · **Status:** accepted
- **Decision:** exact duplicates by SHA-256; near-duplicates by zero-mean normalised cross-correlation at 64×64, ρ ≥ 0.98, with a threshold sweep (Vangala et al., arXiv:2610.00421, preprint). Replaces perceptual hashing; details in `docs/protocol.md`, Section 10, A1.
- **Why:** on the Kermany chest X-rays a common perceptual-hash setting flagged 93 % of the test split, where pixel-level checks found none (same paper, Sec. II-A, Appendix C).
- **Result** (`results/data_checks/duplicates.json`): no test image duplicates a train or validation image; 8 validation images are exact copies of training images (validation slightly optimistic, stated as a limitation); 18 exact pairs within train and 3 within test (those 3 test X-rays count twice). Patient-level overlap cannot be checked (no patient IDs).

## D16. Kaggle jobs as the main GPU (supersedes the GPU part of D11)
- **Date:** 2026-12-20 · **Status:** accepted (Joseph, 2026-12-20)
- **Decision:** GPU runs are Kaggle jobs, started from the laptop with the Kaggle CLI (`kaggle kernels push`, `status`, `output`). Colab (D11) becomes the fallback.
- **Why:** Colab through VS Code needs Joseph to run each cell [observed in D11's test, not a cited fact]; Kaggle jobs can be started, watched and collected from the terminal [cited: Kaggle CLI docs, https://github.com/Kaggle/kaggle-api/tree/main/docs, kernels.md], so runs and their checks can be automated and repeated.
- **Setup:** CLI 2.2.5 via `uv tool install kaggle --with six` (the package omits its `six` dependency); login by `kaggle auth login`, credentials in `~/.kaggle/`, outside the repo. Data: private Kaggle dataset `josephforson/pneumoniamnist-medmnist-plus`, unmodified copies of the two Zenodo files, with attribution as CC BY 4.0 §3(a)(1) requires. No internet in jobs (except the R1/R2 jobs, D18). Published MD5s are stored in `scripts/check_md5.py`, output `results/data_checks/md5.json` (added 2026-12-20 after the Phase 1 review).
- **Test result** (`kaggle/00_check/`, output `results/env_checks/kaggle_check.json`, 2026-12-20): 2 × Tesla T4 (15.6 GB each); Python 3.13.16, torch 2.11.0 + CUDA 13.0; MD5 of both files matches Zenodo; split and class counts match `results/data_checks/split_counts.json` (0 mismatches).
- **Unknown, not yet checked:** weekly GPU quota and maximum run length (Kaggle's docs pages could not be read from the terminal). Training must checkpoint and resume regardless (D11).
- **Versions:** Kaggle and Colab both run torch 2.11; the rule "no features newer than torch 2.11" stands.
- **Follow-up, test suite on Kaggle (2026-12-20):** all 41 tests of the data module (commit bd2bf48) pass on Kaggle: Python 3.13.16, torch 2.11.0, torchvision 0.26.0, pytest 8.4.2 (job `kaggle/01_tests/`, output `results/env_checks/kaggle_tests.json` and `kaggle_test_output.txt`). The code on Kaggle was checked file by file against bd2bf48 (done interactively on 2026-12-20; the comparison was not saved). Correction (2026-12-20, Phase 1 review): this output was produced by an earlier, uncommitted version of `kaggle/01_tests/run_tests.py`; its `commit` field holds the dataset folder name, because Kaggle had unpacked the archive. The committed script reads a `COMMIT` file instead. Code reaches jobs as a private dataset `josephforson/medical-imaging-xai-code` (licence "other": all rights reserved until the repo licence is chosen). Kaggle unpacks uploaded `.tar.gz` archives, so bundles carry a `COMMIT` file. Only warning: Python's `fork()` DeprecationWarning in the two tests with DataLoader workers, as locally.

## D17. Training setup on Kaggle, from the Phase 1 timing run
- **Date:** 2026-12-20 · **Status:** accepted (Joseph, 2026-12-20)
- **Timing run** (development, not a result; `kaggle/02_timing/`, output `results/env_checks/kaggle_timing.json`, code commit 2329379): ResNet18 at 224, random weights, batch 64, augmentation on, deterministic cuDNN, one Tesla T4, 4 CPUs. GPU compute alone 0.188 s/step (13.9 s per 74-step epoch). Training epoch 14.8 / 15.1 s with 0 loader workers (corrected 2026-12-20 after the Phase 1 review; first written as 15.0 / 15.1), 15.8 / 16.2 s with 2, 17.1 / 18.1 s with 4; validation pass 0.6–0.9 s; peak GPU memory 1.7 GB. One run, 2 epochs per setting: differences of about 1 s may be noise.
- **Reading [reasoned]:** training is limited by the GPU. Data loading alone takes 9.3 s per epoch without workers, but CUDA runs asynchronously, so loading the next batch overlaps with GPU work (15 s measured, not 9.3 + 13.9). Extra workers did not help here.
- **Decision:**
  - `num_workers = 0` for training: fastest in this run, and it avoids the `fork()` DeprecationWarning (multi-threaded parent) seen with workers.
  - One GPU per run.
  - Mixed precision is not used: the protocol does not include it, and it changes numerics; adding it would need an amendment.
- **Budget, ResNet18 only (upper bound, 100 epochs without early stopping, 15.67 s per epoch: the slower epoch, 15.05 s, plus the validation pass, 0.62 s):** 26 min per run. 6 learning-rate runs plus R1, R2, S1 × seeds: 15 runs ≈ 6.5 h with 3 seeds, 21 runs ≈ 9.1 h with 5 seeds. Early stopping will shorten this.
- **Still needed:**
  - custom CNN timing, after its architecture amendment (not assumed cheaper);
  - the weekly Kaggle GPU quota (unknown);
  - ImageNet weights for R1/R2 without internet (private dataset, or internet for those jobs).

  The 3-vs-5-seed decision waits for these.
- **Follow-up, custom CNN timing (2026-12-20):** `kaggle/03_timing_models/`, output `results/env_checks/kaggle_timing_models.json`, code commit 0ff78ac; both models in one session, D17 settings, 3 epochs each (development run: trained on the training split; a validation forward pass for timing only, outputs discarded; the test images are read into memory by `build_datasets` but never passed through a model; wording corrected 2026-12-20 after the Phase 1 review).
  - Custom CNN (A3): 13.5–13.6 s per epoch, validation pass 0.46 s, peak GPU memory 2.1 GB. ResNet18: 15.1–15.6 s, 0.61 s, 1.7 GB; within about 3 % of the first timing session.
  - The custom CNN needs 0.88 of ResNet18's time per epoch, although it has 0.48 of its multiply-adds: operation counts do not predict GPU time here. The cause was not investigated; it does not affect any decision.
  - Budget, upper bound (100 epochs, no early stopping; 13.99 s and 15.95 s per epoch: mean of 3 epochs plus the validation pass):
    - 3 seeds: 24 runs, about 10.1 GPU hours;
    - 5 seeds: 34 runs, about 14.4 GPU hours.

    The exploratory linear probe is not included.
  - Still unknown: the weekly Kaggle GPU quota, needed for the seed decision.

## D18. ImageNet weights for R1 and R2: downloaded in the job, hash checked (amends D16's no-internet rule for these jobs)
- **Date:** 2026-12-20 · **Status:** accepted (Joseph, 2026-12-20)
- **Decision:** the R1 and R2 Kaggle jobs run with internet enabled, and torchvision downloads `resnet18-f37072fd.pth` (IMAGENET1K_V1) from download.pytorch.org. All other jobs stay offline. No copy of the weights is uploaded to Kaggle.
- **Check:** `src/models.py` verifies the file's full SHA-256 (`f37072fd47e89c5e…`) before every pretrained load. [cited: torch 2.16 source, `torch.hub.load_state_dict_from_url`] torch.hub checks only the 8-character prefix, and only while downloading; a cached file is loaded unchecked.
- **Reference hash:** computed on 2026-12-20 from the file downloaded from download.pytorch.org; its prefix matched torchvision's file name, and its size (46,830,571 bytes) matched torchvision's metadata (44.661 MiB).
- **Why not a private copy [reasoned]:** torchvision states that pre-trained weights "may have their own licenses or terms and conditions derived from the dataset used for training" and leaves permission to the user [cited: torchvision models documentation]. ImageNet's terms of access could not be read (image-net.org refused connections, 2026-12-20). Re-hosting is avoided until they are checked.
- **To do before publication:** read ImageNet's terms of access and state the use of ImageNet-pretrained weights in the paper.
  - Done 2026-12-26, with one limit: image-net.org still refused connections, so the terms were read in the copy on the dataset's Hugging Face page (https://huggingface.co/datasets/ILSVRC/imagenet-1k), not on the official site.
  - [cited: that page] The database is to be used "only for non-commercial research and educational purposes". The terms listed there do not mention models or weights trained on it.
  - [cited: torchvision models documentation and repository README] The pre-trained models "may have their own licenses or terms and conditions derived from the dataset used for training"; no licence is stated for `IMAGENET1K_V1`.
  - [reasoned] This study is non-commercial research, used only the weights, and never accessed the ImageNet images. Whether the terms reach weights derived from them (torchvision's, and our R1 and R2) is not settled by these sources. The paper and README say so; if R1 and R2 are ever shared, they carry the same note.
  - Trained weights (Joseph, 2026-12-26: "do what's best", on this proposal): publish C1, C2 and S1 with the first push; R1 and R2 on request, for non-commercial research.
- **Test on Kaggle (2026-12-20):** job `kaggle/04_weights/` (internet on, code commit df8e8a2), output `results/env_checks/kaggle_weights.json`.
  - The file was not cached before the run, was downloaded, and passed the SHA-256 check (46,830,571 bytes).
  - Two weight sums agree with the laptop's (`results/env_checks/local_weights.json`, added after the Phase 1 review): conv1 0.2767811817150516 on Kaggle (GPU) vs 0.2767811817150525 on the laptop (CPU), a difference of 9e-16; layer4.1.bn2 running variance 6.500671291723847 on both. Corrected 2026-12-20: first written as "equal". [reasoned] The sums were computed on different devices, and floating-point summation order can differ there; the tensors themselves were not compared element by element.
  - Forward pass on the GPU gives shape (2, 1). Versions: torch 2.11.0, torchvision 0.26.0.


## D19. Paper format: MIDL full-paper template, as a preprint (supersedes D1's length and template choice)
- **Date:** 2026-12-21 · **Status:** accepted (Joseph, 2026-12-21)
- **Checked** on the official sites, 2026-12-21:
  - ISBI 2027: four pages for all technical content; a fifth page only for references, ethics or acknowledgements (USD 200 fee); template `spconf.sty`, two columns; submission deadline 2 November 2026 (passed); preprints allowed; AI-generated content must be disclosed [cited: https://biomedicalimaging.org/2027/papers/].
  - MIDL 2027: full papers up to 10 pages excluding references, acknowledgements and appendices; deadline December 2026 (passed). Short papers: 3 pages excluding references, no appendices, not in the proceedings, deadline not yet set; single-blind; posting a preprint is not prior publication; official LaTeX template `midl.cls` [cited: https://2027.midl.io/call-for-papers, https://2027.midl.io/author-instructions, https://2027.midl.io/important-dates].
- **Decision:** the paper uses the MIDL full-paper template (one column, main text about 10 pages, details in appendices) and is written as a preprint. A 3-page short version may be cut from it later if the MIDL 2027 short-paper call opens; any submission is decided separately.
- **Why [reasoned]:** the protocol requires every configuration, metric, check and deviation to be reported (Section 9); four pages cannot hold them without dropping results. Both full-paper deadlines have passed, so no length limit of a submission applies now.
- **Template:** `midl.cls` from https://github.com/MIDL-Conference/MIDLLatexTemplate (commit f783cac, 2026-09-25), LaTeX Project Public License 1.3, kept unmodified; compiles locally with `latexmk`.
- **AI assistance** is disclosed in the paper: Claude helped with code and writing and was rater 2 in the visual check (A9).
  - Update (2026-12-26, Joseph): the preprint draft carries no separate AI-assistance statement. Claude's part as rater 2 stays in Methods, since it is part of the method. To revisit before any submission: a venue may require a statement (ISBI does, see above).
- **Unchanged from D1:** the planned sections, local build, README link; D2 (every number and figure from code).

---

## Open questions
- **Disk space:** resolved: space was freed, and `.venv` and the data are installed (28 GB free on 2026-12-20).
- **Python version:** resolved. The local `.venv` uses Python 3.13 (corrected; this line first said 3.14, see D11); Kaggle jobs run Python 3.13 (D16).
- **Repo visibility:** no longer blocks the jobs: code reaches Kaggle as the private dataset `josephforson/medical-imaging-xai-code` (D16 follow-up, `kaggle/push_code.sh`). When to make the GitHub repo public is still open. Settled 2026-12-20: the commit author email stays (the repository belongs with that identity), MIT licence, README, history cleaned before the first push (`docs/commit-map.md`). Still to confirm: GitHub account, repository name and visibility.
