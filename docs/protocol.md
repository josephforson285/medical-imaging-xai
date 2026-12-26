# Experimental protocol (pre-registration)

**Status:** v2, accepted by Joseph on 2026-12-19. It becomes binding when committed to git, before the first training run; the commit date is the record. Decision references (D*n*) point to `docs/decisions.md`; paper references (entry *n*) point to `papers/reading-notes.md`.

**Labels.** Claims are marked **[cited]** (source given), **[reasoned]** (our own argument, stated so it can be checked) or **[assumption]** (to verify). Choices without a label are design decisions.

**Changing this protocol.** The protocol can and will be rethought. Every change is dated and listed in Section 10 with its reason:
- an **amendment** is made before any test-set result exists. It is normal design work, recorded so the history is visible;
- a **deviation** is made after test results exist. It is reported in the paper, and results under the original plan are reported too where possible.

---

## 1. Questions

1. **Model.** On PneumoniaMNIST at 224×224, how does a small custom CNN trained from scratch compare with an ImageNet-pretrained ResNet18, in discrimination and cost? A ResNet18 trained from scratch separates the effect of pretraining from that of the architecture.
2. **Augmentation.** Does training-time augmentation change test performance, for each architecture?
3. **Calibration.** How well calibrated is each model, and does temperature scaling fitted on validation improve test calibration, given the class-mix shift between validation (≈74 % pneumonia) and test (62.5 %) [cited: entry 2]?
4. **Explanations.** What image regions do Grad-CAM maps highlight for correct and incorrect predictions, and do they suggest shortcut features? Maps can suggest a shortcut; finding none does not show there is none.

We state no expected outcomes. Questions 1–3 have the fixed analyses in Sections 5–7. Question 4 is qualitative and exploratory.

**Scope.** This is a methods study on a public research dataset, not a clinical study. Nothing here supports clinical use [cited: MedMNIST v2 states the data are not for clinical use, entry 1].

## 2. Data

- **Dataset:** PneumoniaMNIST from MedMNIST+ at 224×224 (Yang et al., Zenodo, https://doi.org/10.5281/zenodo.10519652), official splits 4,708 / 524 / 624 [cited: entry 5]. Source: Kermany et al. (2018) [cited: entry 2]. Licence: [assumption] to check on the Zenodo page in Phase 1. *[Checked in Phase 1: CC BY 4.0, Zenodo record 10519652, API field `license`, re-checked 2026-12-20.]*
- **Splits are used as released.** We do not re-split. The split may not be patient-level [cited: not documented, entries 1, 5]; this is a stated limitation.
- **Duplicate check (Phase 1):** exact and near-duplicate images across splits, by perceptual hashing. The count is reported. If any test image has a near-duplicate in training or validation, a secondary result is added: test ROC-AUC recomputed without those images. The main test set is never changed. *[Method changed by A1: correlation instead of perceptual hashing; see Section 10.]*
- **Development** (debugging, timing, smoke tests) may use 28/64/128. Those runs are logged, never reported as results, and never touch the test set.
- **Preprocessing:** intensities scaled to [0, 1], then:
  - Custom CNN: one channel, normalised with the training-set mean and standard deviation (computed on train only).
  - ResNet18, pretrained (R1, R2) **and from scratch (S1)**: the grey channel is copied to 3 channels and normalised with the ImageNet mean and standard deviation. S1 uses exactly R1's input pipeline, so S1 vs R1 differs only in the initial weights. [reasoned] C1 vs S1 also differs in input normalisation; this small confound is stated in the paper.

## 3. Configurations

| ID | Model | Augmentation |
|---|---|---|
| C1 | Custom CNN, random initialisation | off |
| C2 | Custom CNN, random initialisation | on |
| R1 | ResNet18, ImageNet weights, fine-tuned end-to-end | off |
| R2 | ResNet18, ImageNet weights, fine-tuned end-to-end | on |
| S1 | ResNet18, random initialisation | off |

- **Custom CNN:** the architecture is written into this protocol (as an amendment) **before any run whose validation score is used for a decision**. Constraint: last convolutional feature map at least 7×7 (D12), then global average pooling and a linear layer with one output. If development runs are used to choose between designs, at most 3 candidates are tried, each is logged with its validation loss, and the lowest validation loss wins. [reasoned] Without this cap the custom CNN could be tuned on validation while ResNet18 is not, which would bias Question 1. *[Settled by A3: one fixed design, no selection; see Section 10.]*
- **ResNet18:** torchvision weights `IMAGENET1K_V1` (R1, R2) or random initialisation (S1); final layer replaced by a linear layer with one output; Grad-CAM target `layer4[-1]`.
- **Exploratory:** ResNet18 with frozen backbone (linear probe), if time allows. Its settings are fixed here, before its test results are seen: same recipe as R1, learning rate chosen the same way. Reported in a separate table.
- **Augmentation (training set only),** applied to the [0, 1] image before normalisation: random rotation ±10°, random translation up to 5 %, random scaling 0.95–1.05, brightness/contrast jitter ±10 %. These ranges are [assumption]: modest values chosen before any run, not tuned, not taken from a paper. *[Implementation details (fill value, order, interpolation) fixed by A2; see Section 10.]*
- **No horizontal flip.** [reasoned] Chest anatomy is not left–right symmetric (the heart lies mostly on the left), and laterality markers would be mirrored, so a flipped image is not a realistic X-ray.

## 4. Training

Adapted from Doerrich et al. [cited: entry 5, Training Pipeline]: from them we take AdamW, cosine schedule, batch size 64, 100 epochs and early stopping on validation. Our own choices, which the paper does not specify or does differently: a single-logit loss (they use two-class cross-entropy), weight decay, patience, the selection criterion and the learning-rate selection.

- **Loss:** binary cross-entropy on one logit (`BCEWithLogitsLoss`), **no class weights**. [reasoned] Class weights change the probabilities the model learns to output, which would confound the calibration question; imbalance is handled in evaluation instead (balanced accuracy, validation-chosen threshold).
- **Optimiser:** AdamW, weight decay 0.01 (the PyTorch default [cited: PyTorch documentation]), cosine schedule over 100 epochs, batch size 64.
- **Learning rate,** chosen once per model (custom CNN, pretrained ResNet18, scratch ResNet18) from {1e-4, 3e-4, 1e-3}: one run per value, seed 100, augmentation off. Criterion: the minimum validation loss reached over epochs; ties go to the smaller rate. The chosen rate is used for both augmentation settings.
  - Why [cited + reasoned]: Doerrich et al. used 1e-4 for ImageNet-pretrained models (paper, Training Pipeline and model list). Models trained from scratch may need a different rate; testing three values avoids handicapping them.
  - Known limitation [reasoned]: choosing with augmentation off may slightly disadvantage C2 and R2.
  - These 9 runs use validation only and are reported in an appendix.
- **Model selection:** the checkpoint with the lowest validation loss; early stopping with patience 10 epochs on validation loss.
- **Seeds:** 3 per configuration (0, 1, 2), set for Python, NumPy and PyTorch. `torch.backends.cudnn.deterministic = True`, `benchmark = False`. [cited: PyTorch reproducibility notes] Results are still not guaranteed bit-identical across GPUs or library versions; the versions used are recorded. 15 confirmatory runs. *[GPU determinism: see A4, Section 10.]*
- **Interruptions:** checkpoints (model, optimiser, scheduler, RNG states, epoch) are saved every epoch; a resumed run continues from the last checkpoint. Resumption is logged.
- No other hyperparameter search.
- **Known compromise [reasoned]:** the 524 validation images serve learning-rate choice, checkpoint selection, threshold and temperature. Reusing them makes validation scores optimistic; the set is too small to split further. Stated as a limitation. The test set is unaffected.

## 5. Evaluation

Every metric is computed on the test set once, after all configurations are trained and every choice is frozen (D5).

- **Primary metric: ROC-AUC** on test, because it does not depend on a threshold.
  - [reasoned] If only the class proportions change between sets (the label distribution shifts but the images within each class do not), ROC-AUC, sensitivity, specificity and balanced accuracy are unchanged. Accuracy, precision, F1 and PR-AUC do change. Whether the shift here is only in class proportions is [assumption].
  - **Ceiling:** published ResNet-18 AUC on this task is about 98 % [cited: entry 5], so differences may be smaller than the test-set uncertainty. A difference whose interval includes zero is reported as "no detectable difference", never as "equivalent". We do not set a minimum important difference: this study has no clinical basis for one.
- **Key secondary metric:** balanced accuracy at the validation-chosen threshold.
- **Thresholds.** Every threshold metric is reported at two thresholds, each set per run:
  - (a) logit 0, i.e. probability 0.5;
  - (b) the logit that maximises Youden's J (sensitivity + specificity − 1) on validation; ties go to the value closest to logit 0.
  - Thresholds are stored as logits, so temperature scaling leaves every decision unchanged.
  - [reasoned] Youden's J weights a missed pneumonia and a false alarm equally. Clinically they are not equal, and choosing the trade-off needs clinical input that this study does not have. Threshold (b) is a neutral reference, not an operating point for patient care.
- **Other secondary metrics,** at both thresholds: accuracy, sensitivity, specificity, precision, F1, confusion matrix. Also PR-AUC, with the test prevalence (0.625) stated as its chance-level baseline.
- **Cost:** parameter count; training time per epoch; inference time per image measured after 10 warm-up batches, batch size 64, median of 5 repeats, on GPU (Colab T4) and laptop CPU. [assumption] Colab timings vary between sessions; the hardware and session are recorded. *[GPU jobs moved to Kaggle (D16), so the GPU timing will be on a Kaggle T4; see A5, Section 10.]*
- Metric code is tested against scikit-learn before use (D6).

## 6. Calibration

All on P(pneumonia), on test, for every run.

- **Main calibration measure: NLL** (the training loss evaluated on test). [cited + reasoned] Guo et al. use NLL as a calibration-sensitive measure and fit temperature by it (entry 4). It needs no binning.
- **Also reported:** Brier score; ECE with 15 equal-width bins; reliability diagram with bin counts.
  - The 15 bins follow Guo et al. [cited: entry 4], but Guo bins the confidence of the predicted class, whereas we bin P(pneumonia). The two give different ECE values.
  - [assumption] ECE estimates are noisy and may be biased with few samples per bin; to check in Nixon et al. (2019). ECE is therefore descriptive only.
- **Temperature scaling:** one T per run, fitted by minimising NLL on validation. AUC and threshold decisions are unchanged (Section 5).
- **Pre-specified estimand:** for each configuration, Δ = (metric after temperature scaling) − (metric before), for test NLL and test Brier, averaged over the 3 seeds, with a 95 % paired bootstrap interval (Section 7).
- **Expected limit [reasoned]:** if only the class mix changes, the correct adjustment adds a constant to the logit; temperature scaling multiplies the logit, so it cannot make that adjustment. Temperature scaling may therefore help on validation more than on test. We report the result either way. We do not correct for the test prevalence, since that uses test-set information.

## 7. Statistics

- **Per configuration:** mean ± standard deviation over the 3 seeds for every metric.
- **Bootstrap:** 2,000 resamples of the test images, stratified by class (prevalence stays 0.625), fixed seed, 95 % percentile intervals. Per run, and for the comparisons below.
- **Comparisons,** two-sided, all on test ROC-AUC:
  - **Primary:** C1 vs R1 (custom CNN vs pretrained ResNet18, no augmentation).
  - **Secondary:** C2 vs R2; C1 vs C2; R1 vs R2; S1 vs R1 (pretraining); C1 vs S1 (architecture, both from scratch). Interpreted with the number of comparisons in mind; reported with both 95 % and Bonferroni-adjusted 99.17 % (6 comparisons) intervals.
- **Estimand:** the difference in mean test ROC-AUC over the 3 seeds (the quantity in the results table). In each resample, the same test images are used for both configurations and every run's AUC is recomputed.
- **What the interval does and does not cover [reasoned]:** it reflects uncertainty from the finite test set, with the trained models held fixed. It does not cover variation from retraining with other seeds. So we also report the three per-seed differences (same seed index).
- **Reading rule:** a difference is called "detectable" only if the 95 % interval excludes zero **and** all three per-seed differences have the same sign. [reasoned] The sign condition is a heuristic safeguard, not a test: with no true difference, three signs agree by chance 25 % of the time (2 × 0.5³).
- **Calibration** (Section 6) and **balanced accuracy** use the same bootstrap and reading rule, and are secondary.

## 8. Explainability

- Grad-CAM [cited: entry 3] on the seed-0 model of each configuration, on test images, after all metrics are computed.
- Pneumonia maps use the logit z; normal maps use −z. Maps are upsampled bilinearly to 224×224 [cited: entry 3].
- **Image selection:** 8 test images per cell (TP, TN, FP, FN) per model, drawn at random with a fixed seed, using threshold (b). If a cell has fewer than 8 images, all are shown. No hand-picking.
- **Sanity check:** maps are recomputed after randomising the model's weights [cited: Adebayo et al., 2018; method to confirm when read]. Similarity between original and randomised maps: Spearman rank correlation per image, summarised by median and range. Reported descriptively; high similarity means the maps say little about what the model learned.
- **Whole-test-set summary:** mean map per predicted class; and the share of map mass in the outer 10 % border, with each map normalised to sum to 1. A uniform map would put 36 % in that border (1 − 0.8²), so that is the reference value. [reasoned] A 7×7 map upsampled to 224 is coarse, so this measure is rough.
- **Reading the maps:** we note recurring attention to non-anatomical features (text markers, image borders, devices). We do not claim that maps locate lesions or show clinical reasoning; there are no lesion annotations to check against. *[Details fixed, the check widened to all test images and the border reference corrected by A8; see Section 10.]* *[Method for this note fixed by A9; see Section 10.]*

## 9. What will be reported regardless of outcome

All configurations, all seeds, the learning-rate runs and any custom-CNN candidates; all pre-specified metrics, including bad results; every amendment and deviation.

## 10. Amendments and deviations

### A1. Duplicate check by correlation, not perceptual hashing (amendment, accepted by Joseph 2026-12-19)
- **Changes** Section 2, duplicate check. Written before any training. (It was also written before the check was run, in the same session, but not committed separately, so git does not timestamp that order.)
- **New method:** exact duplicates by SHA-256 of the 224×224 pixels; near-duplicates by zero-mean normalised cross-correlation ρ at 64×64 (the Pearson correlation of the pixels), flagged at ρ ≥ 0.98, with counts reported for τ ∈ {0.90, 0.95, 0.98, 0.99, 0.995} [cited: Vangala et al., arXiv:2610.00421, 2026, preprint, Sec. II-A]. The closest cross-split pairs are inspected by eye. Resizing 224 → 64 by area averaging is our choice; the paper does not state its method.
- **Correction (2026-12-21, while writing the paper):** "area averaging" above is imprecise. The resize is Pillow's `BOX` filter (as run, unchanged). At 224 → 64 the scale is 3.5, and `BOX` gives each output pixel the equal-weight mean of the 3 or 4 input pixels whose centres fall in its window, in each direction, rounded to 8 bits after each pass; it is not the exact area average [cited: Pillow `src/libImaging/Resample.c`, `box_filter` and `precompute_coeffs`; a hand implementation of that rule matches Pillow 13.0.0 pixel for pixel on 200 random and 300 validation images]. The results are unaffected; only the description changes.
- **Reason:** on the Kermany chest X-rays, our source data, a 64-bit difference hash at Hamming radius 5 flagged 93 % of the test split as leaked, while byte- and pixel-level checks found no duplicates [cited: same paper, Sec. II-A and Appendix C]. A hash threshold would therefore measure shared anatomy rather than duplication. Their audit used a 5,216 / 624 train/test version of the Kermany data (their Table I), not MedMNIST+, so our own result is still needed.
- **Unchanged:** the follow-up rule. If any test image is flagged against train or validation, test ROC-AUC is also reported without those images; the main test set is not changed.
- **Not covered:** different images of the same patient. MedMNIST+ ships no patient IDs, so patient-level overlap stays a stated limitation.

### A2. Augmentation implementation details (amendment, accepted by Joseph 2026-12-20)
- **Changes** Section 3, augmentation: fixes details the protocol left open. Written before any training run. The first version was written before the augmentation code; the "Fill at the edge" bullet, the fill-area figures and the correction in the Fill bullet were added after the code's tests and an independent review, before this amendment was committed (2026-12-20).
- **Fill:** pixels uncovered by rotation, translation or down-scaling are filled with the training-set mean pixel value (on the [0, 1] scale), not torchvision's default 0. [reasoned] Border pixels (the outermost 1-pixel ring of each image, corner pixels counted twice) of the 224 training images are not dark (mean 0.506, median 0.537; 4.8 % below 0.05; measured 2026-12-20, `scripts/check_borders.py`), so a black fill would add a feature that only augmented training images have. The fill covers 6.5 % of an image on average (95th percentile 12.0 %, maximum 14.6 %; 2,000 draws, same script). The fill equals the training mean, which the custom CNN's normalisation maps to 0; the brightness and contrast step that follows then changes the fill along with the rest of the image, so after the full augmentation it is near 0, not exactly 0 (corrected 2026-12-20 after the independent review; verified by running).
- **Fill at the edge:** computed as affine(x − f) + f, so a pixel a fraction m inside the image becomes m·v + (1 − m)·f. [cited: torchvision 0.29.2 source, `_apply_grid_transform`] torchvision's own fill gives m·(m·v − f) + f, which darkens the fill edge by up to 25 % (at m = 0.5); found by a unit test on 2026-12-20, before the amendment was committed.
- **Interpolation:** bilinear, not torchvision's default nearest-neighbour. [reasoned] Nearest-neighbour leaves blocky edges after small rotations, another artefact absent from real images.
- **Order:** geometric transform (rotation, translation, scaling in one affine step), then brightness and contrast. Implementation: torchvision `v2.RandomAffine` (wrapped as above) and `v2.ColorJitter` [cited: torchvision 0.29.2 source]: translation is rounded to whole pixels (at most 11 at 224); brightness multiplies the image by b, contrast blends it with its own mean, x' = c·x + (1 − c)·mean(x), with b, c uniform in [0.9, 1.1], applied in random order per image, output clipped to [0, 1].
- **Unchanged:** the ranges in Section 3, training set only, no flip.

### A3. Custom CNN architecture (amendment, accepted by Joseph 2026-12-20)
- **Changes** Section 3, custom CNN: fixes the architecture the protocol left open. Written before any custom CNN run and before its implementation in `src/`; the size figures below come from a throw-away prototype used only to count parameters and operations (no training).
- **One fixed design, no selection.** The option to choose among up to 3 candidates by validation loss is not used. [reasoned] ResNet18 is not tuned either, so tuning only the custom CNN would bias Question 1 (C1 vs R1); it also avoids another use of the validation set.
- **Architecture** (input 1 × 224 × 224, normalised with the training mean and standard deviation, Section 2):

  | Stage | Layers | Output |
  |---|---|---|
  | 1 | 2 × [3×3 conv (padding 1, no bias) → BatchNorm → ReLU], 16 channels | 16 × 224 × 224 |
  | 2–5 | 2×2 max-pool (stride 2), then 2 × [conv → BatchNorm → ReLU], 32 / 64 / 128 / 256 channels | down to 256 × 14 × 14 |
  | 6 | 2×2 max-pool, then 2 × [conv → BatchNorm → ReLU], 256 channels | 256 × 7 × 7 |
  | Head | global average pooling → linear 256 → 1 | 1 logit |

  12 convolutional layers. Grad-CAM target: the output of stage 6 (256 × 7 × 7, after the last ReLU), the same 7 × 7 resolution as ResNet18's `layer4[-1]`.
- **Initialisation:** as torchvision's ResNet [cited: torchvision 0.29.2 source, `ResNet.__init__`]: convolutions Kaiming-normal (`mode="fan_out"`, `nonlinearity="relu"`); BatchNorm weight 1, bias 0; linear layer PyTorch default.
- **No dropout.** [reasoned] ResNet18 has none; weight decay (Section 4) is the only explicit regulariser in both models.
- **Size** (computed 2026-12-20 with a forward-hook counter that reproduces torchvision's published ResNet18 figures, 11,689,512 parameters and 1.814 G operations [cited: `ResNet18_Weights.IMAGENET1K_V1.meta`]): 2,360,401 parameters and 0.874 G multiply-adds per image (reproduced by `tests/test_models.py` on the `src/` implementation, 2026-12-20), against 11,177,025 and 1.814 G for ResNet18 with one output. Receptive field of the last convolution: 284 px, more than the 224 px image. GPU time is measured separately (Phase 1), not inferred from these counts.
- **Why this design [reasoned]:**
  - 7 × 7 final map, as ResNet18, so Grad-CAM maps and the border measure (Section 8) are compared at the same resolution.
  - A final unit sees the whole image; the 5-stage alternatives considered (14 × 14 final map) see 134–140 px. All designs compared: `scripts/cnn_candidates.py`, output `results/design/cnn_candidates.json` (added 2026-12-20 after the Phase 1 review, so the comparison no longer rests on the throw-away prototype).
  - Small: about a fifth of ResNet18's parameters and half its multiply-adds.
  - A simple repeated pattern (two 3 × 3 convolutions per stage, width doubling after pooling up to 256), easy to describe and reproduce. The pattern follows VGG (Simonyan & Zisserman, 2015); to be checked against that paper before citing it.
- **Consequence for Question 1 [reasoned]:** C1 vs S1 compares two whole architectures (depth, residual connections, stem, width), not one feature; the paper says so.

### Note on markers in the protocol body (2026-12-20)
After the Phase 1 review, short markers in the form *[…]* were added to Sections 2, 3, 4, 5 and the closing list, pointing to the amendment or decision that changed each passage. The original text is unchanged; only the markers were added.

### A4. Deterministic GPU training (amendment, accepted by Joseph 2026-12-20; the Kaggle check below must pass before any training run)
- **Changes** Section 4, seeds and reproducibility. Written before any training run.
- **Problem:** `torch.nn.AdaptiveAvgPool2d` is non-deterministic when differentiated on a CUDA tensor; strict mode raises an error for it [cited: `torch.use_deterministic_algorithms` docstring, torch 2.16]. Both models use it: the custom CNN's global average pooling (A3) and ResNet18's `avgpool`. With `cudnn.deterministic = True` alone, two runs with the same seed can therefore still differ.
- **Change 1, pooling:** global average pooling is computed as `x.mean(dim=(2, 3))` in both models (for ResNet18 by replacing `avgpool`). [reasoned] The forward result is the same average; the floating-point summation order may differ from `AdaptiveAvgPool2d`, so values can differ in the last bits (on the laptop CPU, torch 2.16, both forward and backward agreed exactly on a random 8 × 256 × 7 × 7 input, 2026-12-20; not yet compared on GPU). The backward pass spreads each gradient evenly over the 7 × 7 positions, with no accumulation into shared memory. The architecture and the Grad-CAM targets (A3, Section 8) are unchanged.
- **Change 2, strict mode:** every training and Grad-CAM run calls `torch.use_deterministic_algorithms(True)` (default `warn_only=False`), so any other non-deterministic operation raises an error instead of passing silently. Convolutions switch to deterministic versions in this mode [cited: same docstring]. Max-pooling in 2D is not listed there.
- **Check before any training run (Kaggle, torch 2.11):** two identical short runs (same seed, same data, a few hundred steps) on one T4 must give bit-identical weights. If strict mode raises an error for an operation in torch 2.11, the operation is recorded here and a deterministic replacement is chosen before any run. `CUBLAS_WORKSPACE_CONFIG` is not mentioned in the torch 2.16 docstring or the 2.11 reproducibility notes we read; it is set only if the check or an error requires it.
- **Result (Kaggle, 2026-12-20, commit 8a9464a; `kaggle/05_determinism/`, output `results/env_checks/kaggle_determinism.json`):** Tesla T4, torch 2.11.0+cu130, cuDNN 92700, driver 580.178.04. Full test suite: 74 passed, 2 skipped (cached weights absent offline, by design). Two identical 150-step runs per model (A4 pooling, strict mode, seed 0): weights, buffers and all 150 losses bit-identical for the custom CNN (74 tensors) and ResNet18 (122 tensors). Strict mode raised no error; `CUBLAS_WORKSPACE_CONFIG` was not needed.
- **Correction (2026-12-20, after the Kaggle check):** the Problem above does not apply to our models. In torch 2.11, `adaptive_avg_pool2d` with output size 1 × 1 (non-quantized input) returns `input.mean({-1, -2}, keepdim=true)` [cited: PyTorch v2.11.0 source, `aten/src/ATen/native/AdaptiveAveragePooling.cpp`, lines 116–125]; the docstring's non-determinism concerns the general kernel. Locally (torch 2.16) the backward of `AdaptiveAvgPool2d(1)` is `MeanBackward1`, and of `AdaptiveAvgPool2d(2)` `AdaptiveAvgPool2DBackward0`. Consistent with this, on Kaggle the old pooling under strict mode raised no error (so the planned negative control did not test strict mode), and two runs with the old pooling and without strict mode were also bit-identical. Change 1 therefore computes what the models computed before; it was written on the docstring alone, without checking the code path for a 1 × 1 output. Change 2 (strict mode) remains the guard against other non-deterministic operations.
- **Self-check (added 2026-12-20, replaces the negative control):** every training and Grad-CAM run calls `check_strict_mode(device)` (`src/repro.py`) after `set_deterministic()`. It stops the run unless strict mode is on without `warn_only`, and, on CUDA, unless strict mode stops the backward of adaptive average pooling to 2 × 2, an operation listed as raising [cited: same docstring]. So each run shows that its own protection is active. GPU result (Kaggle T4, torch 2.11.0+cu130, commit afba3b6, 2026-12-20; `kaggle/06_strict_check/`, output `results/env_checks/kaggle_strict_check.json`): with strict mode off the canary runs; with strict mode on it raises "adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation" and the self-check passes; with `warn_only=True` it only warns and the self-check refuses. On CUDA, `AdaptiveAvgPool2d(1)` has backward `MeanBackward1` (2 × 2: `AdaptiveAvgPool2DBackward0`) and its backward runs under strict mode, confirming the correction above on the GPU. Test suite: 81 passed, 2 skipped (cached weights absent offline).
- **Limit [cited: PyTorch reproducibility notes, 2.11]:** results are still not guaranteed to be identical across PyTorch releases or platforms. The claim is reproducibility on the recorded Kaggle setup (GPU type, driver, torch version).

### A5. GPU cost measurement on Kaggle (amendment, accepted by Joseph 2026-12-20)
- **Changes** Section 5, cost: GPU timings are measured on a Kaggle T4 (one GPU, D16, D17), not a Colab T4. Laptop CPU timings unchanged. [assumption] Kaggle timings may also vary between sessions; the GPU, driver, torch version and session are recorded, as Section 5 already requires.

### A6. Training loop details (amendment, accepted by Joseph 2026-12-20)
- **Changes** Section 4: fixes details the protocol and its source leave open. Written before the training code and before any training run. The source states only 100 epochs, early stopping on validation, AdamW, learning rate 1e-4, "a cosine annealing learning rate scheduler with a single cycle" and batch size 64 [cited: Doerrich et al., entry 5, Training Pipeline, p. 13]; it gives no warm-up, step unit, minimum rate or stopping rule.
- **Schedule:** `torch.optim.lr_scheduler.CosineAnnealingLR(T_max=100, eta_min=0)`, stepped once after each epoch, no warm-up. Epoch e (counted from 0) trains at lr · (1 + cos(π e / 100)) / 2 [cited: closed form in the `CosineAnnealingLR` docstring, torch 2.16]. Early stopping does not rescale the schedule. [reasoned] One cycle over the maximum of 100 epochs follows the source; no warm-up because the source mentions none.
- **Validation loss:** mean BCE over all 524 validation images (sum over batches divided by 524, so the smaller last batch is not over-weighted), model in eval mode, no gradients, no augmentation. Computed after every epoch.
- **Early stopping and selection:** an epoch improves if its validation loss is strictly lower than the best so far (no minimum change). Training stops after 10 consecutive epochs without improvement, or after 100 epochs. The selected model is the one from the epoch with the lowest validation loss (the first such epoch if tied).
- **Batches:** all 74 training batches per epoch, the last with 36 images (no `drop_last`). Shuffled by the loader's own generator (`make_loader`, seed = run seed); `num_workers` 0 (D17).
- **Order at start:** `seed_everything(seed)`, `set_deterministic()`, `check_strict_mode(device)` (A4), then data, model, optimiser, scheduler, loader. Model initialisation therefore depends only on the seed.
- **Checkpoints:** after every epoch, written atomically (temporary file, then rename): model, optimiser, scheduler, the random states of Python, NumPy, PyTorch CPU and CUDA, the loader generator's state, epoch, best validation loss and its epoch, epochs without improvement, and the per-epoch log. The best model's weights are saved separately when the validation loss improves. A resumed run must continue exactly as an uninterrupted run would; this is tested (a run interrupted and resumed gives bit-identical weights and log on CPU) before any GPU run.
- **Per-epoch log:** epoch, learning rate used, mean training loss (over images, as measured during the epoch, in train mode), validation loss, seconds. Also recorded per run: configuration, seed, `num_workers`, versions, GPU, commit.
- **Not used:** gradient clipping, mixed precision (D17), label smoothing.
- **Implementation (added 2026-12-20; `src/train.py`, commit d571a83):** the CPU resume test passes (`tests/test_train.py`). Two details beyond the text above: a resume is refused if the torch, torchvision, CUDA or cuDNN version, the GPU, the GPU count or the code commit differs from the run's first session, since the run could then not continue exactly; and the log's "seconds" is recorded as training and validation time separately. Both details confirmed by Joseph 2026-12-20.
- **GPU resume check (Kaggle, 2026-12-20, commit 55d39c2; `kaggle/07_resume_check/`, output `results/env_checks/kaggle_resume_check.json`):** Tesla T4, torch 2.11.0+cu130, one GPU visible. Full test suite: 103 passed, 2 skipped (cached ImageNet weights absent offline, by design). Development runs, not results: custom CNN and ResNet18 from scratch, augmentation on, learning rate 1e-3, seed 0, 3 epochs on the training split with validation after each (test split not read). Per model, a run killed with SIGKILL during epoch 1 and resumed in a new process was bit-identical to an uninterrupted run in every value of `checkpoint.pt` and `best.pt` (weights, optimiser, scheduler, early stopping, log without timings, random states, loader generators). A negative control resumed without restoring the random states differed (144 and 236 checkpoint values), so the comparison can fail. The recorded driver field listed the driver twice, because nvidia-smi lists both physical GPUs; fixed afterwards (`driver_version` in `src/train.py`).


### Record: learning-rate runs (Section 4; 2026-12-20, not an amendment)
- **Run:** Kaggle job `kaggle/08_lr_runs/`, Tesla T4, torch 2.11.0+cu130, commit ddf6c95; 9 runs, seed 100, augmentation off, validation split only (the test split was not read). All 9 stopped early; every run file was checked independently (settings, logged learning rate against the cosine closed form, best epoch against the log, stop exactly 10 epochs after the best, no NaN or inf, one session each). Test suite in the job: 104 passed, 2 skipped (the cached-weights tests: the suite runs before any run downloads the weights). Elapsed 1.03 h. Outputs: `results/lr_runs/`.
- **Choice** by `scripts/choose_lr.py` (rule of Section 4, `src/lr_choice.py`), minimum validation loss per rate (best epoch, epochs run):

| Model | 1e-4 | 3e-4 | 1e-3 | Chosen |
|---|---|---|---|---|
| Custom CNN (C1, C2) | 0.053020 (13, 24) | **0.035482** (27, 38) | 0.041827 (7, 18) | 3e-4 |
| ResNet18 pretrained (R1, R2) | 0.026616 (10, 21) | **0.026295** (2, 13) | 0.047151 (9, 20) | 3e-4 |
| ResNet18 from scratch (S1) | 0.072497 (2, 13) | 0.079902 (9, 20) | **0.072384** (19, 30) | 1e-3 |

- **Observed, not interpreted:** for two models the margin is small (pretrained: 0.026295 vs 0.026616; from scratch: 0.072384 vs 0.072497), from one seed each. The rule was fixed before the runs and is applied as written; the single-seed choice is the limitation already stated in Section 4.
- *[Correction 2026-12-20: the 9 run files in `results/lr_runs/runs/` were left out of the original commit by a `.gitignore` rule (`runs/`) and added in commit 7d27d9e; `scripts/choose_lr.py` regenerates `lr_choice.json` from them byte for byte. Commit ddf6c95 above is the hash before the history rewrite (now 215ff41; `docs/commit-map.md`).]*

### Record: confirmatory runs (Section 4; 2026-12-20, not an amendment)
- **Run:** Kaggle job `kaggle/09_confirmatory/`, one job, 2026-12-20 11:58–13:30 UTC (5537 s; 1.46 h of it in training and validation epochs). Every run: Tesla T4 (one visible), driver 580.178.04, torch 2.11.0+cu130, torchvision 0.26.0+cu130, CUDA 13.0, cuDNN 92700, Python 3.13.16, NumPy 2.1.3, commit 6c11416. Settings as in Section 4 and A6, with the learning rates of the record above; seeds 0, 1, 2; batch size 64, `num_workers` 0. Training reads only the training and validation splits (`src/train.py`; tested with a data file without test arrays); the test split was not read.
- **Outcome:** all 15 runs stopped early, each in one session (no interruption, no resume). Outputs: `results/confirmatory/` (run files and job summary); the selected weights (`best.pt`) are kept outside the repository.
- **Independent check** (a script separate from the job's own checks): settings per run; logged learning rate against the cosine closed form; improvement flags against strict improvement; best epoch and loss against the log; stop exactly 10 epochs after the best; no NaN or inf; environment and commit; each `best.pt` against its run file, loaded into its model with all weights finite. No problems found. Nine deliberate mistakes planted in copies of the files (seed, augmentation, learning rate, best epoch, NaN, stop rule, improvement flag, commit, swapped run) were each detected.
- **Validation loss at the selected epoch** (selected epoch, epochs run). Validation only: these numbers selected the checkpoints, so they are optimistic (Section 4, known compromise), and they are not the study's comparison, which is on test (Sections 5, 7).

| Config | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| C1 | 0.047575 (14, 25) | 0.060817 (12, 23) | 0.046199 (22, 33) |
| C2 | 0.061163 (6, 17) | 0.051927 (16, 27) | 0.046384 (17, 28) |
| R1 | 0.022823 (10, 21) | 0.017986 (2, 13) | 0.021315 (15, 26) |
| R2 | 0.044979 (8, 19) | 0.038444 (2, 13) | 0.034541 (7, 18) |
| S1 | 0.069440 (4, 15) | 0.062712 (6, 17) | 0.075829 (8, 19) |

- **Test suite in the job (deviation, own error):** the suite did not run. Collection stopped at `tests/test_lr_choice.py`, which imported a helper as `tests.test_train`; on Kaggle an installed package named `tests` (`/usr/local/lib/python3.13/dist-packages/tests/`) shadows the repository's `tests/` folder. The job continued to training because it records the suite result without acting on it. Consequence: none for the training code, which is unchanged since the learning-rate job's commit (ddf6c95, now 215ff41), whose suite passed on Kaggle (104 passed, 2 skipped); only `src/lr_choice.py` and its tests were new. Fixed in commit b46317a (helper moved to `tests/conftest.py`); full suite on Kaggle at b46317a: 131 passed, 2 skipped (cached ImageNet weights absent offline), with the shadowing package confirmed (`results/env_checks/kaggle_tests_b46317a.json`). The evaluation job will stop unless its suite passes.

### A7. Evaluation details (amendment, accepted by Joseph 2026-12-20)
- **Changes** Sections 5, 6 and 7: fixes details they leave open. Written after training and before any prediction on a test image exists.
- **Order (the test set is used once):**
  1. All evaluation code (metrics, temperature, thresholds, bootstrap, analysis script) is written, tested against scikit-learn and hand-worked cases, and committed. Dry runs use a fake data file; no real test image passes through a model before step 2.
  2. One Kaggle job (`kaggle/10_evaluation/`) runs the full test suite and stops unless it passes; checks each selected checkpoint (`best.pt`) against SHA-256 hashes committed beforehand; computes the logit of every validation and test image for all 15 models (eval mode, no augmentation, the normalisation used in training); and times inference (below). It writes logits only and computes no metric.
  3. The committed analysis script computes every reported number from those logits. It is not changed after the job; if a change is unavoidable, it is recorded here as a deviation and both results are reported.
- **Decision rule:** predicted pneumonia if z ≥ t, for a logit z and threshold t (stored as a logit, Section 5).
  - Threshold (a): t = 0.
  - Threshold (b): Youden's J(t) = sensitivity + specificity − 1 on validation. [reasoned] J only changes where t crosses a validation logit, so it is constant between consecutive distinct validation logits. Candidates: the midpoint of each such gap, and 0. Among the candidates with maximal J, t is the one closest to 0 (if two are equally close, the smaller). This applies Section 5's tie rule while staying independent of whether z = t counts as positive.
- **Threshold metrics:** sensitivity TP/(TP+FN), specificity TN/(TN+FP), precision TP/(TP+FP), F1, accuracy, balanced accuracy (sensitivity + specificity)/2, confusion matrix. Pneumonia (label 1) is the positive class. Precision and F1 with no predicted positives are reported as undefined, not 0.
- **ROC-AUC:** the probability that a random pneumonia image has a higher logit than a random normal image, ties counting one half (equal to scikit-learn's `roc_auc_score`, checked in the tests).
- **PR-AUC:** average precision, AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ, not interpolated [cited: scikit-learn 1.10 `average_precision_score` docstring]. Chance level: the test prevalence, 0.625.
- **Calibration measures** on p = σ(z): NLL, the mean binary cross-entropy (natural log, as in training); Brier score, mean (p − y)²; ECE with 15 equal-width bins [b/15, (b+1)/15), the last closed at 1, ECE = Σ_b (n_b / N) |ȳ_b − p̄_b|, empty bins skipped. The reliability diagram shows ȳ_b against p̄_b with n_b.
- **Temperature scaling:** β = 1/T minimises the validation NLL of βz. [reasoned] That NLL is convex in β (a logistic loss of a linear function of β), and its derivative (1/N) Σ (σ(βz_i) − y_i) z_i is non-decreasing, so the minimiser is the root of the derivative; it is found by bisection to 1e-12, with no extra package. If no finite positive root exists (for example, the validation logits separate the classes perfectly), this is reported, and that run's temperature-scaled values are undefined. T is fitted once per run and held fixed in the bootstrap.
- **Bootstrap:** 2,000 resamples of the test images, drawn with replacement within each class (234 normal, 390 pneumonia), NumPy `default_rng(20261220)`. One set of resampled indices is shared by every run, metric and comparison (paired). Thresholds and T stay fixed (fitted on validation). Intervals: percentiles 2.5–97.5 (95 %) and 0.4167–99.5833 (99.17 %, Bonferroni for 6 comparisons), NumPy's default (linear) percentile.
- **Summaries:** mean and sample standard deviation (n − 1) over the 3 seeds. Comparisons, estimand and reading rule as in Section 7.
- **Cost:** parameter count from `count_params`. Training time per epoch: per run, the mean of the logged training seconds per epoch; then mean ± SD over seeds. Inference time per image: random inputs of the model's input shape (1 × 224 × 224 for the custom CNN, 3 × 224 × 224 for ResNet18), batch 64, eval mode, no gradients, 10 warm-up batches, then 5 repeats of 10 batches each; reported as the median repeat time ÷ 640. On GPU, the clock is read after `torch.cuda.synchronize()`. [reasoned] Neither model branches on pixel values, so random inputs time the same computation as real ones and avoid another pass over the test set. GPU: in the Kaggle job; CPU: the laptop, in a separate script, with the CPU model and thread count recorded.
- **Duplicates (Section 2, A1):** no test image has an exact copy or a near-duplicate (ρ ≥ 0.98) in training or validation (highest ρ: 0.927 to training, 0.911 to validation; `results/data_checks/duplicates.json`), so the secondary result of Section 2 does not apply. The 3 exact pairs within test stay; the main test set is never changed. The 8 validation images that copy training images stay in validation for threshold (b) and temperature, as they did for checkpoint selection; stated as a limitation (Joseph's decision, 2026-12-20).
- **Grad-CAM (Section 8):** a separate later job, after these metrics are computed.


### Record: evaluation (Sections 5-7, A7; 2026-12-20, not an amendment)
- **Version 1, stopped before any data (own error):** Kaggle job `kaggle/10_evaluation/`, commit 621309f, started 17:04 UTC. It stopped at its test gate: 13 tests failed because the temperature test's reference used `LogisticRegression(alpha=0)`, a scikit-learn 1.10 form; Kaggle has scikit-learn 1.6.1 (`penalty=None`). No checkpoint, data file or test image was read, so the test set was not used. The new tests had not been run on Kaggle before the job. Fixed in commit ed6b97f (checked with scikit-learn 1.10 and 1.6.1; the old test file under 1.6.1 fails the same 13 tests); full suite on Kaggle at ed6b97f: 310 passed, 2 skipped (cached ImageNet weights). Outputs: `results/evaluation/v1_stopped_at_test_gate/`, `results/env_checks/kaggle_tests_ed6b97f.json`.
- **Version 2, the single use of the test set:** same job file, commit ed6b97f, 2026-12-20 17:56-17:59 UTC (166 s); Tesla T4 (one visible), driver 580.178.04, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, deterministic mode. Checks, in order: suite 310 passed, 2 skipped (cached ImageNet weights only); the 15 checkpoints match `results/confirmatory/weights_sha256.json`; for all 15 models the validation loss recomputed from the new logits equals the stored one (worst relative difference 5.2e-7, tolerance 1e-5), before any test image; label counts 135/389 (validation) and 234/390 (test). Output: `results/evaluation/` (`logits.npz`, SHA-256 dd93cd24..., `evaluation.json`, `gpu_timing.json`, `kaggle_tests.txt`).
- **Analysis:** `scripts/analyse.py`, unchanged since commit 2f730f6 (before job version 1), run once on `logits.npz` with `gpu_timing.json` at commit cc7fe97: 2,000 stratified resamples, seed 20261220 (A7). Output: `results/evaluation/analysis.json`. Independent check: scikit-learn applied to `logits.npz` reproduces all 15 test ROC-AUCs and balanced accuracies at threshold (b) to within 1e-16. No deviation from A7.
- **Results** (test set; mean ± sample SD over seeds 0, 1, 2; rounded to 4 decimals, temperature and threshold to 3; quantities fitted on validation are marked):

| Metric (test) | C1 | C2 | R1 | R2 | S1 |
|---|---|---|---|---|---|
| ROC-AUC | 0.9567 ± 0.0048 | 0.9806 ± 0.0091 | 0.9824 ± 0.0080 | 0.9898 ± 0.0033 | 0.9620 ± 0.0118 |
| PR-AUC (AP) | 0.9528 ± 0.0049 | 0.9850 ± 0.0080 | 0.9834 ± 0.0101 | 0.9932 ± 0.0025 | 0.9728 ± 0.0110 |
| Balanced accuracy (a) | 0.8278 ± 0.0063 | 0.8567 ± 0.0470 | 0.8842 ± 0.0209 | 0.9051 ± 0.0134 | 0.8271 ± 0.0331 |
| Balanced accuracy (b) | 0.8682 ± 0.0116 | 0.9003 ± 0.0299 | 0.8959 ± 0.0261 | 0.9225 ± 0.0153 | 0.8477 ± 0.0228 |
| Sensitivity (b) | 0.9915 ± 0.0053 | 0.9957 ± 0.0015 | 0.9983 ± 0.0015 | 0.9932 ± 0.0015 | 0.9889 ± 0.0015 |
| Specificity (b) | 0.7450 ± 0.0285 | 0.8048 ± 0.0583 | 0.7934 ± 0.0534 | 0.8519 ± 0.0291 | 0.7066 ± 0.0471 |
| NLL | 0.5594 ± 0.0586 | 0.3225 ± 0.0758 | 0.4246 ± 0.1233 | 0.2367 ± 0.0519 | 0.4639 ± 0.1091 |
| NLL after temperature | 0.4539 ± 0.0202 | 0.3561 ± 0.1344 | 0.3607 ± 0.0624 | 0.2353 ± 0.0286 | 0.4617 ± 0.1293 |
| Brier | 0.1095 ± 0.0052 | 0.0818 ± 0.0244 | 0.0779 ± 0.0156 | 0.0564 ± 0.0086 | 0.1063 ± 0.0226 |
| Brier after temperature | 0.1057 ± 0.0052 | 0.0840 ± 0.0283 | 0.0758 ± 0.0137 | 0.0565 ± 0.0073 | 0.1062 ± 0.0238 |
| ECE | 0.1273 ± 0.0050 | 0.1071 ± 0.0304 | 0.0901 ± 0.0161 | 0.0676 ± 0.0059 | 0.1241 ± 0.0280 |
| Temperature T (validation) | 1.286 ± 0.114 | 0.917 ± 0.192 | 1.193 ± 0.245 | 0.991 ± 0.162 | 1.029 ± 0.182 |
| Threshold (b), logit (validation) | 1.478 ± 0.827 | 1.004 ± 0.300 | 1.155 ± 2.236 | 0.772 ± 0.370 | 0.654 ± 0.598 |

- **Comparisons** (Section 7; A − B; paired bootstrap; "detectable" = 95 % interval excludes 0 and all three per-seed differences share a sign). Primary: C1 − R1 on ROC-AUC.

| ROC-AUC: A − B | Estimate | 95 % | 99.17 % | Per seed (0, 1, 2) | Detectable |
|---|---|---|---|---|---|
| C1 − R1 | -0.0257 | [-0.0361, -0.0160] | [-0.0399, -0.0128] | -0.0203, -0.0335, -0.0232 | yes |
| C2 − R2 | -0.0092 | [-0.0158, -0.0037] | [-0.0182, -0.0025] | -0.0193, -0.0077, -0.0005 | yes |
| C1 − C2 | -0.0239 | [-0.0350, -0.0141] | [-0.0393, -0.0113] | -0.0090, -0.0282, -0.0345 | yes |
| R1 − R2 | -0.0074 | [-0.0149, -0.0014] | [-0.0172, +0.0002] | -0.0079, -0.0024, -0.0118 | yes |
| S1 − R1 | -0.0203 | [-0.0309, -0.0101] | [-0.0344, -0.0072] | -0.0146, -0.0422, -0.0042 | yes |
| C1 − S1 | -0.0053 | [-0.0165, +0.0041] | [-0.0222, +0.0074] | -0.0058, +0.0088, -0.0190 | no |

| Balanced accuracy (b): A − B | Estimate | 95 % | 99.17 % | Per seed (0, 1, 2) | Detectable |
|---|---|---|---|---|---|
| C1 − R1 | -0.0276 | [-0.0437, -0.0128] | [-0.0500, -0.0052] | -0.0662, +0.0085, -0.0252 | no |
| C2 − R2 | -0.0222 | [-0.0360, -0.0088] | [-0.0408, -0.0051] | -0.0372, -0.0073, -0.0222 | yes |
| C1 − C2 | -0.0321 | [-0.0480, -0.0157] | [-0.0532, -0.0096] | -0.0179, -0.0543, -0.0239 | yes |
| R1 − R2 | -0.0266 | [-0.0433, -0.0098] | [-0.0493, -0.0047] | +0.0111, -0.0701, -0.0209 | no |
| S1 − R1 | -0.0481 | [-0.0677, -0.0298] | [-0.0750, -0.0235] | -0.0850, -0.0372, -0.0222 | yes |
| C1 − S1 | +0.0205 | [+0.0023, +0.0402] | [-0.0037, +0.0454] | +0.0188, +0.0457, -0.0030 | no |

- **Temperature effect** (Section 6 estimand: after − before, mean over seeds; same bootstrap and reading rule):

| Temperature effect (after − before) | Estimate | 95 % | 99.17 % | Per seed (0, 1, 2) | Detectable |
|---|---|---|---|---|---|
| C1 NLL | -0.1055 | [-0.1324, -0.0795] | [-0.1418, -0.0727] | -0.0829, -0.0735, -0.1601 | yes |
| C1 Brier | -0.0037 | [-0.0049, -0.0026] | [-0.0053, -0.0022] | -0.0033, -0.0025, -0.0055 | yes |
| C2 NLL | +0.0336 | [+0.0241, +0.0440] | [+0.0216, +0.0473] | +0.1129, +0.0037, -0.0158 | no |
| C2 Brier | +0.0022 | [+0.0014, +0.0029] | [+0.0012, +0.0032] | +0.0073, +0.0002, -0.0010 | no |
| R1 NLL | -0.0639 | [-0.0840, -0.0456] | [-0.0907, -0.0401] | -0.1045, +0.0231, -0.1102 | no |
| R1 Brier | -0.0021 | [-0.0029, -0.0014] | [-0.0032, -0.0011] | -0.0038, +0.0008, -0.0034 | no |
| R2 NLL | -0.0014 | [-0.0035, +0.0008] | [-0.0042, +0.0016] | -0.0232, +0.0243, -0.0053 | no |
| R2 Brier | +0.0000 | [-0.0003, +0.0004] | [-0.0005, +0.0005] | -0.0011, +0.0015, -0.0004 | no |
| S1 NLL | -0.0022 | [-0.0061, +0.0015] | [-0.0077, +0.0028] | +0.0335, +0.0169, -0.0569 | no |
| S1 Brier | -0.0000 | [-0.0005, +0.0004] | [-0.0006, +0.0006] | +0.0018, +0.0007, -0.0026 | no |

- **Cost** (A7): parameters 2,360,401 (custom CNN) and 11,177,025 (ResNet18); inference on the Kaggle T4, median of 5 repeats: 0.876 ms per image (custom CNN) and 1.026 ms (ResNet18); training seconds per epoch, mean over seeds: C1 15.35, C2 15.42, R1 16.60, R2 16.71, S1 16.68.
- **Laptop CPU timing** (A7; `scripts/time_cpu.py`, commit eac1ab0, 2026-12-20; output `results/evaluation/cpu_timing.json`): Intel Core i5-1334U, 10 PyTorch threads (default; 12 logical CPUs), torch 2.16.0+cpu (the GPU timing used torch 2.11), deterministic mode, mains power. Median of 5 repeats: 28.4 ms per image (custom CNN) and 33.7 ms (ResNet18). The repeats varied widely (custom CNN 13.3-19.5 s, ResNet18 16.1-22.9 s per 640 images): the laptop was in use during the run (a browser open; 1-minute load average 1.0 before it), so these figures are rough. The measurement was taken once and is reported as measured; an earlier dry run on an uncommitted tree (development, not a result) gave 19.5 and 28.7 ms. `analysis.json` was regenerated by `scripts/analyse.py`, unchanged, with this file as an added input (commit 1cf34c4): of its 2,551 earlier values only the code commit differs; the CPU entries are added.
- **Observed, not interpreted:** sensitivity is about 0.99 in every configuration, specificity much lower (0.71-0.85 at threshold (b)); the pneumonia share is 0.742 in validation and 0.625 in test (Section 5 anticipated a possible class-mix shift; whether it explains this is not tested here). R1's threshold (b) varies widely between seeds (SD 2.24). For R1 − R2 on ROC-AUC the 99.17 % interval reaches +0.0002. Temperature scaling lowered test NLL and Brier detectably only for C1; for C2 the intervals lie above 0 (worse after scaling) but the seeds disagree. No result here concerns clinical use.

### A8. Grad-CAM details and the weight-randomisation check (accepted by Joseph 2026-12-20; a deviation by this section's definition)
- **Changes** Section 8: fixes details it leaves open, and widens the randomisation check from the displayed images to the whole test set. Written after the test metrics above exist and before any Grad-CAM map has been computed, so by the rule at the top of the protocol it is a **deviation**; it is reported as one, and the check is also reported for the displayed images as Section 8 implied (below). [reasoned] No detail here depends on the test metrics.
- **Models:** the seed-0 model of each configuration (Section 8), its selected checkpoint checked against `results/confirmatory/weights_sha256.json` (as A7); eval mode, no augmentation, the input normalisation used in training, strict mode with its self-check (A4). Device, versions and commit are recorded.
- **Map:** feature maps A (K × 7 × 7) at `gradcam_target` (stage 6 output for the custom CNN, A3; `layer4[-1]` for ResNet18, Section 3); score s = z for pneumonia, s = −z for normal (Section 8); α_k = mean over the 7 × 7 positions of ∂s/∂A_k; map L = ReLU(Σ_k α_k A_k), 7 × 7 [cited: entry 3, Eq. 1–2].
- **Which class:** each image's map is for the class the model predicts at its threshold (b), z ≥ t_b (A7), with t_b of that run from `results/evaluation/analysis.json`. [reasoned] The map then relates to the decision the model made, including for FP and FN images, and matches Section 8, which groups images by TP, TN, FP, FN at threshold (b) and averages maps per predicted class.
- **Upsampling and normalisation:** 7 × 7 → 224 × 224 bilinear (`torch.nn.functional.interpolate`, `align_corners=False`), for display and for the whole-test-set summary of Section 8. [reasoned, checked numerically 2026-12-20] Both networks reduce 224 to 7 (stride 32), so each map cell summarises a 32 × 32 block; with `align_corners=False` each inner cell's value lands exactly at its block's centre, while `align_corners=True` would shift cells by up to about 10 pixels; the outermost 16 pixels repeat the edge cells. Bilinear weights are non-negative, so the upsampled map stays ≥ 0. For the border share and the mean maps, each upsampled map is divided by its sum; an all-zero map cannot be, so it is counted and left out. Displayed maps are scaled by their own maximum to [0, 1]; an all-zero map is shown blank and marked.
- **Displayed images:** per model, one `numpy.random.default_rng(20261221)`; for the cells TP, TN, FP, FN in this order, `rng.choice` of min(8, n) test indices of that cell (sorted ascending), without replacement; shown in ascending index order (Section 8: 8 per cell, fixed seed, no hand-picking). For the seed-0 models the FN cells hold 1 to 4 images, so all are shown.
- **Randomisation check** (model parameter randomisation, cascading [cited: entry 6, Sec. 3.1]):
  - Blocks, from the top: custom CNN `fc`, `stages[5]`, …, `stages[0]` (7 steps); ResNet18 `fc`, `layer4`, `layer3`, `layer2`, `layer1`, stem (`conv1`, `bn1`) (6 steps). At step k, the top k blocks are re-initialised and the rest keep their trained weights; the last step is the fully re-initialised network.
  - Re-initialisation: each model's own initialisation, so the random network is an untrained network of the same architecture (the paper's comparison, entry 6, p. 2). Convolutions Kaiming-normal (`mode="fan_out"`, `nonlinearity="relu"`); BatchNorm weight 1, bias 0, running mean 0, running variance 1 (`reset_parameters`); linear layers PyTorch's default (`reset_parameters`) [cited: torchvision 0.29.2 `ResNet.__init__`, as A3; torch 2.16 `BatchNorm` and `Linear` source]. `torch.manual_seed(0)` immediately before each block is re-initialised, so a block's random weights do not depend on the steps before it. [reasoned] The paper used a truncated normal (sd 0.01) and reports the same results with a uniform distribution [cited: entry 6, App. B].
  - Images: all 624 test images. The class (z or −z) is the trained model's predicted class and stays fixed at every step.
  - Similarity: Spearman rank correlation between the trained and the randomised 7 × 7 map (49 values per image): the Pearson correlation of the ranks, tied values given their average rank. Grad-CAM maps are ≥ 0, so the paper's variants with and without absolute values coincide. Undefined if either map is constant (including all zero) or has a non-finite value; such images are counted per model and step and left out of the summary.
  - Summary per model and step: median, minimum and maximum over the images with a defined value, and the number undefined. Descriptive only, no pass threshold (Section 8). For reference, the paper reports values near 0 between unrelated maps [cited: entry 6, App. B].
  - Original plan, reported too: the same summary over the displayed images only (up to 32 per model).
- **Border measure (corrects Section 8):** the border is the set of pixels whose centre lies in the outer 10 % of the width or height, 22 pixels per side at 224. A uniform map puts 1 − (180/224)² = 0.3543 of its mass there, not the 36 % stated in Section 8 (1 − 0.8², which assumes a border 22.4 pixels wide; own approximation, found 2026-12-20). The code computes the reference from the same mask.
- **Not done** (stated as limitations): the independent layer randomisation and the data randomisation test (training on permuted labels) of entry 6; SSIM and HOG similarity.
- **Unchanged:** Section 8's reading of the maps; no claim that maps locate lesions or are clinically meaningful. Passing the check shows only that the maps depend on the learned weights, not that they are faithful [reasoned; entry 6, Sec. 6].
- **Implementation** (recorded 2026-12-20, before the Grad-CAM job; Joseph's decisions of the same day; code: `src/gradcam.py`, `src/gradcam_analysis.py`, `scripts/analyse_gradcam.py`, `kaggle/11_gradcam/`):
  - Cells and classes: each image's cell (TP, TN, FP, FN) and mapped class come from its test logit in `results/evaluation/logits.npz` (SHA-256 dd93cd24…) and t_b in `results/evaluation/analysis.json`, compared in float64 (z ≥ t_b), not from logits recomputed in the job. The job recomputes each logit while computing its map and stops, writing no maps, if any recomputed logit lies on the other side of t_b, or differs from the stored one by more than 1e-4. Before any test image, it also stops if any validation logit recomputed without gradients differs from the stored one by more than 1e-4, or if t_b differs from Youden's threshold refitted on the stored validation logits. So the maps belong to the cells and classes already reported.
  - Re-initialisation runs on the CPU (`torch.manual_seed(0)` inside `torch.random.fork_rng`, so the global random state is restored), and the model is then moved to the GPU: a random draw on a GPU tensor uses the GPU's generator, so the same seed would give other weights there. The SHA-256 of each step's weights is recorded; after the job it will be compared with the same re-initialisation of the same checkpoints on the laptop (another torch version), with no data.
  - Border share: per model and predicted class, the mean over the defined maps (equal to the border share of the mean map, which is checked), median, minimum and maximum, with the number of all-zero maps left out. Upsampling and normalisation in float64.
  - The job writes maps and logits only; every reported number is computed from them by `scripts/analyse_gradcam.py`, committed before the job and not changed after it.

### Record: Grad-CAM (Section 8, A8; 2026-12-20, not an amendment)
- **Run:** Kaggle job `kaggle/11_gradcam/`, version 1, commit c4a79d8, 2026-12-20 21:04-21:08 UTC (222 s, of which the test suite 150 s); Tesla T4 (one visible), driver 580.178.04, torch 2.11.0+cu130, torchvision 0.26.0+cu130, CUDA 13.0, cuDNN 92700, Python 3.13.16, NumPy 2.1.3, SciPy 1.16.3; internet off; the checkpoints come from the confirmatory job's output (job 09, a kernel source). Models: the seed-0 run of each configuration (A8).
- **Checks, in order; each had to pass before the next step** (`kaggle/11_gradcam/gradcam_job.py`):
  1. The bundled `results/evaluation/logits.npz` and `analysis.json` have their committed SHA-256 (dd93cd24..., 980883...).
  2. Test suite: 453 passed, 2 skipped (the cached-ImageNet-weights tests only; the job has no internet and needs none). The CUDA Grad-CAM test under strict mode ran and passed for both architectures.
  3. The 5 seed-0 checkpoints match `results/confirmatory/weights_sha256.json`, and their settings match their run names; deterministic mode and its self-check (A4) passed.
  4. For every run, t_b in `analysis.json` equals Youden's threshold refitted on the stored validation logits; the dataset labels equal the stored ones (validation 135/389, test 234/390, normal/pneumonia).
  5. Before any test image: validation logits recomputed without gradients equal the stored ones (largest absolute difference 0.0, all 5 models; tolerance 1e-4).
  6. Trained maps of all 624 test images: the logits recomputed with the maps equal the stored ones (largest absolute difference 0.0); no image changed side of t_b (the stored test logit closest to t_b lies 0.0047 from it, C2); no trained map is all zero.
  7. Cascading randomisation: 7 steps for the custom CNN, 6 for ResNet18, 32 in all, with the SHA-256 of each step's weights recorded. At the last step the weights are identical within each architecture (C1 = C2; R1 = R2 = S1; 29 distinct hashes of 32), as re-initialising every block after `torch.manual_seed(0)` implies.
- **Output** (commit dc3ad35): `results/gradcam/gradcam.npz` (SHA-256 23fd3da0..., as recorded by the job), `gradcam.json`, `kaggle_tests.txt` (the job's test output). The downloaded files equal the committed ones byte for byte.
- **Summary:** `scripts/analyse_gradcam.py` and the `src` code it uses, last changed in commit 1abe1ff, before the job's commit, and unchanged since, run once on the job output at commit dc3ad35 (clean tree). Before summarising it repeats the checks of steps 4 and 6 (t_b against Youden refitted, labels, side changes, tolerance) and checks that each mean border share equals the border share of the mean map. Output: `results/gradcam/summary.json`, with the SHA-256 of its four inputs (`gradcam.npz`, `logits.npz`, `analysis.json`, `split_counts.json`); and `summary_arrays.npz` (per-image values and mean maps, SHA-256 05560a23...), not committed (Joseph's decision, 2026-12-20): it is derived, and the same script regenerates it byte for byte (checked 2026-12-20).
- **Independent check:** `scripts/check_gradcam_summary.py` (commit 17c128a) recomputes `summary.json` without `src.gradcam` or `src.gradcam_analysis`: bilinear upsampling by an explicit 224 × 7 weight matrix, the border by an integer pixel rule, Spearman's ρ by `scipy.stats.spearmanr`, statistics by Python's `statistics` module, A8's display selection replayed, and the cells by brute force (they also equal the threshold-(b) confusion matrices in `analysis.json`). All counts and indices agree exactly; the 243 numerical values agree to within 2.2e-16. Its `--planted` mode plants ten mistakes one at a time in copies of `summary.json` (border shares, ρ statistics, counts, a displayed index, a cell count, the uniform reference); each is detected.
- **Laptop check of the re-initialisation** (A8, Implementation): `scripts/check_reinit_hashes.py` (commit 1277572) on the laptop CPU, torch 2.16.0+cpu, torchvision 0.29.2+cpu, weights only, no data: each checkpoint is first checked against `weights_sha256.json`, then the cascade is repeated. The SHA-256 of the weights equals the job's at all 32 steps (`results/gradcam/laptop_reinit_hashes.json`).
- **This record:** generated from the result files by `scripts/record_gradcam.py` and checked against them by `scripts/check_record_gradcam.py` (commit 17c128a; its `--planted` mode plants mistakes in copies of the text). *[Correction 2026-12-21: from commit 8241548 both scripts stopped, because their rule counted any file added to `src/` (the A9 modules) as a change to the analysis code; found while checking the A9 record. The rule now covers the files of `scripts/analyse_gradcam.py` and `src/` present at the job's commit, none of which has changed. The record was regenerated with the corrected scripts: only the scripts' commit and this note changed; no result changed.]*
- **Cells and displayed images** (seed-0 models, test set, threshold (b); t_b fitted on validation, rounded to 3 decimals; displayed = min(8, n) per cell, A8):

| Model | t_b (validation) | TP | TN | FP | FN | Displayed images | Closest stored test logit to t_b |
|---|---|---|---|---|---|---|---|
| C1 | 0.524 | 389 | 167 | 67 | 1 | 25 | 0.0268 |
| C2 | 1.141 | 388 | 176 | 58 | 2 | 26 | 0.0047 |
| R1 | 2.638 | 389 | 198 | 36 | 1 | 25 | 0.0475 |
| R2 | 0.355 | 387 | 194 | 40 | 3 | 27 | 0.0278 |
| S1 | 0.000 | 386 | 160 | 74 | 4 | 28 | 0.0344 |

- **Border share** of the trained maps (A8: 22 pixels per side; each map upsampled and divided by its sum; a uniform map gives 0.3543). Per model and predicted class: number of maps, all-zero maps left out, and the mean, median, minimum and maximum over the maps used; rounded to 4 decimals. Each mean equals the border share of the class's mean map (checked by the summary script and the independent check).

| Model | Predicted class | Maps | All-zero | Mean | Median | Min | Max |
|---|---|---|---|---|---|---|---|
| C1 | pneumonia | 456 | 0 | 0.2925 | 0.2950 | 0.1583 | 0.4709 |
| C1 | normal | 168 | 0 | 0.2575 | 0.2531 | 0.1370 | 0.4278 |
| C2 | pneumonia | 446 | 0 | 0.2524 | 0.2558 | 0.1166 | 0.3589 |
| C2 | normal | 178 | 0 | 0.2702 | 0.2618 | 0.1230 | 0.4800 |
| R1 | pneumonia | 425 | 0 | 0.3435 | 0.3443 | 0.2778 | 0.5241 |
| R1 | normal | 199 | 0 | 0.1889 | 0.1886 | 0.0083 | 0.3071 |
| R2 | pneumonia | 427 | 0 | 0.3298 | 0.3324 | 0.1433 | 0.5289 |
| R2 | normal | 197 | 0 | 0.2081 | 0.2026 | 0.0881 | 0.3833 |
| S1 | pneumonia | 460 | 0 | 0.3728 | 0.3572 | 0.2980 | 0.6624 |
| S1 | normal | 164 | 0 | 0.1883 | 0.1927 | 0.0400 | 0.2984 |

- **Randomisation check** (A8; cascading: at step k the top k blocks are re-initialised). Spearman's ρ between each image's trained map and its map at that step, for all 624 test images and, as Section 8 originally planned, for the displayed images only; undefined values (a constant map) are counted and left out; median, minimum and maximum rounded to 3 decimals.

| Model | Step | Block added | All: undefined | All: median | All: min | All: max | Displayed: undefined (of n) | Displayed: median | Displayed: min | Displayed: max |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 1 | `fc` | 228 | 0.031 | -0.816 | 0.898 | 8 of 25 | 0.002 | -0.516 | 0.788 |
| C1 | 2 | `stages[5]` | 0 | 0.100 | -0.408 | 0.560 | 0 of 25 | 0.101 | -0.211 | 0.374 |
| C1 | 3 | `stages[4]` | 2 | 0.116 | -0.488 | 0.583 | 0 of 25 | 0.050 | -0.260 | 0.370 |
| C1 | 4 | `stages[3]` | 4 | -0.063 | -0.568 | 0.860 | 0 of 25 | -0.015 | -0.490 | 0.560 |
| C1 | 5 | `stages[2]` | 5 | -0.140 | -0.593 | 0.690 | 2 of 25 | -0.089 | -0.388 | 0.497 |
| C1 | 6 | `stages[1]` | 0 | -0.099 | -0.529 | 0.735 | 0 of 25 | -0.124 | -0.460 | 0.518 |
| C1 | 7 | `stages[0]` | 1 | -0.067 | -0.612 | 0.625 | 0 of 25 | -0.125 | -0.522 | 0.438 |
| C2 | 1 | `fc` | 11 | -0.031 | -0.747 | 0.420 | 0 of 26 | -0.240 | -0.643 | 0.329 |
| C2 | 2 | `stages[5]` | 0 | 0.018 | -0.478 | 0.451 | 0 of 26 | 0.032 | -0.210 | 0.250 |
| C2 | 3 | `stages[4]` | 4 | 0.029 | -0.445 | 0.598 | 0 of 26 | 0.062 | -0.395 | 0.331 |
| C2 | 4 | `stages[3]` | 1 | -0.136 | -0.543 | 0.748 | 0 of 26 | -0.051 | -0.540 | 0.482 |
| C2 | 5 | `stages[2]` | 0 | -0.174 | -0.491 | 0.802 | 0 of 26 | -0.131 | -0.488 | 0.638 |
| C2 | 6 | `stages[1]` | 0 | -0.190 | -0.616 | 0.751 | 0 of 26 | -0.067 | -0.445 | 0.684 |
| C2 | 7 | `stages[0]` | 1 | -0.220 | -0.599 | 0.687 | 0 of 26 | -0.195 | -0.471 | 0.507 |
| R1 | 1 | `fc` | 0 | 0.082 | -0.602 | 0.970 | 0 of 25 | 0.175 | -0.350 | 0.892 |
| R1 | 2 | `layer4` | 0 | 0.014 | -0.527 | 0.552 | 0 of 25 | 0.034 | -0.176 | 0.503 |
| R1 | 3 | `layer3` | 0 | -0.137 | -0.559 | 0.471 | 0 of 25 | -0.053 | -0.393 | 0.224 |
| R1 | 4 | `layer2` | 0 | -0.162 | -0.628 | 0.485 | 0 of 25 | -0.097 | -0.383 | 0.190 |
| R1 | 5 | `layer1` | 0 | -0.194 | -0.702 | 0.537 | 0 of 25 | -0.059 | -0.484 | 0.337 |
| R1 | 6 | `stem` | 0 | -0.193 | -0.636 | 0.469 | 0 of 25 | -0.173 | -0.533 | 0.335 |
| R2 | 1 | `fc` | 0 | 0.531 | -0.688 | 0.946 | 0 of 27 | 0.619 | -0.081 | 0.842 |
| R2 | 2 | `layer4` | 0 | -0.089 | -0.471 | 0.363 | 0 of 27 | -0.112 | -0.391 | 0.197 |
| R2 | 3 | `layer3` | 0 | -0.124 | -0.561 | 0.470 | 0 of 27 | -0.130 | -0.360 | 0.311 |
| R2 | 4 | `layer2` | 0 | -0.169 | -0.639 | 0.486 | 0 of 27 | -0.148 | -0.493 | 0.149 |
| R2 | 5 | `layer1` | 0 | -0.196 | -0.692 | 0.450 | 0 of 27 | -0.170 | -0.598 | 0.214 |
| R2 | 6 | `stem` | 0 | -0.193 | -0.661 | 0.518 | 0 of 27 | -0.198 | -0.520 | 0.386 |
| S1 | 1 | `fc` | 0 | 0.123 | -0.435 | 0.660 | 0 of 28 | 0.121 | -0.328 | 0.363 |
| S1 | 2 | `layer4` | 0 | 0.034 | -0.590 | 0.638 | 0 of 28 | -0.065 | -0.314 | 0.265 |
| S1 | 3 | `layer3` | 0 | -0.181 | -0.582 | 0.318 | 0 of 28 | -0.160 | -0.409 | 0.069 |
| S1 | 4 | `layer2` | 0 | -0.131 | -0.590 | 0.416 | 0 of 28 | -0.189 | -0.452 | 0.155 |
| S1 | 5 | `layer1` | 0 | -0.080 | -0.479 | 0.547 | 0 of 28 | -0.058 | -0.479 | 0.179 |
| S1 | 6 | `stem` | 0 | -0.078 | -0.523 | 0.519 | 0 of 28 | -0.035 | -0.433 | 0.200 |

- **Observed, not interpreted:**
  - Every undefined ρ comes from an all-zero map of the randomised model (at every step the count equals the job's count of all-zero maps, and no map has a non-finite value). Most are at C1's first step (`fc` only): 228 of 624. The other 29 are spread over C1 and C2 (table above); the three ResNet18 models have none.
  - Median ρ at the first step (`fc` only): C1 0.031, C2 -0.031, R1 0.082, R2 0.531, S1 0.123. At every later step, every model's median lies between -0.220 and 0.116; at the last step (fully re-initialised network): C1 -0.067, C2 -0.220, R1 -0.193, R2 -0.193, S1 -0.078.
  - At every step of every model, the lowest per-image ρ is at most -0.408 and the highest at least 0.318.
  - Border share: one of the ten means lies above the uniform reference (0.3543): S1, predicted pneumonia, 0.3728. The others range from 0.1883 to 0.3435.
  - The maps were not compared with any annotation; nothing here shows where lesions are, or concerns clinical use (Section 8).
- **Figures** (`results/figures/`, plotting only, no model): `gradcam_displayed_<model>.png`, the 131 displayed images (each as stored, grey 0-255, and with its map: map ÷ its maximum, viridis at 50 % opacity, dashed 22-pixel border); `gradcam_mean_maps.png`, the mean map per model and predicted class × 224² (1 = uniform), one colour scale (0 to 3.54); `gradcam_randomisation.png`, the medians and ranges of the table above. Made by `scripts/figures_gradcam.py` (commit 17c128a) from the published data file (MD5 as published). The presentation was fixed before the first run (Joseph, 2026-12-20; commit 9ba8d93); the figures were redrawn on 2026-12-26 at the paper's text width, with larger text and shorter titles: same images, maps, colours and scales. `scripts/check_figures_gradcam.py` checks every panel and value in `gradcam_figures.json`, and the PNG hashes, against the source files; 14 planted mistakes detected.
- **Deviations:** A8 itself is a deviation (written after the test metrics). The job and the summary followed A8 and its Implementation bullet; no further deviation.

### A9. Blinded visual check of the displayed Grad-CAM maps (accepted by Joseph 2026-12-21; a deviation by this section's definition)
- **Changes** Section 8, "Reading the maps": Section 8 says we "note recurring attention to non-anatomical features (text markers, image borders, devices)" but gives no method. Written after the Grad-CAM maps and figures exist, so it is a **deviation**. Disclosed: both raters have seen the labelled figures (Joseph in messages; an earlier Claude session viewed all 131 while checking the figures). This text was drafted in a session that had not viewed them. The categories are Section 8's, not chosen from the maps.
- **Items** (GRRAS items 6, 7, 11 [cited: entry 7]): the 131 maps displayed per A8 (`results/gradcam/summary.json`, `displayed`), which show 80 distinct test X-rays (50 once, 30 two to five times). Plotting only, no model; drawn from committed files (`gradcam.npz`; the data file, MD5 as published). No sample size calculation: the number is fixed by A8's random selection (fixed seed, up to 8 per cell, no hand-picking).
- **Bright region R:** the pixels where the upsampled 224 × 224 map (A8, float64) is at least half of that map's own maximum, drawn on the sheet as a contour line, no colour map. [reasoned, checked numerically for all 49 cell positions 2026-12-21] The threshold uses the upsampled map's maximum, not the 7 × 7 one: a single cell of value 1 among zeros reaches (63/64)² ≈ 0.969 after upsampling if it is an interior cell (no pixel centre falls on a cell centre), 63/64 ≈ 0.984 on a non-corner edge, and keeps 1 only in a corner (on a 16 × 16 plateau). R is never empty (no displayed map is all zero; Record: Grad-CAM). Half-maximum is a convention fixed before any rating; R shows where the map is bright, not what the model uses.
- **Part 1, presence** (80 X-rays, plain image only): (a) text or marker: letters, digits or symbols in the image; (b) device: tube, line, wire, electrode, clip or other man-made object. Answer each: yes / no / unclear. Full definitions, with the rule "unclear only when the rater cannot decide after looking", in a rater instruction file committed before rating.
- **Part 2, overlap** (131 maps): the plain X-ray beside the X-ray with R. For (a) and (b): does R overlap any part of such an object? yes / no / unclear.
- **Border:** measured, not rated: per displayed map, the share of R's pixels inside the 22-pixel border (A8) and whether R touches it. The border share of all 624 maps is in the record.
- **Blinding:** the sheet is made by a script; items shuffled with `numpy.random.default_rng(20261222)`, separately per part; identified only by an item number (no model, cell, label, z or test index). The key (item → model, test index, cell) is written to a separate file. Stated limits: a repeated X-ray can be recognised; the raters saw the labelled figures beforehand.
- **Raters and order** (GRRAS items 4, 8, 9, 12): Joseph (mathematics and data science background, no training in radiology); Claude (model ID recorded), a language model whose reading of fine detail in grey-scale images is not validated, in a new session given only the sheet and the instructions, told not to open `results/` or the figures. Neither is a radiologist; no rater training beyond the written instructions. Ratings are made independently, with no communication about items. Order: Joseph completes his ratings first, outside the repository, and records the SHA-256 of the finished file in the session before Claude's rating session starts; neither rater sees the other's answers before both files are complete. Both files are then committed, Joseph's checked against its recorded SHA-256, before the key is used. Ratings are not changed afterwards.
- **Analysis** (script and tests committed before rating):
  - per question: Cohen's κ (unweighted, three categories) [cited: entry 8, Eq. 1], the proportion of agreement p_o and the full 3 × 3 table of answers (GRRAS items 13, 15). If the chance agreement p_e (Cohen's p_c) equals 1, κ is reported as undefined, with p_o. Pooled over all models; per-model and per-cell counts are descriptive, without intervals (about 26 maps per model).
  - uncertainty (GRRAS item 13; Joseph, 2026-12-21): 95 % percentile bootstrap intervals for κ and p_o, resampling X-rays, not maps: 2,000 resamples of the 80 X-rays with replacement, `numpy.random.default_rng(20261223)`, one set of resamples shared by both parts and all questions. Part 1 takes the presence answers of the drawn X-rays (an X-ray drawn twice counts twice); Part 2 takes the overlap answers of every map of each drawn X-ray (a cluster bootstrap, so the repeated X-rays are not treated as independent). Percentiles 2.5 and 97.5, NumPy's default (linear), as A7 (`src/stats.py`, `percentile_interval`). Resamples in which κ is undefined are counted and left out; if the point κ is undefined, no interval. [reasoned] The intervals cover the sampling of X-rays only, with the two raters fixed; with 80 X-rays they are approximate, and more so if "yes" answers turn out to be rare. Cohen's analytic standard error is not used: he states it as adequate for N ≥ 100 and independent units [cited: entry 8, pp. 38, 43].
  - tests: κ checked against `sklearn.metrics.cohen_kappa_score`, a direct implementation, and the published examples (entry 8, Table 2: κ .492; entry 9, Tables 1–6), all reproduced 2026-12-21; plus deliberate-mistake checks.
  - no verbal labels such as 'moderate' or 'substantial' (GRRAS item 14: arbitrary). Software and versions reported (item 10).
  - κ can be low despite high agreement when the answers are unbalanced [cited: entry 9, p. 544]; so κ, p_o and the table are always reported together.
  - not reported: proportions of specific agreement, listed by GRRAS for nominal data [cited: entry 7, Table 2] (Joseph, 2026-12-21); the full tables above allow them to be computed.
  - no adjudication; per model and cell (TP, TN, FP, FN): counts per rater and the count where both answer "yes", including items with no object seen.
- **Usable by others:** the sheet, instructions, blank form and key are published with the ratings; the analysis script takes any number of rater files, so later ratings (e.g. by a radiologist) need no code change and are reported separately, dated.
- **Not claimed:** "no" does not show that a model ignores such features (Section 1, Q4); overlap shows where the map is bright, not what the model uses (entry 6). No lesion localisation, no clinical meaning.
- **Reporting:** the write-up follows the GRRAS items (entry 7); the agreement study is named as an interrater agreement study (item 1).
- **Assumption not met** (stated): Cohen's κ assumes independent units [cited: entry 8, p. 38]; Part 2 repeats X-rays across models. The cluster bootstrap allows for this in the interval; the point value still weights an X-ray by its number of maps.
- **Implementation** (Joseph, 2026-12-21, before any rating):
  - Sheet: R is drawn as a line with a light uniform tint inside (one colour, not a colour map), because a line alone is ambiguous here. Measured on the 131 displayed maps from `gradcam.npz` (map arrays only; no image displayed; `scipy.ndimage.label`, 4-connectivity): R touches the image edge in 123 maps; it has 1 part in 97 maps, 2 in 26 and 3 in 8; no R has a hole.
  - R's area per map (share of the 224 × 224 pixels; measured range 0.088 to 0.950, median 0.331; recomputed independently with torch `interpolate` and `binary_fill_holes`) is reported with the overlap answers: per map in the results, and per model and cell as median, minimum and maximum. [reasoned] A larger R overlaps more of any image, so an overlap is less specific when R is large. Descriptive only; no rating changes.
  - Rater instructions: `docs/a9_rater_instructions.md`, committed before rating.
- **Implementation, continued** (Joseph, 2026-12-21, before any rating; code: `src/agreement.py`, `src/a9_sheet.py`, `scripts/make_a9_sheet.py`, `scripts/analyse_a9.py`, `scripts/a9_check_form.py`; independent checks sharing no code with them: `scripts/check_a9_sheet.py`, `scripts/check_a9_analysis.py`; commits 8241548, 700a69b, 310b06e, 7249870 and the one adding this text):
  - Items: the X-rays in ascending test index; the maps in the order C1, C2, R1, R2, S1, then TP, TN, FP, FN, then ascending test index. One `numpy.random.default_rng(20261222)`: `permutation(80)` gives Part 1's order, then `permutation(131)` Part 2's; item k shows element k − 1 of the permuted list.
  - R: pixels exactly at half the maximum belong to R.
  - Pages (presentation proposed by Claude and accepted by Joseph, 2026-12-21; the layout was checked by eye only on a page made from a synthetic image and map): one item per PNG, without metadata. The X-ray as stored (grey 0–255), enlarged 3 × by repeating pixels. R's line is drawn on R's own pixels: those within 2 display pixels (Chebyshev distance) of a pixel outside R, the image edge not counting as outside, in orange (255, 140, 0); the rest of R is tinted with the same colour at 15 %, (85 g + 15 c + 50) // 100 per channel. So "inside R or under its line" (instructions) is exactly R. The only text is "Part p, item n".
  - Measures per map: R's area; its border share (the share of R's pixels in the 22-pixel border of A8); whether R touches that border and the image edge; its number of parts (4-connectivity). Per model and cell, besides the area: the border share's median, minimum and maximum, and the number of R touching the border (Joseph, 2026-12-21; descriptive, like the area).
  - Bootstrap: `rng.integers(0, 80, (2000, 80))` from `numpy.random.default_rng(20261223)`, the columns being the X-rays in ascending test index; one set for both parts, both questions and every pair of raters. κ is computed in integers up to one final division and is undefined exactly when Σ rᵢcᵢ = N² (p_e = 1).
  - Raters: κ for every pair of rater forms, in the order given (table rows: the first rater). Joseph and Claude are the pair this amendment reports; later raters are reported per pair, dated.
  - Forms: a valid form is UTF-8 without byte-order mark, with the blank form's header and rows in its order, and every answer spelled exactly `yes`, `no` or `unclear`; CSV quoting and CRLF line ends are read as CSV defines them. Each rater checks the format before handing in with `check_form.py` in the sheet folder (a copy of `scripts/a9_check_form.py`: standard library only, reads only the form, lists every problem, prints the SHA-256 of a valid form); the instructions say so (paragraph added 2026-12-21, before any rating). The SHA-256 of each handed-in form is recorded, and the analysis refuses a form with another SHA-256.
  - Key and blinding: the sheet script writes the key outside the repository and refuses a key or sheet inside it. The sheet manifest (`results/a9/sheet_manifest.json`, committed before rating) holds the SHA-256 of the key and of every page, and no link between item and model, cell or X-ray; the key file is committed after both forms. Claude's rating session runs in a folder outside the repository that holds only the sheet folder (pages, instructions, blank form, rater record, form check), so the project's notes are not loaded; Claude writes each answer to the form right after its item and records any loss of context in the rater record. [reasoned] The key can be regenerated from committed files with the sheet script, so blinding rests on the raters not doing so, as the instructions ask.
  - Checks: the sheet script stops before writing anything unless the input hashes, the published data file, the labels, the displayed maps and their cells agree; there are 131 maps of 80 X-rays (50 shown once, 30 two to five times); and R's measures equal those stated above. None of the three exact-duplicate test pairs (`results/data_checks/duplicates.json`) has both images among the 80 X-rays; one has one. Dry runs used fake images and simulated forms only: no page with a real X-ray was made, and the dry-run pages (real regions R on fake images) were checked by script, not viewed.
  - Not done (Joseph, 2026-12-21): no comparison of a rater's Part 1 and Part 2 answers.
  - Page PNGs (Joseph, 2026-12-21, before any rating): committed, as `results/a9/sheet/` with the other sheet files, so that the pages rated are published as they were (A9, "Usable by others"). [reasoned, not tested] A rebuild with other library versions, such as another Pillow or FreeType for the header text, may not be byte-identical. The sheet was made once, from the clean tree at commit 0946fcb, outside the repository, and copied unchanged; every file's SHA-256 equals the manifest's, and `scripts/check_a9_sheet.py` passes on both copies (with 23 of 23 planted mistakes detected on the original). The key stays outside the repository until both forms are committed.

### Record: visual check (A9; 2026-12-21, not an amendment)
- **Sheet** (GRRAS items 6, 7, 11 [cited: entry 7]): made once from the clean tree at commit 0946fcb and committed in 95db708 before any rating: 80 test X-rays (Part 1) and the 131 displayed maps (Part 2), 211 items, two questions each (marker, device), answers yes, no, unclear. Key SHA-256 d4d97f9a..., recorded in the manifest before rating. `scripts/check_a9_sheet.py`, rerun for this record on the committed sheet with the committed key: every page, the key's item order, the blank form and the manifest are rebuilt and equal; 23 of 23 planted mistakes detected. The rating folder used by the second rater held only the sheet; its pages equal the manifest (checked by hash after rating).
- **Rater 1, Joseph** (items 4, 8, 9, 12): mathematics and data science background, no training in radiology. Rated outside the repository on 2026-12-21, 11:00-15:48 CAT; device and screen as recorded: "Dell Inc. Dell 15 DC15250 and 1920x1080 resolution screen"; zoomed in: yes. Form handed in 16:06 CAT with SHA-256 6bf1e0f2..., recorded before the second rater's session started.
- **Rater 2, Claude** (items 4, 8, 9, 12): `claude-opus-5-5`, effort high, in Claude Code v2.1.353, started in a folder outside the repository holding only the sheet (no project notes loaded; a team account whose administrator may apply managed settings). Given only the sheet, the instructions and an opening message written by the main session, the Claude session working on the project, and pasted by Joseph (`results/a9/rater2_opening_message.txt`, SHA-256 b79fc777..., the text as given to Joseph; the pasted copy itself was not saved, and the rater record quotes its step 3): work only in that folder, no web, no script except `check_form.py`, write each item's answers before the next page, note any loss of context. Joseph approved its actions (manual approval, then automatic approval of file edits inside the folder). Rated 2026-12-21, 16:26:05-16:39:46 CAT (13 min 41 s for 211 items), each page viewed as an image through its file-reading tool, no zoom. Form SHA-256 f5125e06....
- **Commits, in A9's order:** sheet 95db708; both forms and rater records, unchanged, 7f6a3f3; key e2052cb; analysis d5a65ba. Each form equals its recorded SHA-256.
- **Disclosures and deviations** (events during and after rating, before the analysis):
  1. During his rating Joseph asked the main session whether a letter cut off by the image edge counts. The answer only quoted the instructions ((a) includes "characters that are cut off by the image edge or only partly visible"; 'unclear' only when the rater cannot decide after looking carefully); no item was named. His rater record does not mention it.
  2. Joseph's first format check (`check_form.py`) found 4 answers with a stray space. The main session saw only the line numbers and the type of problem, through filtered output, never the answers; Joseph removed the spaces himself; the checked form is the one recorded (6bf1e0f2...).
  3. **Deviation from the instructions** (rater 2): a question arose during rating, not before it (whether small, regularly spaced tick marks along an image edge count as symbols under (a)). The instructions ask raters to stop before rating and not to interpret unclear rules; the rater instead answered 'unclear' for the marker question wherever such ticks were the only possible marker, the same way throughout, and changed one earlier answer (Part 1, item 1) accordingly (changes are allowed before hand-in). Its record calls this not interpreting the rule; it is reported here as an interpretation.
  4. Rater 2's context was compacted at Part 2, item 89, after the page was viewed and before its answers were written; its record says the answers were written 'from that viewing', without viewing the page again.
  5. After Joseph's form was hashed, parts of rater 2's record were visible on his screen and in the main session, before the analysis. That record states one answer (Part 1, item 1, marker: unclear); no other answer of either form was seen before the analysis.
- **Analysis** (items 10, 13): `scripts/analyse_a9.py` and the `src` code it uses, last changed in commit 0946fcb (before any rating) and unchanged since, run once at commit e2052cb (clean tree); Joseph is the first rater (table rows). 2,000 resamples of the 80 X-rays, `default_rng(20261223)`, as A9. Software: Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1. Independent check: `scripts/check_a9_analysis.py` (scikit-learn, its own bootstrap) recomputes every value and agrees; 19 of 19 planted mistakes detected.
- **This record:** generated by `scripts/record_a9.py` and checked by `scripts/check_record_a9.py` (commit 66afa85; its `--planted` mode plants mistakes in copies of the text).
- **Agreement** (Cohen's κ, unweighted, three categories; p_o the proportion of agreement, p_e the chance agreement; 95 % percentile intervals from the cluster bootstrap over X-rays; resamples with undefined κ left out and counted; rounded to 3 decimals):

| Part | Question | Items | κ | κ 95 % | Undefined resamples | p_o | p_o 95 % | p_e |
|---|---|---|---|---|---|---|---|---|
| 1 | marker | 80 | 0.739 | [0.563, 0.887] | 0 | 0.900 | [0.825, 0.963] | 0.616 |
| 1 | device | 80 | 0.892 | [0.729, 1.000] | 0 | 0.975 | [0.938, 1.000] | 0.769 |
| 2 | marker | 131 | 0.554 | [0.148, 0.854] | 0 | 0.954 | [0.908, 0.991] | 0.897 |
| 2 | device | 131 | 0.747 | [0.468, 0.929] | 1 | 0.947 | [0.894, 0.986] | 0.789 |

- **Full tables** (GRRAS item 15): rows Joseph's answer, columns Claude's.

| Part | Question | Joseph | Claude: yes | Claude: no | Claude: unclear | Total |
|---|---|---|---|---|---|---|
| 1 | marker | yes | 15 | 0 | 0 | 15 |
| 1 | marker | no | 1 | 57 | 7 | 65 |
| 1 | marker | unclear | 0 | 0 | 0 | 0 |
| 1 | device | yes | 9 | 0 | 1 | 10 |
| 1 | device | no | 0 | 69 | 1 | 70 |
| 1 | device | unclear | 0 | 0 | 0 | 0 |
| 2 | marker | yes | 4 | 1 | 0 | 5 |
| 2 | marker | no | 1 | 121 | 4 | 126 |
| 2 | marker | unclear | 0 | 0 | 0 | 0 |
| 2 | device | yes | 12 | 1 | 0 | 13 |
| 2 | device | no | 3 | 112 | 2 | 117 |
| 2 | device | unclear | 0 | 1 | 0 | 1 |

- **Part 2 by model and cell** (descriptive, no intervals): maps; answers 'yes' per rater and both 'yes'; R's area (share of the image) and border share (share of R's pixels in the 22-pixel border), median [min, max], rounded to 3 decimals; maps whose R touches the border.

| Model | Cell | Maps | Marker yes: J / C / both | Device yes: J / C / both | R area | R border share | R touches border |
|---|---|---|---|---|---|---|---|
| C1 | TP | 8 | 0 / 0 / 0 | 3 / 3 / 3 | 0.669 [0.550, 0.892] | 0.271 [0.183, 0.295] | 8 |
| C1 | TN | 8 | 1 / 1 / 1 | 0 / 0 / 0 | 0.367 [0.180, 0.531] | 0.214 [0.091, 0.331] | 8 |
| C1 | FP | 8 | 0 / 0 / 0 | 0 / 0 / 0 | 0.453 [0.170, 0.873] | 0.228 [0.193, 0.476] | 8 |
| C1 | FN | 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0.381 [0.381, 0.381] | 0.371 [0.371, 0.371] | 1 |
| C2 | TP | 8 | 1 / 0 / 0 | 2 / 3 / 2 | 0.399 [0.331, 0.594] | 0.130 [0.036, 0.227] | 8 |
| C2 | TN | 8 | 0 / 0 / 0 | 0 / 0 / 0 | 0.201 [0.101, 0.399] | 0.279 [0.082, 0.396] | 8 |
| C2 | FP | 8 | 0 / 0 / 0 | 0 / 0 / 0 | 0.231 [0.118, 0.376] | 0.140 [0.000, 0.310] | 7 |
| C2 | FN | 2 | 0 / 0 / 0 | 0 / 0 / 0 | 0.180 [0.146, 0.214] | 0.247 [0.176, 0.318] | 2 |
| R1 | TP | 8 | 0 / 1 / 0 | 2 / 2 / 2 | 0.799 [0.579, 0.950] | 0.301 [0.275, 0.350] | 8 |
| R1 | TN | 8 | 1 / 1 / 1 | 0 / 0 / 0 | 0.288 [0.109, 0.363] | 0.150 [0.000, 0.236] | 7 |
| R1 | FP | 8 | 0 / 0 / 0 | 0 / 0 / 0 | 0.338 [0.168, 0.661] | 0.393 [0.243, 0.493] | 8 |
| R1 | FN | 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0.348 [0.348, 0.348] | 0.086 [0.086, 0.086] | 1 |
| R2 | TP | 8 | 0 / 0 / 0 | 3 / 4 / 3 | 0.619 [0.380, 0.875] | 0.293 [0.164, 0.374] | 8 |
| R2 | TN | 8 | 1 / 1 / 1 | 0 / 0 / 0 | 0.234 [0.164, 0.442] | 0.157 [0.008, 0.275] | 8 |
| R2 | FP | 8 | 0 / 0 / 0 | 0 / 0 / 0 | 0.438 [0.245, 0.705] | 0.364 [0.188, 0.385] | 8 |
| R2 | FN | 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0.190 [0.167, 0.396] | 0.223 [0.222, 0.233] | 3 |
| S1 | TP | 8 | 0 / 0 / 0 | 0 / 1 / 0 | 0.322 [0.172, 0.495] | 0.337 [0.277, 0.389] | 8 |
| S1 | TN | 8 | 0 / 0 / 0 | 1 / 0 / 0 | 0.165 [0.124, 0.307] | 0.039 [0.001, 0.309] | 8 |
| S1 | FP | 8 | 1 / 1 / 1 | 0 / 0 / 0 | 0.170 [0.088, 0.220] | 0.495 [0.369, 0.837] | 8 |
| S1 | FN | 4 | 0 / 0 / 0 | 2 / 2 / 2 | 0.163 [0.134, 0.197] | 0.092 [0.000, 0.244] | 3 |

- **Observed, not interpreted:**
  - Part 2, marker: p_o 0.954 but κ 0.554 with a wide interval; 'yes' is rare (Joseph 5, Claude 5 of 131), so p_e is 0.897. κ can be low despite high agreement when the answers are unbalanced [cited: entry 9, p. 544].
  - 'Unclear' answers (Part 1 marker, device; Part 2 marker, device): Joseph 0, 0, 0, 1; Claude 7, 2, 4, 2.
  - Part 1, marker: 8 disagreements, 7 of them Joseph 'no' and Claude 'unclear'. Whether these are the tick-mark images of disclosure 3 was not checked.
  - No verbal labels for κ (GRRAS item 14). The raters are not radiologists; agreement between them does not show that an answer is right, and overlap of R with an object does not show what a model uses (A9, Not claimed).

### A10. Exploratory sensitivity checks of the intervals (2026-12-26; a deviation by this section's definition)
- **Why:** an outside review of the paper draft raised three points: the 3 pairs of identical test images break the bootstrap's independence assumption; 2,000 resamples leave few values beyond the 99.17 % limits; and the 99.17 % level was planned for the six model comparisons (Section 7), but Table "temperature effect" shows ten effects.
- **Status:** written after all test results were known. Exploratory. It uses only the stored logits (`results/evaluation/logits.npz`); no model is run. The results of A7 stay the reported results, whatever these checks give.
- **Checks**, all with the metrics, thresholds, temperatures and reading rule of A7, unchanged:
  1. *Distinct test images:* the second image of each identical pair (test indices 311, 401 and 538; all labelled pneumonia, as are their copies) is left out, giving 621 images; 2,000 resamples, seed 20261220.
  2. *More resamples:* all 624 images, 10,000 resamples, seed 20261220.
  3. *Ten temperature effects:* 99.5 % intervals (Bonferroni for 10) from the resamples of check 2.
- **Reported:** for checks 1 and 2, all 12 comparisons and 10 temperature effects (estimate, 95 % and 99.17 % intervals, detectable or not); in the paper, which conclusions change, and the 99.17 % upper limit of R1 − R2 on ROC-AUC, which lies very close to zero.
- **Corrections to wording from the same review:** (i) Section 5 says Youden's J "weights a missed pneumonia and a false alarm equally"; precisely, it weights sensitivity and specificity equally, and with unequal class sizes a single missed pneumonia and a single false positive do not count the same. (ii) The 25 % in Section 7's reading rule assumes that the three signs are independent; the seeds share one test set, so the figure is only indicative.
- **Result (2026-12-26):** `scripts/sensitivity.py`, committed with its test before the run, run once; output `results/evaluation/sensitivity.json`. In checks 1 and 2 all 12 comparisons and all 10 temperature effects keep their reading (detectable or not). R1 − R2 on ROC-AUC, 99.17 % upper limit: +0.0001 (distinct images) and +0.0003 (10,000 resamples), against +0.0002 in A7. Check 3: the two detectable temperature effects (C1, NLL and Brier) have 99.5 % intervals below zero. `tests/test_sensitivity.py` recomputes three ROC-AUC comparisons per check with a separate implementation.

### A11. Descriptive figures for the short paper (2026-12-26; a deviation by this section's definition)
- **Why:** the short paper (`paper/short.tex`) reports the same study to general readers. Its figures should show the images and the scores, not only summary statistics.
- **Status:** written after all test results were known and before these figures or their counts were computed. Descriptive: no new test, interval or comparison. Only stored results are used (`logits.npz`, `analysis.json`, `gradcam.npz`, `summary.json`) and the public test images, for plotting; no model is run. The results of A7 and A8 stay the reported results.
- **Figures, fixed before the first run:**
  1. *Wall:* every normal test image (234, the identical pairs included), coloured by the number of the 15 runs that predict pneumonia at their own threshold (b); ordered by that number, then by test index. Stated: how many are flagged by no run, by at least one and by all 15. The same counts for the 390 pneumonia images (missed) are stated in the text.
  2. *Scores:* per configuration, the distribution of z − t_b over the test images, by true label, the three seeds pooled with equal weight (kernel density, one bandwidth for all curves). The part of the normal distribution at or above 0 is the mean false-positive share of the three seeds; the curve is smoothed, the share stated is the exact one.
     Panel (b) shows the NLL of every run before and after temperature scaling (values of A7) and counts the runs that improved.
  3. *Randomisation strip:* the trained and the re-initialised Grad-CAM maps of one image, for C1 and R2 (the lowest and the highest mean ROC-AUC). The image is the first displayed true positive of R2, whatever its maps look like.
  4. *ROC curves* (added 2026-12-26 after figures 1 to 3, before it was drawn): the 15 test ROC curves already in the full manuscript (`eval_roc`) in one plot, coloured by configuration, with an enlarged inset showing the operating points at threshold (b). No new values.
  5. *Validation against test at the same threshold* (added 2026-12-26, before it was computed for all runs; the stored validation Youden's J of one run, C1 seed 0, 0.985, had been seen): per configuration, the mean share of normal images at or above threshold (b) on validation (135 normal images) and on test (234), and the same for sensitivity, from the stored logits. Reported whichever way it goes. Descriptive: the threshold was chosen on the same validation images, which also served checkpoint selection, so the validation values are optimistic by construction; the comparison does not separate this optimism from a difference between the two image sets.
  6. *Overlap examples* (added 2026-12-26, before the figure was drawn, but after the four sheet pages had been viewed together with four others): X-ray and outlined region R (A9) for two marker maps and two device maps. Rule: of the maps for which both raters answered yes in Part 2, the two with the smallest region R for each question. The rule was written after the pages were seen and picks the most localised regions, so the examples are not typical; the captions say so. No new rating or value.
  - Figure 1 (wall) and figure 6 are also used in the full manuscript, labelled as added after the results were known.
- **Not claimed:** runs that agree are not independent evidence, since they share training data and, in part, initial weights; agreement on a wrong answer does not show that the label is wrong.
- **Result (2026-12-26):** `scripts/short_paper.py`; output `paper/short/`. Normal images: 111 flagged by no run, 123 by at least one, 13 by all 15. Pneumonia images: 13 of 390 missed by at least one run, none by all 15. Kernel: Gaussian, bandwidth 0.6 logits; axis −14 to 14, scores beyond it not drawn. Image of the strip: test index 113. After the first drawing only labels and layout changed, not the data, order, bandwidth or image. Recomputed by `scripts/check_short_paper.py`.
- **Result of item 5 (2026-12-26):** mean over the three seeds, validation → test, in %. Normal images called pneumonia: C1 0.5 → 25.5, C2 1.0 → 19.5, R1 0.2 → 20.7, R2 1.0 → 14.8, S1 1.7 → 29.3. Pneumonia images called pneumonia (sensitivity): C1 98.5 → 99.1, C2 98.1 → 99.6, R1 99.5 → 99.8, R2 98.5 → 99.3, S1 97.7 → 98.9. In counts per run: 0 to 4 of 135 normal validation images, 27 to 76 of 234 on test. Computed alongside, not listed in item 5: the mean validation ROC-AUC, at least 0.9964 in every configuration. The cause of the gap was not investigated. Recomputed by `scripts/check_short_paper.py`.
- **Item 5 in the full manuscript (2026-12-26):** first used only in the short paper; also reported in `paper/main.tex` (Table `valtest`, text, abstract), labelled there as descriptive, added after the results were known and of unestablished cause. Same values, no new analysis. Recomputed by `scripts/check_paper_tables.py` and `scripts/check_paper_numbers.py`.
- **Item 6 (2026-12-26):** `paper/short/short_overlap.png`. Markers: C1 seed 0, test index 114 (R covers 18.0 % of the image) and S1 seed 0, index 93 (19.7 %). Devices: S1 seed 0, indices 102 (13.4 %) and 132 (19.7 %). Selection and areas recomputed by `scripts/check_short_paper.py` from the forms, the key and the stored maps.

---

## Choices settled on 2026-12-19

1. Primary metric: ROC-AUC.
2. No class weights in the loss.
3. S1 and the learning-rate selection are included.
4. Seeds: 3. May rise to 5 by amendment if Phase 1 timing on Colab allows, before any confirmatory run. *[Timing was done on Kaggle (D17). Settled 2026-12-20 by Joseph: 3 seeds (0, 1, 2), as written; no amendment.]*
5. Augmentation ranges as in Section 3.

Still to add by amendment before the confirmatory runs: the custom CNN architecture (Section 3). *[Done: A3.]*
