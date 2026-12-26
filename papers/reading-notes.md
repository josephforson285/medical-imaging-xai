# Reading notes

PDFs live in this folder and are not committed. Each entry gives: citation, what the paper did, key facts, and what it means for this project.

---

## 1. MedMNIST v2
**Yang, J. et al.** *MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data 10, 41 (2023). arXiv: https://arxiv.org/abs/2110.14795

**What it is.** 18 standardised datasets (12 2D, 6 3D), all at 28×28, with official train/val/test splits and baseline results.

**Key facts for PneumoniaMNIST**
- Source: Kermany et al. (2018); 5,856 paediatric chest X-rays; binary task (pneumonia vs normal).
- Splits 4,708 / 524 / 624. The source training set was split 9:1 into train/val; the paper says the "source validation set" became the test set (PneumoniaMNIST dataset description).
- Images centre-cropped to the short edge, then resized (bicubic) to 28×28.
- Baselines (mean of ≥3 runs, test set, AUC / ACC): ResNet-18 (28) 0.944 / 0.854; ResNet-18 (224) 0.956 / 0.864; ResNet-50 (224) 0.962 / 0.884; Google AutoML Vision 0.991 / 0.946.
- Baseline recipe: grey channel copied to 3 channels, cross-entropy, Adam lr 1e-3, batch 128, 100 epochs, lr ×0.1 at epochs 50 and 75, model selection on validation.
- Metrics: AUC and ACC only. The authors state the data are **not for clinical use**.
- **Terminology (corrected 2026-12-19; an earlier version of this note said "source test set"):** the paper and the `medmnist` package both call it the source *validation* set. Its counts (390 pneumonia / 234 normal) equal the set Kermany et al. tested on (entry 2, p. 1127), so it is the same set under a different name. We call it the test set.

**What it means for us**
- The "224" results here are **28×28 images upsampled**, not real 224 images. Our 224 setting comes from **MedMNIST+**, a later release; we need that paper (Doerrich et al., 2024, *Rethinking model prototyping through the MedMNIST+ dataset collection*, arXiv 2404.15786; link to verify).
- Their baselines give us reference numbers, but only if we match their resolution and setup. We will compare with care.
- The paper does not say whether the 9:1 train/val split is by patient. If one patient has images in both, validation scores are optimistic. **To check** in MedMNIST+ or the code.
- AUC + ACC alone is thin for an imbalanced task. Our richer metric set (D3) is justified.

---

## 2. Kermany et al. (source dataset)
**Kermany, D. S. et al.** *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172, 1122–1131 (2018). https://doi.org/10.1016/j.cell.2018.02.010 · Data: https://doi.org/10.17632/rscbjbr9sj.3

**What it did.** Transfer learning (ImageNet-pretrained Inception V3) on retinal OCT; then the same framework on paediatric chest X-rays to show it generalises.

**Key facts for the chest X-rays**
- Anterior-posterior X-rays of children aged **1–5**, **one hospital** (Guangzhou Women and Children's Medical Center), routine care, retrospective.
- Training 5,232 images: **3,883 pneumonia** (2,538 bacterial, 1,345 viral) and **1,349 normal**, i.e. about **74 % pneumonia**. Test 624 images: 390 pneumonia, 234 normal (62.5 %). *(p. 1127; checked against the PDF, and our data match: `scripts/check_splits.py`, 2026-12-19.)*
- Quality control removed unreadable scans. Labels by two physicians; the evaluation set also checked by a third.
- Results, pneumonia vs normal: accuracy 92.8 %, sensitivity 93.2 %, specificity 90.1 %, AUC 96.8 %.
- Interpretability via **occlusion maps** (OCT only), checked by human experts.

**Issues we noted**
- The text says the training images came "from a total of 5,856 patients", but 5,856 is the total *image* count. Images per patient is unclear.
- Methods say holdout testing ran "after every step" on the test partition and training stopped when that stopped improving. If so, **the test set guided training**, and the reported numbers are optimistic. This is the mistake our D5 rule prevents.
- Single centre, narrow age range, one view: results may not transfer to other hospitals or adults.

**What it means for us**
- **Class imbalance is real** (about 3:1 in training), despite MedMNIST v2 calling imbalance not severe. Report balanced accuracy, sensitivity, specificity and PR-AUC; consider class weights.
- The train (74 %) and test (62.5 %) class mixes differ. This affects calibration and fixed thresholds; worth a line in our calibration analysis.
- Their numbers come from full-resolution images and are not directly comparable to ours.
- Limitations section: single site, paediatric, labels without a stated reference standard.

---

## 3. Grad-CAM
**Selvaraju, R. R. et al.** *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* IJCV (2020); arXiv: https://arxiv.org/abs/1610.02391 (v4 read).

**What it is.** A class-specific heatmap from the last convolutional layer, for any CNN, with no retraining.

**The maths (Sec. 3)**
- Take the class score *y^c* **before** the softmax and the feature maps *A^k* (k = 1…K) of a convolutional layer.
- Weight of map k: α_k^c = (1/Z) Σ_i Σ_j ∂y^c/∂A^k_ij, i.e. the gradient averaged over the map's Z pixels (Eq. 1).
- Map: L^c = ReLU(Σ_k α_k^c A^k) (Eq. 2). The ReLU keeps only regions that push the score *up* for class c.
- The map has the resolution of the feature maps (14×14 for VGG), then is upsampled bilinearly to the image.
- For networks of the CAM form (global average pooling → linear layer), α_k^c equals the CAM weight up to a constant, so Grad-CAM generalises CAM (Sec. 3.1). ResNet18 has exactly this form.
- Negative gradients give "counterfactual" maps: regions that argue against class c (Sec. 3.3).

**Evidence offered**
- Faithfulness: rank correlation with occlusion maps 0.254–0.261, higher than Guided Backprop, c-MWP and CAM (PASCAL VOC 2007 val, Sec. 5.3). A modest correlation, not proof.
- Bias detection (Sec. 6.3): a doctor/nurse model looked at faces and hair; the maps exposed a gender-skewed training set. This is the use case closest to ours.

**What it means for us**
- **Resolution matters.** At 28×28 input, ResNet18's last block gives a map of about 1×1, which carries no spatial information (*assumption from the architecture, to check in code*). Grad-CAM needs the 224 data, and our custom CNN must keep a spatial map (e.g. ≥7×7) before pooling.
- **Binary head.** With one logit z, use *y* = z for pneumonia and *y* = −z for normal. We state this in Methods.
- **Target layer** is a choice to report (ResNet18: last block of `layer4`).
- **What we may claim:** a map shows which regions raised the score; it does not show lesions. Use it to look for shortcuts (text markers, borders, body position), as in Sec. 6.3. This matches the protocol (Section 8: no claim that maps locate lesions).
- Faithfulness is not guaranteed. A sanity check (map changes when the weights are randomised) is worth adding; see the next-reading list.

---

## 4. Calibration
**Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q.** *On calibration of modern neural networks.* ICML 2017. arXiv: https://arxiv.org/abs/1706.04599

**What it is.** Shows that modern deep networks are overconfident, and that a one-parameter fix (temperature scaling) works best among the methods tested.

**Definitions (Sec. 2)**
- Perfect calibration: P(Ŷ = Y | P̂ = p) = p for all p.
- Reliability diagram: split predictions into M equal-width confidence bins; plot accuracy against mean confidence per bin.
- ECE = Σ_m (|B_m|/n) · |acc(B_m) − conf(B_m)| (Eq. 3). The paper uses M = 15.
- MCE: the largest bin gap (Eq. 5). NLL (cross-entropy) is also used as an indirect calibration measure.

**Findings (Sec. 3, 5)**
- Miscalibration grows with depth and width, with Batch Normalization, and with less weight decay (CIFAR-100; association, not causation, as the authors say).
- Networks can keep lowering classification error while NLL overfits; accuracy and calibration are optimised by different settings.
- Typical ECE before calibration 4–10 %. Temperature scaling gave the best ECE on all vision tasks.

**Temperature scaling (Sec. 4)**
- Binary form: q = σ(z / T), one scalar T > 0, fitted by minimising NLL on the **validation** set.
- T > 1 softens confidence. The ranking of samples is unchanged, so accuracy at 0.5 and ROC-AUC do not change.
- All methods assume train, validation and test come from the same distribution.

**What it means for us**
- ResNet18 has BatchNorm and high capacity; expect overconfidence. Compare it with the smaller custom CNN (a real research question, not a foregone result).
- Fit T on validation only (D5). Report ECE, Brier score and NLL before and after, on test.
- **Small sets:** 524 val / 624 test images over 15 bins leave some bins nearly empty, so ECE is noisy. Fix the binning in the protocol (D3) and add bootstrap intervals (D4).
- **Binary ECE choice:** Guo bins the max-class confidence; for a binary task one can also bin P(pneumonia). The two differ. Pick one in the protocol.
- **Shift:** the pneumonia share is 74 % in train/val but 62.5 % in test (entry 2). This breaks Guo's same-distribution assumption, so temperature fitted on validation may not calibrate test well. Report it as a finding, whichever way it goes.

---

## 5. MedMNIST+ benchmark
**Doerrich, S., Di Salvo, F., Brockmann, J. & Ledig, C.** *Rethinking model prototyping through the MedMNIST+ dataset collection.* arXiv: https://arxiv.org/abs/2404.15786 (v3, March 2025). Code: https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus. The dataset itself is cited as Yang et al., MedMNIST+, Zenodo, https://doi.org/10.5281/zenodo.10519652 (2024).

**What it is.** A benchmark of 10 CNNs and ViTs on the 12 MedMNIST+ 2D datasets at 28, 64, 128 and 224 pixels. It compares three ways of training: end-to-end, linear probing (frozen encoder, new head) and k-NN on frozen features.

**Setup (Training Pipeline section)**
- AdamW, lr 1e-4, cosine schedule, batch 64, up to 100 epochs, **early stopping on validation**. Three seeds; mean ± sd of ACC (threshold 0.5) and AUC.
- **Smaller images are zero-padded to 224**, not resized (following Hashemi, 2019). So their "28" setting is a small image in a black frame. MedMNIST v2 upsampled instead (entry 1).
- No data augmentation is mentioned.
- Official MedMNIST+ splits; PneumoniaMNIST 4,708 / 524 / 624. Class balance (Shannon equitability, Eq. 3: −Σ pᵢ ln pᵢ / ln S) is 0.82 in train and val but 0.95 in test (Table 1, p. 4; checked against the PDF, and our data give 0.823 / 0.823 / 0.954). This confirms the shift we noted in entry 2.

**Main findings**
- Accuracy rises with resolution up to 128, then levels off; 128 → 224 rarely helps (Fig. 3).
- End-to-end CNNs beat ViTs; VGG16 and DenseNet-121 rank highest.
- Linear probing and k-NN fall short of end-to-end, but come close with strongly pretrained models (DINO).
- The authors list as limitations: no interpretability analysis, possible dataset biases, and no study of individual datasets.

**PneumoniaMNIST, ResNet-18, end-to-end (Supp. Table S10, mean ± sd over 3 seeds)**

| Resolution | ACC (%) | AUC (%) |
|---|---|---|
| 28 | 83.12 ± 1.10 | 95.01 ± 0.30 |
| 64 | 86.00 ± 1.44 | 94.34 ± 0.71 |
| 128 | 89.85 ± 1.37 | 97.91 ± 0.23 |
| 224 | 91.13 ± 0.96 | 98.04 ± 0.30 |

(Values read from the PDF's text layer, where the table columns come out of order; check against the PDF before quoting them.)

**What it means for us**
- **A reference baseline at 224, with real images.** These are the numbers to compare against, not the MedMNIST v2 ones. Comparisons hold only for a matching setup.
- **AUC near 98 % but accuracy only about 91 %.** The model ranks images well, but the fixed 0.5 threshold misclassifies many. That fits a calibration and threshold problem under the class-mix shift. This gap motivates our calibration section; it is an observation from their table, not something they analyse.
- **Seed variation is large:** ACC sd is about 1–3 points. One run cannot separate two models. Supports D4 (several seeds).
- **Resolution plan:** develop at 64 or 128; run final experiments at 224, which Grad-CAM needs (entry 3). Use the same preprocessing for every model, and state whether small images are padded or resized.
- **Training recipe:** AdamW 1e-4, cosine, batch 64, early stopping on validation is a reasonable published default for ResNet18; adopting it saves tuning.
- **Still open:** the paper does not say whether the train/val split keeps each patient on one side. Kermany's file names include patient IDs (*to check*); MedMNIST does not ship them. Treat the split as possibly not patient-level and say so in Limitations.
- Augmentation and interpretability are not covered there, which leaves room for our project to add something.

---

## 6. Sanity checks for saliency maps
**Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M. & Kim, B.** *Sanity checks for saliency maps.* NeurIPS 2018. arXiv: https://arxiv.org/abs/1810.03292 (v3, 6 Nov 2020, read in full incl. Appendices A–B; page numbers below are the PDF's).

**What it is.** Two randomisation tests that ask whether a saliency map depends on the model and on the data at all. If the map of a randomised model is similar to the trained model's, the map is insensitive to the model's parameters and not helpful for tasks such as model debugging (p. 2).

**The tests**
- **Model parameter randomisation** (Sec. 3, pp. 4–5): compare the map of the trained model with the map of the same architecture with re-initialised weights.
  - *Cascading:* re-initialise from the top layer (logits) downwards, one block at a time, until the whole network is random (Sec. 3.1).
  - *Independent:* re-initialise one layer at a time, all others trained (Sec. 3.2).
- **Data randomisation** (Sec. 4, p. 6): train the same architecture on randomly permuted training labels (to > 95 % training accuracy) and compare maps with those of the model trained on true labels.
- **Re-initialisation** (App. B, p. 14): truncated normal (CNN: mean 0, sd 0.01); uniform gave the same results. For Inception v3, all filter weights, biases and batch-norm variables of each block (17 phases).

**Similarity measures** (Sec. 2.2, p. 4; App. B, pp. 14–15)
- Spearman rank correlation of the two maps, with and without absolute values; SSIM; Pearson correlation of HOG features. SSIM and HOG only for ImageNet.
- Calibration of the measures: a gradient map against a random mask, and two random masks, give values near 0 on all four (|value| ≤ 0.005, except 0.078 for HOG on two uniform masks; 50 ImageNet validation images).

**Findings**
- Gradients and Grad-CAM pass; Guided Backprop and Guided Grad-CAM are invariant to the higher layers' weights and fail (p. 3, contribution 3).
- Grad-CAM "is sensitive to model weights if the randomization is downstream of the last convolutional layer" (Sec. 3.1, p. 4).
- Under random labels, Grad-CAM maps change to "disconnected patches" (Sec. 4, p. 6).
- Visual inspection misleads: some maps of random networks still show the input's structure, like an edge detector (Sec. 1, Fig. 1; Sec. 5.4). Absolute-value Spearman can stay high when the sign of a map has changed (Sec. 3.1, p. 5).
- A model's architecture alone can produce structured maps (Sec. 5.1).

**What it means for us** [reasoned unless cited]
- **Our check (protocol Section 8) is the paper's model parameter randomisation test.** The protocol leaves open which variant, the re-initialisation and the details below; they need an amendment before the Grad-CAM job.
- **Grad-CAM maps are non-negative** (ReLU, App. A.4, p. 13 [cited]), so Spearman with and without absolute values coincide for our maps. A randomised network can give an all-zero map after the ReLU; Spearman is then undefined, so a rule for that case is needed.
- **Passing the check is necessary, not sufficient.** It shows the maps depend on the learned weights; it does not show they are faithful or locate lesions. The paper says the tests can rule a method out for a task, and presents itself as "a stepping stone" towards more rigorous evaluation "rather than a verdict on existing methods" (Sec. 6, p. 10).
- **Their results are on ImageNet, MNIST and Fashion MNIST** (App. B). App. B also describes an Inception v4 trained on paediatric bone-age radiographs, fully re-initialised, "as indicated in figure 1"; Figure 1 in v3 shows only ImageNet images (checked on the page), so no radiograph result was found. Nothing here is a result for our models or chest X-rays; our own check is needed.
- **Data randomisation** would need extra training runs on permuted labels; not in our protocol. If not done, a stated limitation.

---

## 7. Reporting guideline for reliability and agreement studies (GRRAS)
**Kottner, J., Audigé, L., Brorson, S., Donner, A., Gajewski, B.J., Hróbjartsson, A., Roberts, C., Shoukri, M. & Streiner, D.L.** *Guidelines for Reporting Reliability and Agreement Studies (GRRAS) were proposed.* J Clin Epidemiol 64(1):96–106, 2011, https://doi.org/10.1016/j.jclinepi.2010.03.002. Read in full in the republication, Int J Nurs Stud 48(6):661–671, 2011 (stated on its p. 661 as republished from the J Clin Epidemiol article); page numbers below are that version's.

**What it is.** Fifteen reporting items for interrater and intrarater reliability and agreement studies, by eight experts through repeated drafts to consensus (Sec. 2, p. 662; Table 1, p. 663). Also meant for agreement studies that are part of a larger study, where they "provide some minimum requirements" (p. 663).

**Key facts**
- **Agreement vs reliability** (p. 662; Appendix A, pp. 668–669): agreement is the degree to which scores or ratings are identical; reliability is the ability to differentiate among subjects or objects. Kappa statistics are listed as reliability measures; proportions of agreement and of specific agreement as agreement measures for nominal data (Table 2, p. 666).
- **Item 2** (p. 664): define categories explicitly, state the number of categories used and which were actually applied.
- **Items 3, 4, 12** (pp. 664, 667): describe the subjects and the raters (qualifications, training, experience).
- **Items 6, 7** (pp. 664–665): explain how the sample size was chosen; describe the sampling method.
- **Item 8** (p. 665): describe the rating process, including what information raters had and how they were blinded.
- **Item 9** (p. 665): state whether ratings were made independently.
- **Item 10** (pp. 665–666): describe the statistical analysis, state assumptions a priori, report the software. Kappa depends on prevalence; low kappa can reflect rare or hard-to-separate categories (p. 666). With clustered data, report whether data were pooled and how (p. 666).
- **Item 11** (p. 666): actual number of raters, subjects and replicate observations.
- **Item 13** (p. 667): report a combination of coefficients, for example kappa with percentage agreement; single summary measures give limited information. "Confidence intervals as measures of statistical uncertainty should be reported."
- **Item 14** (p. 667): labels such as Landis and Koch's "slight" to "almost perfect" are "clearly arbitrary" and do not show practical relevance.
- **Item 15** (pp. 667–668): give detailed results, for example the full agreement tables, so others can recalculate.

**What it means for us** [reasoned unless cited]
- Our visual check (A9, draft) is an interrater agreement study inside a larger study; GRRAS applies as a reporting checklist.
- **Item 13 conflicts with our draft's "no CI for κ".** The reason for dropping it (items repeat) is a clustering problem that GRRAS asks us to handle and report (p. 666), not a reason to omit uncertainty. Options: Part 1 items (distinct X-rays) are distinct units; Part 2 maps could be resampled by X-ray (cluster bootstrap). To decide with Joseph.
- GRRAS lists proportions of specific agreement for nominal data (Table 2, p. 666); the source for their definition (Cicchetti & Feinstein 1990, Part II) is not yet read.
- No verbal labels for κ (item 14).

## 8. Cohen's kappa
**Cohen, J.** *A coefficient of agreement for nominal scales.* Educational and Psychological Measurement 20(1):37–46, 1960, https://doi.org/10.1177/001316446002000104. Read in full (PDF from a third-party site; pages as printed).

**Key facts**
- **Assumptions** (p. 38): units independent; categories independent, mutually exclusive and exhaustive; judges operate independently. No criterion of correctness; the judges are deemed equally competent.
- **Definition** (p. 40, Eq. 1–2): κ = (p_o − p_c)/(1 − p_c), with p_c the sum over categories of the products of the two judges' marginal proportions (p. 38). κ is the proportion of chance-expected disagreements that do not occur.
- **Limits** (pp. 41–42): κ = 1 only with perfect agreement, which requires identical marginals; the lower limit depends on the marginals. **Maximum κ** given the marginals (Eq. 6, p. 42): κ_M = (p_oM − p_c)/(1 − p_c), p_oM the sum of the smaller marginal of each category.
- **Standard error** (Eq. 7, p. 43): σ_κ ≈ √(p_o(1 − p_o)/(N(1 − p_c)²)), an approximation (treats p_c as fixed), stated adequate for N ≥ 100; normal-theory limits κ ± 1.96σ_κ (p. 44). Testing κ against 0 is "of as little value" as for any reliability coefficient (p. 44).
- **Worked example** (Table 2, p. 45; 3 categories, N = 200): p_o = .70, p_c = .41, κ = .492, κ_M = .831, σ_κ = .055, 95 % limits .384–.600.

**What it means for us** [reasoned unless cited]
- **Known-answer test:** reproduced on 2026-12-21 with `sklearn.metrics.cohen_kappa_score` (1.10.0): κ 0.4915; by direct formula p_o 0.70, p_c 0.41, κ_M 0.8305, σ_κ 0.0549. Use as a test case.
- **Assumption 1 is broken in Part 2 of A9** (the same X-ray appears in up to 5 maps), so Cohen's σ_κ does not apply there as stated; Part 1 (80 distinct X-rays) meets it more closely.
- "Unclear" as a third answer keeps categories exhaustive and mutually exclusive, as assumption 2 requires.

## 9. The kappa paradoxes
**Feinstein, A.R. & Cicchetti, D.V.** *High agreement but low kappa: I. The problems of two paradoxes.* J Clin Epidemiol 43(6):543–549, 1990, https://doi.org/10.1016/0895-4356(90)90158-L (DOI checked in Europe PMC, 2026-12-21). Read in full.

**Key facts**
- **First paradox** (p. 544): with high p_e, a high p_o gives a low κ. Example: p_o = 0.85 gives κ = 0.70 (Table 1) or 0.32 (Table 2), depending on the marginal totals.
- **Second paradox** (p. 545): κ is higher with asymmetrical than with symmetrical imbalance of the marginals (Tables 3–4: p_o 0.60, κ 0.13 vs 0.26), and with imperfect than perfect symmetry (Tables 5–6: p_o 0.90, κ 0.44 vs 0.74).
- **κ_max does not fix either paradox** and worsens the second (pp. 546–547).
- The chance correction assumes each observer has a fixed prior probability of positive responses, which the authors consider inappropriate for blinded observers (p. 548). Their remedy (other indexes) is in Part II.

**What it means for us** [reasoned unless cited]
- A9's note that κ can be low despite high agreement now has a source (p. 544); report p_o, κ and the full table together, as GRRAS item 13 also asks.
- **Known-answer tests:** the six κ values (0.70, 0.32, 0.13, 0.26, 0.44, 0.74) reproduced with scikit-learn on 2026-12-21 (0.6995, 0.3182, 0.1304, 0.2593, 0.4444, 0.7368).
- Part I points to Part II for "alternative indexes" and a strategy to resolve the paradoxes (p. 548); not yet read, so whether it defines the proportions of specific agreement listed by GRRAS is unchecked.

---

## 10. Hospital-system confounding in pneumonia CNNs
**Zech, J.R., Badgeley, M.A., Liu, M., Costa, A.B., Titano, J.J. & Oermann, E.K.** *Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study.* PLOS Medicine 15(11): e1002683, 2018. https://doi.org/10.1371/journal.pmed.1002683 (open access, CC BY). Read in full (papers/zech2018.pdf, 17 pages; page numbers as printed).

**What it did.** Trained DenseNet-121 models (ImageNet weights, images resized to 224 × 224) to detect pneumonia on 158,323 frontal chest X-rays from three hospital systems: NIH (112,120, 30,805 patients), Mount Sinai (MSH; 42,396, 12,904 patients) and Indiana University (IU; 3,807, 3,683 patients), adults (mean ages 46.9, 63.2, 49.6) (Abstract, p. 1; Table 1, p. 8). Patients split 70/10/20 into train/tune/test at NIH and MSH; IU only as external test (p. 5). "This study did not have a prospective analysis plan" (Methods, Datasets, p. 4).

**Findings**
- Internal (same hospital system) test AUC exceeded external AUC in 3 of 5 natural comparisons (Results, p. 7; Table 2, p. 10). Example: trained on MSH + NIH, internal 0.931 vs IU 0.815 (P = 0.001).
- Pneumonia prevalence differed hugely: MSH 34.2 %, NIH 1.2 %, IU 1.0 % (p. 7). A trivial model ranking cases only by each hospital system's prevalence reached AUC 0.861 on the joint MSH–NIH test set (p. 8).
- A CNN trained to identify the hospital system did so for 99.95 % of NIH and 99.98 % of MSH test radiographs (and 95.59 % of IU) (p. 8). Most 7 × 7 subregions alone predicted NIH with ≥ 95 % certainty (mean 35.7 of 49, N = 100); "Laterality labels were particularly influential" (p. 8). Fig. 2 (p. 11): "the CNN has learned to detect a metal token that radiology technicians place on the patient in the corner of the image field of view"; heatmaps from 7 × 7 class activation maps (Zhou et al.), Methods p. 6.
- Within MSH, a CNN separated inpatient portable from emergency-department radiographs with 100 % accuracy; the two groups differed in pneumonia prevalence (41.1 % vs 32.8 %) (p. 8–9). After the fact: different scanner manufacturers, one stored with inverted grey scale and distinctive laterality and portable-scanner text (Discussion, p. 13).
- Engineered-prevalence cohorts: the larger the prevalence difference between the two training sites, the better internal AUC and the worse external generalisation (pp. 9–10; Fig. 3).
- Discussion: methods to interrogate features "remain inexact (e.g., heatmaps)" (p. 12); a pneumothorax CNN may learn chest tubes (citing Oakden-Rayner) and a pneumonia CNN could learn that portable scans carry more pneumonia (pp. 13–14).
- Limitations they state: patient-population details unknown; MSH labels from an NLP model assigned more liberally; no clinical context; small IU set gives wide CIs (p. 14).

**What it means for us** [reasoned unless cited]
- **Direct support for A9's question.** Laterality markers (text or metal tokens) and acquisition details can carry site and prevalence information that a CNN detects (p. 8, Fig. 2). Our single-hospital data (entry 2) cannot show site confounding, but markers and devices may still correlate with label within one hospital (e.g. portable or inpatient scans, cf. p. 13). Cite for: shortcut features in chest X-rays, laterality markers, need for external testing.
- **Their heatmaps are CAM on a hospital-system classifier**, not on the pneumonia model. Do not say they showed pneumonia models attend to markers.
- Adult, multi-site, multi-label setting with NLP labels: none of their numbers transfer to PneumoniaMNIST. Use only for the mechanism and the warning.
- Their test-set use is clean in the sense they state (all results on held-out test, p. 5), but they had no prospective analysis plan (p. 4): a useful contrast for our pre-registration, stated neutrally.

---

## 11. ResNet
**He, K., Zhang, X., Ren, S. & Sun, J.** *Deep residual learning for image recognition.* arXiv:1512.03385v1, 10 Dec 2015 (the only arXiv version; published at CVPR 2016, not checked). Read in full (papers/1512.03385v1.pdf, downloaded from arXiv 2026-12-21, SHA-256 1e0651b6...; page numbers as printed).

**What it is.** Residual learning: a block computes y = F(x) + x, the stacked layers fitting the residual F (Eq. 1, Sec. 3.2, p. 3). Motivation: the "degradation problem", where deeper plain networks have higher *training* error (Fig. 1, Sec. 1).

**Architecture facts we use (Table 1, p. 5; Sec. 3.3–3.4, pp. 3–4)**
- 18-layer net: conv1 7×7, 64, stride 2; 3×3 max pool, stride 2; then four stages of two blocks, each block two 3×3 convolutions, widths 64, 128, 256, 512; downsampling by stride 2 in conv3_1, conv4_1, conv5_1; output 7×7 at 224 input; average pool and a fully connected layer. 1.8 × 10⁹ FLOPs, which the paper counts as multiply-adds (p. 3).
- Batch normalisation after each convolution, before the activation (Sec. 3.4, p. 4); second ReLU after the addition (p. 3).
- Shortcuts when dimensions increase (p. 4): option A identity with zero-padding (no parameters); option B projection by 1×1 convolution (Eq. 2). ResNet-18/34 in Table 2 use option A (Sec. 4.1, p. 5); B is slightly better than A for ResNet-34 (Table 3, p. 6).
- ImageNet: ResNet-18 top-1 error 27.88 %, plain-18 27.94 %; at 18 layers the residual net mainly converges faster (Table 2, Fig. 4, pp. 5–6).

**Checked against our code** (torchvision 0.29.2 source, laptop; 2026-12-21): `resnet18` has the stem and stage layout above, gives a 512 × 7 × 7 map at 224 input, and uses projection shortcuts (1×1 convolution + batch norm, stride 2) in the first block of layers 2–4, i.e. **option B**, not the option A of the paper's ResNet-18. Our multiply-add count (1.814 G, `scripts/check_paper_tables.py`) agrees with the paper's 1.8 × 10⁹.

**What it means for us** [reasoned unless cited]
- Cite He et al. for the architecture, and say "as implemented in torchvision" with option B named, so no reader assumes the paper's exact ResNet-18.
- The custom CNN differs from ResNet18 in depth, residual connections, stem and width (Methods); this paper is the reference for the ResNet side of that list.
- Nothing here concerns medical images or Grad-CAM; no result of this paper is used as evidence about our task.

## 12. Two studies on the same X-rays (checked for Related work, 2026-12-26)
Both now read in full (2026-12-26). Neither reports a randomisation check of its maps, repeated training runs or temperature scaling; no supplement is mentioned in either.

- **Tong et al.** *Does Bigger Mean Better? Comparative Analysis of CNNs and Biomedical Vision-Language Models in Medical Diagnosis.* arXiv:2510.00411v3 (papers/2510.00411v3.pdf). PneumoniaMNIST, official split, small CNN at 64×64 against zero-shot BiomedCLIP. Their "calibration" is a decision threshold tuned for F1 on validation; temperature scaling is named as future work. CNN: accuracy 0.8317, F1 0.8803. Shows Grad-CAM maps and reads them as evidence of a valid strategy, with no randomisation check.
- **Ridwan, R.** *XAI-Guided Analysis of Residual Networks for Interpretable Pneumonia Detection in Paediatric Chest X-rays.* arXiv:2507.18647v1 (papers/2507.18647v1.pdf). ImageNet-pretrained ResNet-50 on the Kermany X-rays, AUC 98.91 % on its own split (validation and test combined), so not comparable with ours. Names label-randomisation checks as future work. Its uncertainty maps come from Monte Carlo dropout, not from repeated training; calibration is only discussed through a histogram of residuals.
- **Set aside:** Zhong et al., *Int. J. Graphic Design* 3(2), 2025: its "PneumoniaMNIST-compatible" data were generated with a fixed seed, not the real images.

---

## Next to read
11. Nixon et al., *Measuring Calibration in Deep Learning*, CVPR Workshops 2019. https://arxiv.org/abs/1904.01685. Problems with ECE binning; helps fix our calibration metric.
12. Saerens, Latinne & Decaestecker, *Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure*, Neural Computation 14(1), 2002. https://doi.org/10.1162/089976602753284446 (to verify). Source for the claim in the protocol (Section 6) that a class-mix shift needs an additive logit correction, which temperature scaling cannot provide.
13. Cicchetti, D.V. & Feinstein, A.R., *High agreement but low kappa: II. Resolving the paradoxes*, J Clin Epidemiol 43:551–558, 1990, https://doi.org/10.1016/0895-4356(90)90159-M (DOI and pages checked in Europe PMC, 2026-12-21). Alternative indexes to κ (entry 9, p. 548); to check whether it defines the proportions of specific agreement that GRRAS lists for nominal data (entry 7, Table 2). Needed only if A9 reports them.
