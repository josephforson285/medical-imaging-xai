# Reproducing the study, credits and licences

The short version is in the [README](../README.md).

## How the work is done

- **Prespecified protocol.** It was committed to this repository before any training run, but not lodged with a public registry. Later changes are dated and listed in its Section 10, as amendments, or as deviations when made after test results existed.
- **Test metrics were computed once,** after every choice had been fixed. Every selection used the validation set: learning rate, checkpoint, threshold and temperature. The Grad-CAM analysis read the test images afterwards and changed no model or metric.
- **Reproducibility.** Training is seeded and runs in PyTorch's deterministic mode, with a self-check in every run. A run interrupted and resumed on the GPU was bit-identical to an uninterrupted run ([`results/env_checks/`](../results/env_checks/)).
- **Tests against independent references,** with deliberate mistakes to show that each test can fail.
- **Claims are cited or labelled.** Design decisions are in [`docs/decisions.md`](decisions.md) and paper notes in [`papers/reading-notes.md`](../papers/reading-notes.md).

## Repository layout

```
docs/        protocol, decision log, rater instructions
paper/       paper source, generated tables and numbers
papers/      reading notes (the PDFs are not included)
src/         data, models, training, metrics, statistics, Grad-CAM, rater agreement
tests/       pytest suite
scripts/     data checks, analyses, figures, tables, and independent checkers for them
kaggle/      GPU jobs run on Kaggle (one folder per job)
results/     run records, evaluation, Grad-CAM, visual check, figures
demo/        try the trained models on your own image (not part of the study)
notebooks/   Colab environment check
```

## Setup

Python 3.13, CPU only (GPU work runs on Kaggle):

```bash
uv venv --python 3.13
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The versions are pinned. torch and torchvision are pinned to their CPU builds.

## Data

Download `pneumoniamnist.npz` and `pneumoniamnist_224.npz` from the MedMNIST+ Zenodo record (https://doi.org/10.5281/zenodo.10519652) into `data/`, then check them against the published MD5s:

```bash
python scripts/check_md5.py
python scripts/check_splits.py       # split sizes and class counts
```

The data files are not part of this repository. The trained weights of C1, C2 and S1 are in the release [`weights-v1`](https://github.com/josephforson285/medical-imaging-xai/releases/tag/weights-v1); those of R1 and R2 are available on request for non-commercial research.

## Tests

```bash
python -m pytest
```

Tests that need the data files, the cached ImageNet weights or the trained weights are skipped if those are absent.

## GPU jobs

Each folder in `kaggle/` is one Kaggle job: a script plus `kernel-metadata.json`. The jobs read the code and the data from private Kaggle datasets (the code is uploaded with `kaggle/push_code.sh`, and a `COMMIT` file records the commit). To rerun a job, upload your own copies of both and change the dataset and kernel ids in `kernel-metadata.json`. Each job writes its versions, GPU and commit into its results.

## Data and credits

- **PneumoniaMNIST (MedMNIST+)**, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data files are not redistributed here, but some X-rays from them are shown in this repository, under the same licence:
  - `results/figures/duplicates_closest_pairs.png`: arranged in pairs, with text added;
  - `results/figures/gradcam_displayed_*.png`: shown plain and with a Grad-CAM map and a border line overlaid;
  - `paper/short/short_wall.png`: reduced and coloured;
  - `paper/short/short_xrays.png` and `paper/short/short_melt.png`: Grad-CAM maps overlaid (the first also shows the plain X-rays);
  - `paper/short/short_overlap.png`: outline and tint added;
  - `results/a9/sheet/`: enlarged three times; on some pages an outline and a tint are added.
  - Dataset: Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H. & Ni, B. *[MedMNIST+] 18x Standardized Datasets for 2D and 3D Biomedical Image Classification with Multiple Size Options.* Zenodo, version 3.0. https://doi.org/10.5281/zenodo.10519652
  - Yang, J. et al. *MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data 10, 41 (2023).
  - Doerrich, S., Di Salvo, F., Brockmann, J. & Ledig, C. *Rethinking model prototyping through the MedMNIST+ dataset collection.* arXiv:2404.15786.
  - Source images: Kermany, D. S. et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172, 1122–1131 (2018).
- **ImageNet ResNet18 weights:** torchvision `IMAGENET1K_V1`, downloaded at run time and checked by SHA-256. They are not redistributed here. torchvision states no specific licence for them; ImageNet's terms limit the database itself to non-commercial research and educational use, so check that your use is allowed.

## Licence

Code, documentation and the released weights of C1, C2 and S1: [MIT](../LICENSE). The text and figures of both papers (`paper/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Not covered by the MIT licence: the X-ray images listed above (CC BY 4.0), `paper/midl.cls` (LPPL 1.3), and the dataset and the ImageNet-pretrained weights, which keep their own terms.
