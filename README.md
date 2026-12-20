# Explainable and calibrated pneumonia classification on PneumoniaMNIST

A pre-registered methods study on paediatric chest X-rays (PneumoniaMNIST, MedMNIST+, 224 × 224). It compares a small custom CNN with ResNet18 (ImageNet-pretrained and from scratch), with and without augmentation, and examines calibration and Grad-CAM explanations.

**This is a methods study on a public research dataset, not a clinical study. Nothing here supports clinical use.**

## Status

Work in progress. **No results yet.** Results will be reported only after all runs have finished and every choice has been frozen, including the ones that turn out badly.

- Done: data checks, data pipeline, models, a deterministic and resumable training loop, environment checks on the Kaggle GPU, learning-rate selection (validation set only; protocol Section 10).
- To do: confirmatory runs, evaluation, calibration, Grad-CAM, report.

## Questions

1. **Model.** How does a small custom CNN trained from scratch compare with an ImageNet-pretrained ResNet18, in discrimination and cost? A ResNet18 trained from scratch separates the effect of pretraining from that of the architecture.
2. **Augmentation.** Does training-time augmentation change test performance, for each architecture?
3. **Calibration.** How well calibrated is each model, and does temperature scaling fitted on validation improve test calibration, given the class-mix shift between validation and test?
4. **Explanations.** What do Grad-CAM maps highlight for correct and incorrect predictions, and do they suggest shortcut features? Maps can suggest a shortcut. They do not locate lesions.

The full plan (configurations, metrics, statistics, and every later change with its date and reason) is in [`docs/protocol.md`](docs/protocol.md).

## How the work is done

- **Pre-registration.** The protocol was committed before any training run. Changes are dated amendments, listed in its Section 10.
- **The test set is used once,** at the end. Every selection uses the validation set: learning rate, checkpoint, threshold and temperature.
- **Reproducibility.** Training is seeded and runs in PyTorch's deterministic mode, with a self-check in every run. A run interrupted and resumed on the GPU was bit-identical to an uninterrupted run ([`results/env_checks/`](results/env_checks/)).
- **Tests against independent references,** with deliberate mistakes to show that each test can fail.
- **Claims are cited or labelled.** Design decisions are in [`docs/decisions.md`](docs/decisions.md) and paper notes in [`papers/reading-notes.md`](papers/reading-notes.md).

## Repository layout

```
docs/        protocol (pre-registration) and decision log
papers/      reading notes (the PDFs are not included)
src/         data pipeline, models, training loop, reproducibility, learning-rate choice
tests/       pytest suite
scripts/     data checks and analysis scripts
kaggle/      GPU jobs run on Kaggle (one folder per job)
results/     data checks, environment checks and design records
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

The data files are not part of this repository.

## Tests

```bash
python -m pytest
```

Tests that need the data files, or the cached ImageNet weights, are skipped if those are absent.

## GPU jobs

Each folder in `kaggle/` is one Kaggle job: a script plus `kernel-metadata.json`. The jobs read the code and the data from private Kaggle datasets (the code is uploaded with `kaggle/push_code.sh`, and a `COMMIT` file records the commit). To rerun a job, upload your own copies of both and change the dataset and kernel ids in `kernel-metadata.json`. Each job writes its versions, GPU and commit into its results.

## Data and credits

- **PneumoniaMNIST (MedMNIST+)**, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Not modified, and not redistributed here.
  - Yang, J. et al. *MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data 10, 41 (2023).
  - Doerrich, S., Di Salvo, F., Brockmann, J. & Ledig, C. *Rethinking model prototyping through the MedMNIST+ dataset collection.* arXiv:2404.15786.
  - Source images: Kermany, D. S. et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172, 1122–1131 (2018).
- **ImageNet ResNet18 weights:** torchvision `IMAGENET1K_V1`, downloaded at run time and checked by SHA-256. They are not redistributed here.

## Licence

Code and documentation: [MIT](LICENSE). The dataset and the pretrained weights keep their own terms.
