# Demo: try the models on your own X-ray

**Not for medical use, and not part of the study.** The models learned from chest X-rays of children aged one to five at one hospital. They answer "pneumonia" or "normal" for any picture.

```bash
python demo/app.py --weights DIR     # DIR/<run>/best.pt for the 15 runs
```

Open http://127.0.0.1:8000. You need the dataset in `data/` (see the main README) and the trained weights of all 15 models (C1, C2 and S1 are in the release [`weights-v1`](https://github.com/josephforson285/medical-imaging-xai/releases/tag/weights-v1); R1 and R2 on request); their SHA-256 values are checked.

## A blind try

1. Decide first how many images you will try and where you will get them. Take them as they come, not the ones that look easy.
2. Save each image. Note what the source says about it, and choose that label **before** asking the models. The models never receive it.
3. Every try is logged, including refused ones (default `~/xray-demo/log.jsonl`: file name, hashes, label, answers; not the image).

## What the page does with an image

- Crops it to a square and resizes it to 224 × 224. MedMNIST+ describes the same steps but not the interpolation; bicubic is our assumption.
- Compares it with the dataset. Many paediatric chest X-rays online may come from the same source. Test images are refused; training and validation images are run, marked, and left out of the tally. The comparison finds near-identical copies only: a cropped, rotated or annotated copy can pass, and so can another X-ray of the same child.
- Shows the 15 answers and a Grad-CAM map for seed 0 of each configuration.

## What the answers can and cannot tell you

A handful of images shows how the models behave. It does not measure accuracy: that needs a labelled set from another hospital, with the plan written down first. Use public images only, never a patient's private X-ray.
