"""Inference time per image (protocol Section 5, amendment A7).

Random inputs of the model's input shape, batch 64, eval mode, no gradients,
10 warm-up batches, then 5 repeats of 10 batches each. On CUDA the clock is
read after torch.cuda.synchronize(), so queued GPU work is included. The
per-image figure (median repeat / 640) is computed in src/analysis.py.
"""

import time

import torch

BATCH_SIZE = 64
WARMUP_BATCHES = 10
BATCHES_PER_REPEAT = 10
REPEATS = 5
INPUT_SHAPES = {"custom": (1, 224, 224), "resnet18": (3, 224, 224)}


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def repeat_seconds(model, input_shape, device, batch_size=BATCH_SIZE, warmup=WARMUP_BATCHES,
                   per_repeat=BATCHES_PER_REPEAT, repeats=REPEATS, seed=0):
    """Wall-clock seconds of each repeat (list of `repeats` floats).

    One random batch is made once (fixed seed) and reused: the models do not
    branch on pixel values, so the values do not change the computation.
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((batch_size, *input_shape), generator=gen).to(device)
    model = model.to(device).eval()
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        _sync(device)
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(per_repeat):
                model(x)
            _sync(device)
            times.append(time.perf_counter() - t0)
    return times


def timing_record(models, device, environment):
    """The timing file read by src/analysis.inference_seconds_per_image.

    models: {name: model}, names in INPUT_SHAPES.
    """
    return {
        "batch_size": BATCH_SIZE, "warmup_batches": WARMUP_BATCHES,
        "batches_per_repeat": BATCHES_PER_REPEAT,
        "models": {name: repeat_seconds(m, INPUT_SHAPES[name], device) for name, m in models.items()},
        "environment": environment,
    }
