"""End to end: a real batch from the data pipeline through each model and the
loss, as training will do it (protocol Sections 2-4). Not a measure of anything."""

from pathlib import Path

import pytest
import torch

from src.data import build_datasets, make_loader
from src.models import CustomCNN, resnet18

DATA = Path(__file__).resolve().parents[1] / "data/pneumoniamnist_224.npz"


@pytest.mark.parametrize("pipeline, make", [
    ("custom", lambda: CustomCNN()),
    ("resnet", lambda: resnet18(pretrained=False)),
])
def test_batch_through_model_and_loss(pipeline, make):
    if not DATA.exists():
        pytest.skip(f"{DATA} not present")
    torch.manual_seed(0)
    train = build_datasets(DATA, pipeline, augment=True)["train"]
    x, y = next(iter(make_loader(train, 4, shuffle=True, seed=0)))
    model = make()
    logits = model(x)
    assert logits.shape == (4, 1)
    # squeeze(1), not squeeze(): a batch of one must stay shape (1,)
    loss = torch.nn.BCEWithLogitsLoss()(logits.squeeze(1), y)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    # the loss refuses (B, 1) logits against (B,) labels, so a missing squeeze fails loudly
    with pytest.raises(ValueError):
        torch.nn.BCEWithLogitsLoss()(logits, y)
