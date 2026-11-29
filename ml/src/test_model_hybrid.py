import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_hybrid import HybridCNNViT  # noqa: E402


def test_output_shape():
    assert HybridCNNViT(3)(torch.randn(4, 1, 20, 9, 9)).shape == (4, 3)


def test_gradients_reach_every_parameter():
    m = HybridCNNViT(3)
    torch.nn.functional.cross_entropy(m(torch.randn(8, 1, 20, 9, 9)), torch.zeros(8, dtype=torch.long)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_can_overfit_a_tiny_batch():
    torch.manual_seed(0)
    m = HybridCNNViT(3, dropout=0.0)
    y = torch.arange(12) % 3
    x = torch.randn(3, 1, 20, 1, 1)[y] + 0.05 * torch.randn(12, 1, 20, 9, 9)       # each class has its own spectral pattern
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for _ in range(150):
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(m(x), y); loss.backward(); opt.step()
    assert loss.item() < 0.1


def test_eval_mode_is_deterministic():
    m = HybridCNNViT(3).eval()
    x = torch.randn(3, 1, 20, 9, 9)
    assert torch.equal(m(x), m(x))


def test_rejects_wrong_rank_and_bad_heads():
    with pytest.raises(ValueError):
        HybridCNNViT(3)(torch.randn(2, 20, 9, 9))
    with pytest.raises(ValueError):
        HybridCNNViT(3, embed_dim=30, num_heads=4)


def test_parameter_count_is_modest():
    n = sum(p.numel() for p in HybridCNNViT(3).parameters())
    assert 5_000 < n < 60_000
