from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch

from microscopicmodels.model import ModelConfig, TinyLM
from microscopicmodels.sample import generate


def small_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        dim=64,
        hidden_dim=184,
        n_layers=6,
        n_heads=8,
        n_kv_heads=4,
        max_seq_len=64,
        dropout=0.0,
        tie_embeddings=True,
    )


def test_param_count_is_302912() -> None:
    cfg = small_cfg()
    model = TinyLM(cfg)
    assert cfg.param_count() == 302912
    assert sum(p.numel() for p in model.parameters()) == 302912


def test_forward_loss_and_backward() -> None:
    torch.manual_seed(0)
    cfg = small_cfg()
    model = TinyLM(cfg)
    x = torch.randint(0, 256, (2, 8))
    y = torch.randint(0, 256, (2, 8))
    logits, loss, presents = model(x, y)
    assert logits.shape == (2, 8, 256)
    assert presents is None
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    grad = model.tok_embeddings.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(0)
    cfg = small_cfg()
    model = TinyLM(cfg).eval()
    x = torch.randint(0, 256, (2, 8))
    with torch.inference_mode():
        full, _, _ = model(x)
        past = [(None, None)] * cfg.n_layers
        _, _, past = model(x[:, :-1], past_kv=past)
        step, _, _ = model(x[:, -1:], past_kv=past)
    assert torch.allclose(step[:, -1], full[:, -1], atol=1e-5)


def test_generate_is_deterministic() -> None:
    torch.manual_seed(0)
    model = TinyLM(small_cfg()).eval()
    a = generate(model, b"Once", max_new_tokens=8, temperature=0.8, seed=123)
    b = generate(model, b"Once", max_new_tokens=8, temperature=0.8, seed=123)
    assert a == b
    assert a.startswith(b"Once")
    assert len(a) == len(b"Once") + 8


def test_generate_sliding_window_exceeds_context() -> None:
    torch.manual_seed(0)
    cfg = small_cfg()
    cfg.max_seq_len = 16
    model = TinyLM(cfg).eval()
    a = generate(model, b"Once", max_new_tokens=30, temperature=0.8, seed=123)
    b = generate(model, b"Once", max_new_tokens=30, temperature=0.8, seed=123)
    assert a == b
    assert a.startswith(b"Once")
    assert len(a) == len(b"Once") + 30
    fixed = generate(
        model, b"Once", max_new_tokens=30, temperature=0.8, seed=123, sliding_window=False
    )
    assert len(fixed) <= cfg.max_seq_len
