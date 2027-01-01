from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .model import ModelConfig, TinyLM


def load_model(checkpoint_path: Path) -> tuple[TinyLM, ModelConfig, dict[str, Any]]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**checkpoint["config"])
    model = TinyLM(cfg)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, cfg, checkpoint


def _next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int | None,
    generator: torch.Generator,
) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.size(-1))
        threshold = torch.topk(logits, k, dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p is not None and 0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = (cumulative - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_indices, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def generate(
    model: TinyLM,
    prompt: bytes,
    *,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int | None = None,
    seed: int = 1337,
    sliding_window: bool = True,
) -> bytes:
    cfg = model.cfg
    tokens = list(prompt) if prompt else [0]
    if len(tokens) > cfg.max_seq_len:
        tokens = tokens[-cfg.max_seq_len :]
    gen = torch.Generator().manual_seed(int(seed))
    generated = 0
    prompt_keep = max(1, cfg.max_seq_len // 2)

    with torch.inference_mode():
        while generated < max_new_tokens:
            if sliding_window and len(tokens) > prompt_keep:
                ctx = tokens[-prompt_keep:]
            else:
                ctx = tokens
            if len(ctx) >= cfg.max_seq_len:
                break
            past_kv = [(None, None)] * cfg.n_layers
            x = torch.tensor([ctx], dtype=torch.long)
            logits, _, past_kv = model(x, past_kv=past_kv)
            next_logits = logits[:, -1, :]
            chunk = min(cfg.max_seq_len - len(ctx), max_new_tokens - generated)
            for i in range(chunk):
                nxt = _next_token(next_logits, temperature, top_p, top_k, gen)
                tokens.append(int(nxt[0, 0]))
                generated += 1
                if generated >= max_new_tokens or i == chunk - 1:
                    break
                logits, _, past_kv = model(nxt, past_kv=past_kv)
                next_logits = logits[:, -1, :]
            if not sliding_window:
                break
    return bytes(tokens)


def sample_model(
    model_dir: Path,
    checkpoint_path: Path | None = None,
    *,
    prompt: str | None = None,
    tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int | None = None,
    seed: int = 1337,
) -> str:
    model_dir = Path(model_dir)
    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required")
    model, cfg, _ = load_model(checkpoint_path)
    if prompt is None:
        prompt_path = model_dir / "prompt.txt"
        prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else "Once upon a time\n"
    raw = generate(
        model,
        prompt.encode("utf-8"),
        max_new_tokens=tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
    )
    return raw.decode("utf-8", errors="replace")
