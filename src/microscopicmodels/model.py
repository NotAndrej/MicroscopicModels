from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 256
    dim: int = 64
    hidden_dim: int = 184
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4
    max_seq_len: int = 128
    dropout: float = 0.05
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def param_count(self) -> int:
        attn = (
            self.dim * self.dim
            + 2 * self.dim * (self.n_kv_heads * self.head_dim)
            + self.dim * self.dim
        )
        ffn = 3 * self.dim * self.hidden_dim
        per_layer = attn + ffn + 2 * self.dim
        emb = self.vocab_size * self.dim
        return self.n_layers * per_layer + self.dim + emb * (1 if self.tie_embeddings else 2)


def _rope_tables(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return angles.cos(), angles.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos[None, None] - x2 * sin[None, None]
    out[..., 1::2] = x1 * sin[None, None] + x2 * cos[None, None]
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        present = None
        if past_kv is not None:
            past_k, past_v = past_kv
            if past_k is not None:
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)
            present = (k, v)

        repeat = self.n_heads // self.n_kv_heads
        k_att = k.repeat_interleave(repeat, dim=1) if repeat > 1 else k
        v_att = v.repeat_interleave(repeat, dim=1) if repeat > 1 else v
        if past_kv is not None and past_kv[0] is not None and t > 1:
            k_len = k.shape[2]
            scores = (q @ k_att.transpose(-2, -1)) / math.sqrt(self.head_dim)
            q_pos = torch.arange(k_len - t, k_len, device=x.device)
            k_pos = torch.arange(k_len, device=x.device)
            scores = scores.masked_fill(~(k_pos[None, :] <= q_pos[:, None]), float("-inf"))
            weights = self.attn_dropout(torch.softmax(scores, dim=-1))
            y = weights @ v_att
        else:
            y = F.scaled_dot_product_attention(
                q,
                k_att,
                v_att,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=t > 1,
            )
        y = y.transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(y), present


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim)
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h, present = self.attn(self.attn_norm(x), cos, sin, past_kv)
        x = x + self.resid_dropout(h)
        h_norm = self.ffn_norm(x)
        h = self.w2(F.silu(self.w1(h_norm)) * self.w3(h_norm))
        x = x + self.resid_dropout(h)
        return x, present


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed_dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        cos, sin = _rope_tables(cfg.max_seq_len, cfg.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kv: list[tuple[torch.Tensor | None, torch.Tensor | None]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        if idx.dim() != 2:
            raise ValueError("idx must have shape (batch, seq)")
        b, t = idx.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
        past_len = 0
        if past_kv is not None:
            first_k = past_kv[0][0]
            past_len = 0 if first_k is None else first_k.shape[2]
        if past_len + t > self.cfg.max_seq_len:
            raise ValueError("past context plus new tokens exceeds max_seq_len")

        x = self.embed_dropout(self.tok_embeddings(idx))
        cos = self.rope_cos[past_len : past_len + t]
        sin = self.rope_sin[past_len : past_len + t]
        presents = [] if past_kv is not None else None
        for i, block in enumerate(self.layers):
            layer_past = None if past_kv is None else past_kv[i]
            x, present = block(x, cos, sin, layer_past)
            if presents is not None:
                presents.append(present)
        x = self.norm(x)
        if self.lm_head is None:
            logits = F.linear(x, self.tok_embeddings.weight)
        else:
            logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, presents
