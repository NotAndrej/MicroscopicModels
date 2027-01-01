#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def tensor_bytes(name: str, state: dict[str, torch.Tensor], expected: tuple[int, ...]) -> bytes:
    if name not in state:
        raise ValueError(f"missing tensor: {name}")
    t = state[name]
    if tuple(t.shape) != expected:
        raise ValueError(f"{name}: expected shape {expected}, got {tuple(t.shape)}")
    return t.detach().to("cpu", torch.float32).contiguous().numpy().astype("<f4", copy=False).tobytes()


def export(checkpoint_path: Path, output_dir: Path, label: str | None, prompt: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    state = checkpoint["state_dict"]
    vocab = int(cfg["vocab_size"])
    dim = int(cfg["dim"])
    hidden = int(cfg["hidden_dim"])
    layers = int(cfg["n_layers"])
    heads = int(cfg["n_heads"])
    kv_heads = int(cfg["n_kv_heads"])
    max_seq = int(cfg["max_seq_len"])
    tie = bool(cfg.get("tie_embeddings", True))
    head_dim = dim // heads
    kv_dim = kv_heads * head_dim

    if min(vocab, dim, hidden, layers, heads, kv_heads, max_seq) < 1:
        raise ValueError("invalid model config")

    chunks: list[bytes] = []
    order: list[dict[str, object]] = []

    def add(name: str, shape: tuple[int, ...], data: bytes) -> None:
        chunks.append(data)
        order.append({"name": name, "shape": list(shape)})

    add("tok_embeddings.weight", (vocab, dim), tensor_bytes("tok_embeddings.weight", state, (vocab, dim)))
    for i in range(layers):
        prefix = f"layers.{i}"
        for suffix, shape in (
            ("attn_norm.weight", (dim,)),
            ("attn.q_proj.weight", (dim, dim)),
            ("attn.k_proj.weight", (kv_dim, dim)),
            ("attn.v_proj.weight", (kv_dim, dim)),
            ("attn.o_proj.weight", (dim, dim)),
            ("ffn_norm.weight", (dim,)),
            ("w1.weight", (hidden, dim)),
            ("w2.weight", (dim, hidden)),
            ("w3.weight", (hidden, dim)),
        ):
            name = f"{prefix}.{suffix}"
            add(name, shape, tensor_bytes(name, state, shape))
    add("norm.weight", (dim,), tensor_bytes("norm.weight", state, (dim,)))
    if not tie:
        add("lm_head.weight", (vocab, dim), tensor_bytes("lm_head.weight", state, (vocab, dim)))

    freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    rope_shape = (max_seq, head_dim // 2)
    add("rope_cos", rope_shape, angles.cos().contiguous().numpy().astype("<f4", copy=False).tobytes())
    add("rope_sin", rope_shape, angles.sin().contiguous().numpy().astype("<f4", copy=False).tobytes())

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.bin"
    model_path.write_bytes(b"".join(chunks))
    config = {
        "format": "microscopicmodels-web-fp32",
        "id": output_dir.name,
        "label": label or output_dir.name,
        "prompt": prompt,
        "architecture": {
            "vocab_size": vocab,
            "dim": dim,
            "hidden_dim": hidden,
            "n_layers": layers,
            "n_heads": heads,
            "n_kv_heads": kv_heads,
            "max_seq_len": max_seq,
            "head_dim": head_dim,
            "kv_dim": kv_dim,
            "tie_embeddings": tie,
        },
        "weights": {
            "file": "model.bin",
            "dtype": "float32",
            "endianness": "little",
            "order": order,
        },
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(
        f"exported {checkpoint_path} -> {model_path} ({model_path.stat().st_size} bytes, "
        f"{len(order)} tensors, step={checkpoint.get('step')})"
    )
    print(f"wrote {config_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a microscopicmodels checkpoint for the WASM runtime.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--label", help="display label stored in config.json")
    parser.add_argument("--prompt-source", type=Path, help="prompt file to embed in config.json")
    args = parser.parse_args()
    prompt = args.prompt_source.read_text(encoding="utf-8") if args.prompt_source else ""
    export(args.checkpoint, args.output_dir, args.label, prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
