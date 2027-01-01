from __future__ import annotations

import copy
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "vocab_size": 256,
        "dim": 64,
        "hidden_dim": 184,
        "n_layers": 6,
        "n_heads": 8,
        "n_kv_heads": 4,
        "max_seq_len": 512,
        "dropout": 0.05,
        "tie_embeddings": True,
    },
    "train": {
        "batch_size": 32,
        "grad_accum": 1,
        "max_steps": 5000,
        "lr": 0.001,
        "min_lr_ratio": 0.1,
        "warmup_steps": 200,
        "weight_decay": 0.01,
        "beta1": 0.9,
        "beta2": 0.99,
        "grad_clip": 1.0,
        "eval_interval": 250,
        "eval_batches": 20,
        "log_interval": 25,
        "seed": 1337,
    },
    "data": {
        "val_fraction": 0.01,
        "min_val_bytes": 65536,
        "seed": 1337,
    },
}


def default_config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_CONFIG)
