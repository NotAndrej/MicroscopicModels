from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import prepare_data
from .model import ModelConfig, TinyLM

TRAIN_DEFAULTS: dict[str, Any] = {
    "batch_size": 32,
    "grad_accum": 1,
    "max_steps": 1000,
    "lr": 1e-3,
    "min_lr_ratio": 0.1,
    "warmup_steps": 100,
    "weight_decay": 0.01,
    "beta1": 0.9,
    "beta2": 0.99,
    "grad_clip": 1.0,
    "eval_interval": 250,
    "eval_batches": 20,
    "log_interval": 25,
    "seed": 1337,
}


def _load_binary(path: Path) -> np.memmap:
    return np.memmap(path, dtype=np.uint8, mode="r")


def _batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - seq_len, (batch_size,), generator=generator)
    x = torch.stack(
        [torch.from_numpy(data[int(i) : int(i) + seq_len].astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(data[int(i) + 1 : int(i) + 1 + seq_len].astype(np.int64)) for i in ix]
    )
    return x, y


def _lr_at(step: int, max_steps: int, lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    min_lr = lr * min_lr_ratio
    warmup = max(1, warmup_steps)
    if step < warmup:
        return lr * (step + 1) / warmup
    if max_steps <= warmup:
        return lr
    progress = min(1.0, (step - warmup) / (max_steps - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def benchmark_model(
    model_dir: Path,
    dataset_dir: Path,
    *,
    steps: int = 5,
    batch_size: int | None = None,
    seq_len: int | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    model_dir = Path(model_dir)
    dataset_dir = Path(dataset_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_cfg = ModelConfig(**cfg["model"])
    train_cfg = dict(TRAIN_DEFAULTS)
    train_cfg.update(cfg.get("train", {}) or {})

    processed = dataset_dir / "processed"
    if not all((processed / name).is_file() for name in ("train.bin", "meta.json")):
        data_cfg = cfg.get("data", {}) or {}
        prepare_data(
            dataset_dir,
            val_fraction=float(data_cfg.get("val_fraction", 0.01)),
            min_val_bytes=int(data_cfg.get("min_val_bytes", 65536)),
            seed=int(data_cfg.get("seed", 1337)),
        )
    data = _load_binary(processed / "train.bin")
    bs = int(batch_size if batch_size is not None else train_cfg["batch_size"])
    sl = int(seq_len if seq_len is not None else model_cfg.max_seq_len)
    if sl < 1 or sl > model_cfg.max_seq_len:
        raise ValueError(f"seq_len must be between 1 and {model_cfg.max_seq_len}")
    if len(data) <= sl + 1:
        raise ValueError("training data is too small for the requested seq_len")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if threads is not None:
        torch.set_num_threads(int(threads))

    torch.manual_seed(int(train_cfg["seed"]))
    model = TinyLM(model_cfg)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]))
    gen = torch.Generator().manual_seed(int(train_cfg["seed"]) + 1)

    def run_step() -> tuple[int, float]:
        xb, yb = _batch(data, bs, sl, gen)
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(xb, yb)
        loss.backward()
        optimizer.step()
        return xb.numel(), float(loss.item())

    run_step()
    start = time.time()
    tokens = 0
    last_loss = 0.0
    for _ in range(steps):
        n, last_loss = run_step()
        tokens += n
    elapsed = time.time() - start
    return {
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "params": model_cfg.param_count(),
        "seq_len": sl,
        "batch_size": bs,
        "steps": steps,
        "tokens": tokens,
        "seconds": round(elapsed, 3),
        "tokens_per_sec": round(tokens / max(elapsed, 1e-9), 1),
        "sec_per_step": round(elapsed / steps, 3),
        "last_loss": last_loss,
    }


def train_model(
    model_dir: Path,
    dataset_dir: Path,
    out_dir: Path | None = None,
    *,
    steps: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    seed: int | None = None,
    threads: int | None = None,
    reprepare: bool = False,
) -> dict[str, Any]:
    model_dir = Path(model_dir)
    dataset_dir = Path(dataset_dir)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig(**cfg["model"])

    processed = dataset_dir / "processed"
    required = ("train.bin", "val.bin", "meta.json")
    if reprepare or not all((processed / name).is_file() for name in required):
        data_cfg = cfg.get("data", {}) or {}
        prepare_data(
            dataset_dir,
            val_fraction=float(data_cfg.get("val_fraction", 0.01)),
            min_val_bytes=int(data_cfg.get("min_val_bytes", 65536)),
            seed=int(data_cfg.get("seed", 1337)),
        )
    meta = json.loads((processed / "meta.json").read_text(encoding="utf-8"))
    train_data = _load_binary(processed / "train.bin")
    val_data = _load_binary(processed / "val.bin")

    train_cfg = dict(TRAIN_DEFAULTS)
    train_cfg.update(cfg.get("train", {}) or {})
    if steps is not None:
        train_cfg["max_steps"] = int(steps)
    if batch_size is not None:
        train_cfg["batch_size"] = int(batch_size)
    if lr is not None:
        train_cfg["lr"] = float(lr)
    if seed is not None:
        train_cfg["seed"] = int(seed)
    if threads is not None:
        torch.set_num_threads(int(threads))

    run_seed = int(train_cfg["seed"])
    torch.manual_seed(run_seed)
    max_steps = int(train_cfg["max_steps"])
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    batch_size = int(train_cfg["batch_size"])
    grad_accum = max(1, int(train_cfg["grad_accum"]))
    seq_len = min(model_cfg.max_seq_len, len(train_data) - 1)
    if seq_len < 1:
        raise ValueError("training data is too small for one token of context")
    val_seq_len = min(model_cfg.max_seq_len, len(val_data) - 1) if len(val_data) > 1 else 0

    out_dir = Path(out_dir) if out_dir is not None else Path("runs") / model_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.pt"
    last_path = out_dir / "last.pt"

    model = TinyLM(model_cfg)
    if sum(p.numel() for p in model.parameters()) != model_cfg.param_count():
        raise AssertionError("parameter count mismatch")
    print(f"model: {model_cfg.param_count():,} params | seq_len: {seq_len} | steps: {max_steps}")

    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(train_cfg["weight_decay"])},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=float(train_cfg["lr"]),
        betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
    )

    train_gen = torch.Generator().manual_seed(run_seed + 1)

    @torch.inference_mode()
    def estimate_loss() -> dict[str, float]:
        model.eval()
        out: dict[str, float] = {"train": float("nan"), "val": float("nan")}
        eval_batches = int(train_cfg["eval_batches"])
        for name, data, sl in (("train", train_data, seq_len), ("val", val_data, val_seq_len)):
            if sl < 1 or eval_batches < 1:
                continue
            gen = torch.Generator().manual_seed(run_seed + 2)
            losses = []
            for _ in range(eval_batches):
                xb, yb = _batch(data, batch_size, sl, gen)
                _, loss, _ = model(xb, yb)
                losses.append(float(loss.item()))
            out[name] = sum(losses) / len(losses)
        model.train()
        return out

    def save_checkpoint(path: Path, step: int, val_loss: float | None) -> None:
        payload = {
            "format": "microscopicmodels-ckpt-1",
            "config": asdict(model_cfg),
            "train_config": train_cfg,
            "step": step,
            "val_loss": val_loss,
            "manifest_sha256": meta.get("manifest_sha256"),
            "seed": run_seed,
            "params": model_cfg.param_count(),
            "state_dict": model.state_dict(),
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    model.train()
    best_val = float("inf")
    last_val: float | None = None
    start = time.time()
    log_interval = max(1, int(train_cfg["log_interval"]))
    eval_interval = max(1, int(train_cfg["eval_interval"]))
    tokens_window = 0
    window_start = start
    grad_clip = float(train_cfg["grad_clip"])
    base_lr = float(train_cfg["lr"])

    for step in range(max_steps):
        lr_now = _lr_at(
            step,
            max_steps,
            base_lr,
            int(train_cfg["warmup_steps"]),
            float(train_cfg["min_lr_ratio"]),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            xb, yb = _batch(train_data, batch_size, seq_len, train_gen)
            _, loss, _ = model(xb, yb)
            (loss / grad_accum).backward()
            loss_accum += float(loss.item()) / grad_accum
            tokens_window += xb.numel()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        if step % log_interval == 0 or step == max_steps - 1:
            now = time.time()
            tok_s = tokens_window / max(now - window_start, 1e-9)
            print(f"step {step + 1}/{max_steps} | lr {lr_now:.2e} | loss {loss_accum:.4f} | {tok_s:.0f} tok/s")
            tokens_window = 0
            window_start = now

        if (step + 1) % eval_interval == 0 or step + 1 == max_steps:
            losses = estimate_loss()
            last_val = losses["val"] if math.isfinite(losses["val"]) else None
            val_text = f"{last_val:.4f}" if last_val is not None else "n/a"
            print(f"eval step {step + 1} | train {losses['train']:.4f} | val {val_text} | elapsed {time.time() - start:.1f}s")
            if last_val is not None and last_val < best_val:
                best_val = last_val
                save_checkpoint(model_path, step + 1, last_val)

    save_checkpoint(last_path, max_steps, last_val)
    if not model_path.exists():
        save_checkpoint(model_path, max_steps, last_val)

    result = {
        "model": model_dir.name,
        "params": model_cfg.param_count(),
        "steps": max_steps,
        "steps_per_sec": max_steps / max(time.time() - start, 1e-9),
        "best_val_loss": best_val if math.isfinite(best_val) else None,
        "checkpoint": str(model_path),
        "last_checkpoint": str(last_path),
        "elapsed_sec": time.time() - start,
    }
    print(f"saved {model_path}")
    return result
