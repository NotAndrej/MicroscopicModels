from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import default_config
from .data import prepare_data
from .manifest import ManifestError, summarize_lock, validate_manifest, write_lock


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve()


def _check_name(name: str) -> str:
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"invalid model name: {name!r}")
    return name


def _model_dir(root: Path, name: str) -> Path:
    path = root / "models" / _check_name(name)
    if not path.is_dir():
        raise ValueError(f"unknown model: {name}")
    return path


def _dataset_dir(root: Path, name: str) -> Path:
    return root / "datasets" / _check_name(name)


def _load_config(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _dataset_name(config: dict[str, Any], model_name: str) -> str:
    name = config.get("dataset", model_name)
    if not isinstance(name, str):
        raise ValueError("config 'dataset' must be a string")
    return _check_name(name)


def _resolve_dataset_dir(root: Path, model_name: str, config: dict[str, Any]) -> Path:
    return _dataset_dir(root, _dataset_name(config, model_name))


def _cmd_list(args: argparse.Namespace) -> int:
    root = _root(args)
    models_dir = root / "models"
    datasets_dir = root / "datasets"
    model_names = {p.name for p in models_dir.iterdir() if p.is_dir()} if models_dir.is_dir() else set()
    dataset_names = {p.name for p in datasets_dir.iterdir() if p.is_dir()} if datasets_dir.is_dir() else set()
    names = sorted(model_names | dataset_names)
    if not names:
        print("no models")
        return 0
    for name in names:
        cfg_path = models_dir / name / "config.json"
        dataset_name = name
        if cfg_path.is_file():
            try:
                dataset_name = _dataset_name(_load_config(models_dir / name), name)
            except (ValueError, json.JSONDecodeError, OSError):
                dataset_name = name
        dataset_dir = datasets_dir / dataset_name
        if not dataset_dir.is_dir():
            dataset_status = "-"
        elif (dataset_dir / "processed" / "meta.json").is_file():
            dataset_status = "processed"
        elif (dataset_dir / "manifest.yaml").is_file():
            dataset_status = "manifest"
        else:
            dataset_status = "empty"
        model_status = "model" if cfg_path.is_file() else "-"
        print(f"{name}\t{model_status}\tdataset={dataset_name}({dataset_status})")
    return 0


def _cmd_new(args: argparse.Namespace) -> int:
    root = _root(args)
    name = _check_name(args.model)
    model_dir = root / "models" / name
    if model_dir.exists():
        raise ValueError(f"model already exists: {name}")
    dataset_dir = _dataset_dir(root, args.dataset or name)
    config = default_config()
    if args.dataset:
        config["dataset"] = _check_name(args.dataset)
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    if not any(dataset_dir.iterdir()):
        (dataset_dir / ".gitkeep").touch()
    print(f"created model={name} dataset={dataset_dir.name}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    root = _root(args)
    model_dir = _model_dir(root, args.model)
    cfg = _load_config(model_dir)
    dataset_dir = _resolve_dataset_dir(root, args.model, cfg)
    manifest_path = Path(args.manifest).resolve() if args.manifest else dataset_dir / "manifest.yaml"
    lock = validate_manifest(manifest_path)
    write_lock(lock, manifest_path.parent / "manifest.lock.json")
    summary = summarize_lock(lock)
    print(
        f"ok: dataset={summary['dataset']} license={summary['license']} "
        f"sources={summary['sources']} files={summary['files']} bytes={summary['bytes']}"
    )
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    root = _root(args)
    model_dir = _model_dir(root, args.model)
    cfg = _load_config(model_dir)
    dataset_dir = _resolve_dataset_dir(root, args.model, cfg)
    data_cfg = cfg.get("data", {}) or {}
    meta = prepare_data(
        dataset_dir,
        val_fraction=args.val_fraction if args.val_fraction is not None else float(data_cfg.get("val_fraction", 0.01)),
        min_val_bytes=args.min_val_bytes if args.min_val_bytes is not None else int(data_cfg.get("min_val_bytes", 65536)),
        seed=args.seed if args.seed is not None else int(data_cfg.get("seed", 1337)),
    )
    print(
        f"prepared: total={meta['total_bytes']} train={meta['train_bytes']} val={meta['val_bytes']} "
        f"unique_files={meta['unique_files']} duplicate_files={len(meta['duplicate_files'])}"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    root = _root(args)
    model_dir = _model_dir(root, args.model)
    cfg = _load_config(model_dir)
    dataset_dir = _resolve_dataset_dir(root, args.model, cfg)
    from .train import train_model

    out_dir = Path(args.out_dir).resolve() if args.out_dir else root / "runs" / args.model
    result = train_model(
        model_dir,
        dataset_dir,
        out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        threads=args.threads,
        reprepare=args.reprepare,
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    root = _root(args)
    model_dir = _model_dir(root, args.model)
    cfg = _load_config(model_dir)
    dataset_dir = _resolve_dataset_dir(root, args.model, cfg)
    from .train import benchmark_model

    result = benchmark_model(
        model_dir,
        dataset_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        threads=args.threads,
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    root = _root(args)
    model_dir = _model_dir(root, args.model)
    from .sample import sample_model

    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else root / "runs" / args.model / "model.pt"
    text = sample_model(
        model_dir,
        checkpoint,
        prompt=args.prompt,
        tokens=args.tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(text)
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    root = _root(args)
    model_dir = _model_dir(root, args.model)
    cfg = _load_config(model_dir)
    dataset_dir = _resolve_dataset_dir(root, args.model, cfg)
    data_cfg = cfg.get("data", {}) or {}
    meta = prepare_data(
        dataset_dir,
        val_fraction=float(data_cfg.get("val_fraction", 0.01)),
        min_val_bytes=int(data_cfg.get("min_val_bytes", 65536)),
        seed=int(data_cfg.get("seed", 1337)),
    )
    print(
        f"prepared: total={meta['total_bytes']} train={meta['train_bytes']} val={meta['val_bytes']} "
        f"unique_files={meta['unique_files']} duplicate_files={len(meta['duplicate_files'])}"
    )
    from .sample import sample_model
    from .train import train_model

    out_dir = Path(args.out_dir).resolve() if args.out_dir else root / "runs" / args.model
    result = train_model(
        model_dir,
        dataset_dir,
        out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        threads=args.threads,
    )
    prompt_path = model_dir / "prompt.txt"
    prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else None
    text = sample_model(
        model_dir,
        Path(result["checkpoint"]),
        prompt=prompt,
        tokens=args.tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed if args.seed is not None else 1337,
    )
    print("--- sample ---")
    print(text)
    return 0


def _add_model_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="model name under models/")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mm", description="Build byte-level microscopic language models.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--root", default=os.environ.get("MM_ROOT", "."), help="repo root (default: $MM_ROOT or cwd)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list models and datasets")
    p_list.set_defaults(func=_cmd_list)

    p_new = sub.add_parser("new", help="create a model and dataset slot")
    _add_model_arg(p_new)
    p_new.add_argument("--dataset", help="dataset name to use (default: model name)")
    p_new.set_defaults(func=_cmd_new)

    p_validate = sub.add_parser("validate", help="validate a model manifest and write its lock")
    _add_model_arg(p_validate)
    p_validate.add_argument("--manifest", help="path to manifest.yaml (default: datasets/<name>/manifest.yaml)")
    p_validate.set_defaults(func=_cmd_validate)

    p_prepare = sub.add_parser("prepare", help="validate manifest and build train/val byte files")
    _add_model_arg(p_prepare)
    p_prepare.add_argument("--val-fraction", type=float)
    p_prepare.add_argument("--min-val-bytes", type=int)
    p_prepare.add_argument("--seed", type=int)
    p_prepare.set_defaults(func=_cmd_prepare)

    p_bench = sub.add_parser("bench", help="benchmark training throughput")
    _add_model_arg(p_bench)
    p_bench.add_argument("--steps", type=int, default=5)
    p_bench.add_argument("--batch-size", type=int)
    p_bench.add_argument("--seq-len", type=int)
    p_bench.add_argument("--threads", type=int)
    p_bench.set_defaults(func=_cmd_bench)

    p_train = sub.add_parser("train", help="train a model")
    _add_model_arg(p_train)
    p_train.add_argument("--steps", type=int)
    p_train.add_argument("--batch-size", type=int)
    p_train.add_argument("--lr", type=float)
    p_train.add_argument("--seed", type=int)
    p_train.add_argument("--threads", type=int)
    p_train.add_argument("--out-dir")
    p_train.add_argument("--reprepare", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_sample = sub.add_parser("sample", help="sample text from a checkpoint")
    _add_model_arg(p_sample)
    p_sample.add_argument("--checkpoint")
    p_sample.add_argument("--prompt")
    p_sample.add_argument("--tokens", type=int, default=256)
    p_sample.add_argument("--temperature", type=float, default=1.0)
    p_sample.add_argument("--top-p", type=float, default=0.9)
    p_sample.add_argument("--top-k", type=int)
    p_sample.add_argument("--seed", type=int, default=1337)
    p_sample.set_defaults(func=_cmd_sample)

    p_build = sub.add_parser("build", help="validate, prepare, train, and sample")
    _add_model_arg(p_build)
    p_build.add_argument("--steps", type=int)
    p_build.add_argument("--batch-size", type=int)
    p_build.add_argument("--lr", type=float)
    p_build.add_argument("--seed", type=int)
    p_build.add_argument("--threads", type=int)
    p_build.add_argument("--out-dir")
    p_build.add_argument("--tokens", type=int, default=256)
    p_build.add_argument("--temperature", type=float, default=1.0)
    p_build.add_argument("--top-p", type=float, default=0.9)
    p_build.set_defaults(func=_cmd_build)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list" and not hasattr(args, "func"):
        return 0
    try:
        return int(args.func(args))
    except (ManifestError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
