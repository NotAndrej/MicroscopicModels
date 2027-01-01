from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .manifest import validate_manifest, write_lock


def prepare_data(
    dataset_dir: Path,
    *,
    val_fraction: float = 0.01,
    min_val_bytes: int = 65536,
    seed: int = 1337,
) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.yaml"
    lock = validate_manifest(manifest_path)
    write_lock(lock, dataset_dir / "manifest.lock.json")

    base = manifest_path.parent
    entries: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    duplicates: list[dict[str, str]] = []
    bytes_per_source: dict[str, int] = {s["id"]: 0 for s in lock["sources"]}

    for source in lock["sources"]:
        for entry in source["files"]:
            digest = entry["sha256"]
            if digest in seen_hashes:
                duplicates.append(
                    {"path": entry["path"], "duplicate_of": seen_hashes[digest], "sha256": digest}
                )
                continue
            seen_hashes[digest] = entry["path"]
            entries.append({**entry, "source": source["id"]})
            bytes_per_source[source["id"]] += entry["size"]

    if not entries:
        raise ValueError("manifest produced no files")

    random.Random(seed).shuffle(entries)
    buffer = bytearray()
    for entry in entries:
        blob = (base / entry["path"]).read_bytes()
        buffer.extend(blob)
        if not blob.endswith(b"\n"):
            buffer.append(0x0A)

    total = len(buffer)
    if total < 2:
        raise ValueError("corpus is too small to split into train and validation data")
    target_val = max(int(total * val_fraction), min_val_bytes)
    target_val = min(target_val, total - 1)
    split = total - target_val

    processed = dataset_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "train.bin").write_bytes(bytes(buffer[:split]))
    (processed / "val.bin").write_bytes(bytes(buffer[split:]))

    sources_meta = [
        {
            "id": s["id"],
            "url": s["url"],
            "license": s["license"],
            "license_url": s["license_url"],
            "attribution": s["attribution"],
            "bytes": bytes_per_source[s["id"]],
        }
        for s in lock["sources"]
    ]
    meta: dict[str, Any] = {
        "dataset": lock["dataset"],
        "manifest_sha256": lock["manifest_sha256"],
        "total_bytes": total,
        "train_bytes": split,
        "val_bytes": total - split,
        "val_fraction": val_fraction,
        "min_val_bytes": min_val_bytes,
        "seed": seed,
        "unique_files": len(entries),
        "duplicate_files": duplicates,
        "sources": sources_meta,
    }
    (processed / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta
