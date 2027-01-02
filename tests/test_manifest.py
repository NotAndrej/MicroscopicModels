from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from microscopicmodels.data import prepare_data
from microscopicmodels.manifest import ManifestError, validate_manifest


def make_dataset(
    tmp_path: Path,
    files: dict[str, bytes],
    *,
    source_license: str = "CC-BY-4.0",
    dataset_license: str = "ODC-By-1.0",
    redistributable: object = True,
    patterns: list[str] | None = None,
) -> Path:
    dataset_dir = tmp_path / "datasets" / "x"
    for rel, content in files.items():
        path = dataset_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": {"id": "test", "title": "Test", "license": dataset_license},
        "sources": [
            {
                "id": "s",
                "url": "https://example.org/src",
                "license": source_license,
                "license_url": "https://example.org/license",
                "redistributable": redistributable,
                "attribution": "Test",
                "files": patterns or ["raw/*.txt"],
            }
        ],
    }
    (dataset_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return dataset_dir


def test_validate_accepts_permissive(tmp_path: Path) -> None:
    dataset_dir = make_dataset(tmp_path, {"raw/a.txt": b"hello\n"})
    lock = validate_manifest(dataset_dir / "manifest.yaml")
    assert lock["dataset"]["license"] == "ODC-By-1.0"
    assert lock["sources"][0]["files"][0]["path"] == "raw/a.txt"
    assert len(lock["sources"][0]["files"][0]["sha256"]) == 64


@pytest.mark.parametrize("value", [False, "true", None])
def test_validate_rejects_non_redistributable(tmp_path: Path, value: object) -> None:
    dataset_dir = make_dataset(tmp_path, {"raw/a.txt": b"hello\n"}, redistributable=value)
    with pytest.raises(ManifestError, match="redistributable"):
        validate_manifest(dataset_dir / "manifest.yaml")


def test_validate_rejects_sharealike_under_permissive_dataset(tmp_path: Path) -> None:
    dataset_dir = make_dataset(
        tmp_path, {"raw/a.txt": b"hello\n"}, source_license="CC-BY-SA-4.0"
    )
    with pytest.raises(ManifestError, match="share-alike"):
        validate_manifest(dataset_dir / "manifest.yaml")


def test_validate_allows_sharealike_under_sharealike_dataset(tmp_path: Path) -> None:
    dataset_dir = make_dataset(
        tmp_path,
        {"raw/a.txt": b"hello\n"},
        source_license="CC-BY-SA-4.0",
        dataset_license="CC-BY-SA-4.0",
    )
    lock = validate_manifest(dataset_dir / "manifest.yaml")
    assert lock["dataset"]["license"] == "CC-BY-SA-4.0"


@pytest.mark.parametrize(
    "gpl_id",
    ["GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only", "AGPL-3.0-only"],
)
def test_validate_allows_gpl_under_sharealike_dataset(tmp_path: Path, gpl_id: str) -> None:
    dataset_dir = make_dataset(
        tmp_path,
        {"raw/a.txt": b"hello\n"},
        source_license=gpl_id,
        dataset_license="CC-BY-SA-4.0",
    )
    lock = validate_manifest(dataset_dir / "manifest.yaml")
    assert lock["sources"][0]["license"] == gpl_id


def test_validate_allows_gpl_dataset_with_gpl_source(tmp_path: Path) -> None:
    dataset_dir = make_dataset(
        tmp_path,
        {"raw/a.txt": b"hello\n"},
        source_license="GPL-2.0-only",
        dataset_license="GPL-2.0-only",
    )
    lock = validate_manifest(dataset_dir / "manifest.yaml")
    assert lock["dataset"]["license"] == "GPL-2.0-only"
    assert lock["sources"][0]["license"] == "GPL-2.0-only"


def test_validate_accepts_youtube_titles(tmp_path: Path) -> None:
    dataset_dir = make_dataset(
        tmp_path,
        {"raw/a.txt": b"gone wrong\n"},
        source_license="LicenseRef-YouTubeTitles",
        dataset_license="LicenseRef-YouTubeTitles",
    )
    lock = validate_manifest(dataset_dir / "manifest.yaml")
    assert lock["sources"][0]["license"] == "LicenseRef-YouTubeTitles"
    assert lock["dataset"]["license"] == "LicenseRef-YouTubeTitles"


def test_validate_accepts_source_available_mitnc(tmp_path: Path) -> None:
    dataset_dir = make_dataset(
        tmp_path, {"raw/a.txt": b"hello\n"}, source_license="LicenseRef-MITNC-1.1"
    )
    lock = validate_manifest(dataset_dir / "manifest.yaml")
    assert lock["sources"][0]["license"] == "LicenseRef-MITNC-1.1"


def test_validate_accepts_source_available_ietf_tlp(tmp_path: Path) -> None:
    dataset_dir = make_dataset(
        tmp_path, {"raw/a.txt": b"hello\n"}, source_license="LicenseRef-IETF-TLP"
    )
    lock = validate_manifest(dataset_dir / "manifest.yaml")
    assert lock["sources"][0]["license"] == "LicenseRef-IETF-TLP"


def test_validate_rejects_unknown_license(tmp_path: Path) -> None:
    dataset_dir = make_dataset(tmp_path, {"raw/a.txt": b"hello\n"}, source_license="Proprietary")
    with pytest.raises(ManifestError, match="allowlist"):
        validate_manifest(dataset_dir / "manifest.yaml")


def test_validate_rejects_path_escape(tmp_path: Path) -> None:
    (tmp_path / "outside.txt").write_bytes(b"secret\n")
    dataset_dir = make_dataset(
        tmp_path, {"raw/a.txt": b"hello\n"}, patterns=["../outside.txt"]
    )
    with pytest.raises(ManifestError, match="escapes"):
        validate_manifest(dataset_dir / "manifest.yaml")


def test_prepare_dedupes_and_splits(tmp_path: Path) -> None:
    files = {
        "raw/a.txt": b"alpha " * 500,
        "raw/b.txt": b"alpha " * 500,
        "raw/c.txt": b"beta " * 500,
    }
    dataset_dir = make_dataset(tmp_path, files)
    meta = prepare_data(dataset_dir, val_fraction=0.1, min_val_bytes=100, seed=7)
    assert meta["unique_files"] == 2
    assert len(meta["duplicate_files"]) == 1
    train = (dataset_dir / "processed" / "train.bin").read_bytes()
    val = (dataset_dir / "processed" / "val.bin").read_bytes()
    assert len(train) == meta["train_bytes"]
    assert len(val) == meta["val_bytes"]
    assert len(train) + len(val) == meta["total_bytes"]
    assert len(train) > 0 and len(val) > 0

    meta2 = prepare_data(dataset_dir, val_fraction=0.1, min_val_bytes=100, seed=7)
    assert meta2 == meta
    assert (dataset_dir / "processed" / "train.bin").read_bytes() == train
