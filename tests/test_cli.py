from __future__ import annotations

import json
from pathlib import Path

from microscopicmodels.cli import main


def test_new_creates_model_and_dataset(tmp_path: Path) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "datasets").mkdir()
    assert main(["--root", str(tmp_path), "new", "json300k"]) == 0
    cfg_path = tmp_path / "models" / "json300k" / "config.json"
    assert cfg_path.is_file()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model"]["dim"] == 64
    assert (tmp_path / "datasets" / "json300k").is_dir()
    assert main(["--root", str(tmp_path), "list"]) == 0


def test_new_with_dataset_alias(tmp_path: Path) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "datasets").mkdir()
    assert main(["--root", str(tmp_path), "new", "licenses100k", "--dataset", "licenses300k"]) == 0
    cfg = json.loads((tmp_path / "models" / "licenses100k" / "config.json").read_text())
    assert cfg["dataset"] == "licenses300k"
    assert not (tmp_path / "datasets" / "licenses100k").exists()
    assert main(["--root", str(tmp_path), "list"]) == 0
