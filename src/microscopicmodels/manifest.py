from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

PERMISSIVE_LICENSES = frozenset(
    {
        "0BSD",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC0-1.0",
        "CDLA-Permissive-2.0",
        "ISC",
        "MIT",
        "MIT-0",
        "ODC-By-1.0",
        "PDDL-1.0",
        "Unlicense",
        "WTFPL",
        "Zlib",
    }
)
COPYLEFT_LICENSES = frozenset(
    {
        "AGPL-1.0",
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "GPL-1.0",
        "GPL-1.0-only",
        "GPL-1.0-or-later",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-2.0-with-GCC-exception",
        "GPL-2.0-with-autoconf-exception",
        "GPL-2.0-with-bison-exception",
        "GPL-2.0-with-classpath-exception",
        "GPL-2.0-with-font-exception",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "GPL-3.0-with-GCC-exception",
        "GPL-3.0-with-autoconf-exception",
        "LGPL-2.0",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
    }
)
SHAREALIKE_LICENSES = frozenset(
    {
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "CDLA-Sharing-1.0",
        "ODbL-1.0",
    }
) | COPYLEFT_LICENSES
SOURCE_AVAILABLE_LICENSES = frozenset({"LicenseRef-MITNC-1.1", "LicenseRef-IETF-TLP", "LicenseRef-YouTubeTitles"})
ALLOWED_SOURCE_LICENSES = PERMISSIVE_LICENSES | SHAREALIKE_LICENSES | SOURCE_AVAILABLE_LICENSES
DATASET_LICENSES = frozenset({"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "ODC-By-1.0", "LicenseRef-YouTubeTitles"}) | COPYLEFT_LICENSES
SHAREALIKE_DATASET_LICENSES = frozenset({"CC-BY-SA-4.0"}) | COPYLEFT_LICENSES

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_CHUNK = 1 << 20


class ManifestError(ValueError):
    pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _required_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{ctx}: missing or invalid '{key}'")
    return value.strip()


def _source_files(base: Path, patterns: Any, src_id: str, seen_paths: dict[Path, str]) -> list[dict[str, Any]]:
    if not isinstance(patterns, list) or not patterns:
        raise ManifestError(f"source '{src_id}': 'files' must be a non-empty list of relative patterns")
    base_resolved = base.resolve()
    matched: list[dict[str, Any]] = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ManifestError(f"source '{src_id}': invalid file pattern {pattern!r}")
        rel = Path(pattern)
        if rel.is_absolute() or ".." in rel.parts:
            raise ManifestError(f"source '{src_id}': pattern escapes the data directory: {pattern!r}")
        hits = sorted(p for p in base.glob(pattern))
        if not hits:
            raise ManifestError(f"source '{src_id}': pattern matched no files: {pattern!r}")
        for hit in hits:
            resolved = hit.resolve()
            if not resolved.is_relative_to(base_resolved):
                raise ManifestError(f"source '{src_id}': file escapes the data directory: {hit}")
            if not resolved.is_file():
                raise ManifestError(f"source '{src_id}': not a regular file: {hit}")
            if resolved in seen_paths:
                raise ManifestError(
                    f"source '{src_id}': file already matched by '{seen_paths[resolved]}': {resolved.relative_to(base_resolved)}"
                )
            seen_paths[resolved] = src_id
            matched.append(
                {
                    "path": resolved.relative_to(base_resolved).as_posix(),
                    "size": resolved.stat().st_size,
                    "sha256": _sha256_file(resolved),
                }
            )
    matched.sort(key=lambda f: f["path"])
    return matched


def validate_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise ManifestError(
            f"manifest not found: {manifest_path} (expected from the corpus-collection agent)"
        )
    raw_bytes = manifest_path.read_bytes()
    try:
        doc = yaml.safe_load(raw_bytes)
    except yaml.YAMLError as exc:
        raise ManifestError(f"invalid yaml in {manifest_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ManifestError("manifest root must be a mapping")

    dataset = doc.get("dataset")
    if not isinstance(dataset, dict):
        raise ManifestError("manifest: missing 'dataset' mapping")
    ds_id = _required_str(dataset, "id", "dataset")
    ds_title = _required_str(dataset, "title", "dataset")
    ds_license = _required_str(dataset, "license", "dataset")
    if ds_license not in DATASET_LICENSES:
        raise ManifestError(f"dataset license {ds_license!r} is not an allowed open-data license")
    homepage = dataset.get("homepage")
    if homepage is not None and (not isinstance(homepage, str) or not homepage.strip()):
        raise ManifestError("dataset: invalid 'homepage'")

    sources = doc.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ManifestError("manifest: 'sources' must be a non-empty list")

    base = manifest_path.parent
    seen_ids: set[str] = set()
    seen_paths: dict[Path, str] = {}
    locked_sources: list[dict[str, Any]] = []

    for index, src in enumerate(sources):
        ctx = f"source[{index}]"
        if not isinstance(src, dict):
            raise ManifestError(f"{ctx}: must be a mapping")
        src_id = _required_str(src, "id", ctx)
        if not _ID_RE.match(src_id):
            raise ManifestError(f"{ctx}: invalid id {src_id!r}")
        if src_id in seen_ids:
            raise ManifestError(f"{ctx}: duplicate source id {src_id!r}")
        seen_ids.add(src_id)
        ctx = f"source '{src_id}'"

        url = _required_str(src, "url", ctx)
        license_id = _required_str(src, "license", ctx)
        license_url = _required_str(src, "license_url", ctx)
        attribution = _required_str(src, "attribution", ctx)
        redistributable = src.get("redistributable")
        if redistributable is not True:
            raise ManifestError(f"{ctx}: 'redistributable' must be true")
        if license_id not in ALLOWED_SOURCE_LICENSES:
            raise ManifestError(f"{ctx}: license {license_id!r} is not in the open allowlist")
        if license_id in SHAREALIKE_LICENSES and ds_license not in SHAREALIKE_DATASET_LICENSES:
            raise ManifestError(
                f"{ctx}: share-alike license {license_id!r} requires a share-alike dataset license"
            )

        files = _source_files(base, src.get("files"), src_id, seen_paths)
        locked_sources.append(
            {
                "id": src_id,
                "url": url,
                "license": license_id,
                "license_url": license_url,
                "redistributable": True,
                "attribution": attribution,
                "files": files,
            }
        )

    dataset_lock = {
        "id": ds_id,
        "title": ds_title,
        "license": ds_license,
    }
    if homepage is not None:
        dataset_lock["homepage"] = homepage.strip()

    return {
        "lock_version": 1,
        "manifest_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "dataset": dataset_lock,
        "sources": locked_sources,
    }


def write_lock(lock: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def summarize_lock(lock: dict[str, Any]) -> dict[str, Any]:
    files = [f for s in lock["sources"] for f in s["files"]]
    return {
        "dataset": lock["dataset"]["id"],
        "license": lock["dataset"]["license"],
        "sources": len(lock["sources"]),
        "files": len(files),
        "bytes": sum(f["size"] for f in files),
    }
