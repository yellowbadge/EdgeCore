"""Dataset snapshot manifest: hashing and the immutable bundle record.

Blueprint §02: "Pin each input by SHA-256, source, coverage and usage
rights." A manifest is the thing `dataset_snapshot.manifest_sha256` and
`dataset_asset.sha256` point at — it is what makes a snapshot reproducible
and what an export's license guard inspects before writing anything out.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    """Hash a file's bytes. Used for both dataset_asset.sha256 and artifact.sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class DatasetAssetRecord:
    dataset_kind: str  # bars | actions | universe_membership | holdings_seed
    relative_path: str
    sha256: str
    row_count: int


@dataclass(frozen=True, slots=True)
class SnapshotManifest:
    source: str
    license_ref: str
    allow_export: bool
    valid_from: str
    valid_to: str
    cutoff_policy: str
    schema_version: str
    assets: list[DatasetAssetRecord] = field(default_factory=list)

    def to_json(self) -> str:
        """Canonical (sorted-key) JSON — the bytes that manifest_sha256 hashes."""
        payload = {
            "source": self.source,
            "license_ref": self.license_ref,
            "allow_export": self.allow_export,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "cutoff_policy": self.cutoff_policy,
            "schema_version": self.schema_version,
            "assets": sorted(
                (
                    {
                        "dataset_kind": a.dataset_kind,
                        "relative_path": a.relative_path,
                        "sha256": a.sha256,
                        "row_count": a.row_count,
                    }
                    for a in self.assets
                ),
                key=lambda a: (a["dataset_kind"], a["relative_path"]),
            ),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def manifest_sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def build_manifest(
    assets_root: Path,
    asset_paths: dict[str, Path],
    *,
    source: str,
    license_ref: str,
    allow_export: bool,
    valid_from: str,
    valid_to: str,
    cutoff_policy: str,
    schema_version: str,
    row_counts: dict[str, int],
) -> SnapshotManifest:
    """Build a manifest from on-disk assets, hashing each file.

    `asset_paths` maps dataset_kind -> absolute path (must be under assets_root).
    Paths are stored relative to assets_root so manifests are portable.
    """
    assets = []
    for dataset_kind, path in asset_paths.items():
        relative = path.resolve().relative_to(assets_root.resolve())
        assets.append(
            DatasetAssetRecord(
                dataset_kind=dataset_kind,
                relative_path=str(relative),
                sha256=sha256_file(path),
                row_count=row_counts[dataset_kind],
            )
        )
    return SnapshotManifest(
        source=source,
        license_ref=license_ref,
        allow_export=allow_export,
        valid_from=valid_from,
        valid_to=valid_to,
        cutoff_policy=cutoff_policy,
        schema_version=schema_version,
        assets=assets,
    )
