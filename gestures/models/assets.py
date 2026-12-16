"""Managed model manifests, local cache confinement, integrity checks, pinning & rollback."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from gestures.core.exceptions import ModelLoadError
from gestures.models.loader import ModelLoader


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Versioned metadata and provenance record for a managed model asset."""

    model_id: str
    version: str
    task: str
    format: str
    backend: str
    sha256: str
    license: str = "UNSPECIFIED"
    source: str = "local"
    input_schema: Mapping[str, Any] = field(default_factory=dict)
    output_schema: Mapping[str, Any] = field(default_factory=dict)
    filename: str = ""

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("ModelManifest.model_id cannot be empty.")
        if not self.version or not self.version.strip():
            raise ValueError("ModelManifest.version cannot be empty.")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in self.sha256):
            raise ValueError("ModelManifest.sha256 must be a 64-character hex digest.")
        if "/" in self.filename or "\\" in self.filename or ".." in self.filename:
            raise ValueError("ModelManifest.filename must be a safe single filename inside the cache.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "task": self.task,
            "format": self.format,
            "backend": self.backend,
            "sha256": self.sha256.lower(),
            "license": self.license,
            "source": self.source,
            "input_schema": dict(self.input_schema),
            "output_schema": dict(self.output_schema),
            "filename": self.filename,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelManifest:
        return cls(
            model_id=str(data["model_id"]),
            version=str(data["version"]),
            task=str(data["task"]),
            format=str(data["format"]),
            backend=str(data["backend"]),
            sha256=str(data["sha256"]),
            license=str(data.get("license", "UNSPECIFIED")),
            source=str(data.get("source", "local")),
            input_schema=dict(data.get("input_schema") or {}),
            output_schema=dict(data.get("output_schema") or {}),
            filename=str(data.get("filename", "")),
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class ModelAssetManager:
    """Safe managed cache for versioned model manifests with pinning & rollback."""

    def __init__(self, cache_dir: str | Path, *, offline: bool = True) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = bool(offline)
        self._versions: dict[str, dict[str, tuple[ModelManifest, Path | None, str | None]]] = {}
        self._pinned: dict[str, str] = {}
        self._history: dict[str, list[str]] = {}
        self._loader = ModelLoader(self.cache_dir)

    def _confine_path(self, candidate: str | Path) -> Path:
        resolved = Path(candidate).expanduser().resolve()
        try:
            resolved.relative_to(self.cache_dir)
        except ValueError as exc:
            raise ValueError(
                f"Unsafe path {str(candidate)!r}: escapes managed cache directory {str(self.cache_dir)!r}."
            ) from exc
        return resolved

    def register(
        self,
        manifest: ModelManifest,
        *,
        local_path: str | Path | None = None,
        url: str | None = None,
        pin: bool = False,
    ) -> None:
        """Register one versioned model entry with local artifact or explicit remote URL."""
        versions = self._versions.setdefault(manifest.model_id, {})
        resolved_local: Path | None = Path(local_path).expanduser().resolve() if local_path is not None else None
        versions[manifest.version] = (manifest, resolved_local, url)
        if pin or manifest.model_id not in self._pinned:
            self._set_pin(manifest.model_id, manifest.version)

    def _set_pin(self, model_id: str, version: str) -> None:
        prev = self._pinned.get(model_id)
        if prev is not None and prev != version:
            self._history.setdefault(model_id, []).append(prev)
        self._pinned[model_id] = version

    def pin_version(self, model_id: str, version: str) -> None:
        """Pin ``model_id`` to ``version``, recording the prior version for rollback."""
        if model_id not in self._versions or version not in self._versions[model_id]:
            raise KeyError(f"Model {model_id!r} version {version!r} is not registered.")
        self._set_pin(model_id, version)

    def rollback(self, model_id: str) -> str:
        """Restore the previously pinned compatible version for ``model_id``."""
        hist = self._history.get(model_id)
        if not hist:
            raise ValueError(f"No prior version available to roll back for {model_id!r}.")
        target = hist.pop()
        self._pinned[model_id] = target
        return target

    def inspect_model(self, model_id: str, version: str | None = None) -> dict[str, Any]:
        """Inspect manifest, provenance, license & pinned version before loading."""
        ver = version or self._pinned.get(model_id)
        if not ver or model_id not in self._versions or ver not in self._versions[model_id]:
            raise KeyError(f"Unknown model {model_id!r} (version={version!r}).")
        manifest, local_path, url = self._versions[model_id][ver]
        info = manifest.to_dict()
        info["pinned_version"] = self._pinned.get(model_id)
        info["cached_path"] = str(local_path) if local_path and local_path.is_file() else None
        info["remote_url"] = url
        info["size_bytes"] = local_path.stat().st_size if local_path and local_path.is_file() else None
        return info

    def resolve_verified(
        self,
        model_id: str,
        *,
        version: str | None = None,
        task: str | None = None,
        backend: str | None = None,
        allow_download: bool = False,
    ) -> Path:
        """Validate compatibility and SHA-256 checksum before returning loadable file path."""
        ver = version or self._pinned.get(model_id)
        if not ver or model_id not in self._versions or ver not in self._versions[model_id]:
            raise ModelLoadError(model_id, reason=f"Model {model_id!r} (version={ver!r}) is not registered.")
        manifest, local_path, url = self._versions[model_id][ver]

        if task is not None and manifest.task.lower() != task.strip().lower():
            raise ModelLoadError(
                model_id,
                reason=f"Task mismatch: manifest expects {manifest.task!r}, got {task!r}.",
            )
        if backend is not None and manifest.backend.lower() != backend.strip().lower():
            raise ModelLoadError(
                model_id,
                reason=f"Backend mismatch: manifest requires {manifest.backend!r}, got {backend!r}.",
            )

        if local_path is not None:
            if not local_path.is_file():
                raise ModelLoadError(str(local_path), reason="Registered local model file not found.")
            actual = _sha256_file(local_path)
            if actual.lower() != manifest.sha256.lower():
                raise ModelLoadError(str(local_path), reason="SHA-256 checksum mismatch.")
            return local_path

        cache_name = manifest.filename or f"{model_id}_{ver}.{manifest.format.lstrip('.')}"
        cached = self._confine_path(self.cache_dir / cache_name)
        if cached.is_file():
            if _sha256_file(cached).lower() != manifest.sha256.lower():
                raise ModelLoadError(str(cached), reason="Cached artifact failed SHA-256 verification.")
            return cached

        if self.offline or not allow_download or url is None:
            raise ModelLoadError(
                model_id,
                reason="Model not present in local cache and downloads are disabled or offline.",
            )
        downloaded = self._loader.resolve(model_id, url=url, sha256=manifest.sha256, cache_dir=self.cache_dir)
        return self._confine_path(downloaded)

    def cleanup_cache(self, *, keep_pinned: bool = True) -> list[Path]:
        """Remove cached files strictly inside ``cache_dir``, preserving pinned versions if requested."""
        keep: set[Path] = set()
        if keep_pinned:
            for mid, ver in self._pinned.items():
                entry = self._versions.get(mid, {}).get(ver)
                if entry is not None:
                    _, local_p, _ = entry
                    if local_p is not None:
                        keep.add(local_p.resolve())
        removed: list[Path] = []
        for item in sorted(self.cache_dir.iterdir()):
            resolved = self._confine_path(item)
            if resolved.is_file() and resolved not in keep:
                resolved.unlink()
                removed.append(resolved)
        return removed

    def save_index(self) -> Path:
        """Persist manifest registry JSON strictly inside ``cache_dir``."""
        index_path = self._confine_path(self.cache_dir / "manifests.json")
        payload = {
            "pinned": dict(self._pinned),
            "models": {
                mid: {ver: entry[0].to_dict() for ver, entry in vers.items()}
                for mid, vers in self._versions.items()
            },
        }
        index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return index_path


__all__ = [
    "ModelAssetManager",
    "ModelManifest",
]
