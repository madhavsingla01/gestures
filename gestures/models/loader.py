"""Safe resolution of bundled, local, and explicitly requested remote model assets."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from gestures.core.exceptions import ModelLoadError


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """A model known to be bundled with the package."""

    name: str
    filename: str


class ModelLoader:
    """Resolve a model by name from a bundle, a local path, or an explicit URL.

    Remote downloads are opt-in: callers must provide both a cache directory
    and a SHA-256 checksum. This prevents unverified downloads and avoids
    silently writing model files into a user's machine.
    """

    def __init__(self, asset_dir: str | Path, assets: tuple[ModelAsset, ...] = ()) -> None:
        self.asset_dir = Path(asset_dir)
        self._assets = {asset.name.lower(): asset for asset in assets}

    def register(self, name: str, filename: str, *, overwrite: bool = False) -> None:
        """Register an additional bundled asset relative to ``asset_dir``."""
        key = name.strip().lower()
        if not key:
            raise ValueError("Model names cannot be empty.")
        if key in self._assets and not overwrite:
            raise ValueError(f"A model named '{key}' is already registered.")
        self._assets[key] = ModelAsset(key, filename)

    def resolve(
        self,
        name: str,
        *,
        model_path: str | Path | None = None,
        url: str | None = None,
        sha256: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> Path:
        """Return a verified local asset path.

        ``model_path`` has highest priority. For a remote model, both
        ``sha256`` and ``cache_dir`` are required; no download occurs unless a
        URL is supplied explicitly.
        """
        if model_path is not None:
            return self._validate_local_path(Path(model_path))
        if url is not None:
            if not sha256 or cache_dir is None:
                raise ValueError("Remote models require both sha256 and cache_dir.")
            return self._download(name, url, sha256, Path(cache_dir))

        key = name.strip().lower()
        asset = self._assets.get(key)
        if asset is None:
            known = ", ".join(sorted(self._assets)) or "none"
            raise ModelLoadError(model_path=name, reason=f"No bundled model is registered. Available: {known}")
        return self._validate_local_path(self.asset_dir / asset.filename)

    def path_for_filename(self, filename: str) -> Path:
        """Compatibility helper for resolving a direct bundled filename."""
        return self._validate_local_path(self.asset_dir / filename)

    @staticmethod
    def _validate_local_path(path: Path) -> Path:
        path = path.expanduser().resolve()
        if not path.is_file():
            raise ModelLoadError(model_path=str(path), reason="File not found")
        return path

    def _download(self, name: str, url: str, sha256: str, cache_dir: Path) -> Path:
        parsed = urlparse(url)
        if parsed.scheme not in {"https", "http"}:
            raise ValueError("Remote model URLs must use http or https.")
        if len(sha256) != 64 or any(char not in "0123456789abcdefABCDEF" for char in sha256):
            raise ValueError("sha256 must be a 64-character hexadecimal digest.")

        filename = Path(parsed.path).name or f"{name}.task"
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / filename
        expected_hash = sha256.lower()

        if target.is_file() and self._sha256(target) == expected_hash:
            return target

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, dir=cache_dir, suffix=".download") as temp_file:
                temp_path = Path(temp_file.name)
                with urlopen(url, timeout=30) as response:
                    shutil.copyfileobj(response, temp_file)

            actual_hash = self._sha256(temp_path)
            if actual_hash != expected_hash:
                raise ModelLoadError(model_path=url, reason="SHA-256 verification failed")
            os.replace(temp_path, target)
            return target
        except ModelLoadError:
            raise
        except Exception as error:
            raise ModelLoadError(model_path=url, reason=f"Download failed: {error}") from error
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


__all__ = ["ModelAsset", "ModelLoader"]
