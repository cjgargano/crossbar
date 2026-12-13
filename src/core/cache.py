"""On-disk cache for Yahoo API responses.

Stores parsed yfpy results under ``data/cache/`` so repeated runs during development
don't hit Yahoo's (undocumented) rate limits. Entries expire after a TTL; pass
``ttl=None`` for data that never changes (e.g. completed weeks, past seasons).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

_MISSING = object()


class ResponseCache:
    """A simple pickle-backed key/value cache with per-entry expiry.

    Pickle is used because yfpy returns rich model objects rather than plain JSON.
    Only load cache files this project wrote itself; never drop third-party files
    into the cache directory.
    """

    def __init__(self, cache_dir: Path, default_ttl: float | None = 3600.0) -> None:
        """
        Args:
            cache_dir: Directory where cache files are stored (created if missing).
            default_ttl: Seconds before an entry is considered stale; ``None`` means never.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl

    @staticmethod
    def make_key(namespace: str, *args: Any, **kwargs: Any) -> str:
        """Build a stable, filesystem-safe key from a method name and its arguments."""
        payload = json.dumps([namespace, args, kwargs], sort_keys=True, default=str)
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
        return f"{namespace}__{digest}"

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.pkl"

    def get(self, key: str, ttl: float | None | object = _MISSING) -> Any:
        """Return the cached value, or ``_MISSING`` if absent or expired."""
        path = self._path(key)
        if not path.is_file():
            return _MISSING
        effective_ttl = self.default_ttl if ttl is _MISSING else ttl
        if effective_ttl is not None and time.time() - path.stat().st_mtime > effective_ttl:
            return _MISSING
        try:
            with path.open("rb") as fh:
                return pickle.load(fh)
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError):
            # Corrupt or written by an incompatible yfpy version: treat as a miss.
            path.unlink(missing_ok=True)
            return _MISSING

    def set(self, key: str, value: Any) -> None:
        """Write a value to the cache atomically."""
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(value, fh)
        tmp.replace(path)

    def clear(self, namespace: str | None = None) -> int:
        """Delete cached entries (all, or only those for one namespace). Returns count removed."""
        pattern = f"{namespace}__*.pkl" if namespace else "*.pkl"
        removed = 0
        for path in self.cache_dir.glob(pattern):
            path.unlink(missing_ok=True)
            removed += 1
        return removed

    @staticmethod
    def is_miss(value: Any) -> bool:
        """True if ``value`` is the sentinel returned by :meth:`get` on a miss."""
        return value is _MISSING
