"""In-memory, single-run exact-prompt cache.

Scoped to one process execution only: the cache is created fresh at startup
and discarded when the container exits, so it can never cause cross-run
answer memorization -- it only avoids re-billing Fireworks tokens if the
*same* batch happens to contain an exact-duplicate prompt.
"""

from dataclasses import dataclass

from app.utils import hash_text


@dataclass(frozen=True)
class CacheEntry:
    """A cached response for one exact prompt."""

    text: str
    input_tokens: int
    output_tokens: int


class RunScopedCache:
    """Plain dict-backed cache; no eviction needed since one run processes a
    bounded, harness-provided task list."""

    def __init__(self) -> None:
        self._store: dict[str, CacheEntry] = {}

    def get(self, prompt: str) -> CacheEntry | None:
        return self._store.get(hash_text(prompt))

    def set(self, prompt: str, entry: CacheEntry) -> None:
        self._store[hash_text(prompt)] = entry

    def __len__(self) -> int:
        return len(self._store)