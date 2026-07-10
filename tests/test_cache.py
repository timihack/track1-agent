"""Tests for the single-run exact-prompt cache."""

from app.cache import CacheEntry, RunScopedCache


def test_miss_returns_none() -> None:
    cache = RunScopedCache()
    assert cache.get("never seen") is None


def test_hit_returns_stored_entry() -> None:
    cache = RunScopedCache()
    cache.set("hello", CacheEntry(text="world", input_tokens=1, output_tokens=1))
    entry = cache.get("hello")
    assert entry is not None
    assert entry.text == "world"


def test_key_is_case_and_whitespace_insensitive() -> None:
    cache = RunScopedCache()
    cache.set("  Hello There  ", CacheEntry(text="world", input_tokens=1, output_tokens=1))
    assert cache.get("hello there") is not None


def test_len_reflects_entry_count() -> None:
    cache = RunScopedCache()
    assert len(cache) == 0
    cache.set("a", CacheEntry(text="x", input_tokens=1, output_tokens=1))
    assert len(cache) == 1