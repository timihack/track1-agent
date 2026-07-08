"""Small shared utilities with no dependencies on the rest of the app."""

import hashlib


def hash_text(text: str) -> str:
    """One-way, deterministic hash of `text`, normalized for exact-match caching."""
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()[:16]