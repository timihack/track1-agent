"""Maps abstract `ModelTier` (SMALL/MEDIUM/LARGE) to a concrete Fireworks
model id from `ALLOWED_MODELS`.

Exact model ids are only published on launch day, so this can't hardcode
which model is "the small one". Instead it infers relative size from the
`<N>b` parameter-count convention common in open model names (e.g.
`gemma3-2b-it` -> 2, `llama-3.1-70b-instruct` -> 70) and ranks accordingly.
If sizes can't be inferred for at least two distinct models, it falls back to
treating `ALLOWED_MODELS`'s given order as the ascending cost/capability
order (a reasonable convention, and the only signal available in that case).
"""

import re
from dataclasses import dataclass

from app.schemas import ModelTier

_SIZE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)b\b", re.IGNORECASE)
# Mixture-of-Experts models often encode active-parameter count as an "aNb"
# suffix (e.g. "gemma-4-26b-a4b-it" = 26B total, 4B active). Active params is
# a far better proxy for real inference cost/speed than the total count, so
# it takes priority when present.
_ACTIVE_PARAM_PATTERN = re.compile(r"[-_]a(\d+(?:\.\d+)?)b\b", re.IGNORECASE)

_TIER_ORDER: tuple[ModelTier, ...] = (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)


def _parse_size(model_id: str) -> float | None:
    """Best-effort parameter-count guess (in billions) from a model id string."""
    active_match = _ACTIVE_PARAM_PATTERN.search(model_id)
    if active_match:
        return float(active_match.group(1))

    matches = _SIZE_PATTERN.findall(model_id)
    if not matches:
        return None
    # If multiple size-like tokens appear and none is an explicit active-param
    # marker (e.g. a MoE id like "8x7b"), take the max found as a conservative
    # (larger) estimate.
    return max(float(m) for m in matches)


@dataclass(frozen=True)
class ModelCatalog:
    """Ranks a set of Fireworks model ids and resolves tiers to concrete ids."""

    ranked_models: tuple[str, ...]  # ascending by inferred size/cost
    inferred_sizes: dict[str, float | None]

    def resolve(self, tier: ModelTier) -> str:
        """Return the concrete model id for `tier`."""
        n = len(self.ranked_models)
        if n == 0:
            raise ValueError("no models available in catalog")

        if tier == ModelTier.SMALL:
            index = 0
        elif tier == ModelTier.LARGE:
            index = n - 1
        else:
            index = n // 2

        return self.ranked_models[index]

    @property
    def size_inference_used(self) -> bool:
        """True if ranking came from parsed parameter sizes, not list order."""
        known = [s for s in self.inferred_sizes.values() if s is not None]
        return len(set(known)) >= 2


def build_catalog(model_ids: list[str]) -> ModelCatalog:
    """Build a `ModelCatalog` from the raw `ALLOWED_MODELS` list.

    Args:
        model_ids: Model ids in the order given by `ALLOWED_MODELS` (order
            preserved as-is for the no-size-signal fallback).

    Returns:
        A `ModelCatalog` with models ranked ascending by inferred size, or by
        original list order if fewer than two distinct sizes could be inferred.
    """
    if not model_ids:
        raise ValueError("model_ids must not be empty")

    sizes = {model_id: _parse_size(model_id) for model_id in model_ids}
    known_sizes = {size for size in sizes.values() if size is not None}

    if len(known_sizes) >= 2:
        # Known sizes sort by value; unknown sizes (if any) are placed using
        # the median known size so they land in the middle of the ranking
        # rather than being arbitrarily first or last.
        median_known = sorted(known_sizes)[len(known_sizes) // 2]
        ranked = tuple(sorted(model_ids, key=lambda m: sizes[m] if sizes[m] is not None else median_known))
    else:
        # Not enough signal to differentiate by size; trust ALLOWED_MODELS's
        # given order as the ascending cost/capability convention.
        ranked = tuple(model_ids)

    return ModelCatalog(ranked_models=ranked, inferred_sizes=sizes)