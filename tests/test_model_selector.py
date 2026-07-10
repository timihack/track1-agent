"""Unit tests for build_catalog() and ModelCatalog.resolve()."""

import pytest

from app.model_selector import build_catalog
from app.schemas import ModelTier


def test_ranks_by_inferred_parameter_size() -> None:
    catalog = build_catalog(
        [
            "accounts/fireworks/models/llama-70b-instruct",
            "accounts/fireworks/models/gemma3-2b-it",
            "accounts/fireworks/models/gemma3-27b-it",
        ]
    )
    assert catalog.ranked_models == (
        "accounts/fireworks/models/gemma3-2b-it",
        "accounts/fireworks/models/gemma3-27b-it",
        "accounts/fireworks/models/llama-70b-instruct",
    )
    assert catalog.size_inference_used is True


def test_resolve_small_medium_large_with_three_models() -> None:
    catalog = build_catalog(["model-2b", "model-27b", "model-70b"])
    assert catalog.resolve(ModelTier.SMALL) == "model-2b"
    assert catalog.resolve(ModelTier.MEDIUM) == "model-27b"
    assert catalog.resolve(ModelTier.LARGE) == "model-70b"


def test_single_model_resolves_all_tiers_to_it() -> None:
    catalog = build_catalog(["only-model-available"])
    assert catalog.resolve(ModelTier.SMALL) == "only-model-available"
    assert catalog.resolve(ModelTier.MEDIUM) == "only-model-available"
    assert catalog.resolve(ModelTier.LARGE) == "only-model-available"


def test_two_models_medium_leans_toward_larger() -> None:
    catalog = build_catalog(["model-2b", "model-70b"])
    assert catalog.resolve(ModelTier.SMALL) == "model-2b"
    assert catalog.resolve(ModelTier.MEDIUM) == "model-70b"
    assert catalog.resolve(ModelTier.LARGE) == "model-70b"


def test_falls_back_to_list_order_when_sizes_cant_be_inferred() -> None:
    catalog = build_catalog(["firefunction-v2", "some-other-model", "yet-another-model"])
    assert catalog.size_inference_used is False
    assert catalog.ranked_models == ("firefunction-v2", "some-other-model", "yet-another-model")


def test_build_catalog_raises_on_empty_list() -> None:
    with pytest.raises(ValueError):
        build_catalog([])


def test_moe_style_id_parses_reasonably() -> None:
    catalog = build_catalog(["mixtral-8x7b-instruct", "gemma3-2b-it"])
    # 7 should be parsed from "8x7b", making mixtral the larger of the two.
    assert catalog.ranked_models == ("gemma3-2b-it", "mixtral-8x7b-instruct")