"""Tests for app/prompt_shaping.py."""

import pytest

from app.prompt_shaping import CATEGORY_INSTRUCTIONS, CATEGORY_MAX_TOKENS, max_tokens_for, shape_prompt
from app.schemas import Category


def test_every_category_has_a_max_tokens_budget() -> None:
    for category in Category:
        assert category in CATEGORY_MAX_TOKENS
        assert CATEGORY_MAX_TOKENS[category] > 0


def test_every_category_has_an_instruction() -> None:
    for category in Category:
        assert category in CATEGORY_INSTRUCTIONS
        assert len(CATEGORY_INSTRUCTIONS[category]) > 0


def test_shape_prompt_preserves_original_prompt_and_adds_instruction() -> None:
    shaped = shape_prompt(Category.FACTUAL_KNOWLEDGE, "What is the capital of France?")
    assert "What is the capital of France?" in shaped
    assert shaped != "What is the capital of France?"
    assert CATEGORY_INSTRUCTIONS[Category.FACTUAL_KNOWLEDGE] in shaped


def test_max_tokens_for_matches_configured_budget() -> None:
    assert max_tokens_for(Category.SENTIMENT_CLASSIFICATION) == CATEGORY_MAX_TOKENS[Category.SENTIMENT_CLASSIFICATION]


@pytest.mark.parametrize(
    "category,other_category",
    [
        (Category.SENTIMENT_CLASSIFICATION, Category.CODE_GENERATION),
        (Category.NAMED_ENTITY_RECOGNITION, Category.CODE_DEBUGGING),
    ],
)
def test_short_answer_categories_get_tighter_budgets_than_code_categories(category, other_category) -> None:
    assert max_tokens_for(category) < max_tokens_for(other_category)


def test_instructions_are_short_since_they_cost_input_tokens_on_every_call() -> None:
    for instruction in CATEGORY_INSTRUCTIONS.values():
        # Rough word-count ceiling -- these are appended to every single
        # call, so keeping them terse matters for the token-count leaderboard.
        assert len(instruction.split()) <= 14