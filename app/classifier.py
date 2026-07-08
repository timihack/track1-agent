"""Deterministic category + complexity classifier for Track 1 tasks.

Two independent jobs:
  1. Categorize the prompt into one of the 8 capability categories from the
     Participant Guide (used for prompt-shaping and as a routing signal).
  2. Score general complexity 0-1 (length, reasoning density, structure) --
     used to escalate a task to a larger model tier regardless of category.

No network or model call is made here; this must stay fast and deterministic
so every task can be classified before spending any Fireworks tokens.
"""

import re
from dataclasses import dataclass, field

from app.schemas import Category, ModelTier

# --- Category detection --------------------------------------------------
# Each category has keyword/phrase cues (substring, case-insensitive) and
# optionally regex cues. Checked in priority order; the first category to
# match "wins" -- order reflects specificity (more distinctive categories
# first) so e.g. a code-debugging prompt isn't mis-caught by a generic
# "explain" factual-knowledge cue.

_SENTIMENT_CUES: tuple[str, ...] = (
    "sentiment",
    "positive or negative",
    "positive, negative, or neutral",
    "classify the tone",
    "is this review",
    "how does the writer feel",
    "label the emotion",
)

_NER_CUES: tuple[str, ...] = (
    "named entit",
    "extract all",
    "identify all people",
    "identify all organizations",
    "identify all organisations",
    "extract entities",
    "list the people, organizations",
    "list all dates",
    "label each entity",
)

_SUMMARIZATION_CUES: tuple[str, ...] = (
    "summariz",
    "summaris",
    "condense",
    "tl;dr",
    "tldr",
    "give a brief summary",
    "one-sentence summary",
    "in one sentence",
    "shorten this",
)

_LOGIC_CUES: tuple[str, ...] = (
    "logic puzzle",
    "constraint",
    "who is telling the truth",
    "who is lying",
    "deduce",
    "which one of them",
    "each of them",
    "exactly one of",
    "if and only if",
    "knights and knaves",
    "seating arrangement",
)

_MATH_CUES: tuple[str, ...] = (
    "calculate",
    "compute",
    "solve",
    "what percentage",
    "what is the total",
    "how many",
    "average",
    "sum of",
    "profit",
    "discount",
    "interest rate",
    "equation",
    "word problem",
)
_MATH_PATTERN = re.compile(r"\d+\s*[%+\-*/^]|\$\d|\b\d+(\.\d+)?\s*(percent|%)\b", re.IGNORECASE)

_CODE_DEBUG_CUES: tuple[str, ...] = (
    "fix this bug",
    "fix the bug",
    "what's wrong with this code",
    "what is wrong with this code",
    "find the bug",
    "debug this",
    "this code fails",
    "this code doesn't work",
    "this code does not work",
    "why does this code",
    "correct this code",
    "identify the error",
)

_CODE_GEN_CUES: tuple[str, ...] = (
    "write a function",
    "write a program",
    "write code",
    "implement a function",
    "implement the following",
    "write an algorithm",
    "create a function",
)

# Reused from the hybrid-router project: regex cues for actual code syntax
# across common languages (used as a supporting signal for both code categories).
_CODE_SYNTAX_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE | re.MULTILINE)
    for p in (
        r"```",
        r"\bdef\s+\w+\s*\(",
        r"\bfunction\s*\w*\s*\(",
        r"\bfunc\s+\w+\s*\(",
        r"\bfn\s+\w+\s*\(",
        r"#include\s*<",
        r"\bpublic\s+(static\s+)?(void|class)\b",
        r"<\?php",
        r"\bSELECT\b[\s\S]*\bFROM\b",
    )
)

_FACTUAL_CUES: tuple[str, ...] = (
    "what is",
    "what are",
    "who is",
    "who was",
    "explain",
    "define",
    "how does",
    "how do",
    "describe",
    "when did",
    "why does",
    "why is",
)

# General reasoning-density cues that push complexity up regardless of category.
_REASONING_KEYWORDS: tuple[str, ...] = (
    "compare",
    "analyze",
    "analyse",
    "evaluate",
    "justify",
    "step by step",
    "multi-step",
    "trade-off",
    "prove",
    "derive",
)

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s|$)")
_QUESTION_RE = re.compile(r"\?")

_LENGTH_SATURATION_CHARS = 500
_STRUCTURE_SATURATION_COUNT = 4


def _has_code_syntax(prompt: str) -> bool:
    return any(pattern.search(prompt) for pattern in _CODE_SYNTAX_PATTERNS)


def _matches_any(lowered: str, cues: tuple[str, ...]) -> bool:
    return any(cue in lowered for cue in cues)


def detect_category(prompt: str) -> Category:
    """Classify `prompt` into one of the 8 capability categories.

    Checked in an order chosen so more distinctive categories are tried
    before generic ones (e.g. code debugging before generic factual cues).
    """
    lowered = prompt.lower()
    has_code = _has_code_syntax(prompt)

    if has_code and _matches_any(lowered, _CODE_DEBUG_CUES):
        return Category.CODE_DEBUGGING
    if _matches_any(lowered, _CODE_GEN_CUES):
        return Category.CODE_GENERATION
    if has_code and any(w in lowered for w in ("bug", "error", "fails", "doesn't work", "incorrect output")):
        return Category.CODE_DEBUGGING
    if _matches_any(lowered, _SENTIMENT_CUES):
        return Category.SENTIMENT_CLASSIFICATION
    if _matches_any(lowered, _NER_CUES):
        return Category.NAMED_ENTITY_RECOGNITION
    if _matches_any(lowered, _SUMMARIZATION_CUES):
        return Category.SUMMARIZATION
    if _matches_any(lowered, _LOGIC_CUES):
        return Category.LOGICAL_REASONING
    if _matches_any(lowered, _MATH_CUES) or _MATH_PATTERN.search(prompt):
        return Category.MATH_REASONING
    if has_code:
        # Code present but no debugging/generation cue matched -- default
        # code-related tasks to generation (write/complete/extend code).
        return Category.CODE_GENERATION
    if _matches_any(lowered, _FACTUAL_CUES):
        return Category.FACTUAL_KNOWLEDGE

    # No category cue matched at all; factual knowledge is the safest default
    # since it covers general "explain/describe" style questions.
    return Category.FACTUAL_KNOWLEDGE


@dataclass(frozen=True)
class ComplexityResult:
    """Complexity score and the signals that produced it."""

    score: float
    signals: dict[str, float] = field(default_factory=dict)


def score_complexity(prompt: str) -> ComplexityResult:
    """Score general complexity in [0, 1] from length, reasoning density, and structure."""
    length_score = min(1.0, len(prompt) / _LENGTH_SATURATION_CHARS)

    lowered = prompt.lower()
    reasoning_hits = sum(1 for kw in _REASONING_KEYWORDS if kw in lowered)
    reasoning_score = min(1.0, reasoning_hits / 2)

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(prompt) if s.strip()]
    questions = len(_QUESTION_RE.findall(prompt))
    structural_units = max(len(sentences), questions)
    structure_score = min(1.0, max(0, structural_units - 1) / _STRUCTURE_SATURATION_COUNT)

    score = round(min(1.0, 0.4 * length_score + 0.4 * reasoning_score + 0.2 * structure_score), 4)
    return ComplexityResult(
        score=score, signals={"length": length_score, "reasoning": reasoning_score, "structure": structure_score}
    )


# Baseline model tier per category, before any complexity-based escalation.
# Categories that are typically pattern-matching/lookup tasks default to the
# cheapest tier; categories that need multi-step reasoning default higher.
_BASELINE_TIER: dict[Category, ModelTier] = {
    Category.FACTUAL_KNOWLEDGE: ModelTier.SMALL,
    Category.SENTIMENT_CLASSIFICATION: ModelTier.SMALL,
    Category.NAMED_ENTITY_RECOGNITION: ModelTier.SMALL,
    Category.SUMMARIZATION: ModelTier.SMALL,
    Category.MATH_REASONING: ModelTier.MEDIUM,
    Category.CODE_DEBUGGING: ModelTier.MEDIUM,
    Category.CODE_GENERATION: ModelTier.MEDIUM,
    Category.LOGICAL_REASONING: ModelTier.LARGE,
}

_TIER_ORDER: tuple[ModelTier, ...] = (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)


@dataclass(frozen=True)
class ClassificationResult:
    """Full classification outcome for one task."""

    category: Category
    complexity: ComplexityResult
    tier: ModelTier
    reason: str


def classify_task(prompt: str, escalation_threshold: float = 0.6) -> ClassificationResult:
    """Classify `prompt` into a category and pick a model tier.

    The tier starts at the category's baseline and is escalated by one level
    if complexity is high (>= `escalation_threshold`) -- complexity never
    downgrades a tier below the category baseline, since under-provisioning
    accuracy-sensitive categories is a worse trade than a few extra tokens.
    """
    category = detect_category(prompt)
    complexity = score_complexity(prompt)
    baseline = _BASELINE_TIER[category]

    tier = baseline
    escalated = False
    if complexity.score >= escalation_threshold:
        idx = min(_TIER_ORDER.index(baseline) + 1, len(_TIER_ORDER) - 1)
        tier = _TIER_ORDER[idx]
        escalated = tier != baseline

    reason = (
        f"category={category.value} complexity={complexity.score:.2f} "
        f"baseline_tier={baseline.value}"
        + (f" -> escalated to {tier.value}" if escalated else f" -> tier={tier.value}")
    )
    return ClassificationResult(category=category, complexity=complexity, tier=tier, reason=reason)