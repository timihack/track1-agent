"""Deterministic category + complexity classifier for Track 1 tasks.

Two independent jobs:
  1. Categorize the prompt into one of the 8 capability categories from the
     Participant Guide (used for prompt-shaping and as a routing signal).
  2. Score general complexity 0-1 (length, reasoning density, structure) --
     used to escalate a task to a larger model tier regardless of category.

No network or model call is made here; this must stay fast and deterministic
so every task can be classified before spending any Fireworks tokens.

Cue lists are intentionally broad: the evaluation set uses "unseen prompt
variants", so coverage of many realistic phrasings matters more than a
minimal set of textbook-perfect keywords.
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
    "positive, negative",
    "positive, negative, or neutral",
    "favorable or unfavorable",
    "classify the tone",
    "classify the emotion",
    "emotional tone",
    "is this review",
    "is the review",
    "is this feedback",
    "classify this feedback",
    "how does the writer feel",
    "how does the reviewer feel",
    "how does the author feel",
    "how does the customer feel",
    "label the emotion",
    "rate the sentiment",
    "determine the sentiment",
    "what is the sentiment",
    "what's the sentiment",
    "opinion expressed",
    "attitude expressed",
    "does the author like",
    "does the customer like",
    "does the reviewer like",
    "mood of the text",
    "emotional reaction",
    "happy or unhappy",
    "satisfied or dissatisfied",
    "praise or criticism",
    "is the customer complaining",
    "label this text as positive",
    "label this text as negative",
    "tone of this text",
    "tone of this review",
)

_NER_CUES: tuple[str, ...] = (
    "named entit",
    "extract all",
    "identify all people",
    "identify all persons",
    "identify all organizations",
    "identify all organisations",
    "identify all locations",
    "identify all dates",
    "identify all names",
    "identify all companies",
    "extract entities",
    "extract all names",
    "extract all locations",
    "extract all dates",
    "extract all organizations",
    "extract all organisations",
    "extract person names",
    "extract company names",
    "extract key entities",
    "find all people mentioned",
    "find all organizations mentioned",
    "find all locations mentioned",
    "list the people, organizations",
    "list all dates",
    "list all people",
    "list all organizations",
    "list all locations",
    "list all named entities",
    "label each entity",
    "tag the entities",
    "highlight the entities",
    "categorize the entities",
    "entity extraction",
    "identify proper nouns",
    "which people, places, or organizations",
    "who and what is mentioned",
    "extract people, places",
)

_SUMMARIZATION_CUES: tuple[str, ...] = (
    "summariz",
    "summaris",
    "condense",
    "tl;dr",
    "tldr",
    "sum up",
    "recap",
    "distill",
    "boil down",
    "abridge",
    "give a brief summary",
    "provide a summary",
    "write a summary",
    "give a short summary",
    "brief overview of",
    "key points of",
    "main points of",
    "one-sentence summary",
    "in one sentence",
    "in a few words",
    "in one paragraph",
    "in two sentences",
    "shorten this",
    "shorten the following",
    "reduce this to",
    "make this shorter",
    "briefly describe the following text",
    "capture the main idea",
    "extract the key takeaways",
    "highlight the main points",
    "compress this text",
    "give the gist",
    "the gist of",
)

_LOGIC_CUES: tuple[str, ...] = (
    "logic puzzle",
    "constraint",
    "riddle",
    "brain teaser",
    "deductive reasoning",
    "logical deduction",
    "who is telling the truth",
    "who is lying",
    "who is the liar",
    "who always lies",
    "who always tells the truth",
    "truth-teller",
    "one of them is lying",
    "only one statement is true",
    "only one statement is false",
    "which statement is true",
    "which statement is false",
    "statement is true",
    "statements is true",
    "statements are true",
    "which one is true",
    "which one is correct",
    "must be true",
    "must be false",
    "cannot both be true",
    "given the following clues",
    "given the following statements",
    "given these constraints",
    "solve the puzzle",
    "figure out who",
    "determine who",
    "arrange the following",
    "sequence puzzle",
    "matching puzzle",
    "grid puzzle",
    "who owns the",
    "who lives in",
    "each person has a different",
    "no two can be the same",
    "at most one of",
    "at least one of",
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
    "solve for",
    "solve the equation",
    "what percentage",
    "what is the total",
    "what fraction",
    "percent of",
    "percentage of",
    "total cost",
    "total number",
    "how many",
    "how much is",
    "how much does",
    "how much would",
    "how much will",
    "average",
    "sum of",
    "product of",
    "quotient of",
    "difference of",
    "ratio of",
    "proportion of",
    "profit",
    "discount",
    "interest rate",
    "compound interest",
    "simple interest",
    "equation",
    "word problem",
    "find the value of",
    "find x",
    "simplify the expression",
    "evaluate the expression",
    "area of",
    "the area",
    "its area",
    "perimeter of",
    "the perimeter",
    "its perimeter",
    "volume of",
    "the volume",
    "its volume",
    "square root of",
    "distance traveled",
    "time taken",
    "rate of",
    "how old",
    "years old",
    "growth rate",
    "dollars",
    "cents",
    "plus",
    "minus",
    "times",
    "multiplied by",
    "divided by",
    "add ",
    "subtract",
    "multiply",
    "divide",
    "twice",
    "double",
    "triple",
    "half of",
    "quarter of",
)
_MATH_PATTERN = re.compile(
    r"\d+\s*[%+\-*/^]|[\$\u20ac\u00a3\u00a5]\d|\b\d+(\.\d+)?\s*(percent|%)\b", re.IGNORECASE
)

_CODE_DEBUG_CUES: tuple[str, ...] = (
    "fix this bug",
    "fix the bug",
    "fix this function",
    "fix the following code",
    "what's wrong with this code",
    "what is wrong with this code",
    "find the bug",
    "spot the bug",
    "locate the bug",
    "debug this",
    "diagnose the issue",
    "troubleshoot this code",
    "this code fails",
    "this code doesn't work",
    "this code does not work",
    "this function returns the wrong",
    "this returns an incorrect",
    "why does this code",
    "why is this failing",
    "why isn't this working",
    "why doesn't this work",
    "correct this code",
    "correct the following code",
    "repair this code",
    "patch this code",
    "resolve the bug",
    "identify the error",
    "the following code has an issue",
    "the following code has a bug",
    "there is a bug",
    "there's a bug",
)
_CODE_DEBUG_FALLBACK_WORDS: tuple[str, ...] = (
    "bug",
    "error",
    "fails",
    "doesn't work",
    "does not work",
    "incorrect output",
    "wrong output",
    "unexpected result",
    "unexpected output",
    "exception",
    "traceback",
    "crash",
    "broken",
    "not working",
    "doesn't return",
    "incorrect result",
    "throws an error",
    "raises an error",
)

_CODE_GEN_CUES: tuple[str, ...] = (
    "write a function",
    "write a program",
    "write code",
    "write a script",
    "write a class",
    "write a method",
    "write an algorithm",
    "write a recursive function",
    "write an iterative function",
    "write a regex",
    "write a sql query",
    "write the code for",
    "write a piece of code",
    "implement a function",
    "implement a class",
    "implement a method",
    "implement an algorithm",
    "implement the following",
    "create a function",
    "create a program",
    "create a script",
    "create a class",
    "create an api endpoint",
    "build a function",
    "build a program",
    "develop a function",
    "code a function",
    "code a solution",
    "generate a function",
    "generate code",
    "design a function",
    "design an algorithm",
    "define a function that",
    "add a method that",
)

# Multi-language code-syntax detection, ported from the hybrid-router project's
# classifier (32 patterns covering Python, JS/TS, Go, Rust, C/C++, Java, C#,
# PHP, SQL, HTML/CSS, shell) -- an earlier version of this file only ported a
# 9-pattern subset, which missed plain variable declarations and other
# code that doesn't happen to include a function/class definition.
_CODE_SYNTAX_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE | re.MULTILINE)
    for p in (
        r"```",
        r"\bdef\s+\w+\s*\(",
        r"\bfrom\s+[\w.]+\s+import\b",
        r"\bself\.\w+",
        r"\belif\b",
        r"\bfunction\s*\w*\s*\(",
        r"=>\s*\{",
        r"\b(const|let|var)\s+\w+\s*=",
        r"console\.log\s*\(",
        r"\brequire\s*\(\s*['\"]",
        r"\binterface\s+\w+\s*\{",
        r"\bfunc\s+\w+\s*\(",
        r"\bpackage\s+main\b",
        r"\bfmt\.(Print|Sprintf)",
        r"\bfn\s+\w+\s*\(",
        r"\blet\s+mut\b",
        r"\bimpl\s+\w+\s+for\b",
        r"#include\s*<",
        r"\bstd::\w+",
        r"\bint\s+main\s*\(",
        r"\bpublic\s+(static\s+)?(void|class)\b",
        r"System\.out\.println",
        r"\busing\s+System;",
        r"<\?php",
        r"\$this->\w+",
        r"\bSELECT\b[\s\S]*\bFROM\b",
        r"\bCREATE\s+TABLE\b",
        r"\bINSERT\s+INTO\b",
        r"\bUPDATE\b[\s\S]*\bSET\b",
        r"^\s*#!/",
        r"</?(div|span|html|body)[\s>]",
        r"\.\w+\s*\{[\s\S]*:",
    )
)

_FACTUAL_CUES: tuple[str, ...] = (
    "what is",
    "what are",
    "what does",
    "what was",
    "what were",
    "who is",
    "who was",
    "who are",
    "who invented",
    "who discovered",
    "who founded",
    "where is",
    "where was",
    "where does",
    "when did",
    "when was",
    "when is",
    "explain",
    "define",
    "define the term",
    "how does",
    "how do",
    "how did",
    "describe",
    "why does",
    "why is",
    "why did",
    "what causes",
    "what happens when",
    "what happens if",
    "tell me about",
    "give an overview of",
    "give a definition of",
    "list the types of",
    "how many types of",
    "give me information about",
    "provide details about",
    "outline the history of",
    "briefly explain",
    "in simple terms, what is",
)

# General reasoning-density cues that push complexity up regardless of category.
_REASONING_KEYWORDS: tuple[str, ...] = (
    "compare",
    "contrast",
    "analyze",
    "analyse",
    "evaluate",
    "justify",
    "critique",
    "recommend",
    "step by step",
    "multi-step",
    "trade-off",
    "tradeoff",
    "pros and cons",
    "which is better",
    "walk through",
    "walk me through",
    "break down",
    "root cause",
    "in depth",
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
    if has_code and _matches_any(lowered, _CODE_DEBUG_FALLBACK_WORDS):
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