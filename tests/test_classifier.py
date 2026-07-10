"""Unit tests for category detection, complexity scoring, and tier escalation."""

import pytest

from app.classifier import _has_code_syntax, classify_task, detect_category, score_complexity
from app.schemas import Category, ModelTier


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("What is the capital of France?", Category.FACTUAL_KNOWLEDGE),
        ("Explain how photosynthesis works.", Category.FACTUAL_KNOWLEDGE),
        ("Calculate 15% of 240.", Category.MATH_REASONING),
        ("A store sells shirts for $20. If there's a 25% discount, what is the sale price?", Category.MATH_REASONING),
        ("Classify the sentiment of this review as positive, negative, or neutral: 'I loved this movie!'", Category.SENTIMENT_CLASSIFICATION),
        ("Summarize the following text in one sentence: ...", Category.SUMMARIZATION),
        ("Extract all named entities (people, organizations, locations) from this text: ...", Category.NAMED_ENTITY_RECOGNITION),
        (
            "Fix the bug in this code:\n```python\ndef add(a, b):\n    return a - b\n```",
            Category.CODE_DEBUGGING,
        ),
        ("Write a function in Python that reverses a string.", Category.CODE_GENERATION),
        (
            "Three friends, Alice, Bob, and Carol, each have a different pet. Exactly one of them "
            "owns a dog. Alice does not own the dog. Who owns the dog?",
            Category.LOGICAL_REASONING,
        ),
    ],
)
def test_category_detection(prompt: str, expected: Category) -> None:
    assert detect_category(prompt) == expected


def test_short_prompt_has_low_complexity() -> None:
    result = score_complexity("What is the capital of France?")
    assert result.score < 0.35


def test_long_multi_step_prompt_has_high_complexity() -> None:
    prompt = (
        "Compare and analyze the trade-offs between two competing investment strategies. "
        "Evaluate the risk profile of each. Justify your recommendation with a step by step "
        "breakdown of the expected returns under three different market scenarios, and derive "
        "the break-even point for each."
    )
    result = score_complexity(prompt)
    assert result.score >= 0.6


def test_classify_task_escalates_tier_on_high_complexity() -> None:
    # Factual knowledge normally baselines to SMALL, but a long, reasoning-dense
    # version should escalate.
    simple = classify_task("What is the capital of France?")
    assert simple.tier == ModelTier.SMALL

    complex_prompt = (
        "Explain in detail how the European Union's monetary policy evolved after 2008. "
        "Compare it to the US Federal Reserve's approach. Why did the two diverge? "
        "Justify which approach was more effective, step by step, and analyze the risks of each."
    )
    complex_result = classify_task(complex_prompt)
    assert complex_result.tier in (ModelTier.MEDIUM, ModelTier.LARGE)


def test_classify_task_never_downgrades_below_category_baseline() -> None:
    # Logical reasoning baselines to LARGE regardless of complexity score.
    result = classify_task("If A is true and B is false, and exactly one of them must be true, which is it?")
    assert result.tier == ModelTier.LARGE


def test_classification_result_reason_mentions_category_and_tier() -> None:
    result = classify_task("What is the capital of France?")
    assert result.category.value in result.reason
    assert result.tier.value in result.reason


@pytest.mark.parametrize(
    "prompt,expected",
    [
        # factual knowledge -- more phrasing variety
        ("Who invented the telephone?", Category.FACTUAL_KNOWLEDGE),
        ("Where is the Great Barrier Reef located?", Category.FACTUAL_KNOWLEDGE),
        ("What causes the seasons to change?", Category.FACTUAL_KNOWLEDGE),
        ("Tell me about the history of the Roman Empire.", Category.FACTUAL_KNOWLEDGE),
        ("Define the term photosynthesis.", Category.FACTUAL_KNOWLEDGE),
        ("How did the Berlin Wall fall?", Category.FACTUAL_KNOWLEDGE),
        # math reasoning -- word problems without obvious operator symbols
        ("A train travels 60 miles in 1.5 hours. What is its average speed?", Category.MATH_REASONING),
        ("If a shirt costs $40 and is discounted by 30%, how much does it cost now?", Category.MATH_REASONING),
        ("What is the square root of 144?", Category.MATH_REASONING),
        (
            "John is twice as old as Mary. In 5 years, how old will John be if Mary is 10 now?",
            Category.MATH_REASONING,
        ),
        ("Solve for x: 2x + 5 = 17.", Category.MATH_REASONING),
        ("A rectangle has a length of 10cm and width of 4cm. What is its area?", Category.MATH_REASONING),
        # sentiment classification -- varied phrasings
        (
            "Determine the sentiment of this tweet: 'Worst service ever, never coming back.'",
            Category.SENTIMENT_CLASSIFICATION,
        ),
        (
            "Is the following review favorable or unfavorable: 'Absolutely fantastic experience!'",
            Category.SENTIMENT_CLASSIFICATION,
        ),
        ("What's the sentiment of this customer feedback?", Category.SENTIMENT_CLASSIFICATION),
        ("Rate the sentiment of this comment as positive or negative.", Category.SENTIMENT_CLASSIFICATION),
        # summarization -- synonyms for "summarize"
        ("Sum up this article in two sentences: ...", Category.SUMMARIZATION),
        ("Provide a summary of the following passage: ...", Category.SUMMARIZATION),
        ("Give me the gist of this report.", Category.SUMMARIZATION),
        ("Condense the following text into a single paragraph.", Category.SUMMARIZATION),
        # named entity recognition -- entity-type variety
        ("Identify all locations mentioned in this passage: ...", Category.NAMED_ENTITY_RECOGNITION),
        ("List all organizations mentioned in the following news article.", Category.NAMED_ENTITY_RECOGNITION),
        ("Tag the entities (people, places, dates) in this text.", Category.NAMED_ENTITY_RECOGNITION),
        ("Find all people mentioned in this biography.", Category.NAMED_ENTITY_RECOGNITION),
        # logical reasoning -- riddles and true/false puzzles
        ("Solve this riddle: what has keys but can't open locks?", Category.LOGICAL_REASONING),
        ("Given the following clues, determine who owns the fish.", Category.LOGICAL_REASONING),
        ("Only one of these three statements is true. Which one?", Category.LOGICAL_REASONING),
        (
            "Five people are sitting in a row. Given these constraints, who is in the middle seat?",
            Category.LOGICAL_REASONING,
        ),
        # code debugging -- varied failure descriptions
        (
            "There's a bug in this function:\n```python\ndef mul(a,b):\n  return a+b\n```",
            Category.CODE_DEBUGGING,
        ),
        ("Why is this failing?\n```python\nx = [1,2,3]\nprint(x[5])\n```", Category.CODE_DEBUGGING),
        (
            "This function throws an exception, can you find the issue?\n```python\ndef f(x): return 1/x\n```",
            Category.CODE_DEBUGGING,
        ),
        # code generation -- varied verbs/artifacts
        ("Write a script that reads a CSV file and prints the row count.", Category.CODE_GENERATION),
        ("Implement a class representing a binary search tree.", Category.CODE_GENERATION),
        ("Generate code for a function that checks if a number is prime.", Category.CODE_GENERATION),
        ("Create an API endpoint that returns the current time.", Category.CODE_GENERATION),
    ],
)
def test_category_detection_broad_phrasing_coverage(prompt: str, expected: Category) -> None:
    assert detect_category(prompt) == expected


@pytest.mark.parametrize(
    "prompt",
    [
        "What is 45 plus 78?",
        "What is 100 minus 37?",
        "What is 6 times 7?",
        "What is 90 divided by 15?",
        "Add 45 and 78.",
        "Subtract 37 from 100.",
        "A recipe needs twice the amount of flour as sugar. If sugar is 2 cups, how much flour is needed?",
    ],
)
def test_word_form_arithmetic_is_classified_as_math(prompt: str) -> None:
    # The math regex only catches digit-adjacent-to-symbol (45%, $40); plain
    # spelled-out arithmetic needs explicit word-form cues.
    assert detect_category(prompt) == Category.MATH_REASONING


@pytest.mark.parametrize(
    "snippet",
    [
        "const total = price * quantity;\nconsole.log(total);",  # JS, no function
        "let mut counter = 0;\nfor i in 0..10 {\n    counter += i;\n}",  # Rust, no fn keyword
        "int main() {\n    std::cout << \"hi\";\n    return 0;\n}",  # C++, no #include
        "INSERT INTO users (name, age) VALUES ('Tom', 30);",  # SQL, not SELECT
        "$this->name = 'Tom';\necho $this->name;",  # PHP object access
        "#!/bin/bash\necho \"hello world\"",  # shell script
    ],
)
def test_code_detected_across_languages_without_function_definitions(snippet: str) -> None:
    # These deliberately have no function/class definition, only the earlier
    # 9-pattern subset would have missed all of them.
    assert _has_code_syntax(snippet) is True