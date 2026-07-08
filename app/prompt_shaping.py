"""Category-specific prompt shaping and output-token budgets.

Track 1 ranks ascending by TOTAL TOKEN COUNT (input + output, across every
Fireworks call) among submissions that clear an accuracy gate -- it is a raw
token metric, not a dollar-cost one. The two levers we control are:

  1. How many output tokens we allow per call (`CATEGORY_MAX_TOKENS`).
  2. A short instruction nudging the model away from padding its answer with
     unneeded preamble/explanation (`CATEGORY_INSTRUCTIONS`).

Instructions are appended to every prompt in that category, so they cost
input tokens on every single call -- their brevity matters almost as much as
their content. Budgets are NOT uniformly slashed: sentiment classification
explicitly requires "justifying the classification" per the guide, and
math/logical reasoning often need some visible reasoning to stay *correct*
on a smaller model -- failing the accuracy gate scores zero, which is far
worse than a few extra tokens. Categories that are naturally short-answer
(sentiment, NER) get tight budgets; categories that need an artifact or
reasoning trail (code, math, logic) get more headroom.
"""

from app.schemas import Category

CATEGORY_MAX_TOKENS: dict[Category, int] = {
    Category.FACTUAL_KNOWLEDGE: 120,
    Category.MATH_REASONING: 200,
    Category.SENTIMENT_CLASSIFICATION: 60,
    Category.SUMMARIZATION: 120,
    Category.NAMED_ENTITY_RECOGNITION: 120,
    Category.CODE_DEBUGGING: 300,
    Category.LOGICAL_REASONING: 220,
    Category.CODE_GENERATION: 350,
}

CATEGORY_INSTRUCTIONS: dict[Category, str] = {
    Category.FACTUAL_KNOWLEDGE: "Answer directly and concisely, no preamble.",
    Category.MATH_REASONING: "Show only minimal necessary steps, then the final answer.",
    Category.SENTIMENT_CLASSIFICATION: "State the label, then a one-sentence justification only.",
    Category.SUMMARIZATION: "Follow the requested length/format exactly, no extra commentary.",
    Category.NAMED_ENTITY_RECOGNITION: "List only the requested entities, no extra explanation.",
    Category.CODE_DEBUGGING: "State the bug briefly, then give corrected code. Minimal comments.",
    Category.LOGICAL_REASONING: "Reason briefly through the constraints, then state the final answer clearly.",
    Category.CODE_GENERATION: "Provide only the requested code, minimal comments, no extra explanation.",
}

_DEFAULT_MAX_TOKENS = 200
_DEFAULT_INSTRUCTION = "Answer concisely, no unnecessary explanation."


def shape_prompt(category: Category, prompt: str) -> str:
    """Append a short, category-appropriate conciseness instruction to `prompt`."""
    instruction = CATEGORY_INSTRUCTIONS.get(category, _DEFAULT_INSTRUCTION)
    return f"{prompt}\n\n{instruction}"


def max_tokens_for(category: Category) -> int:
    """Return the output-token budget for `category`."""
    return CATEGORY_MAX_TOKENS.get(category, _DEFAULT_MAX_TOKENS)