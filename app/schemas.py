"""Data models for the harness's task/result JSON contract.

Input (`/input/tasks.json`):
    [{"task_id": "t1", "prompt": "..."}, ...]

Output (`/output/results.json`):
    [{"task_id": "t1", "answer": "..."}, ...]
"""

from enum import Enum

from pydantic import BaseModel, Field


class Category(str, Enum):
    """The 8 capability categories from the Participant Guide."""

    FACTUAL_KNOWLEDGE = "factual_knowledge"
    MATH_REASONING = "math_reasoning"
    SENTIMENT_CLASSIFICATION = "sentiment_classification"
    SUMMARIZATION = "summarization"
    NAMED_ENTITY_RECOGNITION = "named_entity_recognition"
    CODE_DEBUGGING = "code_debugging"
    LOGICAL_REASONING = "logical_reasoning"
    CODE_GENERATION = "code_generation"


class ModelTier(str, Enum):
    """Relative capability tier a task is routed to, independent of which
    actual Fireworks model ends up filling that tier (resolved at runtime
    from `ALLOWED_MODELS`)."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class Task(BaseModel):
    """A single input task as read from tasks.json."""

    task_id: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)


class TaskResult(BaseModel):
    """A single output result as written to results.json."""

    task_id: str
    answer: str


class TasksFile(BaseModel):
    """Wrapper used only for validating the raw tasks.json array on load."""

    tasks: list[Task]