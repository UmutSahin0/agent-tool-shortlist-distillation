"""Pydantic schemas shared across the project."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Split = Literal["train", "val", "test"]


class ToolSpec(BaseModel):
    name: str
    description: str
    domain: str
    kind: Literal["read", "write"]
    args_schema: dict[str, Any]
    required_args: list[str]
    # Fact kinds that must be known in the episode before the tool may run
    # (e.g. "order" means some order must have been loaded via get_order).
    preconditions: list[str] = Field(default_factory=list)
    produces: list[str] = Field(default_factory=list)
    next_tools: list[str] = Field(default_factory=list)
    informational: bool = False

    def prompt_schema(self) -> dict[str, Any]:
        """The part of the spec that is shown to the LLM."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_schema,
        }


class GoldStep(BaseModel):
    tool: str
    arguments: dict[str, Any]


class Task(BaseModel):
    task_id: str
    template_family: str
    domain: str
    difficulty: Literal["easy", "medium", "hard"]
    split: Split
    instruction: str
    initial_state: dict[str, Any]
    gold_sequence: list[GoldStep]
    expected_final_state: dict[str, Any]
    # [tool, normalized_key] pairs that must appear in the episode's read log.
    required_reads: list[list[str]] = Field(default_factory=list)


class LLMDecision(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class StepRecord(BaseModel):
    step: int
    tool: Optional[str]
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = False
    observation: Any = None
    error: Optional[str] = None
    shortlist: Optional[list[str]] = None
    shortlist_size: Optional[int] = None
    parse_error: bool = False
    repaired: bool = False
    invalid_tool: bool = False
    fallback: Optional[bool] = None
    confidence: Optional[dict[str, float]] = None
    shortlist_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    schema_tokens: int = 0
