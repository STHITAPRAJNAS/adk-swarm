"""Core data types for the ADK Autonomous Sandbox Swarm."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm

InstructionType = str | Callable[[ReadonlyContext], str]


@dataclass
class AgentRole:
    """Declarative specification for an autonomous specialist in the swarm."""

    name: str
    role: str
    instruction: InstructionType
    model: str | BaseLlm | None = None  # Overrides swarm default model when set
    tools: list[Callable[..., Any]] = field(default_factory=list)
    handoffs: list[str] | None = None  # None = full mesh across all peers
    sandbox_access: bool = True  # Grants real file, Python, and bash tools


@dataclass
class AgentEvent:
    """Real-time trace of one agent turn inside the sandbox."""

    turn: int
    agent: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    handoff_to: str | None = None
    handoff_message: str | None = None
    elapsed_sec: float = 0.0


@dataclass
class TaskDelivery:
    """Final outcome produced by the swarm for a high-level task."""

    goal: str
    model: str
    delivered: bool
    approved: bool
    summary: str
    deliverable_files: list[str]
    workspace_dir: Path
    turns: int
    elapsed_sec: float
    events: list[AgentEvent] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)
    verdicts: list[dict[str, Any]] = field(default_factory=list)
