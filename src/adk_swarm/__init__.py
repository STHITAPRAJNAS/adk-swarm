"""ADK Swarm: Model-agnostic autonomous AI agents collaborating in a live execution sandbox."""

from __future__ import annotations

from .models import describe_model, resolve_model
from .sandbox import SandboxWorkspace
from .swarm import Swarm, default_roles
from .types import AgentEvent, AgentRole, TaskDelivery

__all__ = [
    "AgentEvent",
    "AgentRole",
    "SandboxWorkspace",
    "Swarm",
    "TaskDelivery",
    "default_roles",
    "describe_model",
    "resolve_model",
]
