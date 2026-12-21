"""Lean peer-to-peer communication and shared blackboard tools for ADK Swarm."""

from __future__ import annotations

from typing import Any, Callable

from google.adk.tools import transfer_to_agent
from google.adk.tools.tool_context import ToolContext


def initial_shared_state(goal: str, workspace_dir: str) -> dict[str, Any]:
    """Create initial ADK session.state shared across all agents in the swarm."""
    return {
        "goal": goal,
        "workspace_dir": workspace_dir,
        "plan": [],
        "notes": {},
        "verdicts": [],
        "messages": [],
        "approved": False,
        "delivered": False,
        "summary": "",
        "deliverable_files": [],
    }


def read_shared_state(tool_context: ToolContext) -> dict[str, Any]:
    """Read the shared plan, peer notes, verification verdicts, and recent inter-agent messages."""
    s = tool_context.state
    return {
        "goal": s.get("goal", ""),
        "workspace_dir": s.get("workspace_dir", ""),
        "plan": s.get("plan", []),
        "notes": s.get("notes", {}),
        "latest_verdict": (s.get("verdicts", []) or [None])[-1],
        "recent_messages": (s.get("messages", []) or [])[-8:],
        "approved": s.get("approved", False),
        "delivered": s.get("delivered", False),
    }


def set_plan(steps: list[str], tool_context: ToolContext) -> dict[str, Any]:
    """Publish or update the high-level execution plan for the swarm.

    Args:
        steps: Concise ordered list of milestones required to deliver the goal.
    """
    cleaned = [str(item).strip() for item in steps if str(item).strip()]
    tool_context.state["plan"] = cleaned
    return {"status": "ok", "steps": cleaned}


def post_note(topic: str, content: str, tool_context: ToolContext) -> dict[str, Any]:
    """Share technical findings, design decisions, or test observations with peer agents.

    Args:
        topic: Short key identifying the note (e.g. 'architecture', 'data_schema', 'bug_repro').
        content: Concrete findings for peers to read.
    """
    notes = dict(tool_context.state.get("notes", {}))
    notes[topic] = f"[{tool_context.agent_name}] {content}"
    tool_context.state["notes"] = notes
    return {"status": "posted", "topic": topic}


def approve_or_reject(
    approved: bool,
    feedback: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Record an independent verification verdict after running real commands/tests in the sandbox.

    Args:
        approved: True only if all code, tests, or deliverables were executed and verified in the sandbox.
        feedback: Exact test output, verified capabilities, or concrete defects that must be fixed.
    """
    verdicts = list(tool_context.state.get("verdicts", []))
    entry = {
        "round": len(verdicts) + 1,
        "verifier": tool_context.agent_name,
        "approved": bool(approved),
        "feedback": feedback,
    }
    verdicts.append(entry)
    tool_context.state["verdicts"] = verdicts
    tool_context.state["approved"] = bool(approved)
    return {"status": "recorded", "verdict": entry}


def deliver_task(
    summary: str,
    deliverable_files: list[str] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Formally conclude the task and present the verified deliverables from the sandbox.

    Args:
        summary: Clear summary of what was built/solved, how it was verified, and how to use it.
        deliverable_files: Relative paths of key files produced in the workspace.
    """
    assert tool_context is not None
    tool_context.state["summary"] = summary
    tool_context.state["deliverable_files"] = list(deliverable_files or [])
    tool_context.state["delivered"] = True
    return {
        "status": "delivered",
        "approved": bool(tool_context.state.get("approved", False)),
        "deliverable_files": list(deliverable_files or []),
    }


def make_handoff_tool(allowed_peers: list[str]) -> Callable[..., dict[str, Any]]:
    """Build a direct peer-to-peer `handoff` tool backed by ADK's `transfer_to_agent`."""
    allowed = set(allowed_peers)
    peers_csv = ", ".join(allowed_peers)

    def handoff(
        to_agent: str,
        message: str,
        tool_context: ToolContext,
    ) -> dict[str, Any]:
        """Talk directly to another specialist in the swarm and transfer active control to them.

        Args:
            to_agent: Name of the peer agent to hand off to.
            message: Clear briefing, request, or review feedback for that agent.
        """
        if to_agent not in allowed:
            return {
                "status": "error",
                "error": f"Unknown or disallowed peer '{to_agent}'. Available peers: {peers_csv}",
            }
        sender = tool_context.agent_name
        msgs = list(tool_context.state.get("messages", []))
        msgs.append({"from": sender, "to": to_agent, "message": message})
        tool_context.state["messages"] = msgs

        transfer_to_agent(
            agent_name=to_agent,
            tool_context=tool_context,
            transfer_reason=message,
        )
        return {"status": "handed_off", "from": sender, "to": to_agent}

    handoff.__doc__ = (
        f"Send a direct message and transfer active execution to a peer agent "
        f"(available peers: {peers_csv})."
    )
    return handoff


COORDINATION_TOOLS: list[Callable[..., Any]] = [
    read_shared_state,
    set_plan,
    post_note,
    approve_or_reject,
    deliver_task,
]
