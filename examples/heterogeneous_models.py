"""Example: Running open-ended high-level tasks with single, heterogeneous, or compared models."""

from __future__ import annotations

from adk_swarm import AgentRole, Swarm, default_roles


def build_heterogeneous_roles() -> list[AgentRole]:
    """Assign different frontier models to specialized roles in the same swarm."""
    roles = default_roles()
    role_models = {
        "architect": "gemini-2.5-pro",
        "researcher": "gemini-2.5-flash",
        "builder": "anthropic/claude-sonnet-4-20250514",
        "verifier": "openai/o4-mini",
    }
    for role in roles:
        role.model = role_models.get(role.name)
    return roles


if __name__ == "__main__":
    GOAL = (
        "Create a dependency-free Python cron-expression parser (`cron.py`) supporting "
        "`*`, ranges (`1-5`), steps (`*/15`), and lists (`1,3,5`), plus a `next_runs(expr, n=5)` "
        "helper and a thorough `test_cron.py` pytest suite."
    )

    # 1. Standard single-model run (uses whichever API key is set in your environment)
    swarm = Swarm(model="auto", max_turns=16)
    result = swarm.solve(
        GOAL,
        on_event=lambda ev: print(
            f"[Turn {ev.turn:02d}] {ev.agent} -> {ev.handoff_to or 'working'} "
            f"({', '.join(c['name'] for c in ev.tool_calls)})"
        ),
    )
    print(f"\nWorkspace: {result.workspace_dir}")
    print(f"Verified:  {result.approved}")
    print(f"Files:     {result.deliverable_files}")
    print(result.summary)
