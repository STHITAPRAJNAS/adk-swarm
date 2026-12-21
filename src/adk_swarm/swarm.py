"""Autonomous Model-Agnostic Multi-Agent Swarm running inside a live SandboxWorkspace."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from google.adk.agents import LlmAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

from .models import describe_model, resolve_model
from .sandbox import SandboxWorkspace
from .tools import COORDINATION_TOOLS, initial_shared_state, make_handoff_tool
from .types import AgentEvent, AgentRole, TaskDelivery


def default_roles() -> list[AgentRole]:
    """Generic, domain-agnostic 4-agent engineering & problem-solving swarm."""
    return [
        AgentRole(
            name="architect",
            role="Lead Coordinator & Systems Architect",
            instruction=(
                "You coordinate the swarm to solve any open-ended high-level goal end-to-end inside the live sandbox.\n"
                "1. Inspect the workspace first (`list_files`) so you know whether starting from scratch or an existing repo/dataset.\n"
                "2. Publish a crisp, concrete plan with `set_plan`.\n"
                "3. Use `handoff` to delegate exploration/prototyping to `researcher` (if existing code/data needs analysis) "
                "or directly to `builder` to create real working files and tests.\n"
                "4. NEVER deliver unverified work: ensure `verifier` independently runs and approves (`approved=True`) the deliverables first.\n"
                "5. Once `approved=True`, call `deliver_task(summary, deliverable_files)` with exact usage details and verified files."
            ),
        ),
        AgentRole(
            name="researcher",
            role="Explorer & Empirical Analyst",
            instruction=(
                "You inspect files, datasets, dependencies, and runtime behavior in the live sandbox.\n"
                "1. Use `list_files`, `read_file`, `run_python`, or `run_bash` to gather ground-truth facts — never guess.\n"
                "2. Record concise findings via `post_note` so `builder` and `verifier` have exact context.\n"
                "3. `handoff` to `builder` (or `architect`) with actionable findings."
            ),
        ),
        AgentRole(
            name="builder",
            role="Hands-On Builder & Software/Artifact Creator",
            instruction=(
                "You build real, working artifacts (code, tests, scripts, data outputs, reports) inside the sandbox workspace.\n"
                "1. Read shared notes and any prior `verifier` rejection feedback carefully.\n"
                "2. Create or modify real files using `write_file` / `edit_file`.\n"
                "3. Execute your own code/tests first using `run_python` or `run_bash` to fix syntax or runtime bugs before handing off.\n"
                "4. `handoff` to `verifier` telling them which files were created and how to verify them."
            ),
        ),
        AgentRole(
            name="verifier",
            role="Independent Adversarial Tester & Verifier",
            instruction=(
                "You independently test and audit deliverables inside the live sandbox before anything can be delivered.\n"
                "1. Never take `builder`'s word on faith — actually run the code, CLI, or test suite via `run_bash` / `run_python` and inspect outputs with `read_file`.\n"
                "2. Probe edge cases and check every part of the user's high-level goal.\n"
                "3. Call `approve_or_reject(approved=..., feedback=...)` with concrete evidence (exit codes, test counts, or failure tracebacks).\n"
                "4. If rejected (`approved=False`), `handoff` back to `builder` with exact reproduction details.\n"
                "5. If approved (`approved=True`), `handoff` to `architect` to finalize `deliver_task`."
            ),
        ),
    ]


def _make_role_instruction(
    role: AgentRole,
    peers: list[AgentRole],
) -> Callable[[ReadonlyContext], str]:
    """Inject live coordination state and incoming peer message into each agent's system prompt."""

    def provider(ctx: ReadonlyContext) -> str:
        base = role.instruction(ctx) if callable(role.instruction) else role.instruction
        s = dict(ctx.state) if ctx.state is not None else {}

        peers_block = "\n".join(f"- `{p.name}` ({p.role})" for p in peers) or "- (none)"
        messages = s.get("messages", [])
        last_msg = messages[-1] if messages else None
        incoming = (
            f"\n### Latest Peer Handoff Message\nFrom `{last_msg['from']}` -> `{last_msg['to']}`: {last_msg['message']}\n"
            if last_msg
            else ""
        )

        verdicts = s.get("verdicts", [])
        latest_verdict = verdicts[-1] if verdicts else None
        state_summary = {
            "goal": s.get("goal", ""),
            "workspace_dir": s.get("workspace_dir", ""),
            "plan": s.get("plan", []),
            "notes": s.get("notes", {}),
            "approved": s.get("approved", False),
            "latest_verdict": latest_verdict,
            "delivered": s.get("delivered", False),
        }

        return (
            f"You are `{role.name}` — {role.role}.\n\n"
            f"### Your Responsibilities\n{base}\n\n"
            f"### Peer Specialists Available via `handoff(to_agent, message)`\n{peers_block}\n"
            f"{incoming}\n"
            f"### Shared Swarm Coordination State\n"
            f"```json\n{json.dumps(state_summary, indent=2, ensure_ascii=False)}\n```\n"
        )

    return provider


class Swarm:
    """Lean, model-agnostic multi-agent ADK Swarm that collaborates in a live sandbox to deliver tasks."""

    def __init__(
        self,
        model: str | BaseLlm | None = "auto",
        roles: list[AgentRole] | None = None,
        max_turns: int = 20,
        app_name: str = "adk_swarm",
    ) -> None:
        self.model_spec = model
        self.roles = list(roles) if roles is not None else default_roles()
        if not self.roles:
            raise ValueError("Swarm requires at least one AgentRole.")
        names = [r.name for r in self.roles]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate AgentRole names: {names}")
        self.max_turns = max(1, int(max_turns))
        self.app_name = app_name

    def _build_app(self, sandbox: SandboxWorkspace) -> tuple[App, str]:
        default_resolved = resolve_model(self.model_spec)
        model_label = describe_model(default_resolved)
        sandbox_tools = sandbox.as_tools()
        roles_by_name = {r.name: r for r in self.roles}

        agents: dict[str, LlmAgent] = {}
        for role in self.roles:
            if role.handoffs is None:
                allowed = [r.name for r in self.roles if r.name != role.name]
            else:
                allowed = [n for n in role.handoffs if n in roles_by_name and n != role.name]
            peer_roles = [roles_by_name[n] for n in allowed]

            tools: list[Callable[..., Any]] = list(COORDINATION_TOOLS)
            if role.sandbox_access:
                tools.extend(sandbox_tools)
            if allowed:
                tools.append(make_handoff_tool(allowed))
            tools.extend(role.tools)

            agent_model = resolve_model(role.model) if role.model is not None else default_resolved
            agents[role.name] = LlmAgent(
                name=role.name,
                description=role.role,
                model=agent_model,
                instruction=_make_role_instruction(role, peer_roles),
                tools=tools,
            )

        root = agents[self.roles[0].name]
        root.sub_agents = [agents[r.name] for r in self.roles[1:]]
        app = App(
            name=self.app_name,
            root_agent=root,
            context_cache_config=ContextCacheConfig(),
        )
        return app, model_label

    async def solve_async(
        self,
        goal: str,
        workspace: str | Path | SandboxWorkspace | None = None,
        template_dir: str | Path | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> TaskDelivery:
        """Drop the swarm into a live sandbox workspace to solve an open-ended high-level goal."""
        t0 = time.monotonic()
        if isinstance(workspace, SandboxWorkspace):
            sandbox = workspace
        else:
            sandbox = SandboxWorkspace(root_dir=workspace, template_dir=template_dir)

        app, model_label = self._build_app(sandbox)
        runner = InMemoryRunner(app=app)
        user_id = "swarm_caller"
        session_id = f"run-{uuid.uuid4().hex[:10]}"

        await runner.session_service.create_session(
            app_name=self.app_name,
            user_id=user_id,
            session_id=session_id,
            state=initial_shared_state(goal=goal, workspace_dir=str(sandbox.root_dir)),
        )

        events_trace: list[AgentEvent] = []
        turn_count = 0
        continuation_rounds = 0
        max_continuations = 5

        initial_prompt = (
            f"HIGH-LEVEL TASK:\n{goal}\n\n"
            f"LIVE SANDBOX WORKSPACE: `{sandbox.root_dir}`\n"
            "Collaborate across the swarm, build and test real artifacts inside the sandbox, "
            "have `verifier` run independent checks and record `approve_or_reject`, "
            "and finish by calling `deliver_task`."
        )
        next_prompt = initial_prompt

        while turn_count < self.max_turns and continuation_rounds <= max_continuations:
            continuation_rounds += 1
            gen = runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=next_prompt)],
                ),
            )

            turn_start = time.monotonic()
            current_agent = self.roles[0].name
            current_calls: list[dict[str, Any]] = []
            current_texts: list[str] = []
            handoff_target: str | None = None
            handoff_msg: str | None = None

            def flush_turn() -> None:
                nonlocal turn_count, turn_start, current_calls, current_texts, handoff_target, handoff_msg
                if not current_calls and not current_texts and not handoff_target:
                    return
                turn_count += 1
                rec = AgentEvent(
                    turn=turn_count,
                    agent=current_agent,
                    tool_calls=list(current_calls),
                    text="\n".join(current_texts).strip(),
                    handoff_to=handoff_target,
                    handoff_message=handoff_msg,
                    elapsed_sec=round(time.monotonic() - turn_start, 3),
                )
                events_trace.append(rec)
                if on_event is not None:
                    on_event(rec)
                turn_start = time.monotonic()
                current_calls = []
                current_texts = []
                handoff_target = None
                handoff_msg = None

            try:
                async for ev in gen:
                    if ev.author and ev.author != current_agent and (current_calls or current_texts):
                        flush_turn()
                    if ev.author:
                        current_agent = ev.author

                    for fc in ev.get_function_calls():
                        args_dict = dict(fc.args or {})
                        current_calls.append({"name": fc.name, "args": args_dict})
                        if fc.name == "handoff":
                            handoff_msg = str(args_dict.get("message", ""))

                    if ev.content and ev.content.parts:
                        for part in ev.content.parts:
                            if part.text and part.text.strip():
                                current_texts.append(part.text.strip())

                    if ev.actions and ev.actions.transfer_to_agent:
                        handoff_target = ev.actions.transfer_to_agent
                        flush_turn()
                        current_agent = handoff_target
                        if turn_count >= self.max_turns:
                            break

                    if ev.actions and ev.actions.state_delta and ev.actions.state_delta.get("delivered"):
                        flush_turn()
                        break

                flush_turn()
            finally:
                await gen.aclose()

            session = await runner.session_service.get_session(
                app_name=self.app_name,
                user_id=user_id,
                session_id=session_id,
            )
            state = dict(session.state) if session else {}
            if state.get("delivered") or turn_count >= self.max_turns:
                break

            next_prompt = (
                "The task has not been formally delivered yet (`deliver_task` not called). "
                "Continue collaborating from the current workspace and shared state: ensure deliverables "
                "are built, independently verified (`approve_or_reject`), and delivered via `deliver_task`."
            )

        session = await runner.session_service.get_session(
            app_name=self.app_name,
            user_id=user_id,
            session_id=session_id,
        )
        final_state = dict(session.state) if session else {}
        listed_files = list(final_state.get("deliverable_files") or []) or sandbox.snapshot_files()

        return TaskDelivery(
            goal=goal,
            model=model_label,
            delivered=bool(final_state.get("delivered", False)),
            approved=bool(final_state.get("approved", False)),
            summary=str(final_state.get("summary", "")),
            deliverable_files=listed_files,
            workspace_dir=sandbox.root_dir,
            turns=turn_count,
            elapsed_sec=round(time.monotonic() - t0, 3),
            events=events_trace,
            plan=list(final_state.get("plan", [])),
            notes=dict(final_state.get("notes", {})),
            verdicts=list(final_state.get("verdicts", [])),
        )

    def solve(
        self,
        goal: str,
        workspace: str | Path | SandboxWorkspace | None = None,
        template_dir: str | Path | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> TaskDelivery:
        """Synchronous entry point safe to call from normal scripts or active event loops."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.solve_async(
                    goal=goal,
                    workspace=workspace,
                    template_dir=template_dir,
                    on_event=on_event,
                )
            )

        box: dict[str, Any] = {}

        def _runner() -> None:
            try:
                box["result"] = asyncio.run(
                    self.solve_async(
                        goal=goal,
                        workspace=workspace,
                        template_dir=template_dir,
                        on_event=on_event,
                    )
                )
            except BaseException as exc:
                box["error"] = exc

        thread = threading.Thread(target=_runner, daemon=True)
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["result"]

    @classmethod
    def compare(
        cls,
        goal: str,
        models: list[str | BaseLlm],
        roles: list[AgentRole] | None = None,
        template_dir: str | Path | None = None,
        max_turns: int = 20,
        on_event: Callable[[str, AgentEvent], None] | None = None,
    ) -> list[TaskDelivery]:
        """Test multiple models side-by-side on the exact same high-level task in isolated sandboxes."""
        results: list[TaskDelivery] = []
        for model_item in models:
            label = describe_model(model_item)
            swarm = cls(model=model_item, roles=roles, max_turns=max_turns)
            cb = (lambda ev, lbl=label: on_event(lbl, ev)) if on_event is not None else None
            delivery = swarm.solve(goal=goal, template_dir=template_dir, on_event=cb)
            results.append(delivery)
        return results
