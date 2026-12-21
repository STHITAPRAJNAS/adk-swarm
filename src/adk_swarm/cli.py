"""Live streaming CLI for running high-level tasks on the ADK Sandbox Swarm."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .swarm import Swarm
from .types import AgentEvent, TaskDelivery


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adk-swarm",
        description="Drop a model-agnostic Google ADK agent swarm into a live sandbox with any high-level task.",
    )
    parser.add_argument(
        "goal",
        help="Any generic high-level task (e.g. 'Build a CLI JSON-schema validator with unit tests').",
    )
    parser.add_argument(
        "--model",
        default="auto",
        help="LLM identifier: 'auto', 'gemini-2.5-flash', 'openai/gpt-4.1', 'anthropic/claude-sonnet-4-20250514', 'ollama/qwen2.5-coder', etc.",
    )
    parser.add_argument(
        "--compare",
        default="",
        help="Comma-separated list of models to test side-by-side in isolated sandboxes on the same goal.",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Explicit directory to run inside (default: fresh isolated sandbox directory).",
    )
    parser.add_argument(
        "--template",
        default=None,
        help="Optional template directory/repo copied into each isolated sandbox before execution.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=20,
        help="Maximum collaborative agent turns per run (default: 20).",
    )
    return parser


def _print_live_event(console: Console, ev: AgentEvent, prefix: str = "") -> None:
    tag = f"[{prefix}] " if prefix else ""
    calls = ", ".join(tc["name"] for tc in ev.tool_calls) or "message"
    route = f" -> [bold yellow]{ev.handoff_to}[/bold yellow]" if ev.handoff_to else ""
    detail = ev.handoff_message or (ev.text.splitlines()[0] if ev.text else "")
    snippet = f" — {detail[:110]}" if detail else ""
    console.print(
        f"  {tag}[dim]#{ev.turn:02d}[/dim] [bold magenta]{ev.agent}[/bold magenta] "
        f"[green]({calls})[/green]{route}{snippet}"
    )


def _render_delivery(console: Console, res: TaskDelivery) -> None:
    badge = (
        "[bold green]DELIVERED & VERIFIED[/bold green]"
        if (res.delivered and res.approved)
        else ("[bold yellow]DELIVERED (UNVERIFIED)[/bold yellow]" if res.delivered else "[bold red]INCOMPLETE[/bold red]")
    )
    files_str = ", ".join(res.deliverable_files) if res.deliverable_files else "(none)"
    console.print(
        Panel(
            f"Status: {badge}\n"
            f"Model: [bold cyan]{res.model}[/bold cyan] | Turns: [bold]{res.turns}[/bold] | "
            f"Time: [bold]{res.elapsed_sec:.2f}s[/bold]\n"
            f"Sandbox Workspace: [underline]{res.workspace_dir}[/underline]\n"
            f"Files: {files_str}",
            title="Swarm Run Outcome",
            border_style="green" if (res.delivered and res.approved) else "yellow",
        )
    )
    if res.summary:
        console.print(Panel(Markdown(res.summary), title="Delivery Summary", border_style="blue"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()

    if args.compare:
        models = [m.strip() for m in args.compare.split(",") if m.strip()]
        console.print(
            Panel.fit(
                f"[bold cyan]Goal:[/bold cyan] {args.goal}\n"
                f"[bold cyan]Candidate Models:[/bold cyan] {', '.join(models)}",
                title="Multi-Model Isolated Sandbox Evaluation",
                border_style="cyan",
            )
        )
        results = Swarm.compare(
            goal=args.goal,
            models=models,
            template_dir=args.template,
            max_turns=args.max_turns,
            on_event=lambda model_lbl, ev: _print_live_event(console, ev, prefix=model_lbl),
        )
        table = Table(title="Side-by-Side Model Comparison")
        table.add_column("Model", style="cyan")
        table.add_column("Delivered", justify="center")
        table.add_column("Verifier Approved", justify="center")
        table.add_column("Turns", justify="right")
        table.add_column("Time (s)", justify="right")
        table.add_column("Files Created", justify="right")
        table.add_column("Sandbox Path")
        for r in results:
            table.add_row(
                r.model,
                "YES" if r.delivered else "NO",
                "PASS" if r.approved else "NO",
                str(r.turns),
                f"{r.elapsed_sec:.2f}",
                str(len(r.deliverable_files)),
                str(r.workspace_dir),
            )
        console.print(table)
        return 0 if all(r.delivered for r in results) else 1

    console.print(
        Panel.fit(
            f"[bold cyan]Goal:[/bold cyan] {args.goal}\n"
            f"[bold cyan]Model:[/bold cyan] {args.model}",
            title="ADK Autonomous Sandbox Swarm",
            border_style="cyan",
        )
    )
    swarm = Swarm(model=args.model, max_turns=args.max_turns)
    res = swarm.solve(
        goal=args.goal,
        workspace=args.workspace,
        template_dir=args.template,
        on_event=lambda ev: _print_live_event(console, ev),
    )
    _render_delivery(console, res)
    return 0 if res.delivered else 1


if __name__ == "__main__":
    sys.exit(main())
