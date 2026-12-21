# ADK Swarm (`adk-swarm`)

A lean, **model-agnostic autonomous AI Agent Swarm** built on **Google ADK (`google-adk`) + LiteLLM**.

Drop a team of specialist agents into an isolated **live execution sandbox** (real filesystem, Python, and bash tools) with **any generic high-level goal** — no hardcoded workflows, no domain-specific templates, and no benchmark-harness bloat. Agents self-organize, talk to each other via dynamic ADK handoffs, write and execute real code/files, adversarially verify outputs before delivery, and can pit candidate models side-by-side in clean sandbox clones.

---

## How It Works

```mermaid
flowchart LR
    Goal["Any High-Level Task"] --> Arch["architect<br/>(Plan & Delivery)"]
    Arch <-->|"handoff"| Res["researcher<br/>(Explore & Prototype)"]
    Res <-->|"handoff"| Bld["builder<br/>(Write & Run Code/Files)"]
    Arch <-->|"handoff"| Bld
    Bld <-->|"handoff + repro"| Ver["verifier<br/>(Adversarial Shell/Test Audit)"]
    Ver -->|"approve_or_reject"| Arch
    subgraph Sandbox["Isolated Live SandboxWorkspace"]
        FS["read_file / write_file / edit_file / list_files"]
        Exec["run_python / run_bash"]
    end
    Res --- Sandbox
    Bld --- Sandbox
    Ver --- Sandbox
```

- **Live Isolated Sandbox ([`SandboxWorkspace`](src/adk_swarm/sandbox.py))**: Every run operates inside a real, path-jailed workspace directory (fresh or cloned from `--template ./my-repo`) with `list_files`, `read_file`, `write_file`, `edit_file`, `run_python`, and `run_bash`.
- **Adversarial Verification Gate ([`Swarm`](src/adk_swarm/swarm.py))**: `builder` cannot self-certify completion — `verifier` independently executes the code/tests in the sandbox (`run_bash` / `run_python`) and either kicks real tracebacks back to `builder` or records `approve_or_reject(approved=True)` so `architect` can `deliver_task`.
- **Model-Agnostic via ADK + LiteLLM ([`resolve_model`](src/adk_swarm/models.py))**:
  - Native Gemini: `gemini-2.5-flash`, `gemini-2.5-pro`
  - OpenAI: `openai/gpt-4.1`, `openai/o4-mini`
  - Anthropic: `anthropic/claude-sonnet-4-20250514`
  - Local / Open-Weights: `ollama/qwen2.5-coder`, `deepseek/deepseek-chat`, `groq/...`, `openrouter/...`
  - **Heterogeneous Swarms**: assign different models per [`AgentRole`](src/adk_swarm/types.py) (e.g., Claude `builder` + OpenAI `verifier` + Gemini `architect`).
- **Side-by-Side Model Testing (`Swarm.compare` / `--compare`)**: Evaluate new or competing models on the exact same high-level task in isolated sandbox copies.

---

## Quickstart

```bash
pip install -e .

# Set any supported provider API key (GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.)
export GEMINI_API_KEY="..."

# Give the swarm any generic high-level task
adk-swarm "Build a dependency-free CLI CSV profiler that outputs column types, quantiles, and missing-value stats as JSON, with a passing pytest suite."

# Work against a copy of an existing directory or repository
adk-swarm "Find and fix the race condition in worker.py and add a regression test" \
  --template ./my-service \
  --model anthropic/claude-sonnet-4-20250514

# Compare multiple models side-by-side in isolated sandboxes on the same high-level task
adk-swarm "Implement an HTTP/1.1 router supporting path params, middleware, and tests" \
  --compare gemini-2.5-flash,openai/gpt-4.1,anthropic/claude-sonnet-4-20250514
```

## Python API

```python
from adk_swarm import AgentRole, Swarm

# 1. Solve any high-level task with the default 4-agent team
swarm = Swarm(model="gemini-2.5-flash")  # or "openai/gpt-4.1", "anthropic/claude-sonnet-4-20250514"
delivery = swarm.solve(
    "Create a SQLite-backed job queue module with atomic leasing, retries, and unit tests."
)
print(delivery.approved, delivery.workspace_dir, delivery.deliverable_files)
print(delivery.summary)

# 2. Or define custom specialist roles (even mixing different LLM providers!)
custom_swarm = Swarm(
    roles=[
        AgentRole(
            name="lead",
            role="Task Lead",
            model="gemini-2.5-pro",
            instruction="Plan the task, delegate implementation to coder, require critic approval, then deliver_task.",
        ),
        AgentRole(
            name="coder",
            role="Implementation Engineer",
            model="anthropic/claude-sonnet-4-20250514",
            instruction="Write files and run sanity checks in the sandbox, then handoff to critic.",
        ),
        AgentRole(
            name="critic",
            role="Adversarial Tester",
            model="openai/o4-mini",
            instruction="Run edge-case tests via run_bash/run_python, call approve_or_reject, and handoff to coder or lead.",
        ),
    ]
)
```
