"""End-to-end tests for ADK Swarm live sandbox tools, model resolution, and peer collaboration."""

from __future__ import annotations

from pathlib import Path
from typing import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.genai import types
import pytest

from adk_swarm import SandboxWorkspace, Swarm, resolve_model


class _LiveSandboxTestLlm(BaseLlm):
    """Test-only ADK BaseLlm driving real file creation, real Python/pytest execution, and bug-fix handoffs."""

    model: str = "test-live-sandbox-llm"
    step: int = 0

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.step += 1
        call = self._scripted_call(self.step, llm_request)
        usage = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=20,
            candidates_token_count=20,
            total_token_count=40,
        )
        yield LlmResponse(
            model_version=self.model,
            usage_metadata=usage,
            content=types.Content(role="model", parts=[call]),
            turn_complete=True,
        )

    @staticmethod
    def _scripted_call(step: int, req: LlmRequest) -> types.Part:
        if step == 1:
            return types.Part.from_function_call(
                name="set_plan",
                args={"steps": ["Implement stats.py", "Run adversarial edge-case tests", "Deliver verified module"]},
            )
        if step == 2:
            return types.Part.from_function_call(
                name="handoff",
                args={"to_agent": "builder", "message": "Write stats.py with mean() supporting numbers."},
            )
        if step == 3:
            # Draft v1 intentionally lacks empty-list guard so verifier catches a real ZeroDivisionError!
            return types.Part.from_function_call(
                name="write_file",
                args={
                    "path": "stats.py",
                    "content": "def mean(values: list[float]) -> float:\n    return sum(values) / len(values)\n",
                },
            )
        if step == 4:
            return types.Part.from_function_call(
                name="handoff",
                args={"to_agent": "verifier", "message": "Created stats.py; please test edge cases."},
            )
        if step == 5:
            # Verifier actually executes Python inside the sandbox and triggers ZeroDivisionError!
            return types.Part.from_function_call(
                name="run_python",
                args={"code": "import stats; print(stats.mean([2, 4])); print(stats.mean([]))"},
            )
        if step == 6:
            # Inspect actual stderr from the real run_python function_response
            last_resp = req.contents[-1].parts[0].function_response.response
            assert last_resp["exit_code"] != 0
            assert "ZeroDivisionError" in last_resp["stderr"]
            return types.Part.from_function_call(
                name="approve_or_reject",
                args={"approved": False, "feedback": f"Empty list crashed: {last_resp['stderr'].strip()}"},
            )
        if step == 7:
            return types.Part.from_function_call(
                name="handoff",
                args={"to_agent": "builder", "message": "Fix ZeroDivisionError on mean([]) and add pytest suite."},
            )
        if step == 8:
            return types.Part.from_function_call(
                name="edit_file",
                args={
                    "path": "stats.py",
                    "old_text": "    return sum(values) / len(values)",
                    "new_text": "    if not values:\n        raise ValueError('values must not be empty')\n    return sum(values) / len(values)",
                },
            )
        if step == 9:
            return types.Part.from_function_call(
                name="write_file",
                args={
                    "path": "test_stats.py",
                    "content": (
                        "import pytest\nfrom stats import mean\n\n"
                        "def test_mean_normal():\n    assert mean([10, 20, 30]) == 20.0\n\n"
                        "def test_mean_empty():\n    with pytest.raises(ValueError):\n        mean([])\n"
                    ),
                },
            )
        if step == 10:
            return types.Part.from_function_call(
                name="handoff",
                args={"to_agent": "verifier", "message": "Fixed empty-list check and added test_stats.py."},
            )
        if step == 11:
            return types.Part.from_function_call(
                name="run_bash",
                args={"command": "pytest -q"},
            )
        if step == 12:
            pytest_resp = req.contents[-1].parts[0].function_response.response
            assert pytest_resp["exit_code"] == 0
            assert "2 passed" in pytest_resp["stdout"]
            return types.Part.from_function_call(
                name="approve_or_reject",
                args={"approved": True, "feedback": f"Pytest passed cleanly: {pytest_resp['stdout'].strip()}"},
            )
        if step == 13:
            return types.Part.from_function_call(
                name="handoff",
                args={"to_agent": "architect", "message": "All pytest checks passed; ready to deliver."},
            )
        return types.Part.from_function_call(
            name="deliver_task",
            args={
                "summary": "Delivered verified stats.py with ValueError guard and passing test_stats.py suite.",
                "deliverable_files": ["stats.py", "test_stats.py"],
            },
        )


def test_sandbox_workspace_isolation_and_tools(tmp_path: Path) -> None:
    template = tmp_path / "seed_repo"
    template.mkdir()
    (template / "hello.py").write_text("VALUE = 21\n", encoding="utf-8")

    sandbox = SandboxWorkspace(template_dir=template)
    try:
        tools = {fn.__name__: fn for fn in sandbox.as_tools()}

        # Path traversal outside sandbox is strictly rejected
        traversal = tools["write_file"]("../escaped.txt", "nope")
        assert traversal["status"] == "error"

        # Seed file was cloned without mutating template
        tools["edit_file"]("hello.py", "VALUE = 21", "VALUE = 42")
        assert (template / "hello.py").read_text(encoding="utf-8") == "VALUE = 21\n"

        py_res = tools["run_python"]("import hello; print(hello.VALUE * 2)")
        assert py_res["exit_code"] == 0
        assert py_res["stdout"].strip() == "84"
    finally:
        sandbox.cleanup()


def test_model_agnostic_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_model("gemini-2.5-flash") == "gemini-2.5-flash"

    openai_llm = resolve_model("openai/gpt-4.1")
    assert isinstance(openai_llm, LiteLlm)
    assert openai_llm.model == "openai/gpt-4.1"

    claude_llm = resolve_model("anthropic/claude-sonnet-4-20250514")
    assert isinstance(claude_llm, LiteLlm)
    assert claude_llm.model == "anthropic/claude-sonnet-4-20250514"

    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "OLLAMA_API_BASE"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="No LLM API credentials detected"):
        resolve_model("auto")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    auto_claude = resolve_model("auto")
    assert isinstance(auto_claude, LiteLlm)
    assert "claude" in auto_claude.model


def test_end_to_end_live_sandbox_swarm_and_comparison(tmp_path: Path) -> None:
    template = tmp_path / "starter"
    template.mkdir()
    (template / "README.txt").write_text("Starter workspace\n", encoding="utf-8")

    model_a = _LiveSandboxTestLlm(model="candidate-model-a")
    model_b = _LiveSandboxTestLlm(model="candidate-model-b")

    results = Swarm.compare(
        goal="Implement stats.py with mean() and passing edge-case pytest suite.",
        models=[model_a, model_b],
        template_dir=template,
        max_turns=16,
    )

    assert len(results) == 2
    assert results[0].workspace_dir != results[1].workspace_dir

    for res in results:
        try:
            assert res.delivered is True
            assert res.approved is True
            assert (res.workspace_dir / "stats.py").is_file()
            assert (res.workspace_dir / "test_stats.py").is_file()
            # Confirm first verdict caught the real ZeroDivisionError and second verdict approved after pytest!
            assert len(res.verdicts) == 2
            assert res.verdicts[0]["approved"] is False
            assert "ZeroDivisionError" in res.verdicts[0]["feedback"]
            assert res.verdicts[1]["approved"] is True
        finally:
            SandboxWorkspace(root_dir=res.workspace_dir).reset()
