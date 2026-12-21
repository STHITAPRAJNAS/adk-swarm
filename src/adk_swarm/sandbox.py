"""Isolated live execution sandbox giving agents real filesystem, Python, and shell tools."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

MAX_OUTPUT_CHARS = 12_000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [truncated {len(text) - limit} chars] ...\n{text[-half:]}"


class SandboxWorkspace:
    """Stateful workspace directory where swarm agents read/write files and run real code.

    Supports optional seeding from a `template_dir` so multiple models or swarm
    configurations can tackle the exact same starting codebase/dataset in isolation.
    """

    def __init__(
        self,
        root_dir: str | Path | None = None,
        template_dir: str | Path | None = None,
        prefix: str = "adk_swarm_run_",
    ) -> None:
        self._owns_temp = root_dir is None
        self.template_dir = Path(template_dir).resolve() if template_dir is not None else None
        if root_dir is None:
            self.root_dir = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
        else:
            self.root_dir = Path(root_dir).resolve()
            self.root_dir.mkdir(parents=True, exist_ok=True)

        if self.template_dir is not None:
            self._seed_from_template()

    def _seed_from_template(self) -> None:
        assert self.template_dir is not None
        if not self.template_dir.exists():
            raise FileNotFoundError(f"Template directory does not exist: {self.template_dir}")
        for item in self.template_dir.iterdir():
            dest = self.root_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)

    def reset(self) -> Path:
        """Clear the sandbox workspace and re-seed from `template_dir` if configured."""
        for item in self.root_dir.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        if self.template_dir is not None:
            self._seed_from_template()
        return self.root_dir

    def cleanup(self) -> None:
        """Delete the workspace directory if it was created as an ephemeral temp dir."""
        if self._owns_temp and self.root_dir.exists():
            shutil.rmtree(self.root_dir, ignore_errors=True)

    def resolve_safe(self, relative_path: str) -> Path:
        """Resolve a relative path strictly inside `self.root_dir` (preventing traversal)."""
        candidate = (self.root_dir / relative_path).resolve()
        if candidate != self.root_dir and self.root_dir not in candidate.parents:
            raise ValueError(f"Path '{relative_path}' escapes sandbox root '{self.root_dir}'.")
        return candidate

    def snapshot_files(self) -> list[str]:
        """Return sorted relative paths of all regular files currently in the sandbox."""
        files: list[str] = []
        for path in self.root_dir.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and ".pytest_cache" not in path.parts:
                files.append(str(path.relative_to(self.root_dir)))
        return sorted(files)

    # ------------------------------------------------------------------
    # ADK Agent Toolset bound to this sandbox
    # ------------------------------------------------------------------

    def as_tools(self) -> list[Callable[..., dict[str, Any]]]:
        """Return filesystem, Python, and bash tools scoped to this sandbox."""
        sandbox = self

        def list_files(subdir: str = ".") -> dict[str, Any]:
            """List files and sizes inside the sandbox workspace.

            Args:
                subdir: Relative subdirectory inside the workspace (default '.').
            """
            try:
                target = sandbox.resolve_safe(subdir)
                if not target.exists():
                    return {"status": "not_found", "subdir": subdir}
                entries = []
                for p in sorted(target.rglob("*")):
                    if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
                        continue
                    if p.is_file():
                        entries.append(
                            {
                                "path": str(p.relative_to(sandbox.root_dir)),
                                "bytes": p.stat().st_size,
                            }
                        )
                return {"status": "ok", "workspace": str(sandbox.root_dir), "files": entries[:300]}
            except Exception as exc:
                return {"status": "error", "error": str(exc)}

        def read_file(path: str, start_line: int = 1, end_line: int = 250) -> dict[str, Any]:
            """Read a text file from the sandbox workspace with 1-indexed line numbers.

            Args:
                path: Relative file path inside the sandbox.
                start_line: First line to read (1-indexed).
                end_line: Last line to read (inclusive).
            """
            try:
                target = sandbox.resolve_safe(path)
                if not target.is_file():
                    return {"status": "not_found", "path": path}
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s = max(1, int(start_line))
                e = min(len(lines), max(s, int(end_line)))
                numbered = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))
                return {
                    "status": "ok",
                    "path": path,
                    "total_lines": len(lines),
                    "range": [s, e],
                    "content": _truncate(numbered),
                }
            except Exception as exc:
                return {"status": "error", "error": str(exc)}

        def write_file(path: str, content: str) -> dict[str, Any]:
            """Create or overwrite a file inside the sandbox workspace.

            Args:
                path: Relative path of the file to write.
                content: Complete text contents of the file.
            """
            try:
                target = sandbox.resolve_safe(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                return {
                    "status": "written",
                    "path": str(target.relative_to(sandbox.root_dir)),
                    "bytes": len(content.encode("utf-8")),
                }
            except Exception as exc:
                return {"status": "error", "error": str(exc)}

        def edit_file(path: str, old_text: str, new_text: str) -> dict[str, Any]:
            """Replace an exact snippet inside an existing file in the sandbox workspace.

            Args:
                path: Relative path of the file to modify.
                old_text: Exact substring to replace.
                new_text: Replacement text.
            """
            try:
                target = sandbox.resolve_safe(path)
                if not target.is_file():
                    return {"status": "not_found", "path": path}
                body = target.read_text(encoding="utf-8")
                if old_text not in body:
                    return {"status": "error", "error": "old_text not found in file."}
                updated = body.replace(old_text, new_text, 1)
                target.write_text(updated, encoding="utf-8")
                return {"status": "edited", "path": path}
            except Exception as exc:
                return {"status": "error", "error": str(exc)}

        def run_python(code: str, timeout_sec: int = 30) -> dict[str, Any]:
            """Execute Python code inside the sandbox workspace directory and capture stdout/stderr.

            Args:
                code: Python source code to execute via `python3 -c`.
                timeout_sec: Execution timeout in seconds (max 120).
            """
            capped = max(1, min(120, int(timeout_sec)))
            try:
                env = dict(os.environ)
                existing_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = (
                    f"{sandbox.root_dir}:{existing_pp}" if existing_pp else str(sandbox.root_dir)
                )
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=str(sandbox.root_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=capped,
                )
                return {
                    "exit_code": proc.returncode,
                    "stdout": _truncate(proc.stdout),
                    "stderr": _truncate(proc.stderr),
                }
            except subprocess.TimeoutExpired:
                return {"exit_code": -1, "error": f"Python execution timed out after {capped}s."}
            except Exception as exc:
                return {"exit_code": -1, "error": str(exc)}

        def run_bash(command: str, timeout_sec: int = 30) -> dict[str, Any]:
            """Run a bash shell command inside the sandbox workspace (e.g. pytest, git, CLI checks).

            Args:
                command: Shell command string executed in the sandbox working directory.
                timeout_sec: Execution timeout in seconds (max 120).
            """
            capped = max(1, min(120, int(timeout_sec)))
            try:
                proc = subprocess.run(
                    ["bash", "-lc", command],
                    cwd=str(sandbox.root_dir),
                    capture_output=True,
                    text=True,
                    timeout=capped,
                )
                return {
                    "exit_code": proc.returncode,
                    "stdout": _truncate(proc.stdout),
                    "stderr": _truncate(proc.stderr),
                }
            except subprocess.TimeoutExpired:
                return {"exit_code": -1, "error": f"Command timed out after {capped}s."}
            except Exception as exc:
                return {"exit_code": -1, "error": str(exc)}

        return [list_files, read_file, write_file, edit_file, run_python, run_bash]
