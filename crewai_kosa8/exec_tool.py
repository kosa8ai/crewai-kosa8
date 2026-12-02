"""Run a shell command in a kosa8 Cloud sandbox."""

from __future__ import annotations

import shlex
from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_kosa8.base import Kosa8BaseTool


class Kosa8ExecToolSchema(BaseModel):
    command: str = Field(..., description="Shell command to execute in the sandbox.")
    cwd: str | None = Field(
        default=None,
        description="Working directory to run the command in. Defaults to /workspace.",
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables to set for this command.",
    )
    timeout: int | None = Field(
        default=None,
        description="Maximum seconds to wait for the command to finish (a buffered command runs at most 90 s).",
    )


def _shell_in(cwd: str, command: str) -> str:
    return f"cd {shlex.quote(cwd)} && {command}"


class Kosa8ExecTool(Kosa8BaseTool):
    """Run a shell command inside a kosa8 Cloud sandbox."""

    name: str = "kosa8 Sandbox Exec"
    description: str = (
        "Execute a shell command inside a sealed kosa8 Cloud microVM sandbox and "
        "return the exit code, stdout and stderr. Use this to run builds, package "
        "installs, git operations, tests, or any one-off shell command."
    )
    args_schema: type_[BaseModel] = Kosa8ExecToolSchema

    def _run(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> Any:
        from kosa8 import Kosa8ExecTimeoutError

        sandbox, should_delete = self._acquire_sandbox()
        try:
            try:
                result = sandbox.exec(_shell_in(cwd or self.workdir, command), env=env, timeout_s=timeout)
            except Kosa8ExecTimeoutError as exc:
                return {"exit_code": None, "stdout": "", "stderr": "", "timed_out": True, "error": str(exc)}
            out: dict[str, Any] = {
                "exit_code": result.exit_code,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
            if result.stdout_truncated or result.stderr_truncated:
                out["truncated"] = True
            return out
        finally:
            self._release_sandbox(sandbox, should_delete)
