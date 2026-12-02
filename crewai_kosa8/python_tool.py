"""Run Python in a kosa8 Cloud sandbox's stateful kernel."""

from __future__ import annotations

import shlex
import uuid
from builtins import type as type_
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from crewai_kosa8.base import Kosa8BaseTool


class Kosa8PythonToolSchema(BaseModel):
    code: str = Field(..., description="Python source to execute inside the sandbox.")
    context: str | None = Field(
        default=None,
        description="Name of the kernel context to run in. Variables persist per context. Defaults to 'default'.",
    )
    timeout: float | None = Field(
        default=None,
        description="Maximum seconds to wait for the code to finish.",
    )


class Kosa8PythonTool(Kosa8BaseTool):
    """Run Python code inside a kosa8 Cloud sandbox.

    Code runs in a stateful kernel (`sandbox.run_code`), so imports and
    variables carry over between calls when `persistent=True` or `sandbox_id`
    is set. Sandboxes this tool creates are made with kosa8's
    `persistent=True` container, which the kernel needs. On an attached
    sandbox without one, the code runs as a script with `python3` instead
    (no state between calls).
    """

    name: str = "kosa8 Sandbox Python"
    description: str = (
        "Execute a block of Python code inside a sealed kosa8 Cloud microVM sandbox "
        "and return captured stdout, stderr, the value of the last expression, and "
        "any error. Use this for data processing, quick scripts, or analysis that "
        "should run in an isolated environment."
    )
    args_schema: type_[BaseModel] = Kosa8PythonToolSchema

    _requires_persistent_container: ClassVar[bool] = True

    def _run(
        self,
        code: str,
        context: str | None = None,
        timeout: float | None = None,
    ) -> Any:
        from kosa8 import Kosa8ConflictError

        sandbox, should_delete = self._acquire_sandbox()
        try:
            try:
                answer = sandbox.run_code(code, context=context, timeout_s=timeout)
            except Kosa8ConflictError as exc:
                if getattr(exc, "code", None) != "not_persistent":
                    raise
                return self._run_as_script(sandbox, code, timeout)
            return self._serialize(answer)
        finally:
            self._release_sandbox(sandbox, should_delete)

    def _run_as_script(self, sandbox: Any, code: str, timeout: float | None) -> dict[str, Any]:
        path = f"/workspace/.crewai-kosa8/cell-{uuid.uuid4().hex}.py"
        sandbox.files.write(path, code)
        q = shlex.quote(path)
        result = sandbox.exec(f"python3 {q}; rc=$?; rm -f {q}; exit $rc", timeout_s=timeout)
        error = None
        if result.exit_code not in (0, None):
            error = {"name": "ExitCode", "value": str(result.exit_code), "traceback": result.stderr}
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "results": [],
            "error": error,
            "execution_count": None,
        }

    @staticmethod
    def _serialize(answer: dict[str, Any]) -> dict[str, Any]:
        results = []
        for r in answer.get("results") or []:
            if r.get("type") == "text":
                results.append({"type": "text", "data": r.get("data")})
            else:
                # Images and other rich output are base64; give the agent the type, not the bytes.
                results.append({"type": r.get("type"), "data": "<omitted binary output>"})
        return {
            "stdout": answer.get("stdout", ""),
            "stderr": answer.get("stderr", ""),
            "results": results,
            "error": answer.get("error"),
            "execution_count": answer.get("execution_count"),
        }
