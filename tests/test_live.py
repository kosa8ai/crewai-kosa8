"""Live tier: the tools on kosa8 Cloud, and a CrewAI Agent driven by a scripted LLM.

Skipped without KOSA8_API_KEY. Every sandbox is labelled, has a 600 s lifetime,
and is checked to be gone at the end.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from crewai_kosa8 import Kosa8ExecTool, Kosa8FileTool, Kosa8PythonTool

pytestmark = pytest.mark.kosa8_live

RUN = uuid.uuid4().hex[:12]
LABELS = {"purpose": "crewai-kosa8-test", "run": RUN}
KW: dict[str, Any] = {"ttl_s": 600, "labels": LABELS}


@pytest.fixture(scope="module")
def cloud() -> Iterator[Any]:
    if not os.getenv("KOSA8_API_KEY"):
        pytest.skip("requires KOSA8_API_KEY")
    import kosa8

    c = kosa8.Cloud()
    yield c
    left = [s for s in c.sandboxes.list(labels={"run": RUN}) if s.state not in ("deleted",)]
    for s in left:
        s.delete()
    assert not left, f"sandboxes left behind: {[s.id for s in left]}"


def test_exec_ephemeral(cloud: Any) -> None:
    out = Kosa8ExecTool(**KW)._run(command="pwd; echo err >&2; exit 3")
    assert out == {"exit_code": 3, "stdout": "/workspace\n", "stderr": "err\n"}


def test_python_stateful_and_files_shared(cloud: Any) -> None:
    py = Kosa8PythonTool(persistent=True, **KW)
    try:
        assert py._run(code="x = 6")["error"] is None
        out = py._run(code="print(x * 7)\nx + 1")
        assert out["stdout"] == "42\n" and out["results"] == [{"type": "text", "data": "7"}]
        assert py._run(code="1/0")["error"]["name"] == "ZeroDivisionError"

        sid = py.active_sandbox_id
        files = Kosa8FileTool(sandbox_id=sid)
        sh = Kosa8ExecTool(sandbox_id=sid)
        assert files._run(action="write", path="/workspace/p/a.txt", content="hello foo")["bytes"] == 9
        assert files._run(action="append", path="/workspace/p/a.txt", content="\nfoo bar")["total_bytes"] == 17
        assert files._run(action="read", path="/workspace/p/a.txt")["content"] == "hello foo\nfoo bar"
        assert files._run(action="exists", path="/workspace/p") == {"path": "/workspace/p", "exists": True, "is_dir": True}
        assert files._run(action="exists", path="/workspace/nope")["exists"] is False
        assert files._run(action="info", path="/workspace/p/a.txt")["size"] == 17
        assert [e["name"] for e in files._run(action="list", path="/workspace/p")["entries"]] == ["a.txt"]
        found = files._run(action="find", path="/workspace/p", pattern="foo bar")["matches"]
        assert found == [{"file": "/workspace/p/a.txt", "line": 2, "content": "foo bar"}]
        assert files._run(action="search", path="/workspace", pattern="*.txt")["files"] == ["/workspace/p/a.txt"]
        rep = files._run(action="replace", paths=["/workspace/p/a.txt"], pattern="foo", replacement="baz")
        assert rep["results"][0]["replacements"] == 2
        files._run(action="move", path="/workspace/p/a.txt", destination="/workspace/p/b.sh")
        files._run(action="chmod", path="/workspace/p/b.sh", mode="755")
        assert sh._run(command="ls -l b.sh | cut -c1-10; cat b.sh", cwd="/workspace/p")["stdout"] == "-rwxr-xr-x\nhello baz\nbaz bar"
        files._run(action="delete", path="/workspace/p", recursive=True)
        assert files._run(action="exists", path="/workspace/p")["exists"] is False
    finally:
        py.close()


def test_crewai_agent_with_scripted_llm(cloud: Any) -> None:
    from crewai import Agent, Crew, Task
    from crewai.llms.base_llm import BaseLLM

    shell_input = json.dumps({"command": "echo crew-$((6*7)) > out.txt && cat out.txt"})
    python_input = json.dumps({"code": 'print(open("/workspace/out.txt").read().strip().upper())'})
    script = [
        f"Thought: I should run a command in the sandbox.\nAction: kosa8 Sandbox Exec\nAction Input: {shell_input}",
        f"Thought: Now compute in Python.\nAction: kosa8 Sandbox Python\nAction Input: {python_input}",
        "Thought: I know the answer.\nFinal Answer: CREW-42",
    ]
    seen: list[str] = []

    class ScriptedLLM(BaseLLM):
        def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
            seen.append(messages if isinstance(messages, str) else json.dumps(messages, default=str))
            return script[min(len(seen) - 1, len(script) - 1)]

    import kosa8

    with kosa8.Cloud().sandboxes.create(template="python", persistent=True, **KW) as box:
        agent = Agent(
            role="Engineer",
            goal="Run code in the kosa8 sandbox",
            backstory="Works only in the sandbox.",
            tools=[Kosa8ExecTool(sandbox_id=box.id), Kosa8PythonTool(sandbox_id=box.id)],
            llm=ScriptedLLM(model="scripted"),
            max_iter=5,
        )
        task = Task(description="Write and read a file.", expected_output="The file text upper-cased", agent=agent)
        result = Crew(agents=[agent], tasks=[task]).kickoff()

    assert str(result).strip() == "CREW-42"
    assert len(seen) == 3
    # The tool outputs went back to the model: the exec stdout, then the Python stdout.
    assert "crew-42" in seen[1]
    assert "CREW-42" in seen[2]
