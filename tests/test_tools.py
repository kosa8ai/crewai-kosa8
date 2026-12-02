"""Unit tests: the tools against a mocked kosa8 Cloud client."""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import MagicMock

import pytest
from kosa8 import CloudExecResult, Kosa8ConflictError, Kosa8ExecTimeoutError, Kosa8NotFoundError
from pydantic import ValidationError

from crewai_kosa8 import Kosa8BaseTool, Kosa8ExecTool, Kosa8FileTool, Kosa8PythonTool
from crewai_kosa8.file_tool import Kosa8FileToolSchema


def _result(exit_code: int = 0, stdout: str = "", stderr: str = "", **kw: Any) -> CloudExecResult:
    return CloudExecResult(exit_code=exit_code, stdout=stdout, stderr=stderr, **kw)


@pytest.fixture
def sandbox() -> MagicMock:
    box = MagicMock(name="sandbox")
    box.id = "sbx_test"
    box.exec.return_value = _result(0, "ok\n")
    return box


@pytest.fixture
def client(sandbox: MagicMock) -> MagicMock:
    cloud = MagicMock(name="cloud")
    cloud.sandboxes.create.return_value = sandbox
    cloud.sandboxes.get.return_value = sandbox
    return cloud


def _tool(cls: type[Kosa8BaseTool], client: MagicMock, **kw: Any) -> Any:
    tool = cls(api_key="k8c_live_test", **kw)
    tool._client = client
    return tool


# Lifecycle -----------------------------------------------------------------------------------


def test_ephemeral_creates_and_deletes_each_call(client: MagicMock, sandbox: MagicMock) -> None:
    tool = _tool(Kosa8ExecTool, client)
    tool.run(command="true")
    tool.run(command="true")
    assert client.sandboxes.create.call_count == 2
    assert sandbox.delete.call_count == 2
    assert tool.active_sandbox_id is None


def test_ephemeral_deletes_even_when_the_call_fails(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.exec.side_effect = RuntimeError("boom")
    tool = _tool(Kosa8ExecTool, client)
    with pytest.raises(RuntimeError):
        tool._run(command="true")
    sandbox.delete.assert_called_once()


def test_delete_failure_is_not_raised(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.delete.side_effect = RuntimeError("gone")
    assert _tool(Kosa8ExecTool, client)._run(command="true")["exit_code"] == 0


def test_persistent_reuses_one_sandbox_and_close_deletes_it(client: MagicMock, sandbox: MagicMock) -> None:
    tool = _tool(Kosa8ExecTool, client, persistent=True)
    tool.run(command="a")
    tool.run(command="b")
    client.sandboxes.create.assert_called_once()
    sandbox.delete.assert_not_called()
    assert tool.active_sandbox_id == "sbx_test"
    tool.close()
    sandbox.delete.assert_called_once()
    assert tool.active_sandbox_id is None
    tool.close()  # idempotent
    sandbox.delete.assert_called_once()


def test_attach_never_creates_or_deletes(client: MagicMock, sandbox: MagicMock) -> None:
    tool = _tool(Kosa8ExecTool, client, sandbox_id="sbx_mine")
    tool.run(command="true")
    client.sandboxes.get.assert_called_once_with("sbx_mine")
    client.sandboxes.create.assert_not_called()
    sandbox.delete.assert_not_called()
    assert tool.active_sandbox_id == "sbx_mine"


def test_create_kwargs_defaults_and_overrides(client: MagicMock) -> None:
    tool = _tool(Kosa8ExecTool, client)
    tool.run(command="true")
    assert client.sandboxes.create.call_args.kwargs == {
        "template": "python",
        "ttl_s": 3600,
        "labels": {"integration": "crewai"},
    }
    tool = _tool(
        Kosa8ExecTool,
        client,
        template=None,
        ttl_s=600,
        labels={"team": "a"},
        create_params={"size": "2x4", "labels": {"run": "r1"}, "egress": {"internet": False}},
    )
    tool.run(command="true")
    assert client.sandboxes.create.call_args.kwargs == {
        "ttl_s": 600,
        "labels": {"integration": "crewai", "team": "a", "run": "r1"},
        "size": "2x4",
        "egress": {"internet": False},
    }


def test_python_tool_asks_for_a_persistent_container(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.run_code.return_value = {"stdout": "", "results": []}
    _tool(Kosa8PythonTool, client).run(code="1")
    assert client.sandboxes.create.call_args.kwargs["persistent"] is True


def test_client_is_built_from_key_and_url(monkeypatch: pytest.MonkeyPatch) -> None:
    import kosa8

    seen: dict[str, Any] = {}

    def fake_cloud(api_key: str | None, *, base_url: str | None = None) -> str:
        seen.update(api_key=api_key, base_url=base_url)
        return "client"

    monkeypatch.setattr(kosa8, "Cloud", fake_cloud)
    monkeypatch.setenv("KOSA8_API_KEY", "k8c_live_env")
    monkeypatch.setenv("KOSA8_CLOUD_URL", "https://api.example.test")
    tool = Kosa8ExecTool()
    assert tool._get_client() == "client"
    assert seen == {"api_key": "k8c_live_env", "base_url": "https://api.example.test"}


# Exec ----------------------------------------------------------------------------------------


def test_exec_runs_in_workdir_and_returns_streams(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.exec.return_value = _result(3, "out\n", "err\n")
    out = _tool(Kosa8ExecTool, client)._run(command="make test", env={"A": "1"}, timeout=30)
    assert out == {"exit_code": 3, "stdout": "out\n", "stderr": "err\n"}
    sandbox.exec.assert_called_once_with("cd /workspace && make test", env={"A": "1"}, timeout_s=30)


def test_exec_quotes_cwd_and_flags_truncation(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.exec.return_value = _result(0, "x", stdout_truncated=True)
    out = _tool(Kosa8ExecTool, client)._run(command="ls", cwd="/tmp/my dir")
    assert sandbox.exec.call_args.args[0] == "cd '/tmp/my dir' && ls"
    assert out["truncated"] is True


def test_exec_timeout_is_returned_not_raised(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.exec.side_effect = Kosa8ExecTimeoutError("took too long")
    out = _tool(Kosa8ExecTool, client)._run(command="sleep 999")
    assert out["timed_out"] is True and out["exit_code"] is None
    sandbox.delete.assert_called_once()


def test_exec_tool_metadata() -> None:
    tool = Kosa8ExecTool(api_key="k8c_live_test")
    assert tool.name == "kosa8 Sandbox Exec"
    assert set(tool.args_schema.model_json_schema()["properties"]) == {"command", "cwd", "env", "timeout"}
    assert [e.name for e in tool.env_vars] == ["KOSA8_API_KEY", "KOSA8_CLOUD_URL"]
    assert tool.package_dependencies == ["kosa8"]


# Python --------------------------------------------------------------------------------------


def test_python_serializes_kernel_answer(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.run_code.return_value = {
        "context": "default",
        "execution_count": 2,
        "results": [{"type": "text", "data": "42"}, {"type": "image/png", "data": "iVBOR..."}],
        "stdout": "hi\n",
        "stderr": "",
    }
    out = _tool(Kosa8PythonTool, client)._run(code="print('hi')\n42", context="c1", timeout=10)
    sandbox.run_code.assert_called_once_with("print('hi')\n42", context="c1", timeout_s=10)
    assert out == {
        "stdout": "hi\n",
        "stderr": "",
        "results": [{"type": "text", "data": "42"}, {"type": "image/png", "data": "<omitted binary output>"}],
        "error": None,
        "execution_count": 2,
    }


def test_python_returns_errors(client: MagicMock, sandbox: MagicMock) -> None:
    err = {"name": "ZeroDivisionError", "value": "division by zero", "traceback": "..."}
    sandbox.run_code.return_value = {"results": [], "stdout": "", "stderr": "", "error": err}
    assert _tool(Kosa8PythonTool, client)._run(code="1/0")["error"] == err


def test_python_falls_back_to_a_script_on_a_non_persistent_sandbox(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.run_code.side_effect = Kosa8ConflictError("not persistent", status=409, code="not_persistent")
    sandbox.exec.return_value = _result(0, "6\n")
    out = _tool(Kosa8PythonTool, client, sandbox_id="sbx_mine")._run(code="print(6)")
    path = sandbox.files.write.call_args.args[0]
    assert path.startswith("/workspace/.crewai-kosa8/cell-") and path.endswith(".py")
    assert sandbox.files.write.call_args.args[1] == "print(6)"
    assert sandbox.exec.call_args.args[0].startswith(f"python3 {path};")
    assert out["stdout"] == "6\n" and out["error"] is None


def test_python_other_conflicts_raise(client: MagicMock, sandbox: MagicMock) -> None:
    sandbox.run_code.side_effect = Kosa8ConflictError("busy", status=409, code="busy")
    with pytest.raises(Kosa8ConflictError):
        _tool(Kosa8PythonTool, client)._run(code="1")


# Files ---------------------------------------------------------------------------------------


def test_file_schema_validation() -> None:
    with pytest.raises(ValidationError):
        Kosa8FileToolSchema(action="read")
    with pytest.raises(ValidationError):
        Kosa8FileToolSchema(action="move", path="/a")
    with pytest.raises(ValidationError):
        Kosa8FileToolSchema(action="append", path="/a")
    with pytest.raises(ValidationError):
        Kosa8FileToolSchema(action="chmod", path="/a")
    with pytest.raises(ValidationError):
        Kosa8FileToolSchema(action="replace", paths=["/a"], pattern="x")
    Kosa8FileToolSchema(action="replace", paths=["/a"], pattern="x", replacement="")


def test_file_read_text_binary_and_fallback(client: MagicMock, sandbox: MagicMock) -> None:
    tool = _tool(Kosa8FileTool, client)
    sandbox.files.read.return_value = b"hello"
    assert tool._run(action="read", path="/w/a.txt") == {"path": "/w/a.txt", "encoding": "utf-8", "content": "hello"}
    assert tool._run(action="read", path="/w/a.txt", binary=True)["content"] == base64.b64encode(b"hello").decode()
    sandbox.files.read.return_value = b"\xff\xfe"
    out = tool._run(action="read", path="/w/b.bin")
    assert out["encoding"] == "base64" and "note" in out


def test_file_write_append_binary(client: MagicMock, sandbox: MagicMock) -> None:
    tool = _tool(Kosa8FileTool, client)
    assert tool._run(action="write", path="/w/a", content="hi") == {"status": "written", "path": "/w/a", "bytes": 2}
    sandbox.files.write.assert_called_with("/w/a", b"hi")
    tool._run(action="write", path="/w/b", content=base64.b64encode(b"\x00\x01").decode(), binary=True)
    sandbox.files.write.assert_called_with("/w/b", b"\x00\x01")
    sandbox.files.write.return_value = {"size": 7}
    out = tool._run(action="append", path="/w/a", content=" there")
    sandbox.files.write.assert_called_with("/w/a", b" there", append=True)
    assert out == {"status": "appended", "path": "/w/a", "appended_bytes": 6, "total_bytes": 7}


def test_file_list_info_exists(client: MagicMock, sandbox: MagicMock) -> None:
    entries = [
        {"name": "a", "path": "/w/a", "type": "dir", "size": 0, "mode": 493, "mod_time": "t"},
        {"name": "b.txt", "path": "/w/b.txt", "type": "file", "size": 5, "mode": 420, "mod_time": "t"},
    ]
    sandbox.files.list.return_value = entries
    tool = _tool(Kosa8FileTool, client)
    listed = tool._run(action="list", path="/w")["entries"]
    assert listed[0] == {"name": "a", "path": "/w/a", "size": 0, "is_dir": True, "mode": "0o755", "mod_time": "t"}
    assert tool._run(action="info", path="/w/b.txt")["size"] == 5
    assert tool._run(action="exists", path="/w/a/") == {"path": "/w/a/", "exists": True, "is_dir": True}
    assert tool._run(action="exists", path="/w/nope") == {"path": "/w/nope", "exists": False, "is_dir": False}
    with pytest.raises(FileNotFoundError):
        tool._run(action="info", path="/w/nope")
    sandbox.files.list.side_effect = Kosa8NotFoundError("missing", status=404, code="not_found")
    assert tool._run(action="exists", path="/x/y")["exists"] is False


def test_file_delete_mkdir(client: MagicMock, sandbox: MagicMock) -> None:
    tool = _tool(Kosa8FileTool, client)
    assert tool._run(action="delete", path="/w/a", recursive=True)["status"] == "deleted"
    sandbox.files.delete.assert_called_once_with("/w/a", recursive=True)
    assert tool._run(action="mkdir", path="/w/d")["status"] == "created"
    sandbox.files.mkdir.assert_called_once_with("/w/d")


def test_file_shell_actions(client: MagicMock, sandbox: MagicMock) -> None:
    tool = _tool(Kosa8FileTool, client)
    assert tool._run(action="move", path="/w/a b", destination="/w/c")["status"] == "moved"
    assert sandbox.exec.call_args.args[0] == "mv -- '/w/a b' /w/c"

    sandbox.exec.return_value = _result(0, "/w/x.py:3:import os\n/w/y.py:10:a:b\n")
    out = tool._run(action="find", path="/w", pattern="import os")
    assert sandbox.exec.call_args.args[0] == "grep -rnF -- 'import os' /w"
    assert out["matches"] == [
        {"file": "/w/x.py", "line": 3, "content": "import os"},
        {"file": "/w/y.py", "line": 10, "content": "a:b"},
    ]
    sandbox.exec.return_value = _result(1, "")
    assert tool._run(action="find", path="/w", pattern="zzz")["matches"] == []

    sandbox.exec.return_value = _result(0, "/w/x.py\n/w/y.py\n")
    assert tool._run(action="search", path="/w", pattern="*.py")["files"] == ["/w/x.py", "/w/y.py"]
    assert sandbox.exec.call_args.args[0] == "find /w -name '*.py'"

    sandbox.exec.return_value = _result(0)
    out = tool._run(action="chmod", path="/w/run.sh", mode="755", owner="user", group="staff")
    assert sandbox.exec.call_args.args[0] == "chmod 755 /w/run.sh && chown user:staff /w/run.sh"
    assert out == {"status": "permissions_set", "path": "/w/run.sh", "mode": "755", "owner": "user", "group": "staff"}

    sandbox.exec.return_value = _result(1, "", "mv: no such file")
    with pytest.raises(RuntimeError, match="no such file"):
        tool._run(action="move", path="/w/missing", destination="/w/c")


def test_file_replace(client: MagicMock, sandbox: MagicMock) -> None:
    contents = {"/w/a": b"foo foo", "/w/b": b"bar"}

    def read(p: str) -> bytes:
        if p not in contents:
            raise Kosa8NotFoundError("missing", status=404, code="not_found")
        return contents[p]

    sandbox.files.read.side_effect = read
    out = _tool(Kosa8FileTool, client)._run(action="replace", paths=["/w/a", "/w/b", "/w/c"], pattern="foo", replacement="baz")
    sandbox.files.write.assert_called_once_with("/w/a", "baz baz")
    assert [r["success"] for r in out["results"]] == [True, True, False]
    assert [r.get("replacements") for r in out["results"]] == [2, 0, None]


def test_file_tool_requires_path_before_creating_a_sandbox(client: MagicMock) -> None:
    with pytest.raises(ValueError):
        _tool(Kosa8FileTool, client)._run(action="read")
    client.sandboxes.create.assert_not_called()
