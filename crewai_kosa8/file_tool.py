"""Read, write and manage files in a kosa8 Cloud sandbox."""

from __future__ import annotations

import base64
import posixpath
import shlex
from builtins import type as type_
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from crewai_kosa8.base import Kosa8BaseTool

FileAction = Literal[
    "read",
    "write",
    "append",
    "list",
    "delete",
    "mkdir",
    "info",
    "exists",
    "move",
    "find",
    "search",
    "chmod",
    "replace",
]


class Kosa8FileToolSchema(BaseModel):
    action: FileAction = Field(
        ...,
        description=(
            "The filesystem action to perform: "
            "'read' (returns file contents); "
            "'write' (create or replace a file with content; parent folders are created); "
            "'append' (append content to a file; use this for writing large files in chunks); "
            "'list' (lists a directory); "
            "'delete' (removes a file/dir); "
            "'mkdir' (creates a directory); "
            "'info' (returns file metadata); "
            "'exists' (returns whether a path exists); "
            "'move' (rename or relocate a file/dir; requires 'destination'); "
            "'find' (grep file CONTENTS recursively; requires 'pattern'); "
            "'search' (find files by NAME pattern; requires 'pattern'); "
            "'chmod' (change permissions/owner/group; pass at least one of 'mode', 'owner', 'group'); "
            "'replace' (find-and-replace text across files; requires 'paths', 'pattern', and 'replacement')."
        ),
    )
    path: str | None = Field(
        default=None,
        description="Absolute path inside the sandbox. Required for all actions except 'replace' (which uses 'paths').",
    )
    content: str | None = Field(
        default=None,
        description="Content to write or append. If omitted for 'write', an empty file is created.",
    )
    binary: bool = Field(
        default=False,
        description="For 'write'/'append': content is base64 and is uploaded as raw bytes. For 'read': return base64.",
    )
    recursive: bool = Field(default=False, description="For action='delete': remove directories recursively.")
    mode: str | None = Field(
        default=None,
        description="Octal permission string for 'chmod' (e.g. '755' to make a script executable).",
    )
    destination: str | None = Field(default=None, description="For action='move': absolute destination path.")
    pattern: str | None = Field(
        default=None,
        description=(
            "For 'find': text matched against file CONTENTS. "
            "For 'search': glob matched against file NAMES (e.g. '*.py'). "
            "For 'replace': text to replace inside files."
        ),
    )
    replacement: str | None = Field(default=None, description="For action='replace': replacement text for 'pattern'.")
    paths: list[str] | None = Field(
        default=None,
        description="For action='replace': absolute file paths in which to replace 'pattern' with 'replacement'.",
    )
    owner: str | None = Field(default=None, description="For action='chmod': new file owner (user name).")
    group: str | None = Field(default=None, description="For action='chmod': new file group.")

    @model_validator(mode="after")
    def _validate_action_args(self) -> Kosa8FileToolSchema:
        if self.action != "replace" and not self.path:
            raise ValueError(f"action={self.action!r} requires 'path'.")
        if self.action == "append" and self.content is None:
            raise ValueError("action='append' requires 'content'.")
        if self.action == "move" and not self.destination:
            raise ValueError("action='move' requires 'destination'.")
        if self.action in ("find", "search") and not self.pattern:
            raise ValueError(f"action={self.action!r} requires 'pattern'.")
        if self.action == "chmod" and not (self.mode or self.owner or self.group):
            raise ValueError("action='chmod' requires at least one of 'mode', 'owner', or 'group'.")
        if self.action == "replace":
            if not self.paths:
                raise ValueError("action='replace' requires 'paths' (list of file paths).")
            if not self.pattern:
                raise ValueError("action='replace' requires 'pattern'.")
            if self.replacement is None:
                raise ValueError("action='replace' requires 'replacement'.")
        return self


class Kosa8FileTool(Kosa8BaseTool):
    """Read, write and manage files inside a kosa8 Cloud sandbox.

    Most useful with `persistent=True` or an explicit `sandbox_id`. In the
    default ephemeral mode, files disappear when the tool call finishes.
    """

    name: str = "kosa8 Sandbox Files"
    description: str = (
        "Perform filesystem operations inside a sealed kosa8 Cloud microVM sandbox: "
        "read, write, append, list, delete, mkdir, info, exists, move, find "
        "(content grep), search (filename glob), chmod (permissions/owner/group), "
        "and replace (bulk find-and-replace across files)."
    )
    args_schema: type_[BaseModel] = Kosa8FileToolSchema

    def _run(
        self,
        action: FileAction,
        path: str | None = None,
        content: str | None = None,
        binary: bool = False,
        recursive: bool = False,
        mode: str | None = None,
        destination: str | None = None,
        pattern: str | None = None,
        replacement: str | None = None,
        paths: list[str] | None = None,
        owner: str | None = None,
        group: str | None = None,
    ) -> Any:
        if action == "replace":
            if not paths or pattern is None or replacement is None:
                raise ValueError("action='replace' requires 'paths', 'pattern', and 'replacement'")
        elif not path:
            raise ValueError(f"action={action!r} requires 'path'")
        sandbox, should_delete = self._acquire_sandbox()
        try:
            files = sandbox.files
            if action == "read":
                return self._read(files, path, binary=binary)
            if action == "write":
                data = self._payload(content or "", binary)
                files.write(path, data)
                return {"status": "written", "path": path, "bytes": len(data)}
            if action == "append":
                data = self._payload(content or "", binary)
                info = files.write(path, data, append=True)
                return {"status": "appended", "path": path, "appended_bytes": len(data), "total_bytes": info.get("size")}
            if action == "list":
                return {"path": path, "entries": [self._entry(e) for e in files.list(path)]}
            if action == "delete":
                files.delete(path, recursive=recursive)
                return {"status": "deleted", "path": path}
            if action == "mkdir":
                files.mkdir(path)
                return {"status": "created", "path": path}
            if action == "info":
                info = self._stat(files, path)
                if info is None:
                    raise FileNotFoundError(f"no such file or folder: {path}")
                return info
            if action == "exists":
                info = self._stat(files, path)
                return {"path": path, "exists": info is not None, "is_dir": bool(info and info["is_dir"])}
            if action == "move":
                command = f"mv -- {shlex.quote(path)} {shlex.quote(destination or '')}"
                return self._shell(sandbox, command, {"status": "moved", "from": path, "to": destination})
            if action == "find":
                return self._find(sandbox, path, pattern or "")
            if action == "search":
                return self._search(sandbox, path, pattern or "")
            if action == "chmod":
                return self._chmod(sandbox, path, mode=mode, owner=owner, group=group)
            if action == "replace":
                return self._replace(files, paths or [], pattern or "", replacement or "")
            raise ValueError(f"Unknown action: {action}")
        finally:
            self._release_sandbox(sandbox, should_delete)

    @staticmethod
    def _payload(content: str, binary: bool) -> bytes:
        return base64.b64decode(content) if binary else content.encode("utf-8")

    @staticmethod
    def _read(files: Any, path: str, *, binary: bool) -> dict[str, Any]:
        data: bytes = files.read(path)
        if not binary:
            try:
                return {"path": path, "encoding": "utf-8", "content": data.decode("utf-8")}
            except UnicodeDecodeError:
                return {
                    "path": path,
                    "encoding": "base64",
                    "content": base64.b64encode(data).decode("ascii"),
                    "note": "File was not valid utf-8; returned as base64.",
                }
        return {"path": path, "encoding": "base64", "content": base64.b64encode(data).decode("ascii")}

    @staticmethod
    def _entry(entry: dict[str, Any]) -> dict[str, Any]:
        mode = entry.get("mode")
        return {
            "name": entry.get("name"),
            "path": entry.get("path"),
            "size": entry.get("size"),
            "is_dir": entry.get("type") == "dir",
            "mode": oct(mode & 0o7777) if isinstance(mode, int) else mode,
            "mod_time": entry.get("mod_time"),
        }

    def _stat(self, files: Any, path: str) -> dict[str, Any] | None:
        from kosa8 import Kosa8NotFoundError

        norm = posixpath.normpath(path)
        parent, name = posixpath.split(norm)
        if not name:  # "/"
            return {"name": "/", "path": "/", "size": 0, "is_dir": True, "mode": None, "mod_time": None}
        try:
            entries = files.list(parent or "/")
        except Kosa8NotFoundError:
            return None
        for e in entries:
            if e.get("name") == name:
                return self._entry(e)
        return None

    @staticmethod
    def _shell(sandbox: Any, command: str, ok: dict[str, Any]) -> dict[str, Any]:
        result = sandbox.exec(command)
        if result.exit_code != 0:
            raise RuntimeError(f"{command!r} failed: exit_code={result.exit_code}, stderr={result.stderr.strip()!r}")
        return ok

    @staticmethod
    def _find(sandbox: Any, path: str, pattern: str) -> dict[str, Any]:
        result = sandbox.exec(f"grep -rnF -- {shlex.quote(pattern)} {shlex.quote(path)}")
        if result.exit_code not in (0, 1):  # grep: 1 means no match
            raise RuntimeError(f"find failed: exit_code={result.exit_code}, stderr={result.stderr.strip()!r}")
        matches = []
        for line in result.stdout.splitlines():
            file, _, rest = line.partition(":")
            lineno, _, text = rest.partition(":")
            matches.append({"file": file, "line": int(lineno) if lineno.isdigit() else None, "content": text})
        return {"path": path, "pattern": pattern, "matches": matches}

    @staticmethod
    def _search(sandbox: Any, path: str, pattern: str) -> dict[str, Any]:
        result = sandbox.exec(f"find {shlex.quote(path)} -name {shlex.quote(pattern)}")
        if result.exit_code != 0:
            raise RuntimeError(f"search failed: exit_code={result.exit_code}, stderr={result.stderr.strip()!r}")
        return {"path": path, "pattern": pattern, "files": [f for f in result.stdout.splitlines() if f]}

    @staticmethod
    def _chmod(sandbox: Any, path: str, *, mode: str | None, owner: str | None, group: str | None) -> dict[str, Any]:
        q = shlex.quote(path)
        steps = []
        out: dict[str, Any] = {"status": "permissions_set", "path": path}
        if mode is not None:
            steps.append(f"chmod {shlex.quote(mode)} {q}")
            out["mode"] = mode
        if owner is not None or group is not None:
            spec = (owner or "") + (f":{group}" if group else "")
            steps.append(f"chown {shlex.quote(spec)} {q}")
            if owner is not None:
                out["owner"] = owner
            if group is not None:
                out["group"] = group
        return Kosa8FileTool._shell(sandbox, " && ".join(steps), out)

    @staticmethod
    def _replace(files: Any, paths: list[str], pattern: str, replacement: str) -> dict[str, Any]:
        results = []
        for p in paths:
            try:
                text = files.read(p).decode("utf-8")
                count = text.count(pattern)
                if count:
                    files.write(p, text.replace(pattern, replacement))
                results.append({"file": p, "success": True, "replacements": count})
            except Exception as exc:
                results.append({"file": p, "success": False, "error": str(exc)})
        return {"pattern": pattern, "replacement": replacement, "results": results}
