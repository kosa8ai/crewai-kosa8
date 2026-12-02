# Changelog

## 0.1.0

- First version: `Kosa8ExecTool`, `Kosa8PythonTool` and `Kosa8FileTool`, shaped like the E2B and Daytona sandbox tools in `crewai-tools`, on a shared `Kosa8BaseTool`.
- Ephemeral (default), persistent and attach lifecycles; every sandbox the tools create gets a `ttl_s` lifetime (default 3600 s) and an `integration: crewai` label.
- Python runs in kosa8's stateful code kernel, falling back to a `python3` script on an attached sandbox without a persistent container.
- File actions: read, write, append, list, delete, mkdir, info, exists, move, find, search, chmod, replace.
