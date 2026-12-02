"""Shared sandbox lifecycle for the kosa8 CrewAI tools."""

from __future__ import annotations

import atexit
import logging
import os
import threading
from typing import Any, ClassVar

from crewai.tools import BaseTool, EnvVar
from pydantic import ConfigDict, Field, PrivateAttr

logger = logging.getLogger(__name__)

DEFAULT_LABELS: dict[str, str] = {"integration": "crewai"}


class Kosa8BaseTool(BaseTool):
    """Shared base for tools that act on a kosa8 Cloud sandbox.

    Lifecycle modes:
      - persistent=False (default): create a fresh sandbox per `_run` call and
        delete it when the call returns. Nothing leaks if the agent forgets
        cleanup.
      - persistent=True: lazily create one sandbox on first use, cache it on
        the instance, and delete it at process exit (or on `close()`). Files
        and installed packages carry over between calls.
      - sandbox_id=<existing>: attach to a sandbox the caller already owns.
        Never deleted by the tool.

    Every sandbox the tool creates also gets a `ttl_s` lifetime, so kosa8
    Cloud deletes it even if the process dies before cleanup runs.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    package_dependencies: list[str] = Field(default_factory=lambda: ["kosa8"])

    api_key: str | None = Field(
        default_factory=lambda: os.getenv("KOSA8_API_KEY"),
        description="kosa8 Cloud API key (k8c_live_...). Falls back to KOSA8_API_KEY, then the key `kosa8 login` saved.",
        json_schema_extra={"required": False},
    )
    base_url: str | None = Field(
        default_factory=lambda: os.getenv("KOSA8_CLOUD_URL"),
        description="kosa8 Cloud API address. Falls back to KOSA8_CLOUD_URL, then https://api.kosa8.com.",
        json_schema_extra={"required": False},
    )

    persistent: bool = Field(
        default=False,
        description=(
            "If True, reuse one sandbox across all calls to this tool instance "
            "and delete it at process exit. Default False creates and deletes a "
            "fresh sandbox per call."
        ),
    )
    sandbox_id: str | None = Field(
        default=None,
        description=(
            "Attach to an existing sandbox by id instead of creating a new one. The tool will never delete a sandbox it did not create."
        ),
    )
    template: str | None = Field(
        default="python",
        description="kosa8 template for sandboxes the tool creates (the `python` template has python3).",
    )
    ttl_s: int | None = Field(
        default=3600,
        description=(
            "Lifetime in seconds for sandboxes the tool creates: kosa8 Cloud "
            "deletes the sandbox this long after it starts, even if cleanup "
            "never runs. None leaves it to the account default."
        ),
    )
    labels: dict[str, str] | None = Field(
        default=None,
        description="Labels stored on sandboxes the tool creates, merged over {'integration': 'crewai'}.",
    )
    create_params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Extra keyword arguments forwarded to kosa8 `cloud.sandboxes.create` "
            "(e.g. size, image, region, env, egress, secrets, persistent)."
        ),
    )
    workdir: str = Field(
        default="/workspace",
        description="Directory commands start in when no cwd is given. Files under /workspace persist for the sandbox's life.",
    )

    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="KOSA8_API_KEY",
                description="API key for kosa8 Cloud sandboxes (create one at https://app.kosa8.com)",
                required=True,
            ),
            EnvVar(
                name="KOSA8_CLOUD_URL",
                description="kosa8 Cloud API address (optional)",
                required=False,
            ),
        ]
    )

    _client: Any | None = PrivateAttr(default=None)
    _persistent_sandbox: Any | None = PrivateAttr(default=None)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _cleanup_registered: bool = PrivateAttr(default=False)

    # Python tools need kosa8's long-lived container for their stateful kernel.
    _requires_persistent_container: ClassVar[bool] = False

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import kosa8
        except ImportError as exc:  # pragma: no cover - kosa8 is a dependency
            raise ImportError("The 'kosa8' package is required for kosa8 sandbox tools. Install it with: pip install kosa8") from exc
        self._client = kosa8.Cloud(self.api_key, base_url=self.base_url)
        return self._client

    def _create_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.template is not None:
            kwargs["template"] = self.template
        if self.ttl_s is not None:
            kwargs["ttl_s"] = self.ttl_s
        kwargs["labels"] = {**DEFAULT_LABELS, **(self.labels or {})}
        if self._requires_persistent_container:
            kwargs["persistent"] = True
        extra = dict(self.create_params or {})
        if "labels" in extra:
            kwargs["labels"] = {**kwargs["labels"], **(extra.pop("labels") or {})}
        kwargs.update(extra)
        return kwargs

    def _create_sandbox(self) -> Any:
        return self._get_client().sandboxes.create(**self._create_kwargs())

    def _acquire_sandbox(self) -> tuple[Any, bool]:
        """Return (sandbox, should_delete_after_use)."""
        if self.sandbox_id:
            return self._get_client().sandboxes.get(self.sandbox_id), False

        if self.persistent:
            with self._lock:
                if self._persistent_sandbox is None:
                    self._persistent_sandbox = self._create_sandbox()
                    if not self._cleanup_registered:
                        atexit.register(self.close)
                        self._cleanup_registered = True
                return self._persistent_sandbox, False

        return self._create_sandbox(), True

    def _release_sandbox(self, sandbox: Any, should_delete: bool) -> None:
        if not should_delete:
            return
        try:
            sandbox.delete()
        except Exception:
            logger.warning(
                "Could not delete kosa8 sandbox %s after use; its ttl_s will remove it.",
                getattr(sandbox, "id", "?"),
                exc_info=True,
            )

    def close(self) -> None:
        """Delete the cached persistent sandbox if one exists."""
        with self._lock:
            sandbox = self._persistent_sandbox
            self._persistent_sandbox = None
        if sandbox is None:
            return
        try:
            sandbox.delete()
        except Exception:
            logger.warning(
                "Could not delete persistent kosa8 sandbox %s at close(); its ttl_s will remove it.",
                getattr(sandbox, "id", "?"),
                exc_info=True,
            )

    @property
    def active_sandbox_id(self) -> str | None:
        """The id of the sandbox this tool is bound to, if any.

        Returns the attached `sandbox_id`, the id of the lazily created
        persistent sandbox once a call has created it, or None in ephemeral
        mode. Use it to share one sandbox between tools:

            exec_tool = Kosa8ExecTool(persistent=True)
            exec_tool.run(command="pip install httpx")
            file_tool = Kosa8FileTool(sandbox_id=exec_tool.active_sandbox_id)
        """
        if self.sandbox_id:
            return self.sandbox_id
        with self._lock:
            sandbox = self._persistent_sandbox
        if sandbox is None:
            return None
        return getattr(sandbox, "id", None)
