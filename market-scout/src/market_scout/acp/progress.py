"""Normalized provider telemetry with no prompt, query, or response bodies."""

import re
import time
from typing import Any, Callable


class ProviderProgress:
    def __init__(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
        provider: str,
        transport: str,
        timeout: float,
        started: float,
    ) -> None:
        self.callback = callback
        self.provider = provider
        self.transport = transport
        self.timeout = timeout
        self.started = self.last_activity = started
        self.operation = ""
        self.request_id: int | None = None
        self.model = ""
        self.response_started = False
        self.tools: dict[str, tuple[int, str]] = {}

    def request(self, operation: str, request_id: int | None = None) -> None:
        self.operation = operation
        self.request_id = request_id

    def activity(self) -> None:
        self.last_activity = time.monotonic()

    def record(self, phase: str, message: str, **fields: Any) -> None:
        if self.callback is None:
            return
        now = time.monotonic()
        self.callback({
            "type": "provider_progress",
            "message": message,
            "data": {
                "phase": phase,
                "provider": self.provider,
                "transport": self.transport,
                "operation": self.operation,
                "request_id": self.request_id,
                "model": self.model,
                "elapsed_seconds": round(now - self.started, 2),
                "idle_seconds": round(now - self.last_activity, 2),
                "active_tools": sum(state in {"pending", "in_progress"} for _, state in self.tools.values()),
                **fields,
            },
        })

    def set_model(self, model: str | None) -> None:
        if isinstance(model, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}", model):
            self.model = model

    def first_response(self) -> None:
        if not self.response_started:
            self.response_started = True
            self.record("response_started", "Provider response started")

    def tool(self, tool_id: str, kind: str, status: str) -> None:
        if kind not in {"search", "fetch"} or status not in {
            "pending", "in_progress", "completed", "failed", "cancelled", "canceled",
        }:
            return
        previous = self.tools.get(tool_id)
        if previous and previous[1] == status:
            return
        ordinal = previous[0] if previous else len(self.tools) + 1
        self.tools[tool_id] = (ordinal, status)
        label = "Web search" if kind == "search" else "Page retrieval"
        self.record(
            "tool", f"{label} {ordinal} {status.replace('_', ' ')}",
            tool_kind=kind, tool_status=status, tool_number=ordinal,
        )

    def timed_out(self) -> None:
        self.record("timeout", "Provider timed out", timeout_seconds=self.timeout)
