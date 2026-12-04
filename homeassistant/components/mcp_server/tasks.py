"""Request-independent storage for exposed script calls."""

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from mcp import types
from mcp.shared.exceptions import MCPError

from homeassistant.core import HomeAssistant

TASKS = "io.modelcontextprotocol/tasks"
RETENTION = 300
MAX_TASKS = 128
type Owner = tuple[str, tuple[str, ...], bool, str | None]


class TaskParams(types.RequestParams):
    """Identify an existing script call."""

    task_id: str


class UpdateParams(TaskParams):
    """Responses to outstanding input requests."""

    input_responses: dict[str, Any]


@dataclass
class ScriptRun:
    """State of a script call owned by one authenticated caller."""

    owner: Owner
    tool: str
    created: datetime
    updated: datetime
    worker: asyncio.Task[types.CallToolResult]
    expiry: asyncio.TimerHandle | None = None

    def describe(self, task_id: str, *, creating: bool = False) -> dict[str, Any]:
        """Build a Tasks extension response."""
        data = {
            "taskId": task_id,
            "createdAt": self.created.isoformat(),
            "lastUpdatedAt": self.updated.isoformat(),
            "ttlMs": None,
            "pollIntervalMs": 2000,
            "resultType": "task" if creating else "complete",
        }
        if not self.worker.done():
            return {**data, "status": "working"}
        data["ttlMs"] = int(
            ((self.updated - self.created).total_seconds() + RETENTION) * 1000
        )
        if self.worker.cancelled():
            return {**data, "status": "cancelled"}
        if self.worker.exception():
            return {
                **data,
                "status": "failed",
                "error": {"code": -32603, "message": "Script call failed"},
            }
        return {
            **data,
            "status": "completed",
            "result": self.worker.result().model_dump(
                mode="json", by_alias=True, exclude_none=True
            ),
        }


class ScriptTasks:
    """Track work across HTTP requests until entry unload."""

    def __init__(self) -> None:
        """Initialize the task store."""
        self.runs: dict[str, ScriptRun] = {}

    async def async_start(
        self,
        hass: HomeAssistant,
        owner: Owner,
        tool: str,
        invoke: Callable[[], Coroutine[Any, Any, types.CallToolResult]],
    ) -> types.CallToolResult | dict[str, Any]:
        """Schedule a script once and retain its handle."""
        if len(self.runs) >= MAX_TASKS:
            raise MCPError(code=-32025, message="Script task capacity reached")
        task_id = uuid4().hex
        created = datetime.now(UTC)
        worker = hass.async_create_background_task(
            invoke(), f"MCP script {task_id}", eager_start=False
        )
        run = self.runs[task_id] = ScriptRun(owner, tool, created, created, worker)

        def finished(task: asyncio.Task[types.CallToolResult]) -> None:
            if not task.cancelled():
                task.exception()
            if task_id in self.runs:
                run.updated = datetime.now(UTC)
                run.expiry = hass.loop.call_later(
                    RETENTION, self.runs.pop, task_id, None
                )

        worker.add_done_callback(finished)
        # Fast scripts finish in the original response, saving a status round trip.
        done, _ = await asyncio.wait({worker}, timeout=0.25)
        if done:
            self.runs.pop(task_id, None)
            if run.expiry:
                run.expiry.cancel()
            return worker.result()
        return run.describe(task_id, creating=True)

    def close(self) -> None:
        """Release results and signal running calls on unload."""
        for run in self.runs.values():
            if run.expiry:
                run.expiry.cancel()
            run.worker.cancel()
        self.runs.clear()
