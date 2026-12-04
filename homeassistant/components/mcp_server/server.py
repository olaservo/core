"""The Model Context Protocol Server implementation.

The Model Context Protocol python sdk defines a Server API that provides the
MCP message handling logic and error handling. The server implementation provided
here is independent of the lower level transport protocol.

See https://modelcontextprotocol.io/docs/concepts/architecture#implementation-example
"""

from collections.abc import Awaitable, Callable
from dataclasses import replace
import json
import logging
from typing import Any, cast

from mcp import types
from mcp.server import Server, ServerRequestContext
from mcp.shared.exceptions import MCPError
import probatio

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm

from . import agent_extensions as ext
from .const import DOMAIN, STATELESS_LLM_API
from .tasks import TASKS, Owner, ScriptRun, ScriptTasks, TaskParams, UpdateParams
from .types import MCPRequestContext

_LOGGER = logging.getLogger(__name__)

SNAPSHOT_RESOURCE_URI = "homeassistant://assist/context-snapshot"
SNAPSHOT_RESOURCE_MIME_TYPE = "text/plain"
LIVE_CONTEXT_TOOL_NAME = "homeassistant__GetLiveContext"
META_DEVICE_ID = "io.home-assistant/device_id"


def _has_live_context_tool(llm_api: llm.APIInstance) -> bool:
    """Return if the selected API exposes the live context tool."""
    return any(tool.name == LIVE_CONTEXT_TOOL_NAME for tool in llm_api.tools)


def _format_tool(
    tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
) -> types.Tool:
    """Format tool specification."""
    input_schema = probatio.to_openapi(
        tool.parameters,
        custom_serializer=custom_serializer,
        openapi_version="3.1.0",
    )
    mcp_schema: dict[str, Any] = {
        "type": "object",
        "properties": input_schema["properties"],
    }
    # Omitted by to_openapi when the tool has no required parameters.
    if required := input_schema.get("required"):
        mcp_schema["required"] = required
    return types.Tool(
        name=tool.name,
        title=tool.title,
        description=tool.description or "",
        input_schema=mcp_schema,
        annotations=types.ToolAnnotations(
            read_only_hint=tool.annotations.read_only,
            destructive_hint=tool.annotations.destructive,
            idempotent_hint=tool.annotations.idempotent,
            open_world_hint=tool.annotations.open_world,
        ),
    )


async def async_get_api_instance(
    hass: HomeAssistant,
    llm_api_id: str | list[str],
    llm_context: llm.LLMContext,
    read_only: bool,
) -> llm.APIInstance:
    """Get the instance of the LLM API served to MCP clients."""
    # Backwards compatibility with old MCP Server config
    if llm_api_id == STATELESS_LLM_API:
        llm_api_id = llm.LLM_API_ASSIST

    llm_api = await llm.async_get_api(hass, llm_api_id, llm_context)
    if read_only:
        # Removing the tools also blocks calls to them.
        llm_api.tools = [tool for tool in llm_api.tools if tool.annotations.read_only]
    return llm_api


async def create_server(
    hass: HomeAssistant,
    llm_api_id: str | list[str],
    llm_context: llm.LLMContext,
    read_only: bool,
    base_url: str,
    tasks: ScriptTasks | None,
    watch: ext.StateWatch | None,
) -> Server:
    """Create a new Model Context Protocol Server.

    A Model Context Protocol Server object is associated with a single session.
    The MCP SDK handles the details of the protocol. The base URL is the origin
    the client used to reach this instance and is used for absolute URLs.
    """

    async def get_api_instance(
        ctx: ServerRequestContext[Any, MCPRequestContext],
    ) -> llm.APIInstance:
        device_id = device_for(ctx)
        return await async_get_api_instance(
            hass, llm_api_id, replace(llm_context, device_id=device_id), read_only
        )

    async def handle_list_prompts(
        ctx: ServerRequestContext[Any],
        params: types.PaginatedRequestParams | None = None,
    ) -> types.ListPromptsResult:
        llm_api = await get_api_instance(ctx)
        return types.ListPromptsResult(
            prompts=[
                types.Prompt(
                    name=llm_api.api.name,
                    description=f"Default prompt for Home Assistant {llm_api.api.name} API",
                )
            ]
        )

    async def handle_get_prompt(
        ctx: ServerRequestContext[Any],
        params: types.GetPromptRequestParams,
    ) -> types.GetPromptResult:
        llm_api = await get_api_instance(ctx)
        if params.name != llm_api.api.name:
            raise ValueError(f"Unknown prompt: {params.name}")

        return types.GetPromptResult(
            description=f"Default prompt for Home Assistant {llm_api.api.name} API",
            messages=[
                types.PromptMessage(
                    role="assistant",
                    content=types.TextContent(
                        type="text",
                        text=llm_api.api_prompt,
                    ),
                )
            ],
        )

    async def handle_list_resources(
        ctx: ServerRequestContext[Any],
        params: types.PaginatedRequestParams | None = None,
    ) -> types.ListResourcesResult:
        llm_api = await get_api_instance(ctx)
        if not _has_live_context_tool(llm_api):
            return types.ListResourcesResult(resources=[])

        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    uri=SNAPSHOT_RESOURCE_URI,
                    name="assist_context_snapshot",
                    title="Assist context snapshot",
                    description=(
                        "A snapshot of the current Assist context, matching the"
                        " existing homeassistant__GetLiveContext tool output."
                    ),
                    mime_type=SNAPSHOT_RESOURCE_MIME_TYPE,
                )
            ]
        )

    async def handle_read_resource(
        ctx: ServerRequestContext[Any],
        params: types.ReadResourceRequestParams,
    ) -> types.ReadResourceResult:
        uri = params.uri
        if tasks is not None and str(uri) == ext.URI:
            if not _has_live_context_tool(await get_api_instance(ctx)):
                raise MCPError(code=-32602, message="Unknown skill resource")
            return types.ReadResourceResult(
                contents=[
                    types.TextResourceContents(
                        uri=ext.URI, mime_type="text/markdown", text=ext.BODY
                    )
                ]
            )
        if str(uri) != SNAPSHOT_RESOURCE_URI:
            raise ValueError(f"Unknown resource: {uri}")

        llm_api = await get_api_instance(ctx)
        if not _has_live_context_tool(llm_api):
            raise ValueError(f"Unknown resource: {uri}")

        tool_response = await llm_api.async_call_tool(
            llm.ToolInput(tool_name=LIVE_CONTEXT_TOOL_NAME, tool_args={})
        )
        if tool_response.error:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="snapshot_error",
            )

        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=SNAPSHOT_RESOURCE_URI,
                    mime_type=SNAPSHOT_RESOURCE_MIME_TYPE,
                    text=cast(str, tool_response.data["result"]),
                )
            ]
        )

    async def list_tools(
        ctx: ServerRequestContext[Any],
        params: types.PaginatedRequestParams | None = None,
    ) -> types.ListToolsResult:
        """List available time tools."""
        llm_api = await get_api_instance(ctx)
        return types.ListToolsResult(
            tools=[
                _format_tool(tool, llm_api.custom_serializer) for tool in llm_api.tools
            ]
        )

    async def call_tool(
        ctx: ServerRequestContext[Any],
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult | dict[str, Any]:
        """Handle calling tools."""
        llm_api = await get_api_instance(ctx)
        tool_input = llm.ToolInput(
            tool_name=params.name, tool_args=params.arguments or {}
        )
        _LOGGER.debug("Tool call: %s(%s)", tool_input.tool_name, tool_input.tool_args)

        tool = next((t for t in llm_api.tools if t.name == params.name), None)
        if isinstance(tool, llm.NamespacedTool):
            tool = tool.tool
        if (
            tasks is not None
            and isinstance(tool, llm.ActionTool)
            and tool.integration == "script"
            and supports_tasks(ctx)
        ):
            return await tasks.async_start(
                hass, owner(ctx), params.name, lambda: invoke(llm_api, tool_input)
            )
        return await invoke(llm_api, tool_input)

    def owner(ctx: ServerRequestContext[Any]) -> Owner:
        if llm_context.context is None or not (user_id := llm_context.context.user_id):
            raise MCPError(code=-32602, message="Authenticated task owner required")
        apis = (llm_api_id,) if isinstance(llm_api_id, str) else tuple(llm_api_id)
        return user_id, apis, read_only, device_for(ctx)

    server = Server[Any](
        name="home-assistant",
        icons=[
            types.Icon(
                src=f"{base_url}/static/icons/favicon-192x192.png",
                mime_type="image/png",
                sizes=["192x192"],
            )
        ],
        on_list_prompts=handle_list_prompts,
        on_get_prompt=handle_get_prompt,
        on_list_resources=handle_list_resources,
        on_read_resource=handle_read_resource,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
    if tasks is None or watch is None:
        return server
    register_tasks(server, tasks, owner, get_api_instance)
    register_assist_extensions(
        server, hass, llm_context, llm_api_id, get_api_instance, watch
    )
    return server


def device_for(ctx: ServerRequestContext[Any, MCPRequestContext]) -> str | None:
    """Resolve the caller device for this request."""
    device_id: object = ctx.request.device_id if ctx.request is not None else None
    # Request metadata is authoritative, including an explicit null device ID.
    if ctx.meta is not None:
        device_id = ctx.meta.get(META_DEVICE_ID, device_id)
    if device_id is not None and not isinstance(device_id, str):
        raise ValueError(f"{META_DEVICE_ID} must be a string")

    return device_id


async def invoke(
    llm_api: llm.APIInstance, tool_input: llm.ToolInput
) -> types.CallToolResult:
    """Invoke the tool using the caller's selected API."""
    try:
        tool_response = await llm_api.async_call_tool(tool_input)
    except (HomeAssistantError, probatio.Invalid) as e:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Error calling tool: {e}")],
            is_error=True,
        )
    return types.CallToolResult(
        content=[
            types.TextContent(
                type="text",
                text=json.dumps(tool_response.data, ensure_ascii=False),
            )
        ],
        is_error=tool_response.error,
    )


def supports_tasks(ctx: ServerRequestContext[Any]) -> bool:
    """Check the task declaration on this request."""
    capabilities = ctx.session.client_capabilities
    return bool(
        capabilities and capabilities.extensions and TASKS in capabilities.extensions
    )


def register_tasks(
    server: Server,
    tasks: ScriptTasks,
    owner: Callable[[ServerRequestContext[Any]], Owner],
    get_api_instance: Callable[[ServerRequestContext[Any]], Awaitable[llm.APIInstance]],
) -> None:
    """Register operations on stored script calls."""

    async def find_run(ctx: ServerRequestContext[Any], task_id: str) -> ScriptRun:
        if not supports_tasks(ctx):
            raise MCPError(
                code=-32021,
                message="Missing required client capability",
                data={"requiredCapabilities": {"extensions": {TASKS: {}}}},
            )
        run = tasks.runs.get(task_id)
        if (
            run is None
            or run.owner != owner(ctx)
            or not any(
                tool.name == run.tool for tool in (await get_api_instance(ctx)).tools
            )
        ):
            raise MCPError(code=-32602, message="Unknown task")
        return run

    async def get_task(
        ctx: ServerRequestContext[Any], params: TaskParams
    ) -> dict[str, Any]:
        return (await find_run(ctx, params.task_id)).describe(params.task_id)

    async def cancel_task(
        ctx: ServerRequestContext[Any], params: TaskParams
    ) -> dict[str, Any]:
        (await find_run(ctx, params.task_id)).worker.cancel()
        return {"resultType": "complete"}

    async def update_task(
        ctx: ServerRequestContext[Any], params: UpdateParams
    ) -> dict[str, Any]:
        await find_run(ctx, params.task_id)
        return {"resultType": "complete"}

    server.extensions[TASKS] = {}
    server.add_request_handler("tasks/get", TaskParams, get_task)
    server.add_request_handler("tasks/cancel", TaskParams, cancel_task)
    server.add_request_handler("tasks/update", UpdateParams, update_task)


def register_assist_extensions(
    server: Server,
    hass: HomeAssistant,
    llm_context: llm.LLMContext,
    llm_api_id: str | list[str],
    get_api_instance: Callable[[ServerRequestContext[Any]], Awaitable[llm.APIInstance]],
    watch: ext.StateWatch,
) -> None:
    """Register discovery and polling for the active Assist context."""

    async def list_skills(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams
    ) -> dict[str, Any]:
        available = _has_live_context_tool(await get_api_instance(ctx))
        return {
            "skills": [ext.MANIFEST] if available else [],
            "ttlMs": 0,
            "cacheScope": "private",
        }

    async def get_skill(
        ctx: ServerRequestContext[Any], params: types.ReadResourceRequestParams
    ) -> dict[str, Any]:
        if str(params.uri) != ext.URI or not _has_live_context_tool(
            await get_api_instance(ctx)
        ):
            raise MCPError(code=-32602, message="Unknown skill")
        return {"skill": ext.MANIFEST, "ttlMs": 0, "cacheScope": "private"}

    configured = [llm_api_id] if isinstance(llm_api_id, str) else llm_api_id
    offers_assist = bool(
        {STATELESS_LLM_API, llm.LLM_API_ASSIST}.intersection(configured)
    )

    async def list_events(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams
    ) -> dict[str, Any]:
        return {"events": [ext.EVENT]}

    async def poll_event(
        ctx: ServerRequestContext[Any], params: ext.PollParams
    ) -> dict[str, Any]:
        if params.name != ext.EVENT_NAME:
            raise MCPError(code=-32023, message="Unknown event")
        return await ext.poll_state(
            hass,
            watch,
            llm_context.context.user_id if llm_context.context else None,
            params,
        )

    server.extensions[ext.SKILLS] = {}
    server.add_request_handler("skills/list", types.PaginatedRequestParams, list_skills)
    server.add_request_handler("skills/get", types.ReadResourceRequestParams, get_skill)
    if not offers_assist:
        return
    server.extensions[ext.EVENTS] = {}
    server.add_request_handler("events/list", types.PaginatedRequestParams, list_events)
    server.add_request_handler("events/poll", ext.PollParams, poll_event)
