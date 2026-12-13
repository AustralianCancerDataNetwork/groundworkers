from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from difflib import get_close_matches
from functools import partial, wraps
from threading import Lock, Thread
from types import MappingProxyType
from typing import Annotated, Any, Literal, get_args, get_origin, get_type_hints
from weakref import finalize

from anyio import CapacityLimiter
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, ValidationError, validate_call

from groundworkers.base.effects import AppendDestinationError, ToolEffectPolicy
from groundworkers.base.errors import (
    ERROR_CODES,
    GroundworkersError,
    exception_chain,
    internal_error_response,
    is_query_canceled,
    is_retryable,
    query_timeout_error,
    scrub_error_message,
)
from groundworkers.base.replies import ReplyStatus, ToolReply
from groundworkers.base.workers import (
    TOOL_WORKER_LIMIT,
    run_blocking,
    tool_worker_limiter,
)
from groundworkers.server_instructions import build_instructions
from groundworkers.toolsets import (
    Backend,
    CostClass,
    DataClass,
    EffectClass,
    ToolMeta,
    select_tools,
)

logger = logging.getLogger(__name__)
_REPLY_STATUSES = frozenset(get_args(ReplyStatus))

_READ_ONLY_TOOL_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

_EFFECT_ANNOTATIONS: dict[EffectClass | None, ToolAnnotations | None] = {
    "read": _READ_ONLY_TOOL_ANNOTATIONS,
    "append": _READ_ONLY_TOOL_ANNOTATIONS.model_copy(update={"readOnlyHint": False}),
    None: None,
}


@dataclass(frozen=True)
class _MCPCallValidation:
    tool_manager: Any
    call_tool: Callable[..., Awaitable[Any]]
    reply_tools: frozenset[str]
    server: Any

    async def __call__(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
        convert_result: bool = False,
    ) -> Any:
        tool = self.tool_manager.get_tool(name)
        if error := await self._access_error(name, tool):
            return error
        argument_error = _undeclared_argument_error(tool, arguments)
        if argument_error is not None:
            return self._error_result(name, argument_error)
        try:
            result = await self.call_tool(
                name,
                arguments,
                context=context,
                convert_result=False,
            )
        except Exception as exc:
            error_body = _argument_validation_body(exc, tool)
            if error_body is None:
                raise
            return self._error_result(name, error_body)
        if _is_tool_error(result):
            return self._error_result(
                name, _sanitise_tool_result(result, tool_name=name)
            )
        if name in self.reply_tools and tool is not None:
            result = _effective_defaults(result, tool, arguments)
        if convert_result and tool is not None:
            try:
                converted = tool.fn_metadata.convert_result(result)
                if name in self.reply_tools:
                    content, _ = converted
                    return CallToolResult(content=content, structuredContent=result)
                return converted
            except ValidationError as exc:
                return self._error_result(
                    name,
                    internal_error_response(
                        exc,
                        logger=logger,
                        boundary=f"mcp.output.{name}",
                    ),
                )
        return result

    def _error_result(self, name: str, error: dict[str, Any]) -> CallToolResult:
        if name in self.reply_tools:
            error = _reply_error_fields(error)
        return _mcp_error_result(error)

    async def _access_error(self, name: str, tool: Any) -> Any:
        if self.server is None:
            return None
        if error := self.server._tool_effect_error(name):
            return self._error_result(name, error.to_dict())
        if tool is not None:
            return await _health_call_error(
                name, self.server, reply_contract=name in self.reply_tools
            )
        return None


_SUBSCHEMA_KEYS = frozenset({"items", "additionalProperties", "not"})
_SUBSCHEMA_LIST_KEYS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})


def _without_generated_titles(schema: Any, generated: str | None = None) -> Any:
    """Drop ``title`` where it only restates a name pydantic derived it from.

    Pydantic titles each property after its name (``active_only`` becomes
    ``"Active Only"``), each ``$defs`` entry after its key, and the argument model
    ``<function>Arguments``. Those titles repeat what the schema already says and
    cost model context. A title that differs from the generated form is kept.
    """
    if not isinstance(schema, dict):
        return schema
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str) and value == generated:
            continue
        if key == "properties" and isinstance(value, dict):
            result[key] = {
                name: _without_generated_titles(
                    sub, name.title().replace("_", " ")
                )
                for name, sub in value.items()
            }
        elif key == "$defs" and isinstance(value, dict):
            result[key] = {
                name: _without_generated_titles(sub, name) for name, sub in value.items()
            }
        elif key in _SUBSCHEMA_KEYS:
            result[key] = _without_generated_titles(value)
        elif key in _SUBSCHEMA_LIST_KEYS and isinstance(value, list):
            result[key] = [_without_generated_titles(item) for item in value]
        else:
            result[key] = value
    return result


def _drop_generated_schema_titles(app: Any) -> None:
    tool_manager = getattr(app, "_tool_manager", None)
    if tool_manager is None:
        return
    for tool in tool_manager.list_tools():
        root_title = tool.parameters.get("title")
        tool.parameters = _without_generated_titles(
            tool.parameters,
            root_title if isinstance(root_title, str) and root_title.endswith("Arguments") else None,
        )


def _install_mcp_argument_validation(
    app: Any,
    *,
    reply_tools: Collection[str] = (),
    server: Any = None,
) -> Any:
    """Validate calls and apply live health decisions at the MCP boundary."""
    tool_manager = getattr(app, "_tool_manager", None)
    if tool_manager is None:
        return app

    tool_manager.call_tool = _MCPCallValidation(
        tool_manager,
        tool_manager.call_tool,
        frozenset(reply_tools),
        server,
    )
    if server is not None and server.health_monitor is not None:
        app.list_tools = partial(_list_tools_with_health, app.list_tools, server)
        app._mcp_server.list_tools()(app.list_tools)
    return app


async def _list_tools_with_health(list_tools: Callable[..., Awaitable[Any]], server: Any):
    tools = await list_tools()
    health = await server.health_monitor.get_all()
    hidden = server.health_hidden_tool_reasons(health)
    return [tool for tool in tools if tool.name not in hidden]


async def _health_call_error(
    name: str, server: Any, *, reply_contract: bool = False
) -> Any:
    """Return an MCP error when a declared tool dependency is unavailable."""
    if server.health_monitor is None:
        return None
    metadata = server._tool_metadata.get(name)
    if metadata is None or not metadata.required_backends:
        return None
    monitor = server.health_monitor
    backends = sorted(
        backend for backend in metadata.required_backends if backend in monitor.probes
    )
    # Refresh only this tool's backends, so a call never waits on unrelated probes.
    results = await asyncio.gather(*(monitor.get(backend) for backend in backends))
    unavailable = [
        (backend, result)
        for backend, result in zip(backends, results, strict=True)
        if not result.available
    ]
    if not unavailable:
        return None
    backend, result = unavailable[0]
    error = GroundworkersError(
        "BACKEND_UNAVAIL",
        f"{backend} backend is unavailable: {result.detail or 'probe failed'}",
    )
    payload = error.to_dict()
    return _mcp_error_result(
        _reply_error_fields(payload) if reply_contract else payload
    )


def _undeclared_argument_error(
    tool: Any, arguments: dict[str, Any]
) -> dict[str, Any] | None:
    if tool is None:
        return None
    fields = tool.fn_metadata.arg_model.model_fields
    declared = {field.alias or name for name, field in fields.items()}
    undeclared = sorted(set(arguments) - declared)
    if not undeclared:
        return None
    details = []
    for argument in undeclared:
        matches = get_close_matches(argument, sorted(declared))
        detail = f"{argument} (did you mean '{matches[0]}'?)" if matches else argument
        details.append(detail)
    return GroundworkersError(
        "INVALID_INPUT",
        "Undeclared tool argument(s): " + ", ".join(details),
        target=undeclared[0],
    ).to_dict()


def _argument_validation_body(exc: Exception, tool: Any) -> dict[str, Any] | None:
    if tool is None:
        return None
    validation = next(
        (item for item in exception_chain(exc) if isinstance(item, ValidationError)),
        None,
    )
    if validation is None or validation.title != tool.fn_metadata.arg_model.__name__:
        return None
    return _validation_error_body(validation)


def _validation_error_body(exc: ValidationError) -> dict[str, Any]:
    errors = exc.errors(include_input=False, include_url=False)
    messages = [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in errors
    ]
    target = ".".join(str(part) for part in errors[0]["loc"]) if errors else None
    return GroundworkersError(
        "INVALID_INPUT",
        "; ".join(messages) or "The supplied arguments are invalid.",
        target=target,
    ).to_dict()


def _is_tool_error(result: Any) -> bool:
    return isinstance(result, dict) and result.get("error") is True


def _reply_error_fields(error: dict[str, Any]) -> dict[str, Any]:
    hint = (
        "Check the tool's argument names and bounds."
        if error["code"] == "INVALID_INPUT"
        else None
    )
    return {"target": None, "hint": hint, **error}


def _mcp_error_result(payload: dict[str, Any]) -> CallToolResult:
    """Return a sanitized tool error through MCP's execution-error channel."""
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, indent=2))],
        isError=True,
    )


def _effective_defaults(
    payload: dict[str, Any], tool: Any, arguments: dict[str, Any]
) -> dict[str, Any]:
    """Echo defaults omitted by the caller for tools returning a status field."""
    effective = dict(payload.get("effective_params") or {})
    fields = tool.fn_metadata.arg_model.model_fields
    for name, field in fields.items():
        alias = field.alias or name
        if alias in arguments or name in arguments or field.is_required():
            continue
        try:
            value = field.get_default(call_default_factory=True)
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        if value is None:
            continue
        effective.setdefault(alias, value)
    updated = dict(payload)
    if effective:
        updated["effective_params"] = effective
    else:
        updated.pop("effective_params", None)
    return updated


@dataclass(frozen=True)
class PromptArgument:
    """One explicitly advertised string argument for an MCP prompt."""

    name: str
    description: str | None = None
    required: bool = False


@dataclass(frozen=True)
class _RegisteredPrompt:
    """Transport-neutral prompt registration retained until ``run()``."""

    func: Callable[..., Any]
    title: str | None
    description: str | None
    arguments: tuple[PromptArgument, ...] | None


def _callable_name(func: Callable[..., Any]) -> str:
    """Registration name for a decorated callable.

    Decorators are applied to plain functions, which always carry ``__name__``.
    The fallback keeps partials and other ``__name__``-less callables registrable
    rather than raising at import time.
    """
    return getattr(func, "__name__", None) or repr(func)


def _close_call_runner(runner: asyncio.Runner) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        runner.close()
    else:
        Thread(target=runner.close, daemon=True).start()


async def _await_result(result: Awaitable[Any]) -> Any:
    return await result


class GroundworkersMCPServer:
    def __init__(self, name: str, *, effect_policy: ToolEffectPolicy | None = None) -> None:
        self.name = name
        self._initialize_tool_registry()
        self.effect_policy = effect_policy or ToolEffectPolicy()
        self._call_runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)
        self._call_lock = Lock()
        finalize(self, _close_call_runner, self._call_runner)

    def _initialize_tool_registry(self) -> None:
        self._tools: dict[str, Callable[..., Any]] = {}
        self._tool_annotations: dict[str, ToolAnnotations | None] = {}
        self._tool_metadata: dict[str, ToolMeta] = {}
        self._reply_contract_tools: set[str] = set()
        self._disabled_cost_classes: dict[str, str] = {}
        self._disabled_data_classes: dict[str, str] = {}
        self._disabled_effect_classes: dict[str, str] = {}
        self._registration_toolsets: frozenset[str] = frozenset()
        self._resolve_write_target: Callable[[str], str] | None = None
        self._prompts: dict[str, _RegisteredPrompt] = {}
        self._resources: dict[str, tuple[Callable[..., Any], str | None]] = {}

    @property
    def health_monitor(self) -> Any:
        return getattr(self, "_health_monitor", None)

    @health_monitor.setter
    def health_monitor(self, monitor: Any) -> None:
        self._health_monitor = monitor

    def tool(
        self,
        name: str | None = None,
        *,
        toolsets: Collection[str] = (),
        annotations: ToolAnnotations | None = None,
        result_model: type[BaseModel] | None = None,
        required_backends: Collection[Backend] | None = None,
        cost_class: CostClass | None = None,
        data_class: DataClass | None = None,
        record_level_input: bool = False,
        effect_class: EffectClass | None = None,
        writes_to: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or _callable_name(func)
            effect = effect_class if self._registration_toolsets else effect_class or "read"
            derived = _EFFECT_ANNOTATIONS[effect]
            if annotations is not None and any(
                value != getattr(derived or _READ_ONLY_TOOL_ANNOTATIONS, field)
                for field, value in annotations.model_dump(exclude_none=True).items()
            ):
                raise ValueError(
                    "Tool annotations contradict those derived by the host. "
                    "Declare effect_class and let the host set the annotations."
                )
            target, exclusion = self._write_target(effect, writes_to, result_model)
            guarded = _guard_tool(
                func, tool_name, result_model, partial(self._tool_execution, tool_name), effect
            )
            self._tools[tool_name] = guarded
            self._tool_annotations[tool_name] = derived
            metadata = ToolMeta(
                frozenset(toolsets),
                frozenset(required_backends) if required_backends is not None else None,
                cost_class,
                data_class,
                record_level_input,
                effect,
                target,
                exclusion,
            )
            self._tool_metadata[tool_name] = self._tool_meta(metadata)
            if result_model is not None and issubclass(result_model, ToolReply):
                self._reply_contract_tools.add(tool_name)
            else:
                self._reply_contract_tools.discard(tool_name)
            return guarded

        return decorator

    def _tool_meta(self, metadata: ToolMeta) -> ToolMeta:
        """Freeze explicit toolsets or inherit the current registration default."""
        return ToolMeta(
            metadata.toolsets or self._registration_toolsets,
            metadata.required_backends,
            metadata.cost_class,
            metadata.data_class,
            metadata.record_level_input,
            metadata.effect_class,
            metadata.writes_to,
            metadata.write_exclusion_reason,
        )

    def _write_target(
        self,
        effect: EffectClass | None,
        field: str | None,
        result_model: type[BaseModel] | None,
    ) -> tuple[str | None, str | None]:
        if effect != "append":
            if field is not None:
                raise ValueError("writes_to requires effect_class='append'.")
            return None, None
        if not field or self._resolve_write_target is None:
            raise ValueError("Append tools require a registered plugin database field.")
        if result_model is None or not issubclass(result_model, ToolReply):
            raise ValueError("Append tools require a structured append reply.")
        if "receipt" not in result_model.model_fields and not any(
            _is_append_item_list(field.annotation)
            for field in result_model.model_fields.values()
        ):
            raise ValueError(
                "Append replies require a receipt for each successful write."
            )
        try:
            return self._resolve_write_target(field), None
        except AppendDestinationError as exc:
            return field, str(exc)

    @contextmanager
    def _tool_execution(self, name: str) -> Generator[None, None, None]:
        if error := self._tool_effect_error(name):
            raise error
        with self.effect_policy.attribution(self._tool_metadata[name].effect_class, name):
            yield

    @contextmanager
    def plugin_registration(
        self,
        plugin_name: str,
        *,
        resolve_write_target: Callable[[str], str] | None = None,
    ) -> Generator[None, None, None]:
        """Tag untagged tools and restore the registry if registration fails."""
        previous = self._registration_toolsets
        previous_target = self._resolve_write_target
        registrations = (
            self._tools.copy(),
            self._tool_annotations.copy(),
            self._tool_metadata.copy(),
            self._reply_contract_tools.copy(),
            self._prompts.copy(),
            self._resources.copy(),
        )
        self._registration_toolsets = frozenset({f"plugin:{plugin_name}"})
        self._resolve_write_target = resolve_write_target
        try:
            yield
        except BaseException:
            (
                self._tools,
                self._tool_annotations,
                self._tool_metadata,
                self._reply_contract_tools,
                self._prompts,
                self._resources,
            ) = registrations
            raise
        finally:
            self._registration_toolsets = previous
            self._resolve_write_target = previous_target

    def prompt(
        self,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        arguments: list[PromptArgument] | tuple[PromptArgument, ...] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            prompt_name = name or _callable_name(func)
            explicit_arguments = _prompt_arguments(arguments)
            registered_func = _guard_prompt_arguments(func, explicit_arguments)
            self._prompts[prompt_name] = _RegisteredPrompt(
                registered_func,
                title,
                description,
                explicit_arguments,
            )
            return registered_func

        return decorator

    def resource(
        self,
        uri: str,
        description: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self._resources[uri] = (func, description)
            return func

        return decorator

    def list_tools(self) -> list[str]:
        return sorted(self.available_tools())

    def available_tools(self) -> frozenset[str]:
        """Return the registered tool names available for advertisement."""
        selected = select_tools(
            {name: self._tool_metadata[name].toolsets for name in self._tools},
            include=None,
            exclude=frozenset(),
        )
        return frozenset(
            name
            for name in selected
            if not self._class_exclusion_reason(self._tool_metadata[name])
        )

    def _class_exclusion_reason(self, metadata: ToolMeta) -> str | None:
        if reason := self._effect_exclusion_reason(metadata):
            return reason
        for label, value, disabled in (
            ("cost_class", metadata.cost_class, self._disabled_cost_classes),
            ("data_class", metadata.data_class, self._disabled_data_classes),
        ):
            if disabled and (value is None or value in disabled):
                reason = disabled.get(value or "undeclared")
                if reason is None:
                    reason = next(iter(disabled.values()))
                return f"{label}={value or 'undeclared'}: {reason}"
        return None

    def _effect_exclusion_reason(self, metadata: ToolMeta) -> str | None:
        return metadata.write_exclusion_reason or self.effect_policy.exclusion(
            metadata.effect_class, self._disabled_effect_classes
        )

    def _tool_effect_error(self, name: str) -> GroundworkersError | None:
        metadata = self._tool_metadata.get(name)
        if metadata is not None and (reason := self._effect_exclusion_reason(metadata)):
            return GroundworkersError("POLICY_DENIED", reason, target=name)
        return None

    @property
    def undeclared_effect_tools(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                name
                for name, metadata in self._tool_metadata.items()
                if metadata.effect_class is None
            )
        )

    @property
    def disabled_tool_classes(self) -> Mapping[str, Mapping[str, str]]:
        """Read-only reasons for cost and data classes excluded from discovery."""
        return MappingProxyType(
            {
                "cost_class": MappingProxyType(self._disabled_cost_classes),
                "data_class": MappingProxyType(self._disabled_data_classes),
                "effect_class": MappingProxyType(self._disabled_effect_classes),
            }
        )

    @property
    def excluded_tool_class_reasons(self) -> Mapping[str, str]:
        """Reasons for registered tools excluded by active class filters."""
        return MappingProxyType(
            {
                name: reason
                for name, metadata in self._tool_metadata.items()
                if (reason := self._class_exclusion_reason(metadata)) is not None
            }
        )

    def disable_tool_classes(
        self,
        *,
        cost_classes: Collection[CostClass] = (),
        data_classes: Collection[DataClass] = (),
        effect_classes: Collection[EffectClass] = (),
        reason: str,
    ) -> None:
        """Hide matching tools; tools with undeclared selected metadata fail closed."""
        self._disabled_cost_classes.update({item: reason for item in cost_classes})
        self._disabled_data_classes.update({item: reason for item in data_classes})
        self._disabled_effect_classes.update({item: reason for item in effect_classes})

    def list_prompts(self) -> list[str]:
        return sorted(self._prompts.keys())

    def list_resources(self) -> list[str]:
        return sorted(self._resources.keys())

    def call(self, tool_name: str, /, *args: Any, **kwargs: Any) -> Any:
        """Invoke a tool, reusing a loop for synchronous calls to async tools."""
        result = self._tools[tool_name](*args, **kwargs)
        if not inspect.isawaitable(result):
            return result
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            with self._call_lock:
                return self._call_runner.run(
                    _await_result(result), context=copy_context()
                )
        return result

    async def call_async(self, tool_name: str, /, *args: Any, **kwargs: Any) -> Any:
        """Call a registered tool from an existing async runtime."""

        result = self._tools[tool_name](*args, **kwargs)
        return await result if inspect.isawaitable(result) else result

    def call_prompt(self, name: str, **kwargs: Any) -> Any:
        return self._prompts[name].func(**kwargs)

    @property
    def instructions(self) -> str | None:
        # Resolve against the final tool registry, including late plugin registration.
        text, _ = build_instructions(self.available_tools())
        return text

    def describe_instructions(self) -> dict[str, Any]:
        text, sections = build_instructions(self.available_tools())
        return {
            "present": text is not None,
            "chars": len(text) if text is not None else 0,
            "sections": list(sections),
        }

    def describe_tools(self) -> dict[str, dict[str, Any]]:
        description: dict[str, dict[str, Any]] = {}
        available = self.available_tools()
        health_hidden = self.health_hidden_tool_reasons()
        for name, func in self._tools.items():
            if name not in available and name not in health_hidden:
                continue
            signature = inspect.signature(func)
            description[name] = {
                "signature": str(signature),
                "doc": inspect.getdoc(func) or "",
                "toolsets": sorted(self._tool_metadata[name].toolsets),
            }
            if name not in available or name in health_hidden:
                description[name]["available"] = False
                if name in health_hidden:
                    description[name]["hidden_reason"] = health_hidden[name]
            if (annotations := self._tool_annotations.get(name)) is not None:
                description[name]["annotations"] = annotations.model_dump()
        return description

    def health_hidden_tool_reasons(
        self, health: Mapping[str, Any] | None = None
    ) -> dict[str, str]:
        """Explain registered tools whose declared backend is currently down."""
        if self.health_monitor is None:
            return {}
        current = health or {
            name: self.health_monitor.cached(name)
            for name in self.health_monitor.probes
        }
        unavailable = {
            name: result
            for name, result in current.items()
            if result is not None and not result.available
        }
        return {
            tool_name: "; ".join(
                f"{backend}: {unavailable[backend].detail or 'unavailable'}"
                for backend in sorted(metadata.required_backends or ())
                if backend in unavailable
            )
            for tool_name, metadata in self._tool_metadata.items()
            if metadata.required_backends
            and any(backend in unavailable for backend in metadata.required_backends)
        }

    def describe_prompts(self) -> dict[str, dict[str, Any]]:
        description: dict[str, dict[str, Any]] = {}
        for name, prompt in self._prompts.items():
            description[name] = {
                "signature": str(inspect.signature(prompt.func)),
                "title": prompt.title or "",
                "description": prompt.description or "",
                "arguments": (
                    [
                        {
                            "name": argument.name,
                            "description": argument.description or "",
                            "required": argument.required,
                        }
                        for argument in prompt.arguments
                    ]
                    if prompt.arguments is not None
                    else None
                ),
            }
        return description

    def describe_resources(self) -> dict[str, dict[str, Any]]:
        description: dict[str, dict[str, Any]] = {}
        for uri, (func, resource_description) in self._resources.items():
            description[uri] = {
                "description": resource_description or "",
            }
        return description

    def run(
        self,
        transport: Literal["stdio", "sse", "streamable-http"] = "stdio",
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:
        try:
            from mcp.server.fastmcp import FastMCP
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The official MCP Python SDK is required to run the server. Install project dependencies first."
            ) from exc

        # groundworkers is a pure request/response MCP dependency, so each POST
        # is handled independently (stateless_http=True). In stateful mode with
        # json_response=True, StreamableHTTPServerTransport tears down its server
        # runner task when the first HTTP connection closes and removes the
        # session, so later calls with the same session ID get "Session not
        # found" (404). The adapters (SQLAlchemy engines, connection pools, OMOP
        # graph state) live for the lifetime of the process.
        app = FastMCP(
            self.name,
            instructions=self.instructions,
            host=host,
            port=port,
            json_response=transport == "streamable-http",
            stateless_http=True,
        )
        available = self.available_tools()
        limiter = CapacityLimiter(TOOL_WORKER_LIMIT)
        for tool_name, func in self._tools.items():
            if tool_name not in available:
                continue
            app.tool(
                name=tool_name,
                description=inspect.getdoc(func) or "",
                annotations=self._tool_annotations.get(tool_name),
            )(_transport_tool(func, limiter))
        _drop_generated_schema_titles(app)
        for prompt_name, prompt in self._prompts.items():
            if prompt.arguments is None:
                app.prompt(
                    name=prompt_name,
                    title=prompt.title,
                    description=prompt.description,
                )(prompt.func)
                continue

            from mcp.server.fastmcp.prompts.base import Prompt as FastMCPPrompt
            from mcp.server.fastmcp.prompts.base import (
                PromptArgument as FastMCPPromptArgument,
            )

            app.add_prompt(
                FastMCPPrompt(
                    name=prompt_name,
                    title=prompt.title,
                    description=prompt.description,
                    arguments=[
                        FastMCPPromptArgument(
                            name=argument.name,
                            description=argument.description,
                            required=argument.required,
                        )
                        for argument in prompt.arguments
                    ],
                    fn=prompt.func,
                )
            )
        for uri, (func, description) in self._resources.items():
            app.resource(uri, description=description or "")(func)

        _install_mcp_argument_validation(
            app,
            reply_tools=self._reply_contract_tools,
            server=self,
        ).run(transport=transport)


def _transport_tool(
    func: Callable[..., Any], limiter: CapacityLimiter
) -> Callable[..., Awaitable[Any]]:
    is_async = inspect.iscoroutinefunction(func)

    @wraps(func)
    async def invoke(**kwargs: Any) -> Any:
        token = tool_worker_limiter.set(limiter)
        try:
            if is_async:
                return await func(**kwargs)
            return await run_blocking(func, **kwargs)
        finally:
            tool_worker_limiter.reset(token)

    # wraps copies advertised metadata, including an explicit __signature__.
    return invoke


def _guard_tool(
    func: Callable[..., Any],
    tool_name: str,
    result_model: type[BaseModel] | None,
    execution: Callable[[], AbstractContextManager[None]],
    effect: EffectClass | None,
) -> Callable[..., Any]:
    reply_contract = result_model is not None and issubclass(result_model, ToolReply)
    invoke = validate_call(func) if effect == "append" or reply_contract else func

    if inspect.iscoroutinefunction(func):

        @wraps(func)
        async def guarded(*args: Any, **kwargs: Any) -> Any:
            try:
                with execution():
                    result = await invoke(*args, **kwargs)
            except Exception as exc:
                result = _tool_failure(exc, tool_name)
            return _normalise_tool_result(
                result,
                tool_name=tool_name,
                result_model=result_model,
            )
    else:

        @wraps(func)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            try:
                with execution():
                    result = invoke(*args, **kwargs)
            except Exception as exc:
                result = _tool_failure(exc, tool_name)
            return _normalise_tool_result(
                result,
                tool_name=tool_name,
                result_model=result_model,
            )

    _advertise_tool_signature(func, guarded, result_model)
    return guarded


def _tool_failure(exc: Exception, tool_name: str) -> dict[str, str | bool]:
    if isinstance(exc, GroundworkersError):
        return exc.to_dict()
    if isinstance(exc, ValidationError):
        return _validation_error_body(exc)
    if is_query_canceled(exc):
        return query_timeout_error().to_dict()
    if isinstance(exc, ValueError):
        return GroundworkersError("INVALID_INPUT", str(exc)).to_dict()
    return internal_error_response(exc, logger=logger, boundary=f"mcp.tool.{tool_name}")


def _prompt_arguments(
    arguments: list[PromptArgument] | tuple[PromptArgument, ...] | None,
) -> tuple[PromptArgument, ...] | None:
    """Validate explicit metadata while preserving ``None`` as infer-signature mode."""

    if arguments is None:
        return None
    resolved = tuple(arguments)
    names = [argument.name for argument in resolved]
    if any(not name for name in names):
        raise ValueError("Prompt argument names must not be empty.")
    if len(names) != len(set(names)):
        raise ValueError("Prompt argument names must be unique.")
    return resolved


def _guard_prompt_arguments(
    func: Callable[..., Any],
    arguments: tuple[PromptArgument, ...] | None,
) -> Callable[..., Any]:
    """Apply explicit prompt-argument validation without synthesising signatures."""

    if arguments is None:
        return func

    allowed = {argument.name for argument in arguments}
    required = {argument.name for argument in arguments if argument.required}

    def validate(values: dict[str, Any]) -> None:
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"Unknown prompt arguments: {unknown}")
        missing = sorted(required - set(values))
        if missing:
            raise ValueError(f"Missing required prompt arguments: {missing}")
        non_strings = sorted(
            name for name, value in values.items() if not isinstance(value, str)
        )
        if non_strings:
            raise ValueError(f"Prompt arguments must be strings: {non_strings}")

    if inspect.iscoroutinefunction(func):

        @wraps(func)
        async def async_guarded(**kwargs: Any) -> Any:
            validate(kwargs)
            return await func(**kwargs)

        return async_guarded

    @wraps(func)
    def guarded(**kwargs: Any) -> Any:
        validate(kwargs)
        return func(**kwargs)

    return guarded


def _sanitise_tool_result(result: Any, *, tool_name: str) -> Any:
    if not isinstance(result, dict) or result.get("error") is not True:
        return result
    code = result.get("code")
    if code not in ERROR_CODES:
        return internal_error_response(
            RuntimeError(f"Tool returned unknown error code {code!r}"),
            logger=logger,
            boundary=f"mcp.tool.{tool_name}",
        )
    safe = dict(result)
    safe["message"] = scrub_error_message(str(result.get("message", "Request failed.")))
    safe["retryable"] = is_retryable(str(code))
    if safe.get("target") is None:
        safe.pop("target", None)
    hint = safe.get("hint")
    if hint is None:
        safe.pop("hint", None)
    else:
        safe["hint"] = scrub_error_message(str(hint))
    return safe


def _normalise_tool_result(
    result: Any,
    *,
    tool_name: str,
    result_model: type[BaseModel] | None,
) -> Any:
    reply_contract = result_model is not None and issubclass(result_model, ToolReply)
    if result_model is None:
        return _sanitise_tool_result(result, tool_name=tool_name)
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    result = _sanitise_tool_result(result, tool_name=tool_name)
    if isinstance(result, dict) and result.get("error") is True:
        return _reply_error_fields(result) if reply_contract else result
    try:
        if reply_contract:
            result = _drop_empty_reply_fields(result)
        payload = result_model.model_validate(result).model_dump(mode="json")
        return _reply_payload(payload, result_model) if reply_contract else payload
    except Exception as exc:
        error = internal_error_response(
            exc, logger=logger, boundary=f"mcp.output.{tool_name}"
        )
        return _reply_error_fields(error) if reply_contract else error


def _reply_payload(result: Any, result_model: type[BaseModel]) -> dict[str, Any]:
    """Apply and validate shared success fields without wrapping payload keys."""
    if not isinstance(result, dict):
        raise TypeError("Reply-contract tools must return an object.")
    payload = _drop_empty_reply_fields(result)
    status = payload["status"]
    if status == "partial":
        fields = _reply_item_fields(result_model)
        groups = [payload[name] for name in fields if payload.get(name) is not None]
        if (
            not groups
            or not any(groups)
            or any(
                item.get("status") not in _REPLY_STATUSES
                and not (
                    item.get("status") == "error"
                    and isinstance(item.get("error"), dict)
                    and item["error"].get("code") in ERROR_CODES
                )
                for group in groups
                for item in group
            )
        ):
            raise ValueError("partial replies require a status on every result item")
    return payload


def _drop_empty_reply_fields(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    result = dict(payload)
    for field in ("warnings", "truncation", "effective_params"):
        if result.get(field) in (None, [], {}):
            result.pop(field, None)
    return result


def _reply_item_fields(result_model: type[BaseModel]) -> tuple[str, ...]:
    """Return declared list fields whose elements are item objects."""
    fields = []
    for name, field in result_model.model_fields.items():
        if _is_item_list_annotation(field.annotation):
            fields.append(name)
    return tuple(fields)


def _is_item_list_annotation(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is list:
        item_type = get_args(annotation)[0]
        return get_origin(item_type) is dict or (
            isinstance(item_type, type) and issubclass(item_type, BaseModel)
        )
    return any(
        _is_item_list_annotation(option)
        for option in get_args(annotation)
        if option is not type(None)
    )


def _is_append_item_list(annotation: Any) -> bool:
    if get_origin(annotation) is list:
        item = get_args(annotation)[0]
        return (
            isinstance(item, type)
            and issubclass(item, BaseModel)
            and "receipt" in item.model_fields
        )
    return any(_is_append_item_list(option) for option in get_args(annotation))


def _advertise_tool_signature(
    func: Callable[..., Any],
    guarded: Callable[..., Any],
    result_model: type[BaseModel] | None,
) -> None:
    # wraps preserves annotation strings, but FastMCP evaluates them in
    # this wrapper's globals. Resolve Annotated aliases in the original
    # tool namespace before advertising constrained schemas.
    try:
        resolved = get_type_hints(func, include_extras=True)
    except (NameError, TypeError):
        if result_model is not None:
            raise
        resolved = {}
    if result_model is not None or any(
        get_origin(value) is Annotated for value in resolved.values()
    ):
        signature = inspect.signature(func)
        advertised_signature = signature.replace(
            parameters=[
                param.replace(annotation=resolved.get(name, param.annotation))
                for name, param in signature.parameters.items()
            ],
            return_annotation=result_model
            or resolved.get("return", signature.return_annotation),
        )
        setattr(guarded, "__signature__", advertised_signature)
        guarded.__annotations__ = resolved
        if result_model is not None:
            guarded.__annotations__["return"] = result_model
