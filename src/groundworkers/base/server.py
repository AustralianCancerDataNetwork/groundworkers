from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from difflib import get_close_matches
from functools import wraps
from threading import Lock, Thread
from types import MappingProxyType
from typing import Annotated, Any, Literal, get_origin, get_type_hints
from weakref import finalize

from anyio import CapacityLimiter
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel

from groundworkers.base.errors import (
    ERROR_CODES,
    GroundworkersError,
    internal_error_response,
    is_query_canceled,
    query_timeout_error,
    scrub_error_message,
)
from groundworkers.base.workers import run_blocking, tool_worker_limiter
from groundworkers.server_instructions import build_instructions
from groundworkers.toolsets import ToolMeta, select_tools

logger = logging.getLogger(__name__)

# The runtime QueuePool keeps five connections per engine before overflow.
_TOOL_WORKER_LIMIT = 5
_READ_ONLY_TOOL_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def _tool_annotations_or_default(
    annotations: ToolAnnotations | None,
) -> ToolAnnotations:
    if annotations is not None:
        return annotations
    return _READ_ONLY_TOOL_ANNOTATIONS


def _install_mcp_argument_validation(app: Any) -> Any:
    """Reject unregistered keys before the MCP SDK drops them from arguments."""
    tool_manager = getattr(app, "_tool_manager", None)
    if tool_manager is None:
        return app

    call_tool = tool_manager.call_tool

    async def validate_tool_arguments(
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
        convert_result: bool = False,
    ) -> Any:
        tool = tool_manager.get_tool(name)
        if tool is not None:
            declared = {
                field.alias or field_name
                for field_name, field in tool.fn_metadata.arg_model.model_fields.items()
            }
            undeclared = sorted(set(arguments) - declared)
            if undeclared:
                details = []
                for argument in undeclared:
                    matches = get_close_matches(argument, sorted(declared))
                    hint = f" (did you mean '{matches[0]}'?)" if matches else ""
                    details.append(argument + hint)
                error_result = GroundworkersError(
                    "INVALID_INPUT",
                    "Undeclared tool argument(s): " + ", ".join(details),
                ).to_dict()
                return CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text=json.dumps(error_result, indent=2),
                        )
                    ],
                    isError=True,
                )
        return await call_tool(
            name,
            arguments,
            context=context,
            convert_result=convert_result,
        )

    tool_manager.call_tool = validate_tool_arguments
    return app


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
    def __init__(self, name: str) -> None:
        self.name = name
        self._tools: dict[str, Callable[..., Any]] = {}
        self._tool_annotations: dict[str, ToolAnnotations | None] = {}
        self._tool_metadata: dict[str, ToolMeta] = {}
        self._disabled_toolsets: dict[str, str] = {}
        self._registration_toolsets: frozenset[str] = frozenset()
        self._prompts: dict[str, _RegisteredPrompt] = {}
        self._resources: dict[str, tuple[Callable[..., Any], str | None]] = {}
        self._call_runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)
        self._call_lock = Lock()
        finalize(self, _close_call_runner, self._call_runner)

    def tool(
        self,
        name: str | None = None,
        *,
        toolsets: Collection[str] = (),
        annotations: ToolAnnotations | None = None,
        result_model: type[BaseModel] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or _callable_name(func)

            if inspect.iscoroutinefunction(func):

                @wraps(func)
                async def guarded(*args: Any, **kwargs: Any) -> Any:
                    try:
                        result = await func(*args, **kwargs)
                    except Exception as exc:
                        result = _tool_failure(exc, tool_name)
                    return _normalise_tool_result(
                        result, tool_name=tool_name, result_model=result_model
                    )
            else:

                @wraps(func)
                def guarded(*args: Any, **kwargs: Any) -> Any:
                    try:
                        result = func(*args, **kwargs)
                    except Exception as exc:
                        result = _tool_failure(exc, tool_name)
                    return _normalise_tool_result(
                        result, tool_name=tool_name, result_model=result_model
                    )

            _advertise_tool_signature(func, guarded, result_model)
            self._tools[tool_name] = guarded
            self._tool_annotations[tool_name] = _tool_annotations_or_default(
                annotations
            )
            self._tool_metadata[tool_name] = self._tool_meta(toolsets)
            return guarded

        return decorator

    def _tool_meta(self, toolsets: Collection[str]) -> ToolMeta:
        """Freeze explicit toolsets or inherit the current registration default."""
        return ToolMeta(frozenset(toolsets) or self._registration_toolsets)

    @contextmanager
    def plugin_registration(self, plugin_name: str) -> Iterator[None]:
        """Tag untagged tools and restore the registry if registration fails."""
        previous = self._registration_toolsets
        registrations = (
            self._tools.copy(),
            self._tool_annotations.copy(),
            self._tool_metadata.copy(),
            self._prompts.copy(),
            self._resources.copy(),
        )
        self._registration_toolsets = frozenset({f"plugin:{plugin_name}"})
        try:
            yield
        except BaseException:
            (
                self._tools,
                self._tool_annotations,
                self._tool_metadata,
                self._prompts,
                self._resources,
            ) = registrations
            raise
        finally:
            self._registration_toolsets = previous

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
        return select_tools(
            {name: self._tool_metadata[name].toolsets for name in self._tools},
            include=None,
            exclude=self._disabled_toolsets.keys(),
        )

    @property
    def disabled_toolsets(self) -> Mapping[str, str]:
        """Read-only reasons for toolsets hidden from the advertised surface."""
        return MappingProxyType(self._disabled_toolsets)

    def disable_toolsets(self, toolsets: Collection[str], reason: str) -> None:
        """Hide all tools in selected toolsets from the advertised MCP surface."""
        self._disabled_toolsets.update({toolset: reason for toolset in toolsets})

    def toolset_members(self, toolset: str) -> list[str]:
        """Return every registered tool name assigned to a toolset, including hidden tools."""
        return sorted(
            name
            for name, metadata in self._tool_metadata.items()
            if toolset in metadata.toolsets
        )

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
                return self._call_runner.run(_await_result(result), context=copy_context())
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
        for name, func in self._tools.items():
            if name not in available:
                continue
            signature = inspect.signature(func)
            description[name] = {
                "signature": str(signature),
                "doc": inspect.getdoc(func) or "",
                "toolsets": sorted(self._tool_metadata[name].toolsets),
            }
            if (annotations := self._tool_annotations.get(name)) is not None:
                description[name]["annotations"] = annotations.model_dump()
        return description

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
        limiter = CapacityLimiter(_TOOL_WORKER_LIMIT)
        for tool_name, func in self._tools.items():
            if tool_name not in available:
                continue
            app.tool(
                name=tool_name,
                description=inspect.getdoc(func) or "",
                annotations=self._tool_annotations.get(tool_name),
            )(_transport_tool(func, limiter))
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

        _install_mcp_argument_validation(app).run(transport=transport)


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


def _tool_failure(exc: Exception, tool_name: str) -> dict[str, str | bool]:
    if isinstance(exc, GroundworkersError):
        return exc.to_dict()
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
    return safe


def _normalise_tool_result(
    result: Any,
    *,
    tool_name: str,
    result_model: type[BaseModel] | None,
) -> Any:
    if result_model is None:
        return _sanitise_tool_result(result, tool_name=tool_name)
    if isinstance(result, BaseModel):
        result = result.model_dump(mode="json")
    result = _sanitise_tool_result(result, tool_name=tool_name)
    try:
        return result_model.model_validate(result).model_dump(mode="json")
    except Exception as exc:
        failure = internal_error_response(
            exc, logger=logger, boundary=f"mcp.output.{tool_name}"
        )
        return result_model.model_validate(failure).model_dump(mode="json")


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
