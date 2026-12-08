"""Request-scoped attribution for append tools."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal, get_args

from groundworkers.base.errors import GroundworkersError
from groundworkers.toolsets import EffectClass

PrincipalKind = Literal["unattested", "service", "authenticated"]
PRINCIPAL_KINDS = get_args(PrincipalKind)


class AppendDestinationError(ValueError):
    """An operator-configured destination is unsafe or unsupported for append."""


@dataclass(frozen=True)
class AppendPrincipal:
    kind: PrincipalKind
    identity: str | None


_unattested = AppendPrincipal("unattested", None)
append_principal: ContextVar[AppendPrincipal] = ContextVar(
    "append_principal", default=_unattested
)


def resolve_principal(service_identity: str | None) -> AppendPrincipal:
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ImportError:
        access = None
    else:
        access = get_access_token()
    if access is not None and getattr(access, "subject", None):
        issuer = (getattr(access, "claims", None) or {}).get("iss")
        identity = f"{issuer}#{access.subject}" if issuer else access.subject
        return AppendPrincipal("authenticated", identity)
    if service_identity is not None:
        return AppendPrincipal("service", service_identity)
    return _unattested


@dataclass(frozen=True)
class ToolEffectPolicy:
    allowed: frozenset[EffectClass] = frozenset({"read"})
    minimum_principal: PrincipalKind = "unattested"
    service_principal: str | None = None
    allow_undeclared: bool = False

    def exclusion(
        self, effect: EffectClass | None, disabled: Mapping[str, str]
    ) -> str | None:
        if effect is None:
            if not self.allow_undeclared:
                return "effect_class=undeclared: blocked by allow_undeclared_plugin_tools"
            return (
                "effect_class=undeclared: blocked by effect class filter"
                if disabled
                else None
            )
        if effect not in self.allowed:
            return f"effect_class={effect}: blocked by allow_effect_classes"
        if effect in disabled:
            return f"effect_class={effect}: {disabled[effect]}"
        return None

    @contextmanager
    def attribution(
        self, effect: EffectClass | None, name: str
    ) -> Generator[None, None, None]:
        if effect != "append":
            yield
            return
        principal = resolve_principal(self.service_principal)
        if PRINCIPAL_KINDS.index(principal.kind) < PRINCIPAL_KINDS.index(
            self.minimum_principal
        ):
            raise GroundworkersError(
                "FORBIDDEN",
                f"Append requires a principal of kind {self.minimum_principal}.",
                target=name,
            )
        token = append_principal.set(principal)
        try:
            yield
        finally:
            append_principal.reset(token)
