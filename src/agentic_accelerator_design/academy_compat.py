"""Small Academy import boundary used by tests before dependencies are synced."""

from collections.abc import Callable
from typing import Any, TypeVar, overload

F = TypeVar("F", bound=Callable[..., Any])

try:  # pragma: no cover - exercised when academy-py is installed.
    from academy.agent import Agent, action
except ImportError:  # pragma: no cover - simple local fallback.

    class Agent:
        """Fallback base class for importing agent definitions without Academy."""

    @overload
    def action(method: F, /) -> F: ...

    @overload
    def action(
        *,
        allow_protected_name: bool = False,
        context: bool = False,
    ) -> Callable[[F], F]: ...

    def action(
        method: F | None = None,
        *,
        allow_protected_name: bool = False,
        context: bool = False,
    ) -> F | Callable[[F], F]:
        del allow_protected_name, context

        def decorate(func: F) -> F:
            return func

        if method is None:
            return decorate
        return method
