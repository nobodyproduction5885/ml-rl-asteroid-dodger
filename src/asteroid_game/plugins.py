"""Plugin loading utilities for agent and runtime extensions."""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Protocol

from .agents import AgentWrapper
from .extensions import Extension


class AgentFactory(Protocol):
    """Callable returning an :class:`AgentWrapper` instance."""

    def __call__(self, *args: Any, **kwargs: Any) -> AgentWrapper: ...


class ExtensionFactory(Protocol):
    """Callable returning an :class:`Extension` instance."""

    def __call__(self, *args: Any, **kwargs: Any) -> Extension: ...


class PluginLoadError(RuntimeError):
    """Raised when a plugin entry point cannot be resolved."""


def load_agent_plugin(spec: str, *args: Any, **kwargs: Any) -> AgentWrapper:
    """Instantiate an :class:`AgentWrapper` from a ``module:attribute`` spec."""

    module_name, sep, attribute = spec.partition(":")
    if not sep:
        raise PluginLoadError(
            "Plugin specification must be in the form 'module:attribute'."
        )

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - defensive guard
        raise PluginLoadError(
            f"Unable to import plugin module '{module_name}'."
        ) from exc

    try:
        target = getattr(module, attribute)
    except AttributeError as exc:
        raise PluginLoadError(
            f"Module '{module_name}' does not expose '{attribute}'."
        ) from exc

    candidate = _resolve_candidate(target)
    instance = candidate(*args, **kwargs)
    if not isinstance(instance, AgentWrapper):
        raise PluginLoadError(
            f"Plugin '{spec}' returned incompatible type {type(instance)!r}."
        )
    return instance


def load_extension_plugin(spec: str, *args: Any, **kwargs: Any) -> Extension:
    """Instantiate an :class:`Extension` from a ``module:attribute`` spec."""

    module_name, sep, attribute = spec.partition(":")
    if not sep:
        raise PluginLoadError(
            "Plugin specification must be in the form 'module:attribute'."
        )

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - defensive guard
        raise PluginLoadError(
            f"Unable to import plugin module '{module_name}'."
        ) from exc

    try:
        target = getattr(module, attribute)
    except AttributeError as exc:
        raise PluginLoadError(
            f"Module '{module_name}' does not expose '{attribute}'."
        ) from exc

    candidate = _resolve_candidate(target)
    instance = candidate(*args, **kwargs)
    if not isinstance(instance, Extension):
        raise PluginLoadError(
            f"Plugin '{spec}' returned incompatible type {type(instance)!r}."
        )
    return instance


def _resolve_candidate(target: Any) -> Any:
    if inspect.isclass(target) and issubclass(target, (AgentWrapper, Extension)):
        return target  # type: ignore[return-value]
    if callable(target):
        return target  # type: ignore[return-value]
    raise PluginLoadError(
        f"Plugin target {target!r} is neither callable nor an "
        "AgentWrapper/Extension subclass."
    )


__all__ = [
    "AgentFactory",
    "ExtensionFactory",
    "PluginLoadError",
    "load_agent_plugin",
    "load_extension_plugin",
]
