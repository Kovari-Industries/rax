"""Task campaign / guard plugin loader for the host MCP frontend.

Core platform code under ``rax/`` never imports from ``tasks/`` statically.
Instead, task-specific tools, guards, evaluators, and status blocks attach
through the ``TaskPlugin`` interface resolved dynamically by module path.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any


class TaskPlugin:
    """Base interface for an operator-configured task campaign plugin."""

    disables_gemini: bool = False

    def tools(self) -> list[dict[str, Any]]:
        return []

    def handles(self, name: str) -> bool:
        return any(t['name'] == name for t in self.tools())

    def status_fields(self) -> dict[str, Any]:
        return {}

    def call(self, frontend: Any, name: str, arguments: dict[str, Any], failure: dict[str, Any]):
        raise PermissionError('Unknown tool')

    def on_operator_request(self) -> None:
        pass

    def before_preview(self, action: dict[str, Any]) -> None:
        pass

    def dispatch_motion(self, name: str, arguments: dict[str, Any]):
        raise NotImplementedError

    def after_backend_call(self, name: str, arguments: dict[str, Any], value: Any, images: list[dict[str, Any]]):
        return value, images

    def on_robot_failure(self, name: str, arguments: dict[str, Any], exc: Exception) -> None:
        pass

    def close(self) -> None:
        pass


def towel_inspection_enabled():
    """Shared by the campaign plugin and the generated session contract."""
    import os
    return os.environ.get('RAX_TOWEL_KIND') not in ('rehearsal', 'evaluation')


def default_plugin_spec(config: Any) -> str | None:
    if getattr(config, 'task_plugin', None):
        return config.task_plugin
    if getattr(config, 'towel_station', None):
        return 'tasks.fold_towel.plugin:TowelTaskPlugin'
    return None


def load_task_plugin(config: Any, backend: Any) -> TaskPlugin | None:
    spec = default_plugin_spec(config)
    if not spec:
        return None
    module_name, sep, attr = spec.partition(':')
    if not sep or not module_name or not attr:
        raise ValueError(f'Invalid task_plugin specification {spec!r}; expected "module:Class"')
    cls = getattr(import_module(module_name), attr)
    return cls(config, backend)
