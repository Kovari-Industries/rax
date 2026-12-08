"""Operator-owned session configuration. No values are accepted from agent code."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re

AGENT_EFFORTS = ('none', 'high', 'xhigh', 'max')
CLIS = ('codex', 'agy', 'claude', 'qwen')
DEFAULT_AGENT_CLI = 'codex'
DEFAULT_CODEX_AUTO_COMPACT_TOKENS = 150_000
DEFAULT_AGENT_MODELS = {
    'codex': 'gpt-6.2-sol',
    'agy': 'gemini-4-neon-high',
    'claude': 'claude-opus-5-5',
    'qwen': 'Qwen/Qwen3.5-4B',
}
DEFAULT_AGENT_EFFORTS = {
    'codex': 'xhigh',
    'agy': 'high',
    'claude': 'xhigh',
    'qwen': 'none',
}
CODEX_SERVICE_TIERS = {'gpt-6.2-sol': 'ultrafast', 'gpt-6.2-astra': 'fast'}
AGENT_HARNESS_PRESETS = {
    'sol': {'cli': 'codex', 'model': 'gpt-6.2-sol', 'effort': 'xhigh', 'service_tier': 'ultrafast'},
    'astra': {'cli': 'codex', 'model': 'gpt-6.2-astra', 'effort': 'xhigh', 'service_tier': 'fast'},
    'neon': {'cli': 'agy', 'model': 'gemini-4-neon-high', 'effort': 'high', 'service_tier': None},
    'opus': {'cli': 'claude', 'model': 'claude-opus-5-5', 'effort': 'xhigh', 'service_tier': None},
    'qwen': {'cli': 'qwen', 'model': DEFAULT_AGENT_MODELS['qwen'], 'effort': 'none', 'service_tier': None},
}
DEFAULT_AGENT_PRESET = 'sol'
PROVIDERS = ('claude-login', 'openrouter', 'anthropic')
PROFILES = ('rgb-only', 'rgbd')


def default_observation_profile(robot: str) -> str:
    return 'rgb-only' if robot == 'evo-v4' else 'rgbd'


def format_harness_presets() -> str:
    """Format supported coding-agent harness presets directly from AGENT_HARNESS_PRESETS."""
    lines = []
    for name, spec in AGENT_HARNESS_PRESETS.items():
        parts = [spec['cli'], spec['model'], spec['effort']]
        if spec.get('service_tier'):
            parts.append(spec['service_tier'])
        tag = ' (default)' if name == DEFAULT_AGENT_PRESET else ''
        lines.append(f"  --preset {name:<6s} {' / '.join(parts)}{tag}")
    return '\n'.join(lines)


def dashboard_options() -> dict:
    """Canonical harness, effort, provider, profile, and model options for the operator dashboard."""
    return {
        'clis': list(CLIS),
        'default_cli': DEFAULT_AGENT_CLI,
        'default_preset': DEFAULT_AGENT_PRESET,
        'default_models': dict(DEFAULT_AGENT_MODELS),
        'default_efforts': dict(DEFAULT_AGENT_EFFORTS),
        'efforts': list(AGENT_EFFORTS),
        'providers': list(PROVIDERS),
        'profiles': list(PROFILES),
        'presets': {name: dict(spec) for name, spec in AGENT_HARNESS_PRESETS.items()},
    }


@dataclass(frozen=True)
class Configuration:
    root: Path                      # session directory under the artifact root
    task: str                       # short task id, e.g. "stack_cups"
    task_description: str = ''      # TASK.md body written by the operator
    robot: str = 'evo-v4'             # rax.robots.registry registry key
    # Backend-specific operator settings (bridge URLs, cameras, workspace box, ...).
    backend_options: dict = field(default_factory=dict)
    # Interpreter for the agent's own scripts (a venv without robot SDKs); None: the launcher's.
    agent_python: str | None = None
    observation_profile: str | None = None
    agent_provider: str = 'claude-login'
    agent_effort: str | None = None  # Defaults per CLI (xhigh for codex/claude, high for agy).
    agent_model: str | None = None  # Launcher or provider default when unset.
    session_seconds: int = 4 * 3600
    max_model_calls: int = 4000
    subagents: int = 0              # 0 disables subagent guidance.
    agent_cli: str = DEFAULT_AGENT_CLI
    allow_network: bool = False     # Allow outbound network inside agent sandbox when enabled by operator.
    agent_limits: dict = field(default_factory=dict)  # Configurable agent-in-the-loop budgets/limits.
    task_plugin: str | None = None  # Optional dynamic TaskPlugin ("module:Class").

    towel_station: str | None = None  # Operator-owned campaign and thermal settings.

    towel_profile: str | None = None  # Native robot-active.yaml used to start this Evo run.

    def __post_init__(self):
        if self.observation_profile is None:
            object.__setattr__(self, 'observation_profile', default_observation_profile(self.robot))
        if self.towel_station and (self.robot != 'evo-v4'
                                   or not Path(self.towel_station).is_absolute()):
            raise ValueError('Towel campaigns require physical Evo and an absolute station file')
        if self.towel_station and (not isinstance(self.towel_profile, (str, Path))
                                   or not Path(self.towel_profile).is_absolute()):
            raise ValueError('Towel campaigns require an absolute towel_profile path')
        if self.agent_cli not in CLIS:
            raise ValueError(f'agent_cli must be one of {CLIS}')
        if self.agent_effort is None:
            object.__setattr__(self, 'agent_effort', DEFAULT_AGENT_EFFORTS[self.agent_cli])
        if not isinstance(self.allow_network, bool):
            raise ValueError('allow_network must be a boolean')
        if not isinstance(self.agent_limits, dict):
            raise ValueError('agent_limits must be an object')
        limit = self.model_auto_compact_token_limit
        if type(limit) is not int or not 0 <= limit <= 2**63 - 1:
            raise ValueError('model_auto_compact_token_limit must be a nonnegative 64-bit integer')
        if self.agent_limits.get('thermal_trip_c') is not None and (
                not self.towel_station or self.task_plugin not in (None, 'tasks.fold_towel.plugin:TowelTaskPlugin')):
            raise ValueError('thermal_trip_c requires a monitored towel station')
        if self.task_plugin is not None and not (isinstance(self.task_plugin, str) and ':' in self.task_plugin):
            raise ValueError('task_plugin must be "module:Class"')
        object.__setattr__(self, 'root', Path(self.root).resolve())
        from rax.storage_root import ENVIRONMENT, artifact_root
        if not self.root.is_relative_to(artifact_root()):
            raise ValueError(f'Session artifacts must be under {artifact_root()} (set {ENVIRONMENT} to change it)')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', self.task):
            raise ValueError('Invalid task id')
        if not isinstance(self.task_description, str):
            raise ValueError('task_description must be text')
        from rax.robots.registry import BACKENDS
        if self.robot not in BACKENDS:
            raise ValueError(f"Unknown robot; choose one of {', '.join(sorted(BACKENDS))}")
        if not isinstance(self.backend_options, dict):
            raise ValueError('backend_options must be an object')
        if self.agent_python is not None and not (isinstance(self.agent_python, str)
                                                  and Path(self.agent_python).is_absolute()):
            raise ValueError('agent_python must be an absolute path to a python executable')
        if self.observation_profile not in PROFILES:
            raise ValueError(f'observation_profile must be one of {PROFILES}')
        if self.agent_provider not in PROVIDERS:
            raise ValueError(f'agent_provider must be one of {PROVIDERS}')
        if self.agent_effort == 'none' and self.agent_cli != 'qwen':
            raise ValueError('Only the local Qwen preset uses effort none')
        if self.agent_effort not in AGENT_EFFORTS:
            raise ValueError(f'agent_effort must be one of {AGENT_EFFORTS}')
        if type(self.session_seconds) is not int or not 60 <= self.session_seconds <= 7 * 24 * 3600:
            raise ValueError('session_seconds must be 60..604800')
        if type(self.max_model_calls) is not int or self.max_model_calls < 1:
            raise ValueError('max_model_calls must be positive')
        if type(self.subagents) is not int or not 0 <= self.subagents <= 8:
            raise ValueError('subagents must be 0..8')

    @property
    def model_auto_compact_token_limit(self):
        return self.agent_limits.get('model_auto_compact_token_limit', DEFAULT_CODEX_AUTO_COMPACT_TOKENS)

    @property
    def camera_geometry(self):
        return self.observation_profile == 'rgbd'

    @classmethod
    def from_dict(cls, value):
        return cls(**{'agent_cli': 'codex', **value})  # Preserve saved sessions from before CLI selection.

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self):
        return json.loads(json.dumps(asdict(self), default=str))
