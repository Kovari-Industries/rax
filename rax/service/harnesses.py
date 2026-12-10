"""Canonical coding-agent harness presets, providers, and relay defaults."""
from __future__ import annotations

from pathlib import Path
import tomllib

AGENT_EFFORTS = ('none', 'high', 'xhigh', 'max')
with Path(__file__).with_name('harnesses.toml').open('rb') as _catalog_stream:
    _catalog = tomllib.load(_catalog_stream)

AGENT_HARNESS_PRESETS = {name: {'service_tier': None, **preset} for name, preset in _catalog['presets'].items()}
DEFAULT_AGENT_CLI = _catalog['default_cli']
DEFAULT_AGENT_PRESET = _catalog['cli_defaults'][DEFAULT_AGENT_CLI]
_cli_defaults = {cli: AGENT_HARNESS_PRESETS[name] for cli, name in _catalog['cli_defaults'].items()}
CLIS = tuple(_cli_defaults)
DEFAULT_AGENT_MODELS = {cli: p['model'] for cli, p in _cli_defaults.items()}
DEFAULT_AGENT_EFFORTS = {cli: p['effort'] for cli, p in _cli_defaults.items()}
CODEX_SERVICE_TIERS = {
    p['model']: p['service_tier']
    for p in AGENT_HARNESS_PRESETS.values()
    if p['cli'] == 'codex' and p['service_tier']
}
for _name, _canonical in _catalog['aliases'].items():
    AGENT_HARNESS_PRESETS[_name] = AGENT_HARNESS_PRESETS[_canonical]
LOCAL_MODEL_OPTIONS = {
    AGENT_HARNESS_PRESETS[name]['model']: options for name, options in _catalog['local_models'].items()
}
LOCAL_DEFAULTS = _catalog['local']
RELAY_DEFAULTS = _catalog['relay']
CLAUDE_API_PROVIDERS = _catalog['claude_api']
PROVIDERS = ('claude-login', *CLAUDE_API_PROVIDERS)
DEFAULT_CODEX_AUTO_COMPACT_TOKENS = 150_000
PROFILES = ('rgb-only', 'rgbd')


def saved_cli(name: str) -> str:
    """Translate the retired standalone Qwen CLI in saved configurations and lifecycle records."""
    return AGENT_HARNESS_PRESETS['qwen']['cli'] if name == 'qwen' else name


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
