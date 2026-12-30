"""Pixel-Code-Policy standard bundle contract for compiled pure-code policies.

Usable both inside the RAX repository (``sdk.policy_contract``) and inside
generated agent workspaces (``api.policy_contract``). Uses stdlib and NumPy
geometry validators so policy bundles can be loaded, verified, fitted, replayed
offline, and diagnosed without pulling in host-side services or model SDKs.

Core principles:
- Parameters live as explicit data in ``policy.json`` (never scattered magic numbers).
- Every bundle records ``provenance`` (how parameters were fitted) and SHA-256
  ``source_hashes`` of its entrypoint and helper modules.
- ``replay_policy`` verifies a bundle deterministically offline against recorded
  episodes without opening a robot connection.
- ``write_failure_bundle`` packages unhandled live failures into a structured
  directory so a coding agent can diagnose and fix offline.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import shutil
import string
import subprocess
import sys
import time
from typing import Any, Callable

from .geometry import is_finite_number, is_rigid_matrix, validate_unit_vector

BUNDLE_SCHEMA = "rax.policy-bundle/1"
POLICY_STATUSES = ("draft", "rehearsed", "frozen")

_EVO_JOINT_KEYS = frozenset(
    {
        *(f"{side}_joint{idx}" for side in ("left", "right") for idx in range(1, 8)),
        "carriage_joint",
        "hip_pitch_joint",
        "neck_yaw_joint",
        "neck_pitch_joint",
    }
)
_MOTION_TOOLS = frozenset(
    {
        "evo_move_joints",
        "evo_move_body",
        "evo_follow_path",
        "evo_move_pair",
        "evo_move_eef",
        "evo_move_carriage",
        "evo_move_hip",
        "evo_move_neck",
        "evo_set_grip",
        "evo_gripper",
        "evo_drive",
        "evo_normal_slide",
        "rax_move_base",
        "rax_map_move",
        "mock_move",
    }
)
_POSE_MOTION_TOOLS = frozenset({"evo_follow_path", "evo_move_eef", "evo_move_pair"})
_JOINT_MOTION_TOOLS = frozenset({"evo_move_body", "evo_move_joints"})
_PIXEL_TOOLS = frozenset(
    {"evo_pixel_to_position", "evo_camera_ray", "rax_camera_ray", "evo_sam_segment", "evo_sam_track"}
)
_METHOD_TO_TOOL = {
    "move_joints": "evo_move_joints",
    "move_body": "evo_move_body",
    "follow_path": "evo_follow_path",
    "move_pair": "evo_move_pair",
    "move_eef": "evo_move_eef",
    "move_carriage": "evo_move_carriage",
    "move_hip": "evo_move_hip",
    "move_neck": "evo_move_neck",
    "set_grip": "evo_set_grip",
    "normal_slide": "evo_normal_slide",
    "move_base": "rax_move_base",
    "pixel_to_position": "evo_pixel_to_position",
    "camera_ray": "evo_camera_ray",
}
_OBSERVATION_TOOLS = frozenset(
    {
        "evo_observe",
        "evo_status",
        "evo_history",
        "evo_capabilities",
        "evo_pixel_to_position",
        "evo_camera_ray",
        "evo_camera_geometry",
        "evo_dynamics",
        "evo_fk",
        "evo_ik",
        "evo_sam_segment",
        "evo_sam_track",
        "evo_sam_result",
        "rax_scene",
        "rax_detect_buttons",
        "rax_camera_ray",
        "rax_map_state",
        "mock_observe",
        "status",
    }
)
_OBSERVATION_CALL_NAMES = frozenset(
    {
        "observe",
        "status",
        "state",
        "capabilities",
        "history",
        "detect",
        "segment",
        "localize",
        "plane_fit",
        "pixel_to_position",
        "camera_ray",
        "load_skill",
        "RoomMap",
        "Sam",
        "TableFold",
        "move_until",
        "execute_step",
    }
)


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return True
    return False


def _is_numeric_sequence(node: ast.AST, sizes: tuple[int, ...]) -> bool:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return False
    return len(node.elts) in sizes and all(_is_numeric_literal(elt) for elt in node.elts)


def _is_pixel_literal_arg(key: str, node: ast.AST) -> bool:
    if key in ("pixel",):
        return _is_numeric_sequence(node, (2,))
    if key in ("box", "roi"):
        return _is_numeric_sequence(node, (4,))
    if key == "pixels":
        return (
            isinstance(node, (ast.List, ast.Tuple))
            and bool(node.elts)
            and all(_is_numeric_sequence(elt, (2,)) for elt in node.elts)
        )
    if key == "points":
        if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
            return False
        for elt in node.elts:
            if not isinstance(elt, ast.Dict):
                return False
            for k, v in zip(elt.keys, elt.values):
                if isinstance(k, ast.Constant) and k.value == "pixel" and _is_numeric_sequence(v, (2,)):
                    return True
    return False


def _resolve_expr(node: ast.AST, bindings: dict[str, ast.AST], depth: int = 0) -> ast.AST:
    if depth >= 4 or not isinstance(node, ast.Name):
        return node
    bound = bindings.get(node.id)
    if bound is None:
        return node
    return _resolve_expr(bound, bindings, depth + 1)


def _find_hardcoded_poses(node: ast.AST, bindings: dict[str, ast.AST], hits: list[str], depth: int = 0) -> None:
    if depth > 6:
        return
    resolved = _resolve_expr(node, bindings)
    if isinstance(resolved, ast.Dict):
        for k, v in zip(resolved.keys, resolved.values):
            if isinstance(k, ast.Constant) and k.value in ("position", "midpoint"):
                val = _resolve_expr(v, bindings)
                if _is_numeric_sequence(val, (3,)):
                    hits.append(str(k.value))
            else:
                _find_hardcoded_poses(v, bindings, hits, depth + 1)
    elif isinstance(resolved, (ast.List, ast.Tuple)):
        for elt in resolved.elts:
            _find_hardcoded_poses(elt, bindings, hits, depth + 1)


def _find_hardcoded_joint_dicts(node: ast.AST, bindings: dict[str, ast.AST], hits: list[list[str]], depth: int = 0) -> None:
    if depth > 6:
        return
    resolved = _resolve_expr(node, bindings)
    if isinstance(resolved, ast.Dict):
        literal_joints = [
            str(k.value)
            for k, v in zip(resolved.keys, resolved.values)
            if isinstance(k, ast.Constant)
            and isinstance(k.value, str)
            and k.value in _EVO_JOINT_KEYS
            and _is_numeric_literal(_resolve_expr(v, bindings))
        ]
        if len(literal_joints) >= 2:
            hits.append(sorted(literal_joints))
        for v in resolved.values:
            _find_hardcoded_joint_dicts(v, bindings, hits, depth + 1)
    elif isinstance(resolved, (ast.List, ast.Tuple)):
        for elt in resolved.elts:
            _find_hardcoded_joint_dicts(elt, bindings, hits, depth + 1)


def _call_tool_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        if func.attr in ("value", "call", "execute"):
            if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                return call.args[0].value
            for kw in call.keywords:
                if kw.arg in ("tool", "name") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    return kw.value.value
        if func.attr in _METHOD_TO_TOOL:
            return _METHOD_TO_TOOL[func.attr]
    elif isinstance(func, ast.Name) and func.id in _METHOD_TO_TOOL:
        return _METHOD_TO_TOOL[func.id]
    return None


def _is_observation_call(call: ast.Call, tool_name: str | None) -> bool:
    if tool_name is not None and (tool_name in _OBSERVATION_TOOLS or tool_name.startswith("vision_")):
        return True
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in _OBSERVATION_CALL_NAMES:
        return True
    if isinstance(func, ast.Name) and func.id in _OBSERVATION_CALL_NAMES:
        return True
    return False


def _collect_simple_bindings(tree: ast.AST) -> dict[str, ast.AST]:
    bindings: dict[str, ast.AST] = {}
    rebound: set[str] = set()
    for node in ast.walk(tree):
        target_name: str | None = None
        value: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target_name = node.target.id
            value = node.value
        if target_name is None or value is None:
            continue
        if target_name in bindings:
            rebound.add(target_name)
        else:
            bindings[target_name] = value
    for name in rebound:
        bindings.pop(name, None)
    return bindings


def _entrypoint_ignores_parameters(bundle: PolicyBundle) -> str | None:
    if bundle.bundle_dir is None:
        return None
    try:
        entry_path, fn_name = bundle.entrypoint_path()
    except (OSError, ValueError):
        return None
    try:
        tree = ast.parse(entry_path.read_text(encoding="utf-8"), filename=str(entry_path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    fn_node = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == fn_name),
        None,
    )
    if fn_node is None:
        return None
    positional = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    if len(positional) < 2:
        return None
    param_name = positional[1].arg
    used = any(
        isinstance(node, ast.Name) and node.id == param_name and isinstance(node.ctx, ast.Load)
        for node in ast.walk(fn_node)
    )
    return None if used else param_name


def audit_policy_source(
    py_files: Sequence[Path],
    *,
    bundle: PolicyBundle | None = None,
) -> list[str]:
    """Static anti-magic-number and closed-loop hygiene checks for policies and robot skills.

    Catches hardcoded Cartesian coordinates, hardcoded multi-joint target dicts,
    hardcoded pixel/ROI literals in localization/vision calls, open-loop motion
    scripts that never observe fresh state, and unused/missing PolicyBundle
    parameters or provenance.
    """
    errors: list[str] = []
    motion_tools_seen: list[str] = []
    saw_observation = False

    for path in py_files:
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        bindings = _collect_simple_bindings(tree)
        label = path.name
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            tool_name = _call_tool_name(node)
            if _is_observation_call(node, tool_name):
                saw_observation = True
            if tool_name in _MOTION_TOOLS:
                motion_tools_seen.append(tool_name)

            # 1. Hardcoded Cartesian pose coordinates in path/EEF/pair motion calls.
            if tool_name in _POSE_MOTION_TOOLS:
                pose_hits: list[str] = []
                for arg in node.args:
                    _find_hardcoded_poses(arg, bindings, pose_hits)
                for kw in node.keywords:
                    if kw.arg in ("position", "midpoint") and _is_numeric_sequence(
                        _resolve_expr(kw.value, bindings), (3,)
                    ):
                        pose_hits.append(kw.arg)
                    else:
                        _find_hardcoded_poses(kw.value, bindings, pose_hits)
                for key in sorted(set(pose_hits)):
                    errors.append(
                        f"{label}:{node.lineno}: hardcoded literal {key!r} coordinate in {tool_name}; "
                        "compute targets from fresh observations and explicit parameters"
                    )

            # 2. Hardcoded multi-joint target dicts in joint/body motion calls.
            if tool_name in _JOINT_MOTION_TOOLS:
                joint_hits: list[list[str]] = []
                for arg in node.args:
                    _find_hardcoded_joint_dicts(arg, bindings, joint_hits)
                for kw in node.keywords:
                    _find_hardcoded_joint_dicts(kw.value, bindings, joint_hits)
                if joint_hits:
                    sample = ", ".join(joint_hits[0][:4])
                    errors.append(
                        f"{label}:{node.lineno}: hardcoded literal joint targets ({sample}) in {tool_name}; "
                        "move postures/offsets into policy.json parameters or solve from live observations"
                    )

            # 3. Hardcoded pixel/box literals in localization or segmentation calls.
            if tool_name in _PIXEL_TOOLS:
                for kw in node.keywords:
                    if kw.arg and _is_pixel_literal_arg(kw.arg, _resolve_expr(kw.value, bindings)):
                        errors.append(
                            f"{label}:{node.lineno}: hardcoded literal {kw.arg!r} pixel/box in {tool_name}; "
                            "derive image coordinates from live perception"
                        )

    if motion_tools_seen and not saw_observation:
        tools_csv = ", ".join(sorted(set(motion_tools_seen)))
        errors.append(
            f"open-loop motion without fresh observation/state read (calls {tools_csv} without observing live state)"
        )

    if bundle is not None:
        if bundle.status in ("rehearsed", "frozen"):
            if not bundle.parameters:
                errors.append(
                    f"{bundle.status} PolicyBundle must declare explicit parameters in policy.json"
                )
            if not bundle.provenance:
                errors.append(
                    f"{bundle.status} PolicyBundle must record fitting/trial provenance in policy.json"
                )
        if motion_tools_seen:
            ignored = _entrypoint_ignores_parameters(bundle)
            if ignored is not None:
                errors.append(
                    f"entrypoint {bundle.entrypoint!r} invokes robot motion while ignoring {ignored!r}; "
                    "read tuned offsets/thresholds from policy.json parameters"
                )

    return errors


def file_sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bundle_file(root: Path, rel: str) -> Path:
    part = Path(rel)
    if part.is_absolute() or ".." in part.parts:
        raise ValueError(f"Policy path escapes bundle directory: {rel!r}")
    path = root
    for component in part.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError(f"Symlink in policy path: {rel!r}")
    if not path.is_file():
        raise FileNotFoundError(f"Policy file missing: {rel!r}")
    return path


def source_manifest(paths: Sequence[str | Path], *, root: Path) -> dict[str, str]:
    """Build a deterministic ``{relative_posix_path: sha256}`` map under ``root``."""
    base = Path(root).resolve()
    manifest: dict[str, str] = {}
    for raw in sorted((Path(p).resolve() for p in paths), key=lambda p: p.as_posix()):
        if not raw.is_file():
            raise FileNotFoundError(f"Policy source file not found: {raw}")
        if not raw.is_relative_to(base):
            raise ValueError(f"Policy source file must live inside bundle directory {base}: {raw}")
        rel = raw.relative_to(base).as_posix()
        manifest[rel] = file_sha256(raw)
    return manifest


@dataclass(frozen=True)
class PolicyStepResult:
    """Standard per-step observation/decision/action receipt returned by policy steps."""

    step: str
    ok: bool
    measured: dict[str, Any] = field(default_factory=dict)
    why: str = ""
    frames: tuple[str, ...] = ()
    observation_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "ok": bool(self.ok),
            "measured": self.measured,
            "why": self.why,
            "frames": list(self.frames),
            "observation_ids": list(self.observation_ids),
        }


def policy_result_value(outcome: Any) -> Any:
    """Serialize a step receipt from either the workspace api or the host sdk."""
    to_dict = getattr(outcome, "to_dict", None)
    return to_dict() if callable(to_dict) else outcome


def reject_joint_overrides(value: Any) -> None:
    """Reject retired encoder and tracking overrides anywhere in policy parameters."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"fk_joint_map", "wrist_model_map", "arm_joint_calibration", "tracking_references"}:
                raise ValueError(f"Unsupported joint override {key!r} in policy parameters")
            reject_joint_overrides(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            reject_joint_overrides(child)


@dataclass(frozen=True)
class PolicyBundle:
    """Immutable manifest for a compiled pure-code policy bundle."""

    task: str
    entrypoint: str  # Relative "module.py:callable" inside bundle_dir
    parameters: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)
    structure: dict[str, Any] = field(default_factory=dict)
    source_hashes: dict[str, str] = field(default_factory=dict)
    status: str = "draft"
    schema: str = BUNDLE_SCHEMA
    bundle_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.schema != BUNDLE_SCHEMA:
            raise ValueError(f"Unsupported policy bundle schema {self.schema!r}; expected {BUNDLE_SCHEMA!r}")
        if not isinstance(self.task, str) or not self.task.strip():
            raise ValueError("PolicyBundle.task must be a nonempty string")
        if not isinstance(self.entrypoint, str) or ":" not in self.entrypoint:
            raise ValueError("PolicyBundle.entrypoint must have format 'relative/module.py:callable'")
        rel_mod, fn_name = self.entrypoint.split(":", 1)
        if not rel_mod.endswith(".py") or not fn_name.isidentifier() or Path(rel_mod).is_absolute():
            raise ValueError(f"Invalid PolicyBundle.entrypoint: {self.entrypoint!r}")
        if not isinstance(self.parameters, dict):
            raise ValueError("PolicyBundle.parameters must be a JSON object")
        reject_joint_overrides(self.parameters)
        if not isinstance(self.provenance, dict):
            raise ValueError("PolicyBundle.provenance must be a JSON object")
        if not isinstance(self.structure, dict):
            raise ValueError("PolicyBundle.structure must be a JSON object")
        if not isinstance(self.source_hashes, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and len(v) == 64 and all(c in string.hexdigits for c in v)
            for k, v in self.source_hashes.items()
        ):
            raise ValueError("PolicyBundle.source_hashes must map relative paths to 64-char hex SHA-256 digests")
        if self.status not in POLICY_STATUSES:
            raise ValueError(f"PolicyBundle.status must be one of {POLICY_STATUSES}")
        if self.bundle_dir is not None:
            object.__setattr__(self, "bundle_dir", Path(self.bundle_dir).resolve())

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("bundle_dir", None)
        return data

    def content_hash(self) -> str:
        """Deterministic SHA-256 over the canonical JSON representation of the bundle."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> Path:
        """Atomically write ``policy.json`` (or the specified file path)."""
        target = Path(path)
        if target.is_dir() or target.suffix != ".json":
            target.mkdir(parents=True, exist_ok=True)
            target = target / "policy.json"
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n")
        tmp.replace(target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> PolicyBundle:
        """Load a ``PolicyBundle`` from ``policy.json`` or its containing directory."""
        source = Path(path).resolve()
        manifest_path = source / "policy.json" if source.is_dir() else source
        raw = json.loads(manifest_path.read_text())
        if not isinstance(raw, dict):
            raise ValueError("policy.json must contain a JSON object")
        return cls(**raw, bundle_dir=manifest_path.parent)

    def entrypoint_path(self) -> tuple[Path, str]:
        if self.bundle_dir is None:
            raise ValueError("PolicyBundle has no bundle_dir; load or save it first")
        rel_mod, fn_name = self.entrypoint.split(":", 1)
        return _bundle_file(self.bundle_dir, rel_mod), fn_name

    def verify_sources(self) -> dict[str, str]:
        """Verify every recorded source file SHA-256 matches the file on disk."""
        if self.bundle_dir is None:
            raise ValueError("PolicyBundle has no bundle_dir")
        entry_path, _ = self.entrypoint_path()
        entry_rel = entry_path.relative_to(self.bundle_dir).as_posix()
        if entry_rel not in self.source_hashes:
            raise ValueError(f"Policy entrypoint {entry_rel!r} is missing from source_hashes")
        verified: dict[str, str] = {}
        for rel, expected in self.source_hashes.items():
            resolved = _bundle_file(self.bundle_dir, rel)
            actual = file_sha256(resolved)
            if actual != expected:
                raise ValueError(f"Policy source hash mismatch for {rel!r}: expected {expected}, got {actual}")
            verified[rel] = actual
        return verified


def load_policy(path: str | Path, *, verify_hashes: bool = True) -> tuple[PolicyBundle, Callable[..., Any]]:
    """Load a ``PolicyBundle``, verify source hashes, and import its entrypoint callable."""
    bundle = PolicyBundle.load(path)
    if verify_hashes:
        bundle.verify_sources()
    entry_path, fn_name = bundle.entrypoint_path()
    module_name = f"_rax_policy_{bundle.content_hash()[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, entry_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load policy module from {entry_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, fn_name, None)
    if not callable(fn):
        raise AttributeError(f"Policy entrypoint {bundle.entrypoint!r} is not callable")
    return bundle, fn


def fit_bundle(
    bundle_dir: str | Path,
    *,
    task: str,
    entrypoint: str,
    fit_fn: Callable[[Any], tuple[dict[str, Any], dict[str, Any]]],
    fit_inputs: Any,
    structure: dict[str, Any] | None = None,
    source_files: list[str | Path] | tuple[str | Path, ...] = (),
    status: str = "draft",
) -> PolicyBundle:
    """Run a parameter-fitting function and emit a verified ``policy.json`` bundle."""
    root = Path(bundle_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    parameters, provenance = fit_fn(fit_inputs)
    if not isinstance(parameters, dict) or not isinstance(provenance, dict):
        raise ValueError("fit_fn must return (parameters_dict, provenance_dict)")
    rel_mod, _ = entrypoint.split(":", 1)
    files = [root / rel_mod, *(Path(p) if Path(p).is_absolute() else root / p for p in source_files)]
    hashes = source_manifest(files, root=root)
    enriched_provenance = {"fitted_at_unix_s": round(time.time(), 3), **provenance}
    bundle = PolicyBundle(
        task=task,
        entrypoint=entrypoint,
        parameters=parameters,
        provenance=enriched_provenance,
        structure=dict(structure or {}),
        source_hashes=hashes,
        status=status,
        bundle_dir=root,
    )
    bundle.save(root / "policy.json")
    if structure:
        (root / "structure.json").write_text(
            json.dumps(structure, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    return bundle


def replay_policy(
    bundle_path: str | Path,
    replay_episodes: list[Any],
    *,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Deterministically replay a compiled policy offline across recorded/mock episodes.

    Each element of ``replay_episodes`` is either a ``(name, ctx)`` pair or a
    mock/recorded ``ctx`` object accepted by the policy entrypoint ``fn(ctx, parameters)``.
    """
    bundle, fn = load_policy(bundle_path, verify_hashes=verify_hashes)
    results = []
    passed = 0
    for idx, item in enumerate(replay_episodes):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            ep_name, ctx = item
        else:
            ep_name, ctx = f"episode_{idx + 1}", item
        try:
            outcome = policy_result_value(fn(ctx, bundle.parameters))
            ok = bool(outcome.get("ok")) if isinstance(outcome, dict) else bool(outcome)
            results.append({"episode": ep_name, "ok": ok, "result": outcome})
            if ok:
                passed += 1
        except Exception as exc:
            results.append({"episode": ep_name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    total = len(replay_episodes)
    return {
        "bundle_hash": bundle.content_hash(),
        "task": bundle.task,
        "status": bundle.status,
        "episodes": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": (passed / total) if total else 0.0,
        "results": results,
    }


def write_failure_bundle(
    output_dir: str | Path,
    *,
    bundle_hash: str,
    step: str,
    error: str,
    observation_ids: list[str] | tuple[str, ...] = (),
    measured: dict[str, Any] | None = None,
    frames: list[str | Path] | tuple[str | Path, ...] = (),
    workspace: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist a structured failure bundle for offline coding-agent diagnosis."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    copied_frames: list[str] = []
    frames_dir = out / "frames"
    for frame in frames:
        src = Path(frame)
        if not src.is_absolute() and workspace is not None:
            src = (Path(workspace) / src).resolve()
        if src.is_file():
            frames_dir.mkdir(exist_ok=True)
            dst = frames_dir / src.name
            if dst.exists():
                dst = frames_dir / f"{len(copied_frames)}_{src.name}"
            shutil.copy2(src, dst)
            copied_frames.append(str(dst.relative_to(out)))
    payload = {
        "schema": "rax.failure-bundle/1",
        "timestamp_unix_s": round(time.time(), 3),
        "bundle_hash": bundle_hash,
        "step": step,
        "error": error,
        "observation_ids": list(observation_ids),
        "measured": measured or {},
        "frames": copied_frames,
        "extra": extra or {},
    }
    target = out / "failure.json"
    tmp = out / "failure.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n")
    tmp.replace(target)
    return target


def policy_call_arguments(fn, ctx, bundle, *, workspace, execute, output_dir) -> tuple[tuple, dict]:
    """Bind the runner's arguments without calling the policy."""
    return _bind_policy(inspect.signature(fn), ctx, bundle, workspace=workspace, execute=execute, output_dir=output_dir)


def _bind_policy(sig, ctx, bundle, *, workspace, execute, output_dir):
    params = sig.parameters
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
    options = dict(workspace=workspace, execute=execute, output_dir=output_dir, bundle=bundle)
    kwargs = {name: value for name, value in options.items() if accepts_kwargs or name in params}
    positional = [p for p in params.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    second = bundle.parameters
    if len(positional) >= 2 and positional[1].name == "bundle":
        kwargs.pop("bundle", None)
        second = bundle
    args = (ctx, second)
    sig.bind(*args, **kwargs)
    return args, kwargs


def _declared_signature(node):
    """Build a signature from syntax. Annotations and default expressions stay unevaluated."""
    args = node.args
    parameter = inspect.Parameter
    params = []
    required = len(args.posonlyargs) + len(args.args) - len(args.defaults)
    for i, arg in enumerate(args.posonlyargs + args.args):
        kind = parameter.POSITIONAL_ONLY if i < len(args.posonlyargs) else parameter.POSITIONAL_OR_KEYWORD
        params.append(parameter(arg.arg, kind, default=parameter.empty if i < required else None))
    if args.vararg:
        params.append(parameter(args.vararg.arg, parameter.VAR_POSITIONAL))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        params.append(parameter(arg.arg, parameter.KEYWORD_ONLY, default=parameter.empty if default is None else None))
    if args.kwarg:
        params.append(parameter(args.kwarg.arg, parameter.VAR_KEYWORD))
    return inspect.Signature(params)


def _module_name(root, path):
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _source_imports(node, package):
    """Yield the module, optional imported name and local binding for each import."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.name, None, alias.asname or alias.name.split(".")[0]
    elif isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level:
            module = importlib.util.resolve_name("." * node.level + module, package)
        for alias in node.names:
            yield module, alias.name, alias.asname or alias.name


def _source_bindings(tree, package):
    bindings = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            bindings[node.name] = node
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef)):
            bindings.pop(node.name, None)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            for target in ast.walk(node):
                if isinstance(target, ast.Name) and isinstance(target.ctx, (ast.Store, ast.Del)):
                    bindings.pop(target.id, None)
        else:
            for target_module, name, local in _source_imports(node, package):
                bindings[local] = (target_module, name)
    return bindings


def _entrypoint_signature(bundle, verify_hashes):
    """Read the local import graph and resolve the declared entrypoint without importing it."""
    root = bundle.bundle_dir
    path, name = bundle.entrypoint_path()
    # Python prefers a package over a same-named .py file.
    paths = sorted(root.rglob("*.py"), key=lambda p: p.name == "__init__.py")
    modules = {_module_name(root, p): p for p in paths}
    local_roots = {key.split(".")[0] for key in modules}
    definitions = {}
    pending = [path]
    while pending:
        source = pending.pop()
        module = _module_name(root, source)
        if module in definitions:
            continue
        if verify_hashes and source.relative_to(root).as_posix() not in bundle.source_hashes:
            raise ValueError(f"Policy helper {source.relative_to(root)!s} is missing from source_hashes")
        tree = ast.parse(source.read_text(), filename=str(source))
        # Parsing alone accepts some invalid Python, for example a module-level return.
        compile(tree, str(source), "exec", dont_inherit=True)
        package = module if source.name == "__init__.py" else module.rpartition(".")[0]
        definitions[module] = _source_bindings(tree, package)
        top_level = set(tree.body)
        for node in ast.walk(tree):
            for target, attr, _ in _source_imports(node, package):
                parts = target.split(".")
                # An import can load parent packages and the named submodule.
                names = [".".join(parts[:i]) for i in range(1, len(parts) + 1)]
                if attr:
                    names.append(f"{target}.{attr}")
                pending.extend(modules[key] for key in names if key in modules and key not in definitions)
                if node in top_level and parts[0] not in local_roots and importlib.util.find_spec(parts[0]) is None:
                    raise ValueError(f"ModuleNotFoundError: {target}")

    module = _module_name(root, path)
    visited = set()
    while (module, name) not in visited:
        visited.add((module, name))
        binding = definitions.get(module, {}).get(name)
        if isinstance(binding, ast.FunctionDef):
            if binding.decorator_list:
                raise ValueError(f"Cannot verify decorated entrypoint {name!r} statically")
            return _declared_signature(binding)
        if not binding:
            raise ValueError(f"Entrypoint {name!r} is not callable or has no statically verifiable definition")
        module, name = binding
    raise ValueError(f"Cyclic entrypoint import for {name!r}")


def _vector(value, size):
    return isinstance(value, (list, tuple)) and len(value) == size and all(is_finite_number(v) for v in value)


def _bounds(pair, path):
    if not _vector(pair, 2) or pair[0] > pair[1]:
        raise ValueError(f"{path}: invalid bounds")
    return pair


def _joint_bounds(caps):
    limits = {}
    for source in (caps.get("model", {}).get("limits", {}), caps.get("joint_limits", {})):
        for joint, spec in source.items():
            if isinstance(spec, dict):
                if "min" in spec or "max" in spec:
                    spec = [spec.get("min"), spec.get("max")]
                elif "lower" in spec or "upper" in spec:
                    spec = [spec.get("lower"), spec.get("upper")]
                else:
                    continue  # Velocity and tolerance fields do not specify a position bound.
            low, high = _bounds(spec, f"capabilities limits for {joint}")
            if joint in limits:
                lo, hi = limits[joint]
                low, high = max(lo, low), min(hi, high)
            limits[joint] = _bounds((low, high), f"capabilities limits for {joint}")
    return limits


def _workspace_bounds(box):
    if not isinstance(box, dict) or box.get("frame", "base_link") != "base_link":
        return None
    if "min" in box and "max" in box:
        if not all(_vector(box[key], 3) for key in ("min", "max")):
            raise ValueError("capabilities.workspace: expected min and max XYZ")
        pairs = zip(box["min"], box["max"])
    elif all(axis in box for axis in "xyz"):
        pairs = [box[axis] for axis in "xyz"]
    elif all("min_" + axis in box and "max_" + axis in box for axis in "xyz"):
        pairs = [(box["min_" + axis], box["max_" + axis]) for axis in "xyz"]
    elif all(axis + "_min" in box and axis + "_max" in box for axis in "xyz"):
        pairs = [(box[axis + "_min"], box[axis + "_max"]) for axis in "xyz"]
    else:
        return None
    return [_bounds(pair, f"capabilities.workspace.{axis}") for axis, pair in zip("xyz", pairs)]


def _check_parameters(parameters, caps, summary, errors, warnings):
    limits = _joint_bounds(caps)
    box = _workspace_bounds(caps.get("workspace"))
    if caps.get("workspace") and box is None:
        warnings.append("capabilities.workspace: no identifiable base_link box")

    def visit(value, path, key="", frame=None):
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"{path}: non-finite number")
        if key.endswith(("quaternion_xyzw", "quat_xyzw")):
            q = [value.get(axis) for axis in "xyzw"] if isinstance(value, dict) and len(value) == 4 else value
            ok_q, _ = validate_unit_vector(q, 4, tol=1e-3, label="quaternion")
            if not ok_q:
                errors.append(f"{path}: expected a unit XYZW quaternion")
        if key in ("rotation", "R", "transform", "t_cam_from_world") or key.startswith("T_"):
            size = 3 if key in ("rotation", "R") else 4
            if not is_rigid_matrix(value, size):
                errors.append(f"{path}: invalid rigid {size}x{size} matrix")
        if key in limits and not is_finite_number(value):
            errors.append(f"{path}: expected a finite joint position")
        if key in limits and is_finite_number(value):
            lo, hi = limits[key]
            margin = min(value - lo, hi - value)
            if not math.isfinite(margin):
                raise ValueError(f"{path}: joint margin exceeds numeric range")
            # The Evo carriage is prismatic. Its clearance is measured in metres.
            if key == "carriage_joint":
                previous = summary.get("min_joint_margin_m")
                if previous is None or margin < previous:
                    summary["min_joint_margin_m"] = margin
            elif summary["min_joint_margin_rad"] is None or margin < summary["min_joint_margin_rad"]:
                summary.update(min_joint_margin_rad=margin, tightest_joint=key)
            if margin < 0:
                errors.append(f"{path}: {value} outside joint bounds [{lo}, {hi}]")
        if key == "position" and frame == "base_link" and box:
            if not _vector(value, 3):
                errors.append(f"{path}: expected finite base_link XYZ")
            else:
                for axis, v, (lo, hi) in zip("xyz", value, box):
                    margin = min(v - lo, hi - v)
                    if not math.isfinite(margin):
                        raise ValueError(f"{path}.{axis}: workspace margin exceeds numeric range")
                    previous = summary["min_workspace_margin_m"]
                    if previous is None or margin < previous:
                        summary["min_workspace_margin_m"] = margin
                    if margin < 0:
                        errors.append(f"{path}.{axis}: {v} outside workspace [{lo}, {hi}]")
        if isinstance(value, dict):
            frame = value.get("frame", value.get("frame_id", frame))
            for name in sorted(value):
                child = f"{path}.{name}" if name.isidentifier() else f"{path}[{json.dumps(name)}]"
                visit(value[name], child, name, frame)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                visit(item, f"{path}[{i}]", frame=frame)

    visit(parameters, "$.parameters")


def _check_lint(root, report):
    files = [str(_bundle_file(root, str(p.relative_to(root)))) for p in sorted(root.rglob("*.py"))]
    for tool in ("ruff", "ty"):
        binary = shutil.which(tool)
        if binary is None:
            report["checks"].append({"name": tool, "status": "skipped"})
            report["warnings"].append(f"{tool} is not installed")
            continue
        options = ["--no-fix", "--no-cache"] if tool == "ruff" else ["--python", sys.executable]
        proc = subprocess.run([binary, "check", *options, *files], cwd=root,
                              capture_output=True, text=True, timeout=30)
        report["checks"].append({"name": tool, "status": "failed" if proc.returncode else "passed",
                                 "output": (proc.stdout + proc.stderr).strip()})
        if proc.returncode:
            report["errors"].append(f"{tool} check failed")


def _check_report():
    return {"ok": False, "checks": [], "errors": [], "warnings": [], "bundle_hash": None,
            "summary": {"min_joint_margin_rad": None, "tightest_joint": None, "min_workspace_margin_m": None}}


def check_policy_bundle(bundle_path, *, capabilities=None, verify_hashes=True, run_lint=False) -> dict:
    """Validate the manifest, sources, call signature and metric bounds without calling the policy."""
    report = _check_report()
    stage = "manifest"
    try:
        path = Path(bundle_path).absolute()
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("Symlink in bundle path")
        manifest = _bundle_file(path.resolve(), "policy.json") if path.is_dir() else _bundle_file(path.parent, path.name)
        raw = json.loads(manifest.read_text())
        if not isinstance(raw, dict) or not {"schema", "status"} <= raw.keys():
            raise ValueError("policy.json must declare schema and status")
        root = manifest.resolve().parent
        bundle = PolicyBundle(**raw, bundle_dir=root)
        try:
            report["bundle_hash"] = bundle.content_hash()
        except ValueError:
            pass  # The recursive scan below reports the paths to non-finite parameters.
        report["checks"].append({"name": stage, "status": "passed"})

        stage = "sources"
        # An imported helper can be reached even when only the entrypoint is listed.
        for candidate in root.rglob("*"):
            if candidate.is_symlink():
                raise ValueError(f"Symlink in bundle: {candidate.relative_to(root)}")
        if verify_hashes:
            bundle.verify_sources()
        else:
            bundle.entrypoint_path()
            for rel in bundle.source_hashes:
                _bundle_file(root, rel)
        report["checks"].append({"name": stage, "status": "passed", "hashes_verified": verify_hashes})

        stage = "parameters"
        if capabilities is not None and not isinstance(capabilities, dict):
            raise ValueError("capabilities must be an object")
        _check_parameters(bundle.parameters, capabilities or {}, report["summary"], report["errors"], report["warnings"])
        report["checks"].append({"name": stage, "status": "failed" if report["errors"] else "passed"})
        if report["bundle_hash"] is None and not report["errors"]:
            report["errors"].append("Manifest has a non-finite value outside parameters")
        if report["bundle_hash"]:
            stage = "entrypoint"
            signature = _entrypoint_signature(bundle, verify_hashes)
            _bind_policy(signature, None, bundle, workspace=root, execute=False, output_dir=root)
            report["checks"].append({"name": stage, "status": "passed"})

            stage = "hygiene"
            if bundle.status == "draft" and not bundle.provenance:
                report["warnings"].append("policy.json provenance is empty (record calibration/trial source)")
            bundle_py_files = [
                _bundle_file(root, str(p.relative_to(root)))
                for p in sorted(root.rglob("*.py"))
                if p.is_file()
            ]
            hygiene_errors = audit_policy_source(bundle_py_files, bundle=bundle)
            report["errors"].extend(hygiene_errors)
            report["checks"].append({"name": stage, "status": "failed" if hygiene_errors else "passed"})
        if run_lint:
            stage = "lint"
            _check_lint(root, report)
    except (OSError, ValueError, AttributeError, TypeError, OverflowError, SyntaxError, ImportError, subprocess.SubprocessError) as exc:
        report["checks"].append({"name": stage, "status": "failed"})
        report["errors"].append(f"{stage}: {type(exc).__name__}: {exc}")
    report["ok"] = not report["errors"]
    return report


def rehash_bundle(
    bundle_path: str | Path,
    *,
    include_files: Sequence[str | Path] = (),
    include_all_py: bool = True,
) -> dict[str, Any]:
    """Recompute and atomically persist ``source_hashes`` for a ``PolicyBundle`` after edits."""
    path = Path(bundle_path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink in bundle path")
    manifest_path = _bundle_file(path.resolve(), "policy.json") if path.is_dir() else _bundle_file(path.parent, path.name)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("policy.json must contain a JSON object")
    root = manifest_path.resolve().parent
    bundle = PolicyBundle(**raw, bundle_dir=root)

    entry_path, _ = bundle.entrypoint_path()
    tracked: set[Path] = {entry_path}
    for rel in bundle.source_hashes:
        candidate = root / rel
        if candidate.is_file():
            tracked.add(_bundle_file(root, rel))
    if include_all_py:
        for py_file in sorted(root.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            tracked.add(_bundle_file(root, py_file.relative_to(root).as_posix()))
    for extra in include_files:
        extra_path = Path(extra)
        rel = extra_path.resolve().relative_to(root).as_posix() if extra_path.is_absolute() else extra_path.as_posix()
        tracked.add(_bundle_file(root, rel))

    new_hashes = source_manifest(sorted(tracked), root=root)
    updated_files = sorted(
        k for k in set(new_hashes) | set(bundle.source_hashes)
        if new_hashes.get(k) != bundle.source_hashes.get(k)
    )
    updated = PolicyBundle(
        task=bundle.task,
        entrypoint=bundle.entrypoint,
        parameters=bundle.parameters,
        provenance=bundle.provenance,
        structure=bundle.structure,
        source_hashes=new_hashes,
        status=bundle.status,
        schema=bundle.schema,
        bundle_dir=root,
    )
    updated.save(manifest_path)
    return {
        "ok": True,
        "manifest": str(manifest_path),
        "bundle_hash": updated.content_hash(),
        "source_hashes": updated.source_hashes,
        "updated": updated_files,
    }


def _parse_param_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def apply_param_overrides(parameters: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply dot-path ``key=value`` overrides onto a deep copy of ``parameters``."""
    out = json.loads(json.dumps(parameters))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--param must be KEY=VALUE (got {item!r})")
        path_str, raw_val = item.split("=", 1)
        keys = [part.strip() for part in path_str.split(".") if part.strip()]
        if not keys:
            raise ValueError(f"Empty --param key in {item!r}")
        node = out
        for key in keys[:-1]:
            child = node.get(key)
            if not isinstance(child, dict):
                child = {}
                node[key] = child
            node = child
        node[keys[-1]] = _parse_param_value(raw_val)
    reject_joint_overrides(out)
    return out


def summarize_policy_trace(trace_path: Path | None) -> dict[str, Any]:
    """Summarize ``trace.json`` for live agent handoff (tracking residuals, gates, keyframes)."""
    raw_trace: list[dict[str, Any]] = []
    measured: dict[str, Any] = {}
    if trace_path is not None and Path(trace_path).is_file():
        try:
            payload = json.loads(Path(trace_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        if isinstance(payload, dict):
            if isinstance(payload.get("trace"), list):
                raw_trace = [ev for ev in payload["trace"] if isinstance(ev, dict)]
            if isinstance(payload.get("measured"), dict):
                measured = dict(payload["measured"])

    def _delta_mm(actual: Any, planned: Any) -> list[float] | None:
        if not (isinstance(actual, (list, tuple)) and isinstance(planned, (list, tuple))
                and len(actual) == 3 and len(planned) == 3):
            return None
        try:
            vals = [(float(a) - float(p)) * 1000.0 for a, p in zip(actual, planned)]
        except (TypeError, ValueError):
            return None
        return [round(v, 2) for v in vals] if all(math.isfinite(v) for v in vals) else None

    endpoints: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    gate_bypassed: list[dict[str, Any]] = []
    keyframes: list[dict[str, Any]] = []
    side_deltas: dict[str, list[list[float]]] = {"left": [], "right": []}
    max_palm_err_mm = 0.0
    max_nip_err_mm = 0.0
    stalls_or_timeouts = 0

    for ev in raw_trace:
        etype = ev.get("event")
        if etype == "gate_bypassed":
            gate_bypassed.append({"gate": ev.get("gate", ""), "stage": ev.get("stage", ""), "reason": ev.get("reason", "")})
        elif etype == "keyframe":
            keyframes.append({"tag": ev.get("tag"), "stage": ev.get("stage"), "cameras": ev.get("cameras")})
        elif etype == "pickup_endpoint":
            side = str(ev.get("side", ""))
            raw_tgt = ev.get("target")
            tgt: dict[str, Any] = raw_tgt if isinstance(raw_tgt, dict) else {}
            planned = tgt.get("position")
            actual = ev.get("actual_palm")
            d_mm = ev.get("delta_xyz_mm") if isinstance(ev.get("delta_xyz_mm"), list) else _delta_mm(actual, planned)
            palm_err_m = ev.get("palm_error_m")
            nip_err_m = ev.get("nip_error_m")
            clear_m = ev.get("hand_clearance_m")
            rec: dict[str, Any] = {
                "stage": ev.get("stage"),
                "side": side,
                "phase": ev.get("phase"),
                "delta_xyz_mm": d_mm,
                "palm_error_mm": round(float(palm_err_m) * 1000.0, 2) if isinstance(palm_err_m, (int, float)) and math.isfinite(float(palm_err_m)) else None,
                "nip_error_mm": round(float(nip_err_m) * 1000.0, 2) if isinstance(nip_err_m, (int, float)) and math.isfinite(float(nip_err_m)) else None,
                "hand_clearance_mm": round(float(clear_m) * 1000.0, 2) if isinstance(clear_m, (int, float)) and math.isfinite(float(clear_m)) else None,
            }
            for k in ("tracking_rms_rad", "peak_effort_nm"):
                if ev.get(k) is not None:
                    rec[k] = ev[k]
            if d_mm is not None and side in side_deltas:
                side_deltas[side].append(d_mm)
            if rec["palm_error_mm"] is not None:
                max_palm_err_mm = max(max_palm_err_mm, float(rec["palm_error_mm"]))
            if rec["nip_error_mm"] is not None:
                max_nip_err_mm = max(max_nip_err_mm, float(rec["nip_error_mm"]))
            endpoints.append(rec)
        elif etype in ("laydown_check", "approach_fk", "approach_hover_fk", "approach_stopped_fk"):
            rec = {"event": etype, "stage": ev.get("stage"), "reason": ev.get("reason")}
            for s in ("left", "right"):
                d_mm = _delta_mm(ev.get(f"{s}_actual_palm"), ev.get(f"{s}_planned_palm"))
                if d_mm is not None:
                    rec[f"{s}_delta_xyz_mm"] = d_mm
                    side_deltas[s].append(d_mm)
                err_m = ev.get(f"{s}_error_m")
                if isinstance(err_m, (int, float)) and math.isfinite(float(err_m)):
                    rec[f"{s}_error_mm"] = round(float(err_m) * 1000.0, 2)
                    max_palm_err_mm = max(max_palm_err_mm, float(err_m) * 1000.0)
            endpoints.append(rec)
        elif etype in ("pickup_action_failed", "approach_action_failed", "pickup_interrupted"):
            raw_receipt = ev.get("receipt")
            receipt: dict[str, Any] = raw_receipt if isinstance(raw_receipt, dict) else {}
            reason = str(ev.get("reason") or receipt.get("reason") or "")
            if any(tok in reason.lower() for tok in ("stall", "timeout", "tracking")):
                stalls_or_timeouts += 1
            raw_dyn = receipt.get("dynamics")
            dyn: dict[str, Any] = raw_dyn if isinstance(raw_dyn, dict) else {}
            fail_rec: dict[str, Any] = {
                "event": etype,
                "stage": ev.get("stage"),
                "reason": reason,
                "state": receipt.get("state"),
                "physical_stop_verified": receipt.get("physical_stop_verified"),
            }
            if dyn.get("tracking_rms_rad") is not None:
                fail_rec["tracking_rms_rad"] = dyn.get("tracking_rms_rad")
            if dyn.get("peak_effort_nm") is not None:
                fail_rec["peak_effort_nm"] = dyn.get("peak_effort_nm")
            failures.append(fail_rec)

    mean_delta_xyz_mm = {
        s: [round(sum(v[axis] for v in rows) / len(rows), 2) for axis in range(3)]
        for s, rows in side_deltas.items()
        if rows
    }
    return {
        "tracking_summary": {
            "endpoint_count": len(endpoints),
            "max_palm_error_mm": round(max_palm_err_mm, 2) if endpoints else None,
            "max_nip_error_mm": round(max_nip_err_mm, 2) if max_nip_err_mm > 0.0 else None,
            "mean_delta_xyz_mm": mean_delta_xyz_mm,
            "stalls_or_timeouts": stalls_or_timeouts,
            "failures": failures,
            "endpoints": endpoints,
        },
        "gate_bypassed": gate_bypassed,
        "keyframes": keyframes,
        "measured": measured,
    }


def run_policy_bundle(
    bundle_dir: str | Path,
    *,
    execute: bool = False,
    output_dir: str | Path | None = None,
    workspace: str | Path | None = None,
    param_overrides: Sequence[str] = (),
    verify_hashes: bool = True,
    ctx: Any = None,
) -> dict[str, Any]:
    """Execute a compiled policy bundle in-process and emit a structured handoff report.

    Designed for live agents wrapping a compiled policy: runs at 0 LLM latency until
    completion or any task/qualification gate, then writes ``handoff.json`` with
    signed tracking residuals, keyframes, and exact stop reason so the live agent
    can step in, recover, and patch the bundle.
    """
    ws = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
    out_dir = Path(output_dir) if output_dir is not None else (ws / "output" / f"policy-run-{int(time.time())}")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle, entrypoint = load_policy(bundle_dir, verify_hashes=verify_hashes)
    params = apply_param_overrides(bundle.parameters, param_overrides)

    own_ctx = ctx is None
    if own_ctx:
        from .runtime import Context
        ctx_obj = Context()
    else:
        ctx_obj = ctx

    step = "exception"
    ok = False
    why = ""
    frames: list[str] = []
    measured: dict[str, Any] = {}
    error_detail: dict[str, Any] | None = None

    def _invoke(active_ctx: Any) -> None:
        nonlocal step, ok, why, frames, measured, error_detail
        try:
            res = entrypoint(
                active_ctx,
                params,
                execute=bool(execute),
                workspace=ws,
                output_dir=out_dir,
                bundle=bundle,
            )
            step = str(getattr(res, "step", "complete"))
            ok = bool(getattr(res, "ok", False))
            why = str(getattr(res, "why", "") or "")
            frames = [str(f) for f in (getattr(res, "frames", ()) or ())]
            res_measured = getattr(res, "measured", None)
            if isinstance(res_measured, dict):
                measured = dict(res_measured)
        except Exception as exc:
            step = "exception"
            ok = False
            why = f"{type(exc).__name__}: {exc}"
            error_detail = {"type": type(exc).__name__, "message": str(exc)}
            receipt = getattr(exc, "result", None)
            if isinstance(receipt, dict):
                error_detail["receipt"] = receipt

    if own_ctx:
        with ctx_obj as active_ctx:
            _invoke(active_ctx)
    else:
        _invoke(ctx_obj)

    trace_path = out_dir / "trace.json"
    summary = summarize_policy_trace(trace_path if trace_path.is_file() else None)
    goal_achieved = bool(measured.get("goal_achieved", summary["measured"].get("goal_achieved", False)))
    handoff_required = (not ok) or (bool(execute) and not goal_achieved)
    handoff_path = out_dir / "handoff.json"
    report: dict[str, Any] = {
        "ok": ok,
        "goal_achieved": goal_achieved,
        "handoff_required": handoff_required,
        "execute": bool(execute),
        "step": step,
        "why": why,
        "bundle_dir": str(Path(bundle_dir)),
        "output_dir": str(out_dir),
        "trace_path": str(trace_path) if trace_path.is_file() else None,
        "handoff_path": str(handoff_path),
        "tracking_summary": summary["tracking_summary"],
        "gate_bypassed": summary["gate_bypassed"],
        "keyframes": summary["keyframes"],
        "frames": frames[-6:],
        "measured": {
            k: v
            for k, v in (measured or summary["measured"]).items()
            if k in ("mode", "execute", "goal_achieved", "fold1_direction", "fold2_direction",
                     "fold1_verification", "terminal_verification", "view_agreement")
        },
    }
    if error_detail is not None:
        report["error"] = error_detail
    handoff_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return report


def build_cli_parser():
    parser = argparse.ArgumentParser(prog="python -m api.policy_contract")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Check a policy bundle without calling its entrypoint.")
    check.add_argument("bundle_dir", type=Path)
    source = check.add_mutually_exclusive_group()
    source.add_argument("--capabilities", type=Path, help="Saved evo_capabilities JSON")
    source.add_argument("--live", action="store_true", help="Read capabilities from the managed session")
    check.add_argument("--no-verify-hashes", action="store_true")
    check.add_argument("--lint", action="store_true")

    rehash = sub.add_parser("rehash", help="Refresh SHA-256 source_hashes in policy.json after editing bundle files.")
    rehash.add_argument("bundle_dir", type=Path)
    rehash.add_argument("--files", nargs="*", default=(), help="Optional extra relative files to include in source_hashes")
    rehash.add_argument("--tracked-only", action="store_true", help="Only rehash files already listed in source_hashes (plus entrypoint)")

    run = sub.add_parser("run", help="Run a workspace policy bundle over RAX_MCP_SOCKET and emit handoff.json on completion or gate stop.")
    run.add_argument("bundle_dir", type=Path)
    run.add_argument("--execute", action="store_true", help="Allow live robot motions (default is read-only preview)")
    run.add_argument("--output-dir", type=Path, help="Directory for trace.json and handoff.json")
    run.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="Dot-path parameter override (repeatable)")
    run.add_argument("--no-verify-hashes", action="store_true", help="Skip SHA-256 verification during rapid local iteration")
    return parser


def main(argv=None) -> int:
    args = build_cli_parser().parse_args(argv)
    if args.command == "rehash":
        try:
            report = rehash_bundle(
                args.bundle_dir,
                include_files=args.files,
                include_all_py=not args.tracked_only,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(report, separators=(",", ":"), allow_nan=False))
        return int(not report["ok"])

    if args.command == "run":
        try:
            report = run_policy_bundle(
                args.bundle_dir,
                execute=args.execute,
                output_dir=args.output_dir,
                param_overrides=args.param,
                verify_hashes=not args.no_verify_hashes,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            report = {"ok": False, "handoff_required": True, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(report, separators=(",", ":"), default=str))
        return int(not report["ok"])

    try:
        caps = None
        if args.live:
            from .runtime import Context
            with Context() as ctx:
                caps = ctx.value("evo_capabilities")
        elif args.capabilities:
            caps = json.loads(args.capabilities.read_text())
        report = check_policy_bundle(args.bundle_dir, capabilities=caps, verify_hashes=not args.no_verify_hashes,
                                     run_lint=args.lint)
    except (OSError, RuntimeError, ValueError) as exc:
        report = _check_report()
        report["errors"].append(f"capabilities: {exc}")
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
