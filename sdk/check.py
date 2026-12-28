"""Fast, ground-truth-free pre-flight validator CLI for RAX controllers and scripts.

Usable both inside generated agent workspaces (``python -m api.check``) and on the
host (``scripts/rax check`` / ``python -m sdk.check``). Uses stdlib, NumPy, and
relative SDK imports only, with zero robot motion.

Checks performed in one deterministic pass:
1. Python syntax (``ast.parse``) across target ``.py`` files.
2. RAX paradigm / confinement static check (no direct host/ROS/CAN/Evo-socket imports).
3. Closed-loop & contact-only impedance hygiene static check (no hardcoded Cartesian
   poses, literal multi-joint target dicts, hardcoded pixel crops/ROIs, open-loop
   motion without fresh observations, or ``evo_set_impedance`` paired with free-space
   motion).
4. Optional static lint (``ruff check``) and type check (``ty check``) when installed.
5. Coordinate-convention & geometric invariants across checked JSON files: finite
   values, unit quaternions, unit surface normals, proper SO(3) rotations, SE(3)
   4x4 homogeneous transforms, and valid camera intrinsics ``K``.
6. Joint-limit & soft-margin validation against documented Evo v3 bounds (or
   explicit ``--limits <json>`` / read-only ``--live-limits`` via ``evo_capabilities``),
   plus workspace ``MCP_CONTRACT.json`` ``fixed_sim_joints`` and ``joint_bounds``.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from .geometry import (
    as_matrix,
    is_finite_number,
    validate_intrinsics,
    validate_se3,
    validate_so3,
    validate_unit_vector,
)

DEFAULT_ARM_SOFT_LIMIT_MARGIN_RAD = 0.015
DEFAULT_WRIST_SOFT_LIMIT_MARGIN_RAD = 0.25

# Documented Evo v3 physical bounds (mirrors Evo URDF).
# Pass --limits <evo_capabilities.json> or --live-limits to check all 19+ joints.
DEFAULT_EVO_V3_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "carriage_joint": (0.0, 0.70),
    "neck_yaw_joint": (-1.5708, 1.5708),
    "neck_pitch_joint": (-0.31, 0.456),
    "left_joint2": (-0.20, 1.3963),
    "right_joint2": (-1.3963, 0.20),
    "left_joint4": (-0.0873, 1.8326),
    "right_joint4": (-1.8326, 0.0873),
    "left_joint5": (-1.5708, 1.5708),
    "right_joint5": (-1.5708, 1.5708),
    "left_finger_joint1": (-0.9016, 0.0),
    "right_finger_joint1": (-0.9016, 0.0),
}

_ARM_JOINT_NAMES = frozenset(
    f"{side}_joint{idx}" for side in ("left", "right") for idx in range(1, 8)
)
_EVO_JOINT_KEYS = frozenset(
    {
        *_ARM_JOINT_NAMES,
        "left_finger_joint1",
        "right_finger_joint1",
        "carriage_joint",
        "neck_yaw_joint",
        "neck_pitch_joint",
    }
)
_WRIST_MARGIN_JOINTS = frozenset({"left_joint5", "right_joint5"})

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".agents",
        "runtime",
        "output",
        "node_modules",
    }
)

_FORBIDDEN_IMPORTS = frozenset({"rax", "rclpy", "rospy", "zenoh", "can", "cantools", "python_can"})
_FORBIDDEN_PATH_TOKENS = (
    "/".join(("evo_ws", "src", "evo")),
    "/".join((".local", "evo", "agent")),
    "/".join(("", "run", "evo")),
)

_MOTION_TOOLS = frozenset(
    {
        "evo_move_joints",
        "evo_move_body",
        "evo_follow_path",
        "evo_move_pair",
        "evo_move_eef",
        "evo_move_carriage",
        "evo_move_neck",
        "evo_set_grip",
        "evo_gripper",
        "evo_drive",
        "evo_normal_slide",
        "evo_probe_surface",
        "evo_run_sequence",
        "evo_guarded_touchdown",
        "rax_move_base",
        "mock_move",
    }
)
_FREE_SPACE_MOTION_TOOLS = frozenset(
    {
        "evo_probe_surface",
        "evo_move_eef",
        "evo_move_carriage",
        "evo_move_neck",
        "evo_move_body",
        "evo_move_joints",
        "evo_guarded_touchdown",
    }
)
_FREE_SPACE_METHODS = frozenset(
    {
        "probe_surface",
        "move_eef",
        "safe_park",
        "guarded_touchdown",
        "move_carriage",
        "move_neck",
        "move_body",
        "move_joints",
    }
)
_CONTACT_ESTABLISHING_TOOLS = frozenset({"evo_probe_surface", "evo_guarded_touchdown", "evo_dynamics"})
_CONTACT_ESTABLISHING_METHODS = frozenset({"probe_surface", "guarded_touchdown", "verify_contact_receipt"})
_CONTACT_CONSUMING_TOOLS = frozenset({"evo_follow_path", "evo_move_pair", "evo_normal_slide"})
_CONTACT_CONSUMING_METHODS = frozenset({"follow_path", "move_pair", "normal_slide"})
_POSE_MOTION_TOOLS = frozenset({"evo_follow_path", "evo_move_eef", "evo_move_pair", "evo_run_sequence", "evo_guarded_touchdown"})
_JOINT_MOTION_TOOLS = frozenset({"evo_move_body", "evo_move_joints", "evo_run_sequence"})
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
    "move_neck": "evo_move_neck",
    "set_grip": "evo_set_grip",
    "normal_slide": "evo_normal_slide",
    "probe_surface": "evo_probe_surface",
    "run_sequence": "evo_run_sequence",
    "guarded_touchdown": "evo_guarded_touchdown",
    "move_base": "rax_move_base",
    "pixel_to_position": "evo_pixel_to_position",
    "camera_ray": "evo_camera_ray",
}
_OBSERVATION_TOOLS = frozenset(
    {
        "evo_observe",
        "evo_status",
        "evo_history",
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
        "mock_observe",
        "status",
    }
)
_OBSERVATION_CALL_NAMES = frozenset(
    {
        "observe",
        "status",
        "state",
        "history",
        "detect",
        "segment",
        "localize",
        "plane_fit",
        "pixel_to_position",
        "camera_ray",
        "Sam",
    }
)

_QUAT_KEY_EXACT = frozenset(
    {
        "quaternion",
        "quaternion_xyzw",
        "quaternion_wxyz",
        "quat",
        "quat_xyzw",
        "quat_wxyz",
        "left_quaternion_xyzw",
        "right_quaternion_xyzw",
    }
)
_NORMAL_KEY_EXACT = frozenset(
    {
        "normal",
        "normal_cam",
        "normal_base",
        "plane_normal",
        "plane_normal_cam",
        "plane_normal_base",
        "table_normal",
        "inward_base",
    }
)
_ROT_KEY_EXACT = frozenset({"r", "rot", "rotation", "rot_matrix", "rotation_matrix"})
_SE3_KEY_EXACT = frozenset({"t", "transform", "extrinsics", "t_base_cam", "t_cam_base"})
_NON_TARGET_JOINT_DICT_TOKENS = (
    "limit",
    "vel",
    "acc",
    "tol",
    "gain",
    "kp",
    "kd",
    "delta",
    "offset",
    "step",
    "scale",
    "margin",
    "sag",
    "effort",
    "torque",
    "temp",
    "std",
    "noise",
    "residual",
    "err",
    "weight",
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
    if key == "pixel":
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


def _find_hardcoded_joint_dicts(
    node: ast.AST, bindings: dict[str, ast.AST], hits: list[list[str]], depth: int = 0
) -> None:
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


def _is_nominal_impedance_reset(call: ast.Call) -> bool:
    """Return True when ``evo_set_impedance`` explicitly resets to nominal gains without overrides."""
    has_nominal = False
    for kw in call.keywords:
        if kw.arg == "preset" and isinstance(kw.value, ast.Constant) and kw.value.value == "nominal":
            has_nominal = True
        elif kw.arg in ("kp_scale", "kd_scale", "gripper_kp_scale", "gripper_kd_scale", "target_stiffness_xyz_n_m"):
            return False
    return has_nominal


def _expr_calls_in_order(node: ast.AST) -> list[ast.Call]:
    """Collect calls inside an expression in source evaluation order (skipping nested defs)."""
    out: list[ast.Call] = []

    def _visit(cur: ast.AST) -> None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(cur, ast.Call):
            for arg in cur.args:
                _visit(arg)
            for kw in cur.keywords:
                _visit(kw.value)
            _visit(cur.func)
            out.append(cur)
            return
        for child in ast.iter_child_nodes(cur):
            _visit(child)

    _visit(node)
    return out


def _has_contact_stop_kw(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "contact_stop":
            return not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
    return False


def _check_contact_only_impedance(tree: ast.AST, label: str, errors: list[str]) -> None:
    """Reject free-space or unconfirmed impedance usage in statement order."""
    seen_errors: set[tuple[int, int, str]] = set()

    def _emit(line_a: int, line_b: int, tag: str, msg: str) -> None:
        key = (line_a, line_b, tag)
        if key not in seen_errors:
            seen_errors.add(key)
            errors.append(msg)

    def _step_calls(calls: Sequence[ast.Call], state: tuple[int | None, bool]) -> tuple[int | None, bool]:
        active_imp, has_contact = state
        for call in calls:
            tool_name = _call_tool_name(call)
            func = call.func
            attr = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
            if attr == "set_impedance_preset":
                _emit(
                    call.lineno, -1, "legacy",
                    f"{label}:{call.lineno}: legacy set_impedance_preset() was removed; "
                    "use default Evo position control in free space and call evo_set_impedance only during confirmed contact",
                )
            if tool_name == "evo_set_impedance":
                if not has_contact:
                    _emit(
                        call.lineno, -2, "unconfirmed",
                        f"{label}:{call.lineno}: evo_set_impedance called without prior contact confirmation in scope; "
                        "use default Evo position control in free space and enable impedance only after confirmed contact "
                        "(e.g. evo_probe_surface, guarded_touchdown, or contact_stop)",
                    )
                    active_imp = call.lineno
                elif _is_nominal_impedance_reset(call):
                    active_imp = None
                    has_contact = False
                else:
                    active_imp = call.lineno
            elif tool_name in _FREE_SPACE_MOTION_TOOLS or attr in _FREE_SPACE_METHODS:
                if active_imp is not None:
                    _emit(
                        active_imp, call.lineno, "free_space",
                        f"{label}:{active_imp}: evo_set_impedance paired with free-space motion ({tool_name or attr} at line {call.lineno}); "
                        "use default Evo position control in free space and enable impedance only during confirmed cloth/tabletop contact",
                    )
                active_imp = None
                if tool_name in _CONTACT_ESTABLISHING_TOOLS or attr in _CONTACT_ESTABLISHING_METHODS:
                    has_contact = True
                else:
                    has_contact = False
            elif tool_name in _CONTACT_ESTABLISHING_TOOLS or attr in _CONTACT_ESTABLISHING_METHODS:
                has_contact = True
            elif tool_name in _CONTACT_CONSUMING_TOOLS or attr in _CONTACT_CONSUMING_METHODS:
                active_imp = None
                if _has_contact_stop_kw(call):
                    has_contact = True
        return active_imp, has_contact

    def _merge(a: tuple[int | None, bool], b: tuple[int | None, bool]) -> tuple[int | None, bool]:
        return (a[0] if a[0] is not None else b[0], a[1] or b[1])

    def _walk_stmts(stmts: Sequence[ast.stmt], state: tuple[int | None, bool]) -> tuple[int | None, bool]:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.If):
                state = _step_calls(_expr_calls_in_order(stmt.test), state)
                b_then = _walk_stmts(stmt.body, state)
                b_else = _walk_stmts(stmt.orelse, state) if stmt.orelse else state
                state = _merge(b_then, b_else)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                state = _step_calls(_expr_calls_in_order(stmt.iter), state)
                after = _walk_stmts(stmt.body, state)
                after = _walk_stmts(stmt.body, _merge(after, state))
                state = _merge(after, state)
                if stmt.orelse:
                    state = _walk_stmts(stmt.orelse, state)
            elif isinstance(stmt, ast.While):
                state = _step_calls(_expr_calls_in_order(stmt.test), state)
                after = _walk_stmts(stmt.body, state)
                after = _step_calls(_expr_calls_in_order(stmt.test), _merge(after, state))
                after = _walk_stmts(stmt.body, after)
                state = _merge(after, state)
                if stmt.orelse:
                    state = _walk_stmts(stmt.orelse, state)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    state = _step_calls(_expr_calls_in_order(item.context_expr), state)
                state = _walk_stmts(stmt.body, state)
            elif isinstance(stmt, ast.Try):
                body_st = _walk_stmts(stmt.body, state)
                handler_sts = [_walk_stmts(h.body, state) for h in stmt.handlers]
                else_st = _walk_stmts(stmt.orelse, body_st) if stmt.orelse else body_st
                merged = else_st
                for hs in handler_sts:
                    merged = _merge(merged, hs)
                state = _walk_stmts(stmt.finalbody, merged) if stmt.finalbody else merged
            else:
                state = _step_calls(_expr_calls_in_order(stmt), state)
        return state

    def _audit_scope(stmts: Sequence[ast.stmt]) -> None:
        active_imp, _ = _walk_stmts(stmts, (None, False))
        if active_imp is not None:
            _emit(
                active_imp, -3, "dangling",
                f"{label}:{active_imp}: evo_set_impedance left active at end of scope without a following contact motion or nominal reset",
            )

    _audit_scope(getattr(tree, "body", ()))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _audit_scope(node.body)


def _check_observation_before_motion_in_scope(stmts: Sequence[ast.stmt], label: str, errors: list[str]) -> None:
    """When a scope both observes and commands motion, require an observation before the first motion."""
    saw_obs = False
    first_ungrounded_motion: tuple[int, str] | None = None

    def _visit(items: Sequence[ast.stmt]) -> None:
        nonlocal saw_obs, first_ungrounded_motion
        for stmt in items:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.If):
                for call in _expr_calls_in_order(stmt.test):
                    _inspect(call)
                _visit(stmt.body)
                _visit(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                for call in _expr_calls_in_order(stmt.iter):
                    _inspect(call)
                _visit(stmt.body)
                _visit(stmt.orelse)
            elif isinstance(stmt, ast.While):
                for call in _expr_calls_in_order(stmt.test):
                    _inspect(call)
                _visit(stmt.body)
                _visit(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    for call in _expr_calls_in_order(item.context_expr):
                        _inspect(call)
                _visit(stmt.body)
            elif isinstance(stmt, ast.Try):
                _visit(stmt.body)
                for h in stmt.handlers:
                    _visit(h.body)
                _visit(stmt.orelse)
                _visit(stmt.finalbody)
            else:
                for call in _expr_calls_in_order(stmt):
                    _inspect(call)

    def _inspect(call: ast.Call) -> None:
        nonlocal saw_obs, first_ungrounded_motion
        tool_name = _call_tool_name(call)
        if _is_observation_call(call, tool_name):
            saw_obs = True
        elif tool_name in _MOTION_TOOLS and not saw_obs and first_ungrounded_motion is None:
            first_ungrounded_motion = (call.lineno, tool_name)

    _visit(stmts)
    if saw_obs and first_ungrounded_motion is not None:
        lineno, tool_name = first_ungrounded_motion
        errors.append(
            f"{label}:{lineno}: motion ({tool_name}) appears before any observation/state read in the same scope"
        )


def audit_policy_source(py_files: Sequence[Path]) -> list[str]:
    """Static anti-magic-number, observation-grounding, and contact-only impedance checks."""
    errors: list[str] = []

    for path in py_files:
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        bindings = _collect_simple_bindings(tree)
        label = path.name
        _check_contact_only_impedance(tree, label, errors)
        _check_observation_before_motion_in_scope(getattr(tree, "body", ()), label, errors)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_observation_before_motion_in_scope(node.body, label, errors)

        file_motion_tools: list[str] = []
        file_saw_observation = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            tool_name = _call_tool_name(node)
            if _is_observation_call(node, tool_name):
                file_saw_observation = True
            if tool_name in _MOTION_TOOLS:
                file_motion_tools.append(tool_name)

            # 1. Hardcoded Cartesian pose coordinates in path/EEF/pair/touchdown/sequence motion calls.
            if tool_name in _POSE_MOTION_TOOLS:
                pose_hits: list[str] = []
                if tool_name == "evo_guarded_touchdown" and len(node.args) >= 3:
                    if _is_numeric_sequence(_resolve_expr(node.args[2], bindings), (3,)):
                        pose_hits.append("palm_position")
                for arg in node.args:
                    _find_hardcoded_poses(arg, bindings, pose_hits)
                for kw in node.keywords:
                    if kw.arg in ("position", "midpoint", "palm_position") and _is_numeric_sequence(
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

            # 2. Hardcoded multi-joint target dicts in joint/body/sequence motion calls.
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
                        "solve targets from live observations or pass explicit parameters"
                    )

            # 3. Hardcoded pixel/box literals in localization or segmentation calls.
            if tool_name in _PIXEL_TOOLS:
                for kw in node.keywords:
                    if kw.arg and _is_pixel_literal_arg(kw.arg, _resolve_expr(kw.value, bindings)):
                        errors.append(
                            f"{label}:{node.lineno}: hardcoded literal {kw.arg!r} pixel/box in {tool_name}; "
                            "derive image coordinates from live perception"
                        )

        if file_motion_tools and not file_saw_observation:
            tools_csv = ", ".join(sorted(set(file_motion_tools)))
            errors.append(
                f"{label}: open-loop motion without fresh observation/state read (calls {tools_csv} without observing live state)"
            )

    return errors


def _try_matrix(value: Any, rows: int, cols: int) -> Any:
    try:
        return as_matrix(value, rows, cols)
    except ValueError:
        return None


def _is_quat_key(key: str) -> bool:
    lk = key.lower()
    return lk in _QUAT_KEY_EXACT or lk.endswith(("_quaternion", "_quaternion_xyzw", "_quaternion_wxyz", "_quat", "_quat_xyzw"))


def _is_normal_key(key: str) -> bool:
    lk = key.lower()
    return lk in _NORMAL_KEY_EXACT or lk.endswith(("_normal", "_normal_cam", "_normal_base", "_unit"))


def _is_rot_key(key: str) -> bool:
    lk = key.lower()
    return lk in _ROT_KEY_EXACT or lk.startswith("r_") or lk.endswith(("_r", "_rot", "_rotation"))


def _is_se3_key(key: str) -> bool:
    lk = key.lower()
    return lk in _SE3_KEY_EXACT or lk.startswith("t_") or "_t_" in lk or lk.endswith("_transform")


def _discover_inputs(targets: Sequence[Path]) -> tuple[list[Path], list[Path]]:
    py_files: list[Path] = []
    json_files: list[Path] = []
    seen_py: set[Path] = set()
    seen_json: set[Path] = set()

    def _add_py(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen_py and rp.is_file():
            seen_py.add(rp)
            py_files.append(rp)

    def _add_json(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen_json and rp.is_file():
            seen_json.add(rp)
            json_files.append(rp)

    for raw in targets:
        target = raw.resolve()
        if not target.exists():
            raise FileNotFoundError(f"Target path does not exist: {raw}")
        if target.is_file():
            if target.suffix == ".py":
                _add_py(target)
            elif target.suffix == ".json":
                _add_json(target)
            continue

        for item in sorted(target.rglob("*")):
            if any(part in _SKIP_DIRS for part in item.relative_to(target).parts):
                continue
            if not item.is_file():
                continue
            if item.suffix == ".py":
                _add_py(item)
            elif item.suffix == ".json" and item.name in ("structure.json", "calibration.json", "extrinsics.json"):
                _add_json(item)

    return py_files, json_files


def _check_syntax_and_paradigm(py_files: Sequence[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    syntax_errors: list[str] = []
    paradigm_errors: list[str] = []
    for path in py_files:
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            syntax_errors.append(f"{path}: {exc}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in _FORBIDDEN_IMPORTS:
                        paradigm_errors.append(f"{path}:{node.lineno}: forbidden direct import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in _FORBIDDEN_IMPORTS:
                    paradigm_errors.append(f"{path}:{node.lineno}: forbidden direct import from {node.module!r}")
        for token in _FORBIDDEN_PATH_TOKENS:
            if token in text:
                paradigm_errors.append(f"{path}: hardcoded host/Evo runtime path token {token!r}")

    syntax_res = {
        "name": "syntax",
        "ok": not syntax_errors,
        "status": "passed" if not syntax_errors else "failed",
        "severity": "error",
        "message": f"parsed {len(py_files)} Python file(s)" if not syntax_errors else f"{len(syntax_errors)} syntax error(s)",
        "details": syntax_errors,
    }
    paradigm_res = {
        "name": "paradigm",
        "ok": not paradigm_errors,
        "status": "passed" if not paradigm_errors else "failed",
        "severity": "error",
        "message": "no host/hardware bypass imports or paths" if not paradigm_errors else f"{len(paradigm_errors)} RAX paradigm violation(s)",
        "details": paradigm_errors,
    }
    return syntax_res, paradigm_res


def _resolve_tool_bin(tool_name: str) -> str | None:
    venv_sibling = Path(sys.executable).parent / tool_name
    if venv_sibling.is_file():
        return str(venv_sibling)
    resolved_sibling = Path(sys.executable).resolve().with_name(tool_name)
    if resolved_sibling.is_file():
        return str(resolved_sibling)
    return shutil.which(tool_name)


def _run_external_tool(name: str, tool_bin: str | None, args: list[str], *, skip: bool) -> dict[str, Any]:
    if skip:
        return {
            "name": name,
            "ok": True,
            "status": "skipped",
            "severity": "info",
            "message": "skipped by flag",
            "details": [],
        }
    if not args:
        return {
            "name": name,
            "ok": True,
            "status": "skipped",
            "severity": "info",
            "message": "no Python files to check",
            "details": [],
        }
    if tool_bin is None:
        return {
            "name": name,
            "ok": True,
            "status": "skipped",
            "severity": "info",
            "message": f"{name} not installed in environment",
            "details": [],
        }
    proc = subprocess.run([tool_bin, "check", *args], check=False, text=True, capture_output=True)
    output_lines = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
    ok = proc.returncode == 0
    return {
        "name": name,
        "ok": ok,
        "status": "passed" if ok else "failed",
        "severity": "error",
        "message": f"{name} passed ({len(args)} file(s))" if ok else f"{name} reported issues (exit {proc.returncode})",
        "details": [] if ok else output_lines[:40],
    }


def _check_policy_hygiene(py_files: Sequence[Path]) -> dict[str, Any]:
    errors = audit_policy_source(py_files)
    return {
        "name": "policy_hygiene",
        "ok": not errors,
        "status": "passed" if not errors else "failed",
        "severity": "error",
        "message": (
            f"checked {len(py_files)} Python file(s) for static control hygiene and contact-only impedance"
            if not errors
            else f"{len(errors)} control hygiene / magic-number violation(s)"
        ),
        "details": errors,
    }


def _discover_workspace_contract(targets: Sequence[Path]) -> Mapping[str, Any]:
    for raw in targets:
        start = raw.resolve()
        cur = start if start.is_dir() else start.parent
        for folder in (cur, *cur.parents):
            candidate = folder / "MCP_CONTRACT.json"
            if candidate.is_file():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(data, Mapping):
                        return data
                except (OSError, ValueError):
                    return {}
    return {}


def _load_joint_limits(
    *,
    limits_path: Path | None,
    live_limits: bool,
    arm_margin_rad: float,
    fixed_sim_joints: Sequence[str] = (),
    contract: Mapping[str, Any] | None = None,
    context_factory: Any | None = None,
) -> tuple[dict[str, tuple[float, float]], float, str, set[str], dict[str, tuple[float, float]]]:
    limits = dict(DEFAULT_EVO_V3_JOINT_LIMITS)
    margin = float(arm_margin_rad)
    source = "builtin_evo_v3_defaults"
    fixed: set[str] = {str(j) for j in fixed_sim_joints if str(j).strip()}
    configured_bounds: dict[str, tuple[float, float]] = {}

    def _ingest_bounds(raw_bounds: Any) -> None:
        if not isinstance(raw_bounds, Mapping):
            return
        for jname, entry in raw_bounds.items():
            if isinstance(entry, list) and len(entry) == 2 and all(is_finite_number(v) for v in entry):
                lo, hi = float(entry[0]), float(entry[1])
                if lo < hi:
                    configured_bounds[str(jname)] = (lo, hi)

    if contract:
        raw_fixed = contract.get("fixed_sim_joints")
        if isinstance(raw_fixed, list):
            fixed.update(str(j) for j in raw_fixed if isinstance(j, str) and j.strip())
        _ingest_bounds(contract.get("joint_bounds"))

    def _ingest_payload(raw: Any) -> None:
        nonlocal margin
        if not isinstance(raw, Mapping):
            raise ValueError("Joint limits JSON must be an object")
        motion = raw.get("motion")
        if isinstance(motion, Mapping) and is_finite_number(motion.get("arm_soft_limit_margin_rad")):
            margin = float(motion["arm_soft_limit_margin_rad"])
        raw_fixed = raw.get("fixed_sim_joints")
        if isinstance(raw_fixed, list):
            fixed.update(str(j) for j in raw_fixed if isinstance(j, str) and j.strip())
        _ingest_bounds(raw.get("joint_bounds"))
        table: Any = raw
        if isinstance(raw.get("model"), Mapping) and isinstance(raw["model"].get("limits"), Mapping):
            table = raw["model"]["limits"]
        elif isinstance(raw.get("limits"), Mapping):
            table = raw["limits"]
        for jname, entry in table.items():
            if isinstance(entry, Mapping) and is_finite_number(entry.get("lower")) and is_finite_number(entry.get("upper")):
                lo, hi = float(entry["lower"]), float(entry["upper"])
            elif isinstance(entry, list) and len(entry) == 2 and all(is_finite_number(v) for v in entry):
                lo, hi = float(entry[0]), float(entry[1])
            else:
                continue
            if lo < hi:
                limits[str(jname)] = (lo, hi)

    if limits_path is not None:
        _ingest_payload(json.loads(limits_path.read_text(encoding="utf-8")))
        source = str(limits_path)
    if live_limits:
        factory = context_factory
        if factory is None:
            from .runtime import Context
            factory = Context
        with factory() as ctx:
            caps = ctx.value("evo_capabilities")
        _ingest_payload(caps)
        source = "live:evo_capabilities"
    return limits, margin, source, fixed, configured_bounds


def _is_non_target_dict(parent_key: str) -> bool:
    lk = parent_key.lower()
    return any(tok in lk for tok in _NON_TARGET_JOINT_DICT_TOKENS)


def _walk_json_invariants(
    obj: Any,
    *,
    path: str,
    parent_key: str,
    geom_errors: list[str],
    joint_errors: list[str],
    wrist_warnings: list[str],
    joint_limits: Mapping[str, tuple[float, float]],
    arm_margin_rad: float,
    wrist_margin_rad: float,
    fixed_sim_joints: set[str],
    joint_bounds: Mapping[str, tuple[float, float]],
    stats: dict[str, int],
) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if type(obj) in (int, float):
        if not math.isfinite(float(obj)):
            geom_errors.append(f"{path}: non-finite number {obj!r}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _walk_json_invariants(
                item,
                path=f"{path}[{idx}]",
                parent_key=parent_key,
                geom_errors=geom_errors,
                joint_errors=joint_errors,
                wrist_warnings=wrist_warnings,
                joint_limits=joint_limits,
                arm_margin_rad=arm_margin_rad,
                wrist_margin_rad=wrist_margin_rad,
                fixed_sim_joints=fixed_sim_joints,
                joint_bounds=joint_bounds,
                stats=stats,
            )
        return
    if not isinstance(obj, Mapping):
        return

    skip_joint_bounds = _is_non_target_dict(parent_key)
    if not skip_joint_bounds:
        numeric_keys = {str(k) for k, v in obj.items() if is_finite_number(v)}
        for side in ("left", "right"):
            upper_arm = {f"{side}_joint{i}" for i in range(1, 5)}
            if (numeric_keys & upper_arm) and f"{side}_joint5" not in numeric_keys:
                wrist_warnings.append(
                    f"{path}: commands {side} arm joints without {side}_joint5 "
                    "(include wrist joints in targets near limits to avoid passive sag drift)"
                )
    for key, val in obj.items():
        key_str = str(key)
        child_path = f"{path}.{key_str}" if path else key_str

        if _is_quat_key(key_str) and isinstance(val, list):
            stats["quaternions"] += 1
            ok, reason = validate_unit_vector(val, 4, tol=1e-3, label="quaternion")
            if not ok:
                geom_errors.append(f"{child_path}: {reason}")
            continue

        if _is_normal_key(key_str) and isinstance(val, list):
            stats["normals"] += 1
            ok, reason = validate_unit_vector(val, 3, tol=1e-3, label="normal")
            if not ok:
                geom_errors.append(f"{child_path}: {reason}")
            continue

        if _is_se3_key(key_str):
            m4 = _try_matrix(val, 4, 4)
            if m4 is not None:
                stats["transforms"] += 1
                ok, reason = validate_se3(m4)
                if not ok:
                    geom_errors.append(f"{child_path}: invalid SE(3) transform: {reason}")
                continue

        if _is_rot_key(key_str):
            m3 = _try_matrix(val, 3, 3)
            if m3 is not None:
                stats["rotations"] += 1
                ok, reason = validate_so3(m3)
                if not ok:
                    geom_errors.append(f"{child_path}: invalid SO(3) rotation: {reason}")
                continue

        if key_str.lower() == "k":
            k_res = validate_intrinsics(val)
            if k_res is not None:
                stats["intrinsics"] += 1
                ok, reason = k_res
                if not ok:
                    geom_errors.append(f"{child_path}: invalid camera intrinsics: {reason}")
                continue

        if not skip_joint_bounds and is_finite_number(val) and (
            key_str in fixed_sim_joints or key_str in joint_bounds or key_str in joint_limits
        ):
            q_val = float(val)
            stats["joints"] += 1
            if key_str in fixed_sim_joints:
                joint_errors.append(
                    f"{child_path}: {key_str} is configured as fixed/simulated (fixed_sim_joints); do not command it"
                )
                continue
            if key_str in joint_bounds:
                blo, bhi = joint_bounds[key_str]
                if q_val < blo or q_val > bhi:
                    joint_errors.append(
                        f"{child_path}: {q_val:+.4f} exceeds configured joint_bounds [{blo:+.4f}, {bhi:+.4f}]"
                    )
                    continue
            if key_str in joint_limits:
                lo, hi = joint_limits[key_str]
                margin = arm_margin_rad if key_str in _ARM_JOINT_NAMES else 0.0
                if key_str in _WRIST_MARGIN_JOINTS:
                    margin = max(margin, wrist_margin_rad)
                if q_val < lo or q_val > hi:
                    joint_errors.append(
                        f"{child_path}: {q_val:+.4f} exceeds hard limit [{lo:+.4f}, {hi:+.4f}]"
                    )
                elif margin > 0.0 and (q_val < lo + margin or q_val > hi - margin):
                    clearance = min(q_val - lo, hi - q_val)
                    joint_errors.append(
                        f"{child_path}: {q_val:+.4f} violates {'wrist' if key_str in _WRIST_MARGIN_JOINTS else 'arm'} soft-limit margin {margin:.3f} rad "
                        f"(clearance {clearance:.4f} rad from [{lo:+.4f}, {hi:+.4f}])"
                    )
            continue

        _walk_json_invariants(
            val,
            path=child_path,
            parent_key=key_str,
            geom_errors=geom_errors,
            joint_errors=joint_errors,
            wrist_warnings=wrist_warnings,
            joint_limits=joint_limits,
            arm_margin_rad=arm_margin_rad,
            wrist_margin_rad=wrist_margin_rad,
            fixed_sim_joints=fixed_sim_joints,
            joint_bounds=joint_bounds,
            stats=stats,
        )


def run_preflight_checks(
    targets: Sequence[str | Path] = (".",),
    *,
    limits_path: str | Path | None = None,
    live_limits: bool = False,
    arm_margin_rad: float = DEFAULT_ARM_SOFT_LIMIT_MARGIN_RAD,
    wrist_margin_rad: float = DEFAULT_WRIST_SOFT_LIMIT_MARGIN_RAD,
    fixed_sim_joints: Sequence[str] = (),
    skip_lint: bool = False,
    skip_types: bool = False,
    context_factory: Any | None = None,
) -> dict[str, Any]:
    """Run all deterministic pre-flight checks and return a structured report."""
    t0 = time.perf_counter()
    target_paths = [Path(t) for t in (targets or (".",))]
    py_files, json_files = _discover_inputs(target_paths)

    checks: list[dict[str, Any]] = []

    syntax_res, paradigm_res = _check_syntax_and_paradigm(py_files)
    checks.extend([syntax_res, paradigm_res])
    checks.append(_check_policy_hygiene(py_files))

    py_args = [str(p) for p in py_files]
    checks.append(_run_external_tool("ruff", _resolve_tool_bin("ruff"), py_args, skip=skip_lint))
    checks.append(_run_external_tool("ty", _resolve_tool_bin("ty"), py_args, skip=skip_types))

    contract = _discover_workspace_contract(target_paths)
    joint_limits, effective_margin, limits_source, fixed_joints, configured_bounds = _load_joint_limits(
        limits_path=Path(limits_path) if limits_path is not None else None,
        live_limits=live_limits,
        arm_margin_rad=arm_margin_rad,
        fixed_sim_joints=fixed_sim_joints,
        contract=contract,
        context_factory=context_factory,
    )
    geom_errors: list[str] = []
    joint_errors: list[str] = []
    wrist_warnings: list[str] = []
    stats = {"quaternions": 0, "normals": 0, "rotations": 0, "transforms": 0, "intrinsics": 0, "joints": 0}
    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            geom_errors.append(f"{jf}: invalid JSON ({exc})")
            continue
        _walk_json_invariants(
            payload,
            path=jf.name,
            parent_key="",
            geom_errors=geom_errors,
            joint_errors=joint_errors,
            wrist_warnings=wrist_warnings,
            joint_limits=joint_limits,
            arm_margin_rad=effective_margin,
            wrist_margin_rad=wrist_margin_rad,
            fixed_sim_joints=fixed_joints,
            joint_bounds=configured_bounds,
            stats=stats,
        )

    checks.append(
        {
            "name": "geometry",
            "ok": not geom_errors,
            "status": "passed" if not geom_errors else "failed",
            "severity": "error",
            "message": (
                f"checked {len(json_files)} JSON file(s): "
                f"{stats['quaternions']} quat, {stats['normals']} normal, "
                f"{stats['rotations']} SO(3), {stats['transforms']} SE(3), {stats['intrinsics']} K"
                if not geom_errors
                else f"{len(geom_errors)} geometric convention error(s)"
            ),
            "details": geom_errors,
        }
    )
    checks.append(
        {
            "name": "joint_limits",
            "ok": not joint_errors,
            "status": "passed" if not joint_errors else "failed",
            "severity": "error",
            "message": (
                f"checked {stats['joints']} joint target(s) against {limits_source} (arm margin {effective_margin:.3f} rad, wrist margin {wrist_margin_rad:.2f} rad)"
                if not joint_errors
                else f"{len(joint_errors)} joint-limit or margin violation(s)"
            ),
            "details": joint_errors,
        }
    )

    if wrist_warnings:
        checks.append(
            {
                "name": "wrist_targets",
                "ok": True,
                "status": "warn",
                "severity": "warn",
                "message": f"{len(wrist_warnings)} partial-arm target dict(s) omit joint5",
                "details": wrist_warnings,
            }
        )

    failed = sum(1 for c in checks if not c["ok"])
    warnings = sum(1 for c in checks if c["status"] == "warn")
    skipped = sum(1 for c in checks if c["status"] == "skipped")
    passed = sum(1 for c in checks if c["status"] == "passed")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": failed == 0,
        "elapsed_ms": elapsed_ms,
        "targets": [str(p) for p in target_paths],
        "summary": {"passed": passed, "failed": failed, "warnings": warnings, "skipped": skipped},
        "checks": checks,
    }


def format_report(report: Mapping[str, Any]) -> str:
    s = report["summary"]
    header = (
        f"RAX PRE-FLIGHT CHECK: {'PASS' if report['ok'] else 'FAIL'}  "
        f"(passed={s['passed']} failed={s['failed']} warn={s['warnings']} skipped={s['skipped']} "
        f"in {report['elapsed_ms']:.1f} ms)"
    )
    lines = [header, "-" * len(header)]
    tag_map = {"passed": "PASS", "failed": "FAIL", "warn": "WARN", "skipped": "SKIP"}
    for item in report["checks"]:
        tag = tag_map.get(item["status"], item["status"].upper())
        lines.append(f"[{tag:4s}] {item['name']:<26s} {item['message']}")
        if item["status"] in ("failed", "warn"):
            for detail in item.get("details") or ():
                lines.append(f"       - {detail}")
    return "\n".join(lines)


def build_cli_parser(prog: str = "python -m api.check") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Fast ground-truth-free pre-flight validator for RAX scripts and geometry.",
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["."],
        help="Target file(s) or directories (controller code or calibration JSON).",
    )
    parser.add_argument("--limits", type=Path, help="Optional JSON file with joint limits or evo_capabilities dump")
    parser.add_argument(
        "--live-limits",
        action="store_true",
        help="Read live joint limits and soft margin from evo_capabilities over RAX_MCP_SOCKET (read-only)",
    )
    parser.add_argument(
        "--arm-margin",
        type=float,
        default=DEFAULT_ARM_SOFT_LIMIT_MARGIN_RAD,
        help=f"Arm soft-limit inward margin in radians (default {DEFAULT_ARM_SOFT_LIMIT_MARGIN_RAD})",
    )
    parser.add_argument(
        "--wrist-margin-rad",
        type=float,
        default=DEFAULT_WRIST_SOFT_LIMIT_MARGIN_RAD,
        help="Inward soft limit for wrist joint5, in radians",
    )
    parser.add_argument(
        "--fixed-sim-joints",
        nargs="+",
        default=(),
        help="Additional fixed/simulated joints that must never appear in target maps",
    )
    parser.add_argument("--skip-lint", action="store_true", help="Skip ruff check")
    parser.add_argument("--skip-types", action="store_true", help="Skip ty check")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    prog: str = "python -m api.check",
    context_factory: Any | None = None,
) -> int:
    parser = build_cli_parser(prog=prog)
    args = parser.parse_args(argv)
    try:
        report = run_preflight_checks(
            args.targets,
            limits_path=args.limits,
            live_limits=args.live_limits,
            arm_margin_rad=args.arm_margin,
            wrist_margin_rad=args.wrist_margin_rad,
            fixed_sim_joints=args.fixed_sim_joints,
            skip_lint=args.skip_lint,
            skip_types=args.skip_types,
            context_factory=context_factory,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        err_report = {"ok": False, "error": str(exc)}
        if args.json:
            print(json.dumps(err_report, indent=2, sort_keys=True))
        else:
            print(f"RAX PRE-FLIGHT CHECK: FAIL\nError: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
