"""Fast, ground-truth-free pre-flight validator CLI for RAX controllers and policies.

Usable both inside generated agent workspaces (``python -m api.check``) and on the
host (``scripts/rax check`` / ``python -m sdk.check``). Uses stdlib and relative
SDK imports only, with zero robot motion.

Checks performed in one deterministic pass:
1. Python syntax (``ast.parse``) across target ``.py`` files.
2. RAX paradigm / confinement static check (no direct host/ROS/CAN/Evo-socket imports).
3. Optional static lint (``ruff check``) and type check (``ty check``) when installed.
4. ``PolicyBundle`` contract validation: schema, SHA-256 ``source_hashes``,
   importable entrypoint signature ``(ctx, parameters, ...)``, and provenance.
5. Coordinate-convention & geometric invariants across ``policy.json``,
   ``structure.json``, and checked JSON files: finite values, unit quaternions,
   unit surface normals, proper SO(3) rotations (orthogonal, ``det == +1``),
   SE(3) 4x4 homogeneous transforms, and valid camera intrinsics ``K``.
6. Joint-limit & soft-margin validation against documented Evo v3 bounds (or
   explicit ``--limits <json>`` / read-only ``--live-limits`` via ``evo_capabilities``).
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping, Sequence
import inspect
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from .policy_contract import PolicyBundle, load_policy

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


def _is_finite_num(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _as_float_list(value: Any, length: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) != length:
        return None
    if not all(_is_finite_num(v) for v in value):
        return None
    return [float(v) for v in value]


def _as_matrix(value: Any, rows: int, cols: int) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) != rows:
        return None
    out: list[list[float]] = []
    for row in value:
        parsed = _as_float_list(row, cols)
        if parsed is None:
            return None
        out.append(parsed)
    return out


def _det3(m: list[list[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _check_so3(mat: list[list[float]], *, tol: float = 1e-3) -> tuple[bool, str]:
    max_ortho = 0.0
    for i in range(3):
        for j in range(3):
            dot = sum(mat[k][i] * mat[k][j] for k in range(3))
            expected = 1.0 if i == j else 0.0
            max_ortho = max(max_ortho, abs(dot - expected))
    det = _det3(mat)
    if max_ortho > tol:
        return False, f"not orthogonal (max |R^T R - I| = {max_ortho:.4g} > {tol})"
    if abs(det - 1.0) > tol:
        return False, f"not proper right-handed SO(3) (det(R) = {det:+.4f}, expected +1)"
    return True, "ok"


def _check_se3(mat: list[list[float]], *, tol: float = 1e-3) -> tuple[bool, str]:
    rot = [row[:3] for row in mat[:3]]
    ok_r, msg_r = _check_so3(rot, tol=tol)
    if not ok_r:
        return False, f"upper-left 3x3 {msg_r}"
    bottom = mat[3]
    bottom_err = max(abs(bottom[0]), abs(bottom[1]), abs(bottom[2]), abs(bottom[3] - 1.0))
    if bottom_err > 1e-6:
        return False, f"bottom row must be [0, 0, 0, 1] (got {bottom})"
    return True, "ok"


def _check_intrinsics(raw: Any) -> tuple[bool, str] | None:
    mat = _as_matrix(raw, 3, 3)
    if mat is None:
        flat = _as_float_list(raw, 9)
        if flat is not None:
            mat = [flat[0:3], flat[3:6], flat[6:9]]
    if mat is None:
        return None
    fx, fy = mat[0][0], mat[1][1]
    if fx <= 0.0 or fy <= 0.0:
        return False, f"focal lengths must be positive (fx={fx}, fy={fy})"
    if abs(mat[1][0]) > 1e-6 or abs(mat[2][0]) > 1e-6 or abs(mat[2][1]) > 1e-6 or abs(mat[2][2] - 1.0) > 1e-6:
        return False, "expected upper-triangular camera matrix with bottom row [0, 0, 1]"
    return True, "ok"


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


def _discover_inputs(
    targets: Sequence[Path],
    explicit_bundle: Path | None,
) -> tuple[list[Path], list[Path], list[Path]]:
    py_files: list[Path] = []
    bundle_paths: list[Path] = []
    json_files: list[Path] = []
    seen_py: set[Path] = set()
    seen_bundles: set[Path] = set()
    seen_json: set[Path] = set()

    def _add_py(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen_py and rp.is_file():
            seen_py.add(rp)
            py_files.append(rp)

    def _add_bundle(p: Path) -> None:
        rp = (p / "policy.json" if p.is_dir() else p).resolve()
        if rp not in seen_bundles and rp.is_file():
            seen_bundles.add(rp)
            bundle_paths.append(rp)
            _add_json(rp)
            struct = rp.parent / "structure.json"
            if struct.is_file():
                _add_json(struct)

    def _add_json(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen_json and rp.is_file():
            seen_json.add(rp)
            json_files.append(rp)

    if explicit_bundle is not None:
        _add_bundle(explicit_bundle)

    for raw in targets:
        target = raw.resolve()
        if not target.exists():
            raise FileNotFoundError(f"Target path does not exist: {raw}")
        if target.is_file():
            if target.suffix == ".py":
                _add_py(target)
            elif target.name == "policy.json":
                _add_bundle(target)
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
            elif item.name == "policy.json":
                _add_bundle(item)
            elif item.suffix == ".json" and item.name in ("structure.json", "calibration.json", "extrinsics.json"):
                _add_json(item)

    return py_files, bundle_paths, json_files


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
    # Check the active virtualenv bin/ before following symlinks out of .venv/bin/python.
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


def _check_policy_bundles(bundle_paths: Sequence[Path]) -> list[dict[str, Any]]:
    if not bundle_paths:
        return []
    checks: list[dict[str, Any]] = []
    for manifest in bundle_paths:
        label = str(manifest.parent.name or manifest.name)
        if (manifest.parent / "MCP_CONTRACT.json").is_file() or (manifest.parent / "AGENTS.md").is_file():
            checks.append(
                {
                    "name": f"policy_layout:{label}",
                    "ok": False,
                    "status": "failed",
                    "severity": "error",
                    "message": "policy.json must live in a dedicated bundle subdirectory (e.g. code/<project>_policy/), not at workspace root",
                    "details": [str(manifest)],
                }
            )
            continue
        try:
            bundle = PolicyBundle.load(manifest)
        except (OSError, ValueError, TypeError) as exc:
            checks.append(
                {
                    "name": f"policy_bundle:{label}",
                    "ok": False,
                    "status": "failed",
                    "severity": "error",
                    "message": f"invalid PolicyBundle manifest: {exc}",
                    "details": [str(manifest)],
                }
            )
            continue

        try:
            verified = bundle.verify_sources()
        except (OSError, ValueError) as exc:
            checks.append(
                {
                    "name": f"policy_hashes:{label}",
                    "ok": False,
                    "status": "failed",
                    "severity": "error",
                    "message": str(exc),
                    "details": [str(manifest)],
                }
            )
            continue

        checks.append(
            {
                "name": f"policy_hashes:{label}",
                "ok": True,
                "status": "passed",
                "severity": "error",
                "message": f"verified {len(verified)} source file SHA-256 hash(es) (status={bundle.status})",
                "details": sorted(verified),
            }
        )

        # Verify entrypoint imports cleanly and matches (ctx, parameters, ...) contract.
        try:
            _, fn = load_policy(manifest, verify_hashes=False)
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            positional_ok = (
                sum(
                    1
                    for p in params
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                )
                >= 2
                or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            )
            if not positional_ok:
                checks.append(
                    {
                        "name": f"policy_entrypoint:{label}",
                        "ok": False,
                        "status": "failed",
                        "severity": "error",
                        "message": f"entrypoint {bundle.entrypoint!r} signature {sig} must accept (ctx, parameters)",
                        "details": [],
                    }
                )
            else:
                has_execute = "execute" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params
                )
                msg = f"entrypoint {bundle.entrypoint!r} importable with signature {sig}"
                warnings = []
                if not has_execute:
                    warnings.append("entrypoint does not accept 'execute' kwarg (recommended for dry-run/live --run-policy)")
                if not bundle.provenance:
                    warnings.append("policy.json provenance is empty (record calibration/trial source)")
                checks.append(
                    {
                        "name": f"policy_entrypoint:{label}",
                        "ok": True,
                        "status": "warn" if warnings else "passed",
                        "severity": "warn" if warnings else "error",
                        "message": msg,
                        "details": warnings,
                    }
                )
        except Exception as exc:
            checks.append(
                {
                    "name": f"policy_entrypoint:{label}",
                    "ok": False,
                    "status": "failed",
                    "severity": "error",
                    "message": f"failed to import entrypoint {bundle.entrypoint!r}: {type(exc).__name__}: {exc}",
                    "details": [],
                }
            )
    return checks


def _discover_workspace_contract(targets: Sequence[Path]) -> Mapping[str, Any]:
    """Read nearest workspace MCP_CONTRACT.json (if any) to inherit fixed_sim_joints and joint_bounds."""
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
            if isinstance(entry, list) and len(entry) == 2 and all(_is_finite_num(v) for v in entry):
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
        if isinstance(motion, Mapping) and _is_finite_num(motion.get("arm_soft_limit_margin_rad")):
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
            if isinstance(entry, Mapping) and _is_finite_num(entry.get("lower")) and _is_finite_num(entry.get("upper")):
                lo, hi = float(entry["lower"]), float(entry["upper"])
            elif isinstance(entry, list) and len(entry) == 2 and all(_is_finite_num(v) for v in entry):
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
        numeric_keys = {str(k) for k, v in obj.items() if _is_finite_num(v)}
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

        # 1. Unit quaternions
        if _is_quat_key(key_str) and isinstance(val, list):
            q = _as_float_list(val, 4)
            stats["quaternions"] += 1
            if q is None:
                geom_errors.append(f"{child_path}: expected 4 finite numbers for quaternion")
            else:
                norm = math.sqrt(sum(x * x for x in q))
                if abs(norm - 1.0) > 1e-3:
                    geom_errors.append(f"{child_path}: quaternion is not unit length (||q|| = {norm:.6f})")
            continue

        # 2. Unit surface normals / axes
        if _is_normal_key(key_str) and isinstance(val, list):
            n = _as_float_list(val, 3)
            stats["normals"] += 1
            if n is None:
                geom_errors.append(f"{child_path}: expected 3 finite numbers for unit normal")
            else:
                norm = math.sqrt(sum(x * x for x in n))
                if abs(norm - 1.0) > 1e-3:
                    geom_errors.append(f"{child_path}: normal is not unit length (||n|| = {norm:.6f})")
            continue

        # 3. 4x4 SE(3) homogeneous transforms
        if _is_se3_key(key_str):
            m4 = _as_matrix(val, 4, 4)
            if m4 is not None:
                stats["transforms"] += 1
                ok, reason = _check_se3(m4)
                if not ok:
                    geom_errors.append(f"{child_path}: invalid SE(3) transform: {reason}")
                continue

        # 4. 3x3 SO(3) rotation matrices
        if _is_rot_key(key_str):
            m3 = _as_matrix(val, 3, 3)
            if m3 is not None:
                stats["rotations"] += 1
                ok, reason = _check_so3(m3)
                if not ok:
                    geom_errors.append(f"{child_path}: invalid SO(3) rotation: {reason}")
                continue

        # 5. Camera intrinsics K
        if key_str.lower() == "k":
            k_res = _check_intrinsics(val)
            if k_res is not None:
                stats["intrinsics"] += 1
                ok, reason = k_res
                if not ok:
                    geom_errors.append(f"{child_path}: invalid camera intrinsics: {reason}")
                continue

        # 6. Fixed/simulated joints, configured joint_bounds, and URDF/soft-margin checks
        if not skip_joint_bounds and _is_finite_num(val) and (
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
                margin = (
                    max(arm_margin_rad, wrist_margin_rad)
                    if key_str in _WRIST_MARGIN_JOINTS
                    else (arm_margin_rad if key_str in _ARM_JOINT_NAMES else 0.0)
                )
                if q_val < lo or q_val > hi:
                    joint_errors.append(
                        f"{child_path}: {q_val:+.4f} exceeds hard limit [{lo:+.4f}, {hi:+.4f}]"
                    )
                elif margin > 0.0 and (q_val < lo + margin or q_val > hi - margin):
                    clearance = min(q_val - lo, hi - q_val)
                    kind = "wrist" if key_str in _WRIST_MARGIN_JOINTS else "arm"
                    joint_errors.append(
                        f"{child_path}: {q_val:+.4f} violates {kind} soft-limit margin {margin:.3f} rad "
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
    bundle: str | Path | None = None,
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
    py_files, bundle_paths, json_files = _discover_inputs(
        target_paths,
        Path(bundle) if bundle is not None else None,
    )

    checks: list[dict[str, Any]] = []

    # 1 & 2. Syntax + RAX paradigm checks
    syntax_res, paradigm_res = _check_syntax_and_paradigm(py_files)
    checks.extend([syntax_res, paradigm_res])

    # 3 & 4. ruff + ty (when installed)
    py_args = [str(p) for p in py_files]
    checks.append(_run_external_tool("ruff", _resolve_tool_bin("ruff"), py_args, skip=skip_lint))
    checks.append(_run_external_tool("ty", _resolve_tool_bin("ty"), py_args, skip=skip_types))

    # 5. PolicyBundle contract checks
    checks.extend(_check_policy_bundles(bundle_paths))

    # 6 & 7. Geometric invariants & joint-limit margins across JSON payloads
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
            wrist_margin_rad=float(wrist_margin_rad),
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
                f"checked {stats['joints']} joint target(s) against {limits_source} "
                f"(arm margin {effective_margin:.3f} rad, wrist margin {wrist_margin_rad:.2f} rad)"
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
        description="Fast ground-truth-free pre-flight validator for RAX policies, scripts, and geometry.",
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["."],
        help="Target file(s) or directories (policy bundle, controller code, or calibration JSON).",
    )
    parser.add_argument("--bundle", type=Path, help="Explicit PolicyBundle directory or policy.json to verify")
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
        help=f"Wrist joint5 soft-limit inward margin in radians (default {DEFAULT_WRIST_SOFT_LIMIT_MARGIN_RAD})",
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
            bundle=args.bundle,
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
