"""Pixel-Code-Policy standard bundle contract for compiled pure-code policies.

Usable both inside the RAX repository (``sdk.policy_contract``) and inside
generated agent workspaces (``api.policy_contract``). Uses stdlib only so
policy bundles can be loaded, verified, fitted, replayed offline, and diagnosed
without pulling in host-side services or model SDKs.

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

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable

BUNDLE_SCHEMA = "rax.policy-bundle/1"
POLICY_STATUSES = ("draft", "rehearsed", "frozen")


def file_sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
        if not isinstance(self.provenance, dict):
            raise ValueError("PolicyBundle.provenance must be a JSON object")
        if not isinstance(self.structure, dict):
            raise ValueError("PolicyBundle.structure must be a JSON object")
        if not isinstance(self.source_hashes, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and len(v) == 64 for k, v in self.source_hashes.items()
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
        resolved = (self.bundle_dir / rel_mod).resolve()
        if not resolved.is_relative_to(self.bundle_dir):
            raise ValueError(f"Policy entrypoint escapes bundle directory: {self.entrypoint!r}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Policy entrypoint file missing: {resolved}")
        return resolved, fn_name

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
            resolved = (self.bundle_dir / rel).resolve()
            if not resolved.is_relative_to(self.bundle_dir):
                raise ValueError(f"Policy source path escapes bundle directory: {rel!r}")
            if not resolved.is_file():
                raise FileNotFoundError(f"Policy source file missing: {rel!r}")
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
            outcome = fn(ctx, bundle.parameters)
            if isinstance(outcome, PolicyStepResult):
                outcome = outcome.to_dict()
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
