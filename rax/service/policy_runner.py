"""Generic pure-code policy bundle runner over ``RAX_MCP_SOCKET``.

Invoked by ``rax/harness/session_launcher.py --run-policy <bundle>`` for any
task. Loads a verified ``PolicyBundle`` via ``sdk.policy_contract``, executes
it strictly through the RAX MCP socket (``sdk.runtime.Context``) with zero
LLM tokens in the control loop, and automatically writes a structured failure
bundle on unhandled failure or ``ok=False`` for offline coding-agent diagnosis.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
import traceback
from typing import Any

from rax.json_io import write_private_json
from sdk.policy_contract import PolicyStepResult, load_policy, write_failure_bundle
from sdk.runtime import Context


def _invoke_policy(
    fn: Any,
    ctx: Any,
    bundle: Any,
    *,
    workspace: Path,
    execute: bool,
    output_dir: Path,
) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if accepts_kwargs or "workspace" in params:
        kwargs["workspace"] = workspace
    if accepts_kwargs or "execute" in params:
        kwargs["execute"] = execute
    if accepts_kwargs or "output_dir" in params:
        kwargs["output_dir"] = output_dir
    if accepts_kwargs or "bundle" in params:
        kwargs["bundle"] = bundle

    positional = [
        p for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2 and positional[1].name == "bundle":
        kwargs.pop("bundle", None)
        return fn(ctx, bundle, **kwargs)
    return fn(ctx, bundle.parameters, **kwargs)


def run_policy_bundle(
    bundle_path: str | Path,
    workspace: str | Path,
    output_dir: str | Path,
    *,
    execute: bool = False,
    episodes: int = 1,
    verify_hashes: bool = True,
    context_factory: Any = Context,
) -> dict[str, Any]:
    """Execute a verified policy bundle for ``episodes`` runs over RAX MCP."""
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    ws = Path(workspace).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    bundle, fn = load_policy(bundle_path, verify_hashes=verify_hashes)
    bundle_hash = bundle.content_hash()
    outcomes: list[dict[str, Any]] = []
    all_ok = True

    with context_factory() as ctx:
        for idx in range(1, episodes + 1):
            ep_dir = out / f"episode-{idx:03d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            try:
                raw_outcome = _invoke_policy(
                    fn, ctx, bundle, workspace=ws, execute=execute, output_dir=ep_dir
                )
                if isinstance(raw_outcome, PolicyStepResult):
                    raw_outcome = raw_outcome.to_dict()
                ok = bool(raw_outcome.get("ok")) if isinstance(raw_outcome, dict) else bool(raw_outcome)
                entry: dict[str, Any] = {"episode": idx, "ok": ok, "result": raw_outcome}
                if not ok:
                    all_ok = False
                    step = str(raw_outcome.get("step", "policy")) if isinstance(raw_outcome, dict) else "policy"
                    why = str(raw_outcome.get("why", "policy returned ok=False")) if isinstance(raw_outcome, dict) else "policy returned False"
                    measured = raw_outcome.get("measured", {}) if isinstance(raw_outcome, dict) else {}
                    frames = raw_outcome.get("frames", ()) if isinstance(raw_outcome, dict) else ()
                    obs_ids = raw_outcome.get("observation_ids", ()) if isinstance(raw_outcome, dict) else ()
                    failure_path = write_failure_bundle(
                        ep_dir / "failure-bundle",
                        bundle_hash=bundle_hash,
                        step=step,
                        error=why,
                        observation_ids=obs_ids,
                        measured=measured,
                        frames=frames,
                        workspace=ws,
                        extra={"episode": idx, "execute": execute, "result": raw_outcome},
                    )
                    entry["failure_bundle"] = str(failure_path)
                outcomes.append(entry)
            except Exception as exc:
                all_ok = False
                failure_path = write_failure_bundle(
                    ep_dir / "failure-bundle",
                    bundle_hash=bundle_hash,
                    step="exception",
                    error=f"{type(exc).__name__}: {exc}",
                    workspace=ws,
                    extra={"episode": idx, "execute": execute, "traceback": traceback.format_exc()},
                )
                outcomes.append(
                    {
                        "episode": idx,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "failure_bundle": str(failure_path),
                    }
                )
                break

    summary = {
        "schema": "rax.policy-run/1",
        "task": bundle.task,
        "status": bundle.status,
        "bundle_hash": bundle_hash,
        "execute": execute,
        "episodes_requested": episodes,
        "episodes_completed": len(outcomes),
        "ok": all_ok,
        "outcomes": outcomes,
    }
    write_private_json(out / "result.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Path to policy.json or bundle directory")
    parser.add_argument("--workspace", type=Path, required=True, help="Path to agent-workspace")
    parser.add_argument("--output", type=Path, required=True, help="Directory for run receipts and failure bundles")
    parser.add_argument("--execute", action="store_true", help="Allow policy to execute live motions")
    parser.add_argument("--episodes", type=int, default=1, help="Number of sequential episodes to run")
    parser.add_argument("--no-verify-hashes", action="store_true", help="Skip SHA-256 source hash check (dev only)")
    args = parser.parse_args(argv)
    summary = run_policy_bundle(
        args.bundle,
        args.workspace,
        args.output,
        execute=args.execute,
        episodes=args.episodes,
        verify_hashes=not args.no_verify_hashes,
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
