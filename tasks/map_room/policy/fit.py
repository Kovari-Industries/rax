"""Build and verify the `tasks/map_room/policy` bundle manifest."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sdk.policy_contract import check_policy_bundle, fit_bundle

DEFAULT_PARAMETERS = {
    "map_name": "room_map",
    "initial_scan_steps": 6,
    "max_iterations": 40,
    "max_distance_m": 60.0,
    "max_duration_s": 600.0,
    "min_frontier_cells": 4,
    "blacklist_radius_m": 0.45,
    "blacklist_ttl_steps": 6,
    "plateau_patience": 4,
    "min_area_gain_m2": 0.15,
    "return_to_start": True,
    "local_scan_on_block": True,
    "export_every": 5,
    "observe_cameras": False,
    "settle_s": 0.25,
    "bounds_xy": None,
    "exclude_zones": None,
}

STRUCTURE = {
    "kind": "frontier_room_mapping",
    "stages": [
        "verify_fresh_sensors",
        "initial_360_in_place_scan",
        "frontier_selection_and_astar_plan",
        "obstacle_checked_waypoint_drive",
        "reactive_block_scan_and_replan",
        "loop_closure_return_to_start",
        "export_pgm_yaml_ply_preview",
    ],
    "tools_used": [
        "evo_capabilities",
        "evo_action_status",
        "evo_cancel",
        "rax_map_state",
        "rax_map_plan",
        "rax_map_preview",
        "rax_map_move",
        "rax_map_export",
    ],
}


def fit(inputs: dict | None = None):
    params = {**DEFAULT_PARAMETERS, **(inputs or {})}
    provenance = {
        "method": "default_jetson_112_room_mapping_profile",
        "notes": "Bounded 60 deg initial scan steps, conservative footprint avoidance, loop-closure return.",
    }
    return params, provenance


def main() -> int:
    bundle_dir = Path(__file__).resolve().parent
    bundle = fit_bundle(
        bundle_dir,
        task="map_room",
        entrypoint="policy.py:run",
        fit_fn=fit,
        fit_inputs={},
        structure=STRUCTURE,
        source_files=["policy.py"],
        status="draft",
    )
    report = check_policy_bundle(bundle_dir, verify_hashes=True)
    if not report["ok"]:
        raise SystemExit(f"Policy bundle check failed: {report}")
    print(f"Built {bundle_dir / 'policy.json'} (hash={bundle.content_hash()[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
