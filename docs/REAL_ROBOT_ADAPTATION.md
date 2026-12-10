# Bring RAX up on Evo v4

Run this procedure when connecting RAX to a new Evo v4 installation or changing controllers, calibration, or tool geometry. Record RAX revision, Evo revision, active profile, and calibration ID for every physical trial. See [Evo v4 backend](EVO_V4.md#station-hardware) for hardware limits and [Test guide](../tests/README.md) for offline and isolated simulation checks.

## 1. Host setup and read-only health check

1. Start Evo's exclusive agent profile with `session_root=$RAX_ARTIFACT_ROOT/sessions` (ordinary startup for observation; `evo up active --supervised` only when intending to authorize motion). Keep `$RAX_ARTIFACT_ROOT` outside this checkout and Evo's private runtime.
2. Run the read-only host diagnostic (validates robot identity, `exclusive_agent` mode, `simulated` flag, `feedback_fresh`, `recording`, `motion_blocked`, camera JPEGs/depth PNGs, capture skew, center ray/depth geometry, `allowed_actions`, and live mapping point-cloud freshness when mapping is configured):
   ```bash
   scripts/rax health --save-dir /tmp/evo-health-frames
   ```
   Inspect saved images for camera identity, orientation, and timestamps. Clear the workspace, confirm Evo is armed and idle, then optionally add `--supervised-motion` to verify a physical hold (`physical_stop_verified: true`).
3. Inside a managed workspace, have the agent check the bundle before physical use. Run `python -m api.check <bundle_dir> --live-limits` (or `python -m api.policy_contract check <bundle_dir> --live`) and inspect overlays across two views using the [camera example](../prompts/skills/perception/common/camera-inspection/SKILL.md#check-the-overlay). Return to the host for operator controls.

## 2. Enable motion and verify stops

Clear the arm workspace and base path with a person at the emergency stop. Arm via `scripts/rax arm` (confirm printed session ID) or the operator dashboard (`scripts/rax dashboard`). Test one bounded free-space motion, verify `state == "succeeded"` and `physical_stop_verified == true`, test `evo_cancel` / `evo_hold`, and confirm `scripts/rax disarm` revokes permission across all sessions. On any lost motion response or unverified stop, keep the robot under operator control and restart/re-verify before continuing.

## 3. Physical qualification checklist

Set acceptance limits before each trial, compare Evo feedback against independent physical measurements, and record:

| Check | What to record |
|---|---|
| Camera geometry | Camera/observation IDs, capture skew (ms), target error (mm), reference measurement |
| Arm, hip & carriage tracking | Requested vs. measured positions (rad / m), repeatability, settling time (s) |
| Base travel & stop | Requested vs. measured displacement (m) / yaw (rad), stop time (s), post-stop travel |
| Grasp & release | Gripper angle (rad), fresh proof-lift retention views, layer capture, support before release |

Match trials to Evo's MCAP via `evo_history` (`TrialContext` writes `recording.json`), review with `scripts/rax digest /path/to/session` and `api.policy_contract.replay_policy`, and promote skills to `skill-library/` only for physically tested conditions. For room mapping, see [jetson-112 SLAM](JETSON_112_SLAM.md); for lidar elevator work, see [elevator test plan](evo/ELEVATOR_ROBOT_TEST_PLAN.md).
