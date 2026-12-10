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

Match trials to Evo's MCAP via `evo_history` (`TrialContext` writes `recording.json`), review with `scripts/rax digest /path/to/session` and `api.policy_contract.replay_policy`, and promote skills to `skill-library/` only for physically tested conditions. For lidar elevator work, see the [elevator qualification plan](evo/ELEVATOR_ROBOT_TEST_PLAN.md).

## Mapping profile

Use this procedure on the Evo host when the task requires the mapping profile. Confirm the configured depth and lidar sources on this installation.

Mechanically support the carriage at its homed bottom. Secure the torso upright and the head forward and level. The mapping profile uses real arm feedback and enables the arm controllers. It does not run the startup pose publishers. Keep the full arm workspace clear before activation. Do not restrain the powered arms. Confirm a stationary travel pose before you arm RAX. This profile allows only agent base motion.

### Operator workflow

1. **Preflight and start Evo** (in the Evo checkout; set `stereo_camera.serial_number` first if multiple Orbbec cameras are attached, and enable ME450 LiDARs only after commissioning):
   ```bash
   cfg="$PWD/packages/evo_orchestrator/config"
   profile=(--manifest "$cfg/agent.mapping.manifest.yaml" --config "$cfg/agent.mapping.config.yaml")
   evo preflight "${profile[@]}" && evo up active "${profile[@]}"
   ```
2. **Verify station health and live Orbbec point cloud** (from this RAX checkout — `scripts/rax health` verifies Waveshare cameras, `allowed_actions`, and live mapping `sensors_fresh` + `scan_count > 0`):
   ```bash
   scripts/rax health
   ```
3. **Launch the managed session.** The ordinary startup above leaves motion disabled.
   ```bash
   scripts/rax run map_room --robot evo-v4
   ```
   In another host terminal, use `scripts/rax status` to verify the session binding. Confirm stationary feedback and floor clearance. Use `scripts/rax arm` and verify permission. After the run, use `scripts/rax disarm` and confirm the physical stop. See the [operator sequence](../README.md#quickstart).

   See `tasks/map_room/TASK.md` and `prompts/skills/control/evo-v4/room-mapping/SKILL.md` for the agent workflow and exported artifacts (`maps/room_map/`).
4. **Offline loop-closed map build (`evo_slam`, operator on host in Evo checkout):**
   ```bash
   buck2 run //packages/evo_slam:vis_odometry -- -gtsam --with_ins --loop_closure -mcap <recording.mcap>
   buck2 run //packages/evo_slam:map_builder -- -mcap <recording.mcap> -vo <recording>/visual_odometry.csv -o <recording>_map
   ```
   Pass `--odom-only` to `map_builder` for a wheel-odometry-only rebuild. Offline occupancy export requires an upright base frame and static `base_link -> stereo_camera_color_optical_frame` transform.

### Mapping qualification

| Stage | Procedure | Gate |
|---|---|---|
| Offline | Replay a compatible MCAP (`mcap_reader`, `vis_odometry`) and run RAX against simulated base with absent grippers (timeout, cancel, stale feedback, disallowed limb call). | Replay produces a trajectory; every fault stops/refuses motion and never resumes on reconnect. |
| Stationary | Record stationary robot facing textured objects at measured distances (drive inhibited). | Bag reopens; calibrations, transforms, depth scale, and color/depth pairing (<= 50 ms) validate; `scripts/rax health` passes. |
| Short drive | Cleared area, spotter + physical e-stop: low-speed straight segment, stop, return over marked floor; test stop & lease expiry. | Expiry and measured stops meet agreed limits; replayed displacement agrees with floor marks. |
| Repeatable loop | Drive the same marked loop twice with turns and return to measured start; compare VO-only vs. loop-closed trajectories. | Endpoint/heading errors, rejected steps, dropouts, and repeatability meet agreed limits (wheel odom is a comparator, not ground truth). |
