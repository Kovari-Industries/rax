# Bring RAX up on Evo v3

Use this checklist when connecting RAX to a new Evo v3 host or after changing controller
settings, camera calibration, or tool geometry. Start with the robot at rest and record
the RAX revision, Evo revision, active profile, and calibration IDs for each physical
trial.

## 1. Host & offline verification

1. Follow host setup in [README](../README.md#host-setup) (exclusive Evo agent profile,
   trusted `session_root`, CLI auth/sandbox, and `--control-socket` / `--backend-options`
   if non-default).
2. Run the [unit tests and isolated Evo simulation checks](../tests/README.md) before
   enabling physical motion.

### Local wrist calibration

After qualifying both wrists, install the verified backend options JSON as
`stations/evo-v3/backend-options.json` under `RAX_ARTIFACT_ROOT` (default
`~/.local/share/rax`). Include both serials, capture paths, validated
`camera_in_palm` transforms and station limits. Encoder zeros and direction signs belong to Evo. Omit
`control_socket`. Keep the calibration local to the matching hardware.

On the default Evo socket, `scripts/rax run`, `learn`, `configure`, `health` and
wrist `capture` use this file automatically. Explicit `--backend-options` or
`--wrist-captures` replace the installed settings for that invocation. Saved
sessions retain their recorded options. A missing installation leaves defaults
unchanged. An invalid installation blocks automatic selection.

## 2. Read-only connection and observation checks

On the host, run `scripts/rax health` (pass `--json`
or `--save-dir <dir>` to inspect JPEGs and 16-bit depth PNGs without taking ownership;
pass `--supervised-motion` only with workspace clear and Evo armed/idle to verify a
supervised hold with `physical_stop_verified`). For host-attached wrist cameras, pass
`--backend-options <file>` or `--wrist-captures <file>` to include the configured EVR1 producers.
`scripts/rax run` and `scripts/rax learn` check required producers before launching a session.

Inside a prepared session workspace, verify:
- `evo_capabilities`: `robot == "evo-v3"`, `control == "exclusive_agent"`, `simulated`
  matches target, and `fixed_sim_joints` / `joint_bounds` match the station.
- `evo_status`: fresh feedback, recorder active, no unexpected owner or active action, and
  `motion_blocked` false.
- `evo_observe` + `evo_history`: confirm `base`, `left_arm`, and `right_arm` camera
  identities, orientation, timestamps, and registered wrist `depth_path` PNGs (`rgbd`).
- Metric geometry: test `evo_pixel_to_position` (registered RGB-D) or `evo_camera_ray`
  triangulation / `on_measured_plane` against an independently measured reference target
  before commanding contact.

## 3. Enable motion and verify stops

Clear the workspace with an operator at the emergency stop, arm via supervised startup,
`scripts/rax arm`, or the dashboard, and verify:
- **Dry run & execute:** Check reachability with `evo_preview` (note: robot model only,
  not scene obstacles), run one small clear-space action, and confirm `succeeded`,
  `physical_stop_verified`, and measured state within tolerance.
- **Stop & disarm:** Verify `evo_cancel` / `evo_hold` and `scripts/rax disarm` produce a
  confirmed physical stop. Never repeat an action whose outcome was lost; inspect state
  and re-establish a healthy lease first.

## 4. Physical qualification measurements

Before promoting a routine to the skill library, run supervised clear-space and task-range
checks and record results with units:

| Check | Record |
|---|---|
| Camera geometry | Camera/observation IDs, capture skew (ms), target error (mm), independent reference |
| Arm & carriage tracking | Requested vs. measured positions (rad / m), repeatability, settling time (s) |
| Base travel & stop | Requested vs. measured displacement (m) / yaw (rad), stop time (s), post-stop travel |
| Grasp & release | Gripper angle (rad), fresh proof-lift retention views, support before release |

Match trials to Evo recordings via `evo_history` / `TrialContext` (`recording.json`),
and review offline with `scripts/rax digest` and `api.policy_contract.replay_policy`.

For runtime/lane details see [Evo v3 backend](EVO_V3.md); for optional lidar scene control
see [Elevator qualification plan](evo/ELEVATOR_ROBOT_TEST_PLAN.md).
