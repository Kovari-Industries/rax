# Bring RAX up on Evo v4

Use this procedure when you connect RAX to a new Evo v4 installation or change
the controller, camera calibration, or tool geometry. Start with the robot at
rest. Record the RAX revision, Evo revision, active profile, and calibration
used for each physical trial.

```mermaid
flowchart LR
    Agent[Agent or workspace Python] --> RAX[RAX frontend and Evo adapter]
    RAX -->|Private Unix socket| Evo[Exclusive Evo backend]
    Operator[Operator] -->|Run permission| Evo
    Evo --> Controllers[Evo controllers]
    Controllers -->|Measured state| Evo
    Cameras[Head and wrist cameras] --> Evo
    Evo --> Recording[Operator recording]
    RAX --> Journal[Session images and trial journal]
```

On `jetson-112`, use the exclusive v4.3 profile for Jetson Thor. It enables
both hybrid arms, OpenArm grippers, hip, carriage, swerve base and neck.
The three Waveshare cameras supply RGB. The four Orbbec cameras and three
ME450 LiDARs await backend integration. Check the [hardware table](EVO_V4.md#station-hardware).

## Set up the host

1. Install the matching RAX adapter and Evo backend. Use the exclusive Evo
   agent profile. Ordinary startup permits observation. Reserve supervised
   startup for a run the operator intends to authorize for motion.
2. Set Evo's trusted `session_root` to the directory that directly contains
   the RAX sessions. The default is `~/.local/share/rax/sessions`.
   With a custom artifact root, use `$RAX_ARTIFACT_ROOT/sessions`. Keep
   the artifact root outside the checkout and the private Evo runtime directory.
3. Check the control socket on the host. The adapter default is
   `~/.local/evo/agent/agent.sock`. For a different socket, give
   `scripts/configure_session.py` a JSON file with `--backend-options` and
   set `control_socket` to its absolute path. Use a separate socket and
   session root for the Evo simulator.
4. Configure the session with `--robot evo-v4` and the default `rgb-only` profile. Select `--observation-profile rgbd` for a station with registered depth.
   Keep the operator directory, native socket, and Evo workspace outside the
   agent sandbox. Use the host and session commands in the [README](../README.md).

Run the [offline tests and Evo simulation checks](../tests/README.md)
before physical motion. The isolated Evo test checks the native simulation
flag before it enables the mock actuators.

## Check the connection and observations

On the host, run `python3 scripts/evo_health_check.py`. Use `--json` for a
machine-readable report or `--save-dir <directory>` to inspect the JPEG and
16-bit depth PNG files. The default check reads Evo without taking ownership.
For a supervised hold, clear the workspace, confirm Evo is armed and idle, then
add `--supervised-motion`. Check that Evo reports `physical_stop_verified`.

Use the session's MCP tools or run this example inside the generated agent
workspace. These calls read state and save images (plus registered wrist depth
PNGs when configured).

```python
from api.runtime import Context

with Context() as ctx:
    caps = ctx.value("evo_capabilities")
    status = ctx.value("evo_status")
    print(caps["robot"], caps["control"], caps["simulated"])
    print(status["owner"], status["active_action"], status["armed"],
          status["feedback_fresh"], status["recording"])
    observation = ctx.value("evo_observe")
    print(observation["observation_id"], observation.get("errors"))
    for name, camera in observation["cameras"].items():
        print(name, camera["capture_us"], camera["path"], camera.get("depth_path"))
    print(ctx.value("evo_history").get("recording"))
```

- Check that the robot is `evo-v4`, control is `exclusive_agent`, and
  `simulated` matches the intended target. Before motion, check feedback
  freshness, recorder readiness, the owner, and any active action. Resolve an
  unexpected owner or action with the operator.
- Open the `base`, `left_arm`, and `right_arm` images (and verify registered
  `depth_path` PNGs for depth-enabled cameras under the optional `rgbd` profile). With a visible
  target in the scene, confirm camera identity, orientation, capture time, and
  wrist side. Retrieve the same `observation_id` with `evo_history` and compare
  its timestamps. The dashboard previews the latest complete RGB capture,
  ordered by its oldest camera timestamp.
- For a metric target, check calibration for the cameras used. With registered
  wrist depth (`rgbd`), test `evo_pixel_to_position` with the original
  `observation_id`, wrist camera name, and captured pixel(s). When depth is
  unavailable (`rgb-only`, or on the head camera), give `evo_camera_ray` the
  original observation ID, camera name, and captured pixel, and triangulate
  corresponding points from calibrated views or intersect one ray with a
  measured surface. Verify the result against an independently measured target
  before using it for motion. A suspended cloth corner requires its own
  position estimate.

Before a compiled policy runs on hardware, run `python -m api.policy_contract check <bundle_dir> --capabilities caps.json`.
Use `python -m api.perception overlay` to project the planned waypoints and measured
palm and jaw geometry onto a calibrated capture. Check the pixel errors in a second view.

## Enable motion and verify a stop

On an ordinary startup, read `evo_status` so RAX can identify the native run.
Clear the arm workspace and base path. With a person at the emergency stop,
use the dashboard to select the intended session. Alternatively,
`scripts/rax-operator arm` selects the most recently configured Evo v4
session. Confirm the printed session ID. A supervised startup can supply the
initial permission. Each session on the same backend run shares that
permission. A backend restart creates a new run.

| Step | What to check |
|---|---|
| Specify the target | Use named joints. Arm, hip, neck, and gripper angles are in radians. Carriage travel is in metres. For palm poses, specify `base_link` or `carriage_link` and a unit quaternion in `[x, y, z, w]` order. |
| Preview the path (optional) | Evo runs the same robot-model checks on dispatch; call `evo_preview` (or `Evo(ctx).execute(..., preview=True)`) before moving when you want to inspect the planned trajectory or check reachability first. Inspect scene clearance along the entire arm path separately—model preview checks only the robot model and configured bounds. |
| Hip motion | Use `evo_move_hip` alone or `hip_pitch_joint` in `evo_move_body`. Check stationary joint feedback and base odometry. Positive pitch leans the upper body forward. Recheck clearance and capture geometry. |
| Execute and measure | Send one action and retain its `action_id`. Poll `evo_action_status` until a terminal result. For successful motion, require `succeeded`, `physical_stop_verified`, and final measured state within the task tolerance. |
| Stop or recover | Use `evo_cancel` with the action ID, or `evo_hold`. A separate Python `Context` can request a stop while another call is pending. Verify the terminal stop result. If a motion response is lost, keep the robot under operator control, inspect the state, and obtain a fresh lease before further motion. Never repeat an action whose outcome is unknown. |

Use `scripts/rax-operator disarm` to revoke permission across sessions in the
operator's artifact root. Check for any reported failures. Confirm the physical
stop from Evo feedback. The dashboard arming indicator reports permission.

## Qualify the physical task

Set acceptance limits for the task before each trial. Start with a supervised
movement through clear space. Compare the requested motion, Evo feedback, and
an independent measurement. Repeat over the poses, payloads, and speeds the
task will use. Record the following results with their units.

| Check | What to record |
|---|---|
| Camera geometry | Camera and observation IDs, capture skew (ms), target error (mm), and reference measurement |
| Arm, hip and carriage tracking | Requested and measured positions (rad or m), repeatability at the same target, and settling time (s) |
| Base travel and stop | Requested and measured displacement (m) or yaw (rad), time from stop request to rest (s), and travel after the request (m or rad) |
| Grasp and release | Gripper angle (rad), fresh views of retention after a lift, layer capture, and support before release |

Use the recording path from `evo_history` to match the trial to the operator
recording. `TrialContext` saves this reference in `recording.json` alongside
the call journal. Use offline replay (`api.policy_contract.replay_policy` and
`scripts/rax digest`) to review the action sequence and the original image
evidence. Promote a procedure to the Evo skill library only for the conditions
its physical trials establish.

For local base control and elevator work, check the optional `scene`
capabilities and complete the [elevator qualification plan](evo/ELEVATOR_ROBOT_TEST_PLAN.md).
The [Evo backend guide](EVO_V4.md) lists tools, limits, and simulation checks.
