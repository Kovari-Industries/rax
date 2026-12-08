# Initial RAX driving and SLAM runs on jetson-112

**Proposal.** The first deliverable is one repeatable, supervised drive that
produces a replayable RGB-D recording and a measured trajectory. The robot has
no physical grippers. Its existing Evo agent profile expects two real grippers,
uses three Waveshare RGB cameras, and disables the stereo camera. Do not arm
that profile on this hardware. The following changes and physical checks are
prerequisites for a driving trial.

## Changes to build

1. **Evo owns motion authority.** Add an opt-in jetson-112 base-driving profile.
   Declare the grippers absent and keep the existing joint calibration, torque
   conversion and manipulation profile intact. Inventory how the arms, hip,
   carriage and neck are supported when stationary. Require healthy measured
   feedback or an operator-verified mechanical restraint appropriate to each
   installed axis, with a documented response to loss of support. Never publish
   synthetic finger positions to pass readiness. Enforce the allowed actions at
   the Evo server, including preview and dispatch. Permit bounded drivetrain
   velocity, hold and cancel. Keep lease expiry, command expiry, operator arming,
   e-stop and measured base-stop verification. Revoke drive on stale odometry,
   a fault or lost authority. Test a disconnected client, stale feedback and an
   attempted limb command before using the profile on hardware.
2. **RAX owns trial sequencing.** Discover that profile through capabilities.
   Expose status, observation, history, drive preview, bounded drive, action
   status, hold and cancel. Hide manipulation, jaw tools and navigation goals in
   this task. Reject unsupported calls even from Python policies. Execute one
   short segment at a time with an operator present. Require fresh odometry and
   an independently verified stop before the next segment. Record the session,
   motion run, action IDs, requested velocities, deadlines and stop results.
   The operator selects the area, caps and route and controls arming. The agent
   operates only through the managed RAX session.
3. **Evo records one qualified base-mounted RGB-D camera first.** Select by
   serial and publish color, metric depth, both CameraInfo streams, and the
   depth-to-color and camera-to-base transforms. Verify timestamps, depth scale,
   frame IDs, registration and actual frame rates on a stationary recording.
   Use Evo's bag recorder for the MCAP, wheel odometry, transforms and available
   timestamped IMU. Check recorder health and free space before arming. Stop the
   trial if recording or a required input drops out. Save the finalized bag,
   camera serial and calibration revision alongside the RAX trial log. The
   agent does not need access to the host recorder or raw sensors. Add other
   cameras or LiDAR individually after the first camera and replay qualify.

## Run sequence and acceptance

| Stage | What to do | What must pass |
|---|---|---|
| Offline | Replay a known compatible MCAP and run the RAX sequence against a simulated base with absent grippers. Exercise timeout, cancel, stale feedback and rejected manipulation. | Replay produces a trajectory. Each fault stops or refuses motion, and no segment or previous command resumes on reconnect. |
| Stationary | With drive inhibited, have the operator record the actual stationary robot facing textured objects at measured distances. | The bag reopens, the two camera calibrations match the recorded sizes, transforms resolve, measured depth is plausible, odometry is stationary and color/depth pairing is usable. |
| Short drive | In a cleared area, with a spotter and physical e-stop, test one operator-approved low-speed straight segment, stop, and return over a marked distance. Test stop and loss of lease in the cleared area before extending the route. | Command expiry and measured stops meet limits agreed with the operator before arming. Replayed direction and metric displacement agree with the marked floor and orientation. |
| Repeatable loop | Drive the same marked loop twice, with turns and a return to a measured start pose. Replay each recording with visual odometry alone first, then compare loop closure on the same input. | Report endpoint and heading errors against the marks, tracked/rejected steps, color/depth pairing gaps, sensor dropouts and repeatability. Agree on limits before the run. Wheel odometry is a comparator, never independent ground truth when used by the estimator. |

Use the existing [Evo SLAM tools](https://github.com/Kovari-Industries/evo/tree/jetson-112/packages/evo_slam)
offline in Evo's supported build environment. Run
`buck2 run //packages/evo_slam:mcap_reader -- recording.mcap --topics`
to inspect the bag, then
`buck2 run //packages/evo_slam:vis_odometry -- -mcap recording.mcap`.
Keep the trajectory, `step_debug.csv` and wheel odometry with the bag.
The current reader pairs color and depth one-to-one within 50 ms and needs a
supported color distortion model. A successful tool exit alone does not show
that it tracked the route. Review rejected steps and measured error. A live
localizer publishing a timestamped pose, confidence and tracking-loss state
is a separate milestone before any closed-loop navigation.

## Room-mapping workflow (implemented opt-in profile)

An opt-in room-mapping profile is available for `jetson-112` (no physical grippers,
front Orbbec Gemini 335Lg RGB-D live mapping + optional ME450 LiDARs, and
`allowed_actions: [drive, move_neck]` enforced in `evo_agent_backend`).

1. **Start Evo (operator on host):**
   Launch `evo_orchestrator` with `config/agent.mapping.manifest.yaml` and
   `config/agent.mapping.config.yaml` (set `stereo_camera.serial_number` if
   multiple Orbbec cameras share the host; add `me450_lidars.mode: real` and
   matching `evo_agent_backend.mapping.sources` entries when ME450 LiDARs are
   commissioned). Arm the run only after verifying stationary feedback and
   clear floor around the robot.
2. **Launch a managed RAX session (operator on host):**
   ```bash
   scripts/rax run map_room --robot evo-v4
   ```
   Inside the sandboxed session, RAX uses `rax_map_state`, `rax_map_plan`,
   `rax_map_preview`, `rax_map_move`, and `rax_map_export` (or `api.mapping.RoomExplorer`
   / `tasks/map_room/policy`) to run an initial 360° in-place scan, explore
   frontiers while avoiding obstacles continuously, return to the measured starting pose for
   loop closure, and export `maps/room_map/room_map.{pgm,yaml,ply}`,
   `room_map_preview.png`, and `room_map_metadata.json`.
3. **Offline loop-closed refinement with `evo_slam` (operator on host):**
   ```bash
   buck2 run //packages/evo_slam:vis_odometry -- -gtsam --with_ins --loop_closure -mcap <recording.mcap>
   buck2 run //packages/evo_slam:map_builder -- -mcap <recording.mcap> -vo <recording>/visual_odometry.csv -o <recording>_map
   ```
   `map_builder` projects the recorded RGB-D frames using the loop-closed poses
   and `/tf_static` `base_link -> stereo_camera_color_optical_frame` into a
   colored binary little-endian `.ply` (compatible with `scripts/maps/publish_cloud.py`
   and Ansatz Atlas) plus ROS `.pgm`/`.yaml`, `_preview.png`, and `_summary.json`.
   Pass `--odom-only` to `map_builder` for a quick wheel-odometry-only rebuild
   without running `vis_odometry`.

Offline occupancy export requires an upright base frame. A visual trajectory needs the static base-to-camera transform even when no wheel samples were recorded. The exporter stops if it cannot establish the frame.
