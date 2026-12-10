# Evo v4 backend

RAX connects to Evo's exclusive `evo_agent_backend` over a host-private Unix socket. RAX owns schemas (`rax/robots/evo_v4/{tools,elevator_tools,mapping_tools}.json`), transport, workspace artifact storage, and client-side guards (`fixed_sim_joints`, `joint_bounds`, `allowed_actions`); Evo owns arming, command ownership, model limits, action execution, and measured stops.

## Station hardware

Use this guide on the host running RAX for Evo v4. The reference embodiment has two v4.5 hybrid arms and two installed OpenArm grippers. The loaded model, camera calibration and active action permissions determine which operations are available in a session. See the [mapping profile](REAL_ROBOT_ADAPTATION.md#mapping-profile) for drive-only operation.

| Component | Configuration and physical limits |
|---|---|
| Arms | Two v4.5 hybrid 7-DOF arms (MyActuator J1–J4, Damiao J5–J7); mirrored CAD (same joint signs left/right). |
| OpenArm grippers | Installed; model `left_finger_joint1` / `right_finger_joint1` travel −0.9016 to 0.0 rad. |
| Hip | `hip_pitch_joint` 0.0 to 1.5708 rad (+ leans forward about +Y). |
| Single-stage carriage | `carriage_joint` 0.0 to 0.3634 m (rounded); physical max 0.15 m/s, agent profile cap 0.10 m/s. |
| Base | Three-module holonomic swerve drivetrain. |
| Dynamixel AX-12A neck | `neck_yaw_joint` −1.5708 to +1.5708 rad; `neck_pitch_joint` −0.31 to +0.456 rad. |
| Agent cameras | Three Waveshare 1080p YUYV RGB cameras: `base` (head), `left_arm` / `right_arm` (link 7). |
| Base-shroud sensors | Front Orbbec Gemini 335Lg RGB-D enabled in opt-in mapping profile; additional Orbbecs and three ME450 LiDARs opt-in after commissioning. |

Sessions default to `rgb-only` (`--observation-profile rgbd` when registered depth is available). Guarded towel campaigns require a `temperature_file` backed by a verified telemetry source for both hybrid arms and grippers.

## Capture-time camera and jaw geometry

Nominal mounting geometry from SolidWorks CAD (`base_camera` on `head_link`, wrist cameras on `left_link7`/`right_link7`; `api.perception.camera_to_base` converts body axes to optical axes and defaults to calibrated extrinsics unless `source="cad"` is passed explicitly):

| RGB stream | Body frame | Parent | Translation in parent (m) | Roll, pitch, yaw (rad) |
|---|---|---|---|---|
| Head (`base`) | `base_camera` | `head_link` | 0.075681, −0.000604, 0.115878 | 0, 0.400156, −0.007978 |
| Left wrist (`left_arm`) | `left_arm_camera` | `left_link7` | 0.047358, −0.019250, −0.129217 | 0, 1.396263, 0 |
| Right wrist (`right_arm`) | `right_arm_camera` | `right_link7` | 0.047358, 0.019250, −0.129217 | 0, 1.396263, 0 |

`api.perception.jaw_tip_fk` / `project_jaw_tip` compute the modelled fingertip centre (`left_finger_tip` / `right_finger_tip`, independent of aperture) from the capture's synchronized joint sample (missing/unsynchronized samples error; projection requires captured intrinsics + distortion).

## Tool contract, backend options, and concurrency lanes

- **Schemas & fixtures:** Static copies live in `rax/robots/evo_v4/` (base `tools.json`, optional scene schema `elevator_tools.json`, optional mapping schema `mapping_tools.json`, and `protocol_fixtures.json`). See `prompts/skills/control/evo-v4/robot-interface/SKILL.md` for tool behavior, units, and retained-grip semantics.
- **Compact MCP responses:** `evo_observe` always saves full-resolution RGB JPEGs (and any 16-bit depth PNGs) plus `rgb_bytes`/`rgb_sha256` under `runtime/frames/<frame_id>/`; inline RGB previews are downscaled to `inline_image_max_dim` (default `768`, `0`/`null` for original, or `include_images: false` for paths/metadata only, which `python -m api.perception observe` uses by default). `evo_preview` summarizes trajectories longer than two samples as endpoints plus count (`point_count`/`sample_count`/`trajectory_count`); pass `include_trajectory: true` for all intermediate samples.
- **Operator `backend_options`:** `control_socket` (default `~/.local/evo/agent/agent.sock`), `socket_timeout_s`, `inline_image_max_dim`, optional `wrist_captures` (host EVR1 registered depth; matches measured joints within 20 ms and checks shared EVR SHA-256 digests), `fixed_sim_joints` (auto-derived from `--towel-profile`), and `joint_bounds`. Unknown options are refused. The generated [workspace summaries](ARCHITECTURE.md#workspace-lifecycle) include configured fixed joints and joint bounds. Check live capabilities for allowed actions, status for permission, and MCP schemas for arguments.
- **Arming & lease recovery:** Start Evo's exclusive profile with `session_root=$RAX_ARTIFACT_ROOT/sessions` (ordinary startup allows observation; `evo up active --supervised` authorizes all trials on that backend run; `scripts/rax arm` / `scripts/rax disarm` toggle the bound backend run's permission file). After heartbeat timeout, RAX keeps the owner ID exclusively for priority stops and checks original run, ownership, arming, freshness, and last-action stop evidence before reopening a lease. Never retry an action with an unknown outcome.

```mermaid
flowchart LR
    A[Ordinary calls] --> B[Ordinary dispatcher]
    P[evo_status / evo_action_status] --> D[Priority dispatcher]
    W[rax_wait_action] --> D
    C[evo_sam_cancel] --> Q[Perception-cancel slots]
    S[evo_cancel / evo_hold] --> R[Robot-stop slots]
    B --> E[Evo socket]
    D --> E
    Q --> E
    R --> E
```

A competing ordinary call returns `"Frontend workers busy"` rather than queuing behind a stop; use a separate `Context` in Python to cancel while another call is pending.

## Optional scene and mapping tools

Read `evo_capabilities.scene` and `evo_capabilities.mapping` in the session. The scene tools use fresh lidar geometry for base alignment and doorway clearance. Button recognition additionally needs a configured local detector. The workspace provides `api.base.Base`. The higher-level elevator helpers in `tasks/elevator/elevator.py` stay in the repository. See the [elevator qualification plan](evo/ELEVATOR_ROBOT_TEST_PLAN.md) before physical use.

The mapping profile can allow only `drive` while still providing arm feedback. Check sensor freshness and the allowed actions independently. Use the [operator procedure](REAL_ROBOT_ADAPTATION.md#mapping-profile) to start and qualify this profile.

## SAM 3.1, wrist captures, and recorded table steps

- **SAM 3.1 (`api.vision.Sam`):** Inference runs in Evo's GPU process; RAX validates PNG SHA-256 digests and saves masks/overlays under `runtime/sam/`. Video clips allow up to 64 ordered frames / 10 s; `Sam.wait(timeout_s=...)` requests cancellation on timeout and raises `TimeoutError`. Empty tracking frames are expected on occlusion — never infer identity through missing masks. Saved-clip benchmarks (`sam31-native-video-1008-2026-10-22.3`): short text clip 16/16, generic red towel lift 46/48, partial-occlusion red towel with `"red towel"` prompt 48/48 (vs. 19/48 generic), white towel lift 40/40, white towel fold 32/32.
- **Offline RGB-D pickup inspection:** `python scripts/tools/evo_trial_views.py trials/pickup pickup.jpg --phase after --sensors trials/contact-stream/sensors.jsonl --joint-output pickup-joints.json`. Pair head/wrist snapshots in a `TrialContext` via `api.evo_wrist_capture.record_wrist_pair`.
- **Table steps (`api.evo_table`):** `execute_step`, `TableFold(trial, station).run()` (writes `fold.jsonl` alongside the tool journal), and sensor-terminated `move_until(trial, side, deltas_rad, observe)` (`advance` | `reached` | `unseen`).
- **Earlier perception note (non-qualifying):** On a 12-capture static run (`2026-10-20T22-53Z_run-0000`, max 3-camera skew 40.12 ms), lower-edge SAM line height was more stable than four-corner intersections and gradient refinement (SAM std 0.111 / 0.137 / 0.186 px across 12/12, 12/12, 9/12 fits; gradient refinement 11/12, 0/12, 8/12); keep gradient refinement diagnostic-only.

See [Real-robot adaptation](REAL_ROBOT_ADAPTATION.md) for bring-up and [Test guide](../tests/README.md) for offline/simulation verification.
