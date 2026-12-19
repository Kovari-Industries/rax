# Evo v3 backend

RAX connects to Evo's exclusive agent backend in `evo_orchestrator` over its private Unix
socket (`~/.local/evo/agent/agent.sock` by default; [RAX system interface](https://arxiv.org/html/2610.22496#S4)).
RAX owns tool schemas (`rax/robots/evo_v3/tools.json`, `elevator_tools.json`), local
transport, image files, and workspace formatting; Evo owns arming, ownership, limits,
model validation, action execution, and measured stops.

## Station hardware

Evo v3 has a vertical carriage, mirrored seven-joint arms, two Yubi hands, a swerve base, and a two-axis neck. The `base` camera and wrist streams support registered depth when configured. Sessions default to `rgbd`. Read active bounds and fixed joints from the station contract.

## Operator options, arming, and lease recovery

- **Supported `backend_options`** (unknown keys are refused by `EvoV3Backend`):
  - `control_socket` (absolute Unix socket path), `socket_timeout_s` (0–30 s)
  - `inline_image_max_dim` sets the longest edge of an inline `evo_observe` JPEG in pixels (default 768). Set it to `0` or `null` to send the original size. RAX preserves the aspect ratio and never enlarges an image.
  - `wrist_captures` (host EVR1 wrist RGB-D devices, pairing windows, and optional `camera_in_palm`; exposure-to-state matching requires ≤ 20 ms skew; SDK checks shared EVR digests before use)
  - `fixed_sim_joints` (joint/subsystem names such as `carriage_joint`, `neck_yaw_joint`, `neck_pitch_joint`, `drivetrain` refused before RPC on motion/preview and advertised in `evo_capabilities` / `MCP_CONTRACT.json`)
  - `joint_bounds` (`{joint: [lower, upper]}` enforced before RPC on motion/preview and advertised in `evo_capabilities` / `MCP_CONTRACT.json`)
- **Run-scoped motion permission:** Start Evo's exclusive profile with `session_root` set
  to `$RAX_ARTIFACT_ROOT/sessions`. Ordinary startup permits observation; supervised
  startup (`evo up active --supervised`) or `scripts/rax arm` / dashboard authorizes
  motion for the entire Evo backend run, and `scripts/rax disarm` revokes it across
  sessions. Agent tools cannot arm the robot.
- **Lease & stop authority:** After a heartbeat timeout, RAX retains the previous owner ID
  exclusively for `evo_hold` / `evo_cancel`. Before re-opening a lost lease, it verifies
  the original `motion_run`, unowned/idle/armed/fault-free state, and
  `physical_stop_verified` for its last action. A lost or malformed motion reply drops the
  lease without retrying that action.

## Matching wrist and arm geometry

Evo owns encoder zeros and joint directions. RAX sends measured encoder angles
directly to Evo for FK, IK seeds, wrist projection and dynamics. Only direction
signs are accepted in the native arm model. A nonzero offset or non-unit scale
blocks arm commands and geometry queries. Status, hold and cancel remain available.

Wrist profiles describe optical geometry with `camera_in_palm`. Remove legacy
`fk_joint_map` entries, including sign-only entries. Verify the native directions
and revalidate the mounts before enabling projection. Observation waypoints use
their specified angles. RAX rejects `tracking_references` from prior stops.
SDK sag predictions are diagnostics only. Evo owns any controller compensation.

For an offline comparison, collect corresponding stationary landmarks from the
registered depth images of a settled pair. Use points on the support surface and
at different heights away from it. Exclude the task object and robot. In
`landmarks.json`, supply a `left_arm` and a `right_arm` object. Each has
`points_base_m` (matching rows of XYZ coordinates), an upward unit `normal`,
and `origin_m` on the same plane, each estimated separately using that wrist's
recorded transform. To constrain pose-dependent drift, add an `additional_planes`
array of captures at other wrist angles with the robot base and table stationary.
Each entry contains the recorded `observation_id` and `cameras` metadata plus
`planes` keyed by wrist with the same `normal` and `origin_m` fields. Use only
bare table points. Reserve distinct captures for replay at both high and low poses.

```bash
.venv/bin/python -m rax.harness.wrist_registration /path/to/meta.json landmarks.json > registration.json
.venv/bin/python scripts/tools/replay_learn_series.py /path/to/session tasks/fold_towel/policy --wrist-registration registration.json
```

Configure the [native shadow model](ARCHITECTURE.md#offline-revision-checks) first.
The replay applies the proposed transforms to temporary copies and checks the
native model's direction signs against the recorded model. It leaves recorded frames and live settings unchanged.
Raw landmark errors include depth noise. A relative fit cannot identify a common
base-frame error. Before activating a profile, validate both mounts against a fixed,
independently measured reference across different wrist orientations and check
palm tracking in supervised free space.

## Concurrency lanes

The RAX frontend isolates five call lanes (`rax/service/dispatch.py`) so slow observations,
model calls, or disk writes never block status or stop requests:

```mermaid
flowchart LR
    A[Ordinary calls] --> B[Ordinary dispatcher]
    P[evo_status and evo_action_status] --> D[Priority dispatcher]
    W[rax_wait_action] --> L[Bounded wait slots]
    C[evo_sam_cancel] --> Q[Perception-cancel slots]
    S[evo_cancel and evo_hold] --> R[Robot-stop slots]
    B & D & L & Q & R --> E[Evo socket]
```

- **Robot stops (`evo_cancel`, `evo_hold`):** Bypass dispatchers and audit I/O. If a stop
  RPC fails, RAX halts lease renewal so Evo stops on lease expiry.
- **Perception cancel (`evo_sam_cancel`):** Separate slots; never consumes robot-stop
  slots or touches motion authority.
- **Priority status (`evo_status`, `evo_action_status`) & bounded wait (`rax_wait_action`):**
  Never wait behind ordinary calls; `rax_wait_action` sleeps outside dispatch locks.
- **Ordinary calls:** Serialized (competing calls return busy rather than queuing). Use a
  separate `Context` in Python to cancel while another call is pending.

## Motion, perception, and task helpers

`evo_observe` saves the original RGB JPEGs, registered 16-bit depth PNGs when available,
and camera metadata under `runtime/frames/<frame_id>/`. Calibration and pixel coordinates
refer to these full-resolution files. Use the saved RGB file for crops and pixel projection.

```mermaid
flowchart LR
    A[Camera capture] --> B[Full-resolution RGB and depth files]
    A --> C[Metadata and file paths in MCP text]
    A -->|include_images is true| D[Inline RGB previews]
```

Direct MCP calls include RGB previews by default. Send `{"include_images": false}` for
metadata and paths alone. Workspace scripts that use `python -m api.perception observe`
request this mode by default. Add `--include-images` to include JPEG blocks in the CLI output.

`evo_preview` returns the planning result, including timing, limit margins, and endpoints.
For a trajectory list with more than two samples, RAX returns the first and last entries
and the original count (`point_count`, `sample_count`, or `trajectory_count`).
Set `include_trajectory` to `true` to inspect every sample.

- **General control & cloth skills:** Live tool schemas (`tools.json`), units/frames,
  execution, retained grips, and cloth/towel routines are documented in
  [agent skills](../prompts/skills/README.md) (notably
  [robot-interface](../prompts/skills/control/evo-v3/robot-interface/SKILL.md) and
  [cloth-handling](../prompts/skills/manipulation/evo-v3/cloth-handling/SKILL.md)).
  Optional lidar scene/elevator tools are covered in
  [Elevator primitives](evo/ELEVATOR_PRIMITIVES.md).
- **SAM 3.1 (`api.vision.Sam`):** Inference runs in Evo's GPU process; RAX validates PNG
  digests/dimensions and saves artifacts under `runtime/sam/`. Clips are bounded to 64
  frames over 10 s. `Sam.wait(timeout_s=...)` requests `evo_sam_cancel` and raises
  `TimeoutError` on expiry. Empty video tracking frames are expected during occlusion —
  never interpolate grasp or object identity across missing masks.
- **Offline inspection & dynamics helpers:**
  - `scripts/tools/evo_trial_views.py` renders synchronized head + wrist RGB-D and joint/torque
    panels from a `TrialContext` recording (`sdk/evo_wrist_capture.py`).
  - `sdk/evo_table.py` (`execute_step`, `TableFold`, `move_until`) journals versioned
    table-frame pickup/carry/release steps (`fold.jsonl`).
  - `rax/robots/evo_v3/dynamics.py` (`query_dynamics`), `sdk/dynamics_impedance.py`, and
    `scripts/tools/evo_dynamics_audit.py` expose Cartesian stiffness/damping, gravity/friction
    wrench estimation, and offline MCAP audits.

For first hardware bring-up see [Real-robot adaptation](REAL_ROBOT_ADAPTATION.md); for
offline unit tests and isolated Evo simulation checks see [Test guide](../tests/README.md);
for optional `gemini_generate` setup see [Agent harnesses](AGENT_HARNESSES.md#optional-gemini_generate-tool).
