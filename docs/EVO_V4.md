# Evo v4 backend

RAX uses the versioned Evo agent backend in `evo_orchestrator`. The Python adapter
owns tool schemas, local transport, image files, and result formatting. Evo owns
arming checks, command ownership, limits, model checks, action execution, and
measured stop results. This follows the [RAX system interface](https://arxiv.org/html/2610.22496#S4).

```mermaid
flowchart LR
    A[Agent or Python program] --> B[RAX tools]
    B -->|Private Unix socket| C[Evo agent backend]
    C --> D[Bridge and robot controllers]
    D -->|Measured feedback| C
```

## Station hardware

`jetson-112` runs Kovari Evo v4.3 on Jetson Thor with 122 GiB of unified memory.
Read the live actuator modes and model limits before selecting a target.
The current robot has no physical grippers. The manipulation profile expects both.
See the [proposed base-driving and SLAM runs](JETSON_112_SLAM.md) before bring-up.

| Component | Station configuration and physical limits |
|---|---|
| Arms | Two v4.5 hybrid 7-DOF arms. MyActuator drives J1–J4. Damiao drives J5–J7. The CAD geometry is mirrored. The same joint angles give mirrored poses with the same signs. |
| OpenArm grippers | Absent on the current robot. The model on each side has a `finger_joint1` (`left_finger_joint1` or `right_finger_joint1`). Travel is −0.9016 to 0.0 rad. |
| Hip | `hip_pitch_joint` travels from 0.0 to 1.5708 rad. Positive pitch leans the upper body forward about the base-aligned +Y axis. |
| Single-stage carriage | `carriage_joint` travels from 0.0 to 0.3634 m (rounded). Physical speed limit 0.15 m/s. The agent profile caps commands at 0.10 m/s. |
| Base | Holonomic swerve drivetrain with three modules. |
| Dynamixel AX-12A neck | `neck_yaw_joint` travels from −1.5708 to +1.5708 rad. `neck_pitch_joint` travels from −0.31 to +0.456 rad. |
| Agent cameras | Three Waveshare 1080p YUYV RGB cameras. The articulated head carries `base`. Arm link 7 carries each wrist camera, `left_arm` and `right_arm`. |
| Other installed sensors | Four base-shroud Orbbec 335Lg RGB-D cameras and three ME450 LiDARs await backend integration. |

Sessions default to `rgb-only`. Select `--observation-profile rgbd` on a station
with registered depth. Check `depth_available` and calibration for each capture.
The stock agent profile requires station-specific calibration for metric queries.

For a guarded towel campaign, point the station's `temperature_file` at a
verified telemetry source for both hybrid arms and grippers. The older
single-bus Damiao collector cannot decode this station's full arm telemetry.

## Capture-time camera and jaw geometry

The [SolidWorks wrist assembly probe](https://github.com/Kovari-Industries/evo_v4_anchorpoint/blob/8c4322b4dffb3f7f08c086135b8a048eaddbf5ea/tools/solidworks/exports/wrist_camera/probe.json)
and [arm frame generator](https://github.com/Kovari-Industries/evo_v4_anchorpoint/blob/8c4322b4dffb3f7f08c086135b8a048eaddbf5ea/tools/urdf/new_arm/build_new_arm.py)
provide nominal mounting geometry. The SDK queries the station's current Evo
model for FK. The head and both wrists move relative to `base_link`.

| RGB stream | Evo camera body frame | Fixed parent | CAD translation in parent (m) | CAD roll, pitch, yaw (rad) |
|---|---|---|---|---|
| Head (`base`) | `base_camera` | `head_link` | 0.075681, −0.000604, 0.115878 | 0, 0.400156, −0.007978 |
| Left wrist (`left_arm`) | `left_arm_camera` | `left_link7` | 0.047358, −0.019250, −0.129217 | 0, 1.396263, 0 |
| Right wrist (`right_arm`) | `right_arm_camera` | `right_link7` | 0.047358, 0.019250, −0.129217 | 0, 1.396263, 0 |

The [head](https://github.com/Kovari-Industries/evo/blob/a80cd6e710e7ab268d8f3fe1bdb70d6ac08664d7/packages/evo_description/urdf/neck.xacro),
[left wrist](https://github.com/Kovari-Industries/evo/blob/a80cd6e710e7ab268d8f3fe1bdb70d6ac08664d7/packages/evo_description/urdf/arm/v45_left_arm.xacro),
and [right wrist](https://github.com/Kovari-Industries/evo/blob/a80cd6e710e7ab268d8f3fe1bdb70d6ac08664d7/packages/evo_description/urdf/arm/v45_right_arm.xacro)
use camera body axes. The SDK converts these to optical axes (right, down,
forward). Each returned 4×4 matrix maps optical points in metres to `base_link`.

```python
from api.perception import camera_to_base, jaw_tip_fk, project_jaw_tip

obs = ctx.value("evo_observe", include_images=False)
tip_xyz = jaw_tip_fk(ctx, obs, "base", "left")
head = camera_to_base(ctx, obs, "base")
left = camera_to_base(ctx, obs, "left_arm")
right = camera_to_base(ctx, obs, "right_arm")
tip = project_jaw_tip(ctx, obs, "base", "left")
```

The default reads the saved `camera_to_base` and its calibration provenance.
With the stock hardware profile these calibrated transforms are unavailable.
Use `source="cad"` explicitly for nominal geometry. Projection also requires
intrinsics and distortion for the actual captured image. No focal length is
inferred from the CAD. The tip is the modelled centre at the fingertip height
(`left_finger_tip` or `right_finger_tip`), independent of aperture. It does
not measure either moving contact pad. FK uses only the exposure's joint
sample and reports a missing or unsynchronized sample as an error.

## Tool contract

The adapter exposes discovery, RGB / RGB-D observation and history, FK, IK,
preview, calibrated camera rays, depth back-projection (`evo_pixel_to_position`),
arm motion, grippers, hip pitch, carriage, neck, bounded base velocity, action status,
cancellation, and hold. Optional calibrated scene control adds measured base moves,
button detections, and local doorway traversal. See [elevator primitives](evo/ELEVATOR_PRIMITIVES.md)
for the API, configuration, and qualification limits. RAX task schemas are in `rax/robots/evo_v4/elevator_tools.json`.
RAX keeps the MCP tool schemas and Evo protocol fixtures in `rax/robots/evo_v4/`.
Offline tests use these files and a local protocol peer. The adapter handles
`include_images` and `include_trajectory` locally.

`evo_observe` saves each original RGB JPEG and any registered 16-bit depth PNG
under `runtime/frames/<frame_id>/`. Each camera entry in `meta.json` gives the
JPEG byte count (`rgb_bytes`) and SHA-256 digest (`rgb_sha256`). Use the saved
JPEG for crops and calibrated pixel coordinates. Towel campaigns verify its
digest before archival.

```mermaid
flowchart LR
    A[Camera capture] --> B[Full-resolution files and meta.json]
    B --> C[Paths and capture metadata in MCP text]
    A -->|include_images is true| D[Inline RGB previews]
```

Direct `evo_observe` calls include RGB previews by default. Set the backend
option `inline_image_max_dim` to limit their longest edge in pixels (default
768). RAX preserves the aspect ratio and never enlarges an image. Set the
option to `0` or `null` for the original JPEG. Send `{"include_images": false}`
for files and metadata only. The workspace CLI `python -m api.perception observe`
uses this mode by default. Add `--include-images` to include previews in its JSON output.

Use `evo_move_hip(pitch_rad=...)` for the hip alone. Include `hip_pitch_joint` in
`evo_move_body.targets` for a coordinated endpoint. Both require an enabled hip,
fresh running driver status, stationary measured joints and stationary base odometry
at preview, acceptance and first dispatch. Check clearance as the torso leans forward.
Observe again after motion to update palm and camera poses.

Use SI units and named joints. Gripper positions are radians (`position_rad`).
Carriage position is metres (`position_m`). Cartesian targets name `base_link` or
`carriage_link`. Quaternion order is `[x, y, z, w]`. Force control, arm-to-scene
collision checks, and general navigation are unavailable. Optional point-cloud
base control is reported under `scene` in capabilities. Missing camera calibration
leaves metric image geometry unavailable.

For a host wrist camera, RAX uses the wrist exposure time to select measured
joint positions. The time difference must be at most 20 ms, even if the image
pairing window is wider. Set `geometry_validated: true` only for an extrinsic
verified for the configured camera serial and mounting link. Without matching feedback or validated calibration,
use the wrist image and camera-frame diagnostics only. If a saved observation
uses the shared EVR depth file, the SDK checks its digest before use. Capture a
new observation if the file has changed.

After a heartbeat timeout, RAX can still send a hold or cancel with the previous
owner ID. Before each attempt to open a new lease, it checks the original Evo
run, ownership, arming, feedback and stop evidence for its last action.

The operator must start Evo's explicit exclusive agent profile and set its trusted
`session_root` to the directory that directly contains RAX sessions. The usual RAX
layout is `$RAX_ARTIFACT_ROOT/sessions/<session>`. Keep this artifact root outside
the RAX checkout and the private Evo runtime directory. The default artifact root is
`~/.local/share/rax`. To authorize all trials in one supervised run,
start the exclusive profile at the operator terminal with `evo up active --supervised`
and the usual profile arguments. Starting a RAX trial then requires no separate ARM
command. Ordinary startup permits observation. The operator can enable motion from
the dashboard after the first adapter connection.

Each Evo backend instance owns a private motion permission file. The adapter binds
the session to that instance after it sends `robot: "evo-v4"` and verifies the returned robot identity. Disarming any session
attached to it revokes permission for the entire run. Later sessions see that decision.
An Evo backend restart creates a new permission file. A heartbeat timeout still ends
the client lease and triggers a measured stop. Before starting another trial, review
the stop and acquire a fresh lease. Install the matching Evo backend and RAX controls
together. Agent tools cannot grant motion permission.

For first use on a robot, follow the host, camera, and measured stop checks in
the [Evo v4 adaptation guide](REAL_ROBOT_ADAPTATION.md).

Run these commands from the RAX repository on the Evo host. Set
`RAX_ARTIFACT_ROOT` to the same directory used to create the session.

```bash
scripts/rax-operator status
scripts/rax-operator arm     # With the workspace clear and an operator at the stop, type ARM.
scripts/rax-operator disarm
```

Operator `backend_options` include `control_socket`, `socket_timeout_s`, and optional `wrist_captures` for a station with registered EVR1 depth.
Optional elevator services are configured in Evo under `evo_agent_backend.elevator`. The default
socket is `~/.local/evo/agent/agent.sock`. Configure the exact runtime socket when
using an isolated simulation. Unknown options are refused. The launcher hides the
Evo socket, runtime files, Evo workspace, and session operator directory from the
agent sandbox.

For an idle, powered robot, call `Evo(ctx).initialize_hold()` to hold the measured joint positions. Use this at the start of a policy. It returns after Evo verifies the physical stop.

Before dispatch, run `python -m api.perception overlay` to project FK palms,
jaw tips, the measured support plane and planned waypoints onto brightened,
calibrated frames. Keep the camera extrinsics, depth offset and metric scale fixed
when one image suggests a change. Before changing calibration, confirm the error
with measured reprojection residuals from independent views or with a measured
physical reference. A better visual fit in one image can degrade metric accuracy.
[Agentic Geometric Perception, arXiv:2612.06322, Appendix D and Figure S9](https://arxiv.org/html/2612.06322#A4)

Use `python -m api.policy_contract check <bundle_dir> --capabilities caps.json`
before a compiled policy moves hardware. For cloth, verify retention by observing
the same hem during a proof lift.

An action returns `action_id` and `state: accepted`. Poll `evo_action_status` for a
terminal result. `evo_cancel` and `evo_hold` request a stop. Inspect
`physical_stop_verified` before treating the robot as stopped. A lost or malformed
motion response removes the adapter's lease; the adapter never retries that action.

```python
from api.runtime import Context
from api.evo import Evo

with Context() as ctx:
    state = ctx.value("evo_status")
    result = Evo(ctx).execute("evo_move_neck", yaw_rad=0.1, pitch_rad=0.0)
    assert result["state"] == "succeeded" and result["physical_stop_verified"]
```

Evo runs the same robot-model checks on dispatch. Pass `preview=True` to
`Evo(ctx).execute(...)` for a dry run before dispatch. To inspect the plan,
call `evo_preview`. It returns safety, timing, and margin summaries. For lists
of more than two trajectory samples, it returns the first and last entries
and a count (`point_count`, `sample_count`, or `trajectory_count`).
Set `include_trajectory` to `true` for every sample.

These calls use the same MCP interface as interactive agent calls. Operator
arming and fresh measured state are still required. The RAX frontend isolates
four call lanes so slow observations, model calls, or image writes cannot block
status or stop requests:

- **Robot stops (`evo_cancel`, `evo_hold`):** separate stop slots bypassing both
  dispatchers and frontend audit writes. Evo records stop requests and action
  outcomes in its event log. If a stop RPC fails or is refused, RAX stops lease
  renewal so Evo stops the action on lease expiry; start a new session before
  further motion.
- **Perception cancellation (`evo_sam_cancel`):** separate perception-cancel
  slots that bypass status and audit writes without consuming robot-stop slots
  or affecting motion authority.
- **Priority status (`evo_status`, `evo_action_status`):** separate priority
  dispatcher that does not wait behind ordinary tool calls.
- **Ordinary calls:** serialized on one ordinary dispatcher. A competing
  ordinary request is refused as busy; it cannot remain queued and start motion
  after a stop. A Python program must use a separate `Context` connection to
  stop an action while another call is pending.

```mermaid
flowchart LR
    A[Ordinary calls] --> B[Ordinary dispatcher]
    P[evo_status and evo_action_status] --> D[Priority dispatcher]
    C[evo_sam_cancel] --> Q[Perception-cancel slots]
    S[evo_cancel and evo_hold] --> R[Separate robot-stop slots]
    B --> E[Evo socket]
    D --> E
    Q --> E
    R --> E
```

Base action duration starts when Evo sends the first velocity command. A delayed
first control tick cannot turn an unsent action into a successful result. Gripper
tool descriptions and parameters both specify radians. `evo_history` returns a bounded image index and can retrieve a capture by
`observation_id`, including its original timestamp and measured state.

The dedicated Evo simulation profile uses mock actuators, the existing controllers,
and camera fixtures. Run the complete-path test after starting that isolated profile:

```sh
EVO_AGENT_TEST_SOCKET=/absolute/simulation/agent/agent.sock \
EVO_AGENT_TEST_SESSION_ROOT=/absolute/simulation-rax/sessions \
python -m pytest -q tests/integration/test_evo_agent_runtime.py
```

The test refuses to arm a runtime unless Evo reports simulated actuator modes.
See the [test guide](../tests/README.md) for the optional failure and restart checks.
Use supervised trials to establish physical stopping and task accuracy on each station.

## Cloth routines

Use `Evo.move_body(targets={"left_joint3": 0.15})` for one joint-space
endpoint. Omit `duration_s` for automatic timing. Use `speed_scale` in
(0, 1] to reduce the speed limits. Joint and endpoint moves accept both timing fields. Set duration on each waypoint
for path or pair moves. Set speed scale on the action or the waypoint. For a Cartesian path with intermediate
waypoints, use `evo_follow_path` or `evo_move_pair`. Both can blend through
intermediate waypoints. End the action and verify the measured stop before
a grasp, release, or observation that requires a stationary pose.

Run the full fold cycle in one Python process. Keep the same context for
motion, stop receipts, and observations at grasp and release.

Confirm touchdown in fresh views. A station with an independently validated
scale fixture can use `evo_normal_slide` for the calibrated arm. Supply `side`,
`setup`, `inward_base`, `travel_m`, `duration_s` and `target_n`. The default
profile has no load model.

Grip targets persist during normal actions
while operator arming, measured feedback, recording, and the client lease remain
valid. A retained command is not evidence that cloth is held.

In a towel campaign, the fourth consecutive verified, non-fault force/sensor
stop starts a pause. A successful action clears the count. A verified thermal
or non-fault pause can admit a return to the configured `rest_targets` or a
non-retained jaw release. Hardware faults, unverified stops, and loss of CAN,
feedback, or recording block both commands.

The [cloth handling instructions](../prompts/skills/control/evo-v4/cloth-handling/SKILL.md)
describe the Python routines for crumpled towel unfolding, measured half-folds,
and folded packet stacking. A task perception function must supply current metric
geometry and cloth checks. The library includes calibrated ray triangulation and
measured-plane helpers; it does not include a trained cloth detector. Each routine
stops on uncertain grasp, layer, support, or alignment evidence. The unfold loop
has a finite attempt budget. A failed handover does not release the source hand.

```mermaid
flowchart LR
    A[Current RGB / RGB-D and metric geometry] --> B[Cloth scene and checks]
    B --> C[RAX cloth routine]
    C --> D[Public Evo path and grip tools]
    D --> E[Measured action result]
    E --> A
```

The cloth workflow tests use explicit perception fixtures. They check sequencing,
geometry refusal, bounded retries, complete-packet checks, and release conditions.
They do not simulate cloth mechanics or qualify physical folding performance.
The complete-path mock test also runs the cloth program through the frontend
socket, with the native model, bridge, and measured mock controllers.

Reusable skills live in `prompts/skills/control/evo-v4/`,
`prompts/skills/perception/common/`, `prompts/skills/perception/depth-evo-v4/`, and
`prompts/skills/perception/rgb-only-evo-v4/`. They render into each new RAX
workspace. See the [test guide](../tests/README.md) for the current offline
unit suite and isolated Evo simulation checks.

## Google Gemini

The launcher accepts `--gemini-provider google --gemini-key-file /absolute/private/key`.
The host reads the key; it is not copied into the agent workspace. The Google transport
uses the [documented OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai)
and the fixed model `gemini-4-neon`, with the existing bounded inline-image contract.
It refuses redirects and unsupported OpenRouter reasoning parameters. No remote image
URLs are fetched. Google does not return billed USD through this interface: the harness
retains its full cost reservation, which is an estimate, not a provider-enforced price
ceiling. Use provider-side quotas for an actual billing cap.

Semantic image inspection provides evidence for task checks, not metric geometry
or a clearance certificate. Do not infer permission to upload scenes from an
earlier single-trial approval.

## SAM 3.1 tools

SAM inference and assets live in Evo. This client only forwards jobs, validates
artifacts, and saves them in the workspace. It has no SAM or Triton dependency.
The four tools are registered for interactive calls and Python programs.

```mermaid
flowchart LR
    I[Interactive tools] --> F[RAX frontend]
    P[Python Sam helper] --> F
    F --> E[Evo job service]
    E --> G[Separate SAM GPU process]
    G --> M[Masks and source metadata]
    M --> T[RAX towel decisions]
```

```python
from api.runtime import Context
from api.sam import Sam
from api.trial import TrialContext

with Context() as ctx:
    trial = TrialContext(ctx, "trials/towel-001")
    try:
        observation = trial.value("evo_observe")
        sam = Sam(trial)
        result = sam.wait(sam.segment(observation["observation_id"], camera="base"))
        # Inspect result["frames"][0]["overlay"]["path"] and select a candidate.
        # Use separate task evidence before planning a grasp or fold.
    finally:
        trial.close()
```

The trial log saves source captures even when they were captured before the trial.
Replay verifies image and mask hashes and never opens a robot connection. Clips
are limited to 64 ordered frames over 10 seconds. Default coordinates are captured
pixels. Rectified results retain calibration and an explicit pixel-space label;
convert them back before use with captured-pixel ray tools. Detection alone cannot
establish metric geometry, grasp retention, layers, or success.

The native video profile uses different thresholds from the image profile. Empty
tracking frames are expected when the model loses evidence. Do not fill those gaps
with a claim that a grasp or towel identity remains valid.

### Text tracking during cloth motion

Choose a prompt from visible evidence. For example, use
`sam.track(capture_ids, camera="base", prompt="red towel")` for a red target.
Review the masks before using them in a task. If text does not select the intended
object, use a positive point inside it and negative points on distractors in the
first frame. Do not infer that an absent mask means the object has left the scene.

Evo video profile `sam31-native-video-1008-2026-10-22.3` uses a lower threshold to
match detections to existing tracks. Its higher new-track threshold and upstream
occlusion/removal rules stay in place. Prompt selection and task decisions remain
in RAX. The client does not tune model thresholds or fill missing masks.

| Saved-clip check | Earlier result | Current result |
|---|---:|---:|
| Original short text clip | 13 / 16 target frames | 16 / 16 target frames |
| Red towel lift, generic prompt | 36 / 48 | 46 / 48 |
| Red towel with partial occlusion, generic prompt | 19 / 48 | 19 / 48 |
| Same partial-occlusion clip, `red towel` prompt | — | 48 / 48 |
| White towel lift | 40 / 40 | 40 / 40 |
| White towel fold | 32 / 32 | 32 / 32 |

The longer clips span about nine seconds. Counts refer to the reviewed target ID;
they are not pixel accuracy or task success. A separate synthetic full-occlusion
control returned no masks during the hidden interval and resumed the target ID
afterwards. This does not establish identity through real complete occlusion.
PNG output size can require fewer frames even when a clip is below the
frame-count and duration limits.

SAM cancellation uses the separate perception-cancel lane described above, so
blocked perception cancellations cannot consume robot-stop slots and do not
acquire or revoke motion authority.

`Sam.wait(timeout_s=...)` checks its deadline after status and frame responses.
It requests cancellation and raises `TimeoutError` instead of returning a late
result. A cancellation failure is reported as the cause. The helper does not
interrupt an in-flight synchronous socket call; use a separate `Context` for
urgent cancellation. Cancelling an already completed job does not erase its
successful terminal state.

### Inspect a recorded RGB-D pickup

Use the trial directory that contains `events.jsonl` and the two recorded EVR1 wrist captures for the selected phase. Use an environment with NumPy and OpenCV.

```bash
python scripts/evo_trial_views.py trials/pickup pickup.jpg --phase after \
  --sensors trials/contact-stream/sensors.jsonl --joint-output pickup-joints.json
```

The image shows head RGB, left and right wrist RGB, and registered depth. The viewer selects the head observation referenced by the wrist annotations and checks the recorded image digests. The optional joint panel shows the arm joint readings and the gripper angle, speed and motor torque at each wrist capture. A dash marks a missing reading. Gripper torque is in N·m at the drive. It reports the time difference for each sample. These tools operate offline. A torque change can also result from gravity, acceleration or tracking error. Inspect the fingertip and the table in the paired images when assessing contact.

To capture the paired inputs, call the helper after a head observation in the same `TrialContext`. Use `"before"` before dispatch and `"after"` after measured feedback. Each wrist producer must publish complete EVR1 files by atomic replacement. (Import from `api.evo_wrist_capture` inside an agent workspace, or `sdk.evo_wrist_capture` directly from the RAX checkout.)

```python
from api.evo_wrist_capture import record_wrist_pair

head = trial.value("evo_observe")
record_wrist_pair(trial, "before", left=left_capture, right=right_capture,
                  head_observation_id=head["observation_id"])
```

### Recorded table steps

Use `api.evo_table.execute_step` in one open `TrialContext` for the pickup,
proof pull and carry. Supply the versioned table action, its compiled movement
and an observation callback. Return the placement, frame ID, acquisition and
delivery time, clock, joint positions and the measured pad position in the
same table frame. Include the camera frame IDs, joint sample, jaw encoder,
torques, and the source of each pad or cloth estimate in that observation.
Use `null` for an occluded pad. For a close step, mark whether the view shows
cloth between the pads. For a retained close, set `jaw.retain` to true.

```text
table request + before frame → Evo preview and action → measured stop + after frame
```

Relative arm moves use the measured starting encoders and Evo's joint smoother.
Each result includes the signed XYZ error where an observation of the pad exists.

`api.evo_table.TableFold(trial, station).run()` calls both pickups, the paired
carry, release and settled inspection. The station supplies its camera
observations, calibrated tools and recovery paths. The dispatcher writes
`fold.jsonl` beside the RAX tool journal. The Evo primitive CLI can replay
that file offline. A station can select `normal_slide` for insertion after
its held-out scale calibration passes. The ordinary relative-joint path is
available before calibration.

For a sensor-terminated relative move, call
`api.evo_table.move_until(trial, side, deltas_rad, observe)`. Return the
capture time, observation ID and one decision from the sensor callback.
Use `advance` while the feature is visible, `reached` at the requested
condition and `unseen` when the sensor loses the feature. The tool journals
each new sample. During motion it requests cancellation on the latter two
decisions and returns the measured stop. A geometric crossing needs a separate
cloth observation before the gripper can close.

## Earlier trial evidence

The notes below preserve earlier perception and transport trials. They do not
qualify the current motion backend.

### Earlier towel perception trials

An earlier six-frame held-out comparison and a 12-capture live observation run
(MCAP `2026-10-20T22-53Z_run-0000`, maximum three-camera capture skew
40.121 ms, no RAX motion) established that lower-edge SAM line height was more
stable than four-corner intersections, while gradient refinement did not
consistently improve over the SAM baseline (head/left/right SAM std 0.111 /
0.137 / 0.186 px across 12/12, 12/12, 9/12 accepted fits; gradient refinement
accepted 11/12, 0/12, 8/12). Keep gradient refinement as a diagnostic rather
than a promoted control primitive. Temporal optical flow is not cross-camera
triangulation.
