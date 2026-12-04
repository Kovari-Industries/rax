# Evo v3 backend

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

The adapter exposes discovery, RGB / RGB-D observation and history, FK, IK,
preview, calibrated camera rays, depth back-projection (`evo_pixel_to_position`),
arm motion, grippers, carriage, neck, bounded base velocity, action status,
cancellation, and hold. Optional calibrated scene control adds measured base moves,
button detections, and local doorway traversal. See [elevator primitives](docs/evo/ELEVATOR_PRIMITIVES.md)
for the API, configuration, and qualification limits. RAX task schemas are in `services/evo_v3/elevator_tools.json`.
`services/evo_v3/tools.json` mirrors Evo's generic
`evo_agent_backend/contract/tools.json` schema (RAX extensions such as
`evo_pixel_to_position` and `evo_normal_slide` require a matching Evo backend
build). The old towel socket and EVJ1 transport are removed; there is no
fallback.

Use SI units and named joints. Gripper positions are radians (`position_rad`).
Carriage position is metres (`position_m`). Cartesian targets name `base_link` or
`carriage_link`. Quaternion order is `[x, y, z, w]`. Force control, arm-to-scene
collision checks, and general navigation are unavailable. Optional point-cloud
base control is reported under `scene` in capabilities. Missing camera calibration
leaves metric image geometry unavailable.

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
the session to that instance during the ownership handshake. Disarming any session
attached to it revokes permission for the entire run. Later sessions see that decision.
An Evo backend restart creates a new permission file. A heartbeat timeout still ends
the client lease and triggers a measured stop. Before starting another trial, review
the stop and acquire a fresh lease. Install the matching Evo backend and RAX controls
together. Agent tools cannot grant motion permission.

For first use on a robot, follow the host, camera, and measured stop checks in
the [Evo v3 adaptation guide](docs/REAL_ROBOT_ADAPTATION.md).

Run these commands from the RAX repository on the Evo host. Set
`RAX_ARTIFACT_ROOT` to the same directory used to create the session.

```bash
scripts/rax-operator status
scripts/rax-operator arm     # With the workspace clear and an operator at the stop, type ARM.
scripts/rax-operator disarm
```

Operator `backend_options` are `control_socket` and `socket_timeout_s`.
Optional elevator services are configured in Evo under `evo_agent_backend.elevator`. The default
socket is `~/.local/evo/agent/agent.sock`. Configure the exact runtime socket when
using an isolated simulation. Unknown options are refused. The launcher hides the
Evo socket, runtime files, Evo workspace, and session operator directory from the
agent sandbox.

For an idle, powered robot, call `Evo(ctx).initialize_hold()` to hold the measured joint positions. Use this at the start of a policy. It returns after Evo verifies the physical stop.

For side-view pickup trials, fit each fingertip at a measured jaw opening with
`api.towel_pad_projection.fit_at_opening`. Supply the arm encoders, jaw encoder,
palm transform, and observed 3D pad positions for each raised view. The fit gives
each distinct arm pose one vote and reports the largest error on each axis when
each pose is held out. Use `project` with fresh encoders to predict pad positions
at that opening. Use camera evidence at the hem and during a proof lift to assess
cloth retention.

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

Evo runs the same robot-model checks on dispatch; pass `preview=True` to
`Evo(ctx).execute(...)` (or call `evo_preview` directly) when you want to
inspect the planned trajectory beforehand.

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
python -m pytest -q local_tests/integration/test_evo_agent_runtime.py
```

The test refuses to arm a runtime unless Evo reports simulated actuator modes.
The complete-path checks passed on ARM64 Linux with all actuator groups, a Python
program, cancellation, disarm, lease loss, recorder loss, restart, and shutdown.
See `local_tests/README.md` for the optional failure and restart checks.
Simulation establishes software behavior. Physical stopping and task qualification
remain separate work.

## Cloth routines

Use `Evo.move_body(waypoints=[...])` for a continuous joint-space trajectory.
Supply 1 to 32 waypoints. Each has a nonempty `targets` map and a segment
duration `duration_s` from 0.1 to 29.9 s. Omitted joints hold their previous
target. C² blending keeps position, velocity, and acceleration continuous.
A joint that continues in the same direction passes through an interior
waypoint without a stop. Preview and dispatch check the generated samples.

Chain approach, pull, carry, or park segments when the path has clearance and
the next segment needs no new grasp or observation. For small moves, start
with segments of 0.5 s or more. Increase the duration to meet joint rate limits.
Run the full fold cycle in one Python process. Keep the same context for
motion, stop receipts, and observations at grasp and release.

With a qualified ridge-calibrated force estimate, use one `contact_stop`
approach for touchdown. Check for `reason="contact_detected"` and
`physical_stop_verified=true`. Then use one `evo_normal_slide` action along
the calibrated surface. Set the fixture, travel, and force limits for that
setup. [Force estimation and contact controls](docs/TWO_MODEL_ACTIVE_CONTROL.md)

Grip targets persist during normal actions
while operator arming, measured feedback, recording, and the client lease remain
valid. A retained command is not evidence that cloth is held.

In a towel campaign, the fourth consecutive verified, non-fault force/sensor
stop starts a pause. A successful action clears the count. A verified thermal
or non-fault pause can admit a return to the configured `rest_targets` or a
non-retained jaw release. Hardware faults, unverified stops, and loss of CAN,
feedback, or recording block both commands. [Campaign stop and resume](tasks/evo-v3/towel-pixel/CAMPAIGN.md#stop-and-resume)

The [composable primitive guide](CLOTH_PRIMITIVES.md) describes model-assisted
inspection, small interactions, and trial record/replay. These live entirely in
RAX. The geometric planner is optional; learned policies can use the same motion
interface without it.

The [cloth handling instructions](agent_skills/control/evo-v3/cloth-handling/SKILL.md)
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

Reusable skills live in `agent_skills/control/evo-v3/`,
`agent_skills/perception/common/`, `agent_skills/perception/depth-evo-v3/`, and
`agent_skills/perception/rgb-only-evo-v3/`. They render into each new RAX
workspace. See the [test guide](local_tests/README.md) for the current offline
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
from api.cloth_trial import TrialContext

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

### Inspect a recorded pickup

Use the trial directory that contains `events.jsonl` and the two recorded EVR1 wrist captures for the selected phase. Use an environment with NumPy and OpenCV.

```bash
python scripts/evo_trial_views.py trials/pickup pickup.jpg --phase after \
  --sensors trials/contact-stream/sensors.jsonl --joint-output pickup-joints.json
python scripts/evo_trial_joints.py trials/contact-stream/sensors.jsonl
```

The image shows head RGB, left and right wrist RGB, and registered depth. The viewer selects the head observation referenced by the wrist annotations and checks the recorded image digests. The optional joint panel shows the arm joint readings and the gripper angle, speed and motor torque at each wrist capture. A dash marks a missing reading. Gripper torque is in N·m at the drive. It reports the time difference for each sample. The second command prints the most recent recorded joint sample. These tools operate offline. A torque change can also result from gravity, acceleration or tracking error. Inspect the fingertip and the table in the paired images when assessing contact.

To capture the paired inputs, call the helper after a head observation in the same `TrialContext`. Use `"before"` before dispatch and `"after"` after measured feedback. Each wrist producer must publish complete EVR1 files by atomic replacement. (Import from `api.evo_wrist_capture` inside an agent workspace, or `auto_research_agent.api.evo_wrist_capture` directly from the RAX checkout.)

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

### Preserved operator trials

[Earlier arm-step and J4 hold trials](docs/evo_trials_2026_10_20.md) retain the
recordings, measured errors, and first observed failures from the target branch.
The October 2026 J4 hold-sag measurements predate the shared arm gain and friction
system identification and calibration updates on Evo `v3` (PRs #1301 and #1437).
Compare the measured end pose with the target after each move.
Their diagnostic code is in `operator_trials/`. The exclusive backend replaces
those agent-facing sockets and tools. It does not expose hardware parameter
changes or hold-correction pulses to the agent. The recorded physical tracking
problems remain unqualified by the mock-controller tests.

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

### Read actuator dynamics offline or through the client

`services.evo_v3.dynamics.query_dynamics(ctx, side)` reads the native dynamics tool
when the runtime advertises it. On older runtimes, it reads encoders and queries
palm FK. The fallback supplies a Jacobian and impedance. Gravity torque requires
an independent model or a native dynamics reading.

```mermaid
flowchart LR
    A[Joint feedback and actuator config] --> B[Arm Jacobian and joint gains]
    B --> C[Cartesian stiffness and damping]
    A --> D[Measured torque minus gravity and friction]
    B --> E[Estimated wrench]
    D --> E
    E --> F[Contact fit and event time]
    G[Jaw angle and effort] --> H[Jaw fit]
    C --> I[Action digest]
    F --> I
    H --> I
```

The numerical API is in `auto_research_agent/api/dynamics_impedance.py`.
Use `ActuatorImpedanceConfig.from_damiao_config` for recorded settings.
`jetson105_default(side)` supplies the shared Evo gains and the unloaded
Jetson-105 friction calibration. POS_FORCE stiffness and damping are model
inputs. The firmware gains are unknown.

| Result | Units or convention |
|---|---|
| `K_trans`, `D_trans` | N/m and N·s/m along the base axes |
| `K_x`, `D_x` | Linear then angular axes in `base_link` |
| `principal[name]["axes"]` | Eigenvectors in columns, largest eigenvalue first |
| `sag_mm` | Predicted linear deflection from uncompensated MIT gravity load |
| `wrench_base` | Fx, Fy, Fz in N, then Tx, Ty, Tz in N·m |
| `peak_event_stamp_s` | Original sample time of peak estimated force magnitude |

For an action digest, supply time-ordered samples with `stamp_s`,
`jacobian_6x7`, and either `wrench_base` or `tau_meas` and `tau_gravity`.
Add joint `velocities` for friction correction. Add `pos_m` and `vel_m_s`
for the contact fit. Start with an unloaded sample. Supply `reference_pos_m`
to compare measured displacement with predicted sag at the peak event.
Slip and jaw classifications use changes in measured effort. Validate these
indicators for the material and actuator before using them for decisions.

To inspect a closed recording, run
`.venv/bin/python scripts/evo_dynamics_audit.py path/to/segment.mcap`.
Missing channels have a zero topic count. Unavailable estimates have a null value.
The static tracking error can include friction, payload, contact, and gravity.
