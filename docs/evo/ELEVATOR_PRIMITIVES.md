# Elevator primitives

Opt-in local elevator primitives compose measured base alignment, wrist button viewing,
arm selection, carriage alignment, bounded pressing, and lidar-monitored doorway crossing
over Evo's existing exclusive agent backend. Evo's Rust library provides point-cloud
geometry, lidar heading, local button detection, and pulse planning; RAX provides the
Python wrappers (`sdk/base.py`, `tasks/elevator/elevator.py`) and tool schemas
(`rax/robots/evo_v3/elevator_tools.json`). All inference runs locally with zero internet
or cloud LLM calls.

Status: **not yet qualified for physical elevator operation** (see
[robot test plan](ELEVATOR_ROBOT_TEST_PLAN.md)).

```mermaid
flowchart LR
    P[Local Python task] --> A[RAX trusted adapter]
    A -->|Private Unix socket| E[Evo backend]
    E --> R[Evo Rust geometry, lidar & base planner]
    R --> D[Local button detector]
    E --> C[Robot controllers]
```

## Interfaces & schemas

- **Python wrappers:** `Base` in `sdk/base.py` (workspace `api.base`) and `Elevator`,
  `ElevatorSettings`, `ArmProfile` in `tasks/elevator/elevator.py` (inspect docstrings and
  dataclass fields directly for signatures and defaults). Distances are in metres and
  angles in radians.
- **MCP tools:** `rax_scene`, `rax_base_preview`, `rax_move_base`, `rax_detect_buttons`,
  and `rax_camera_ray` (exact schemas in `rax/robots/evo_v3/elevator_tools.json`).
- **Key behavioral invariants (enforced in code):**
  - Doorway methods work without `button_detection`; button detection is required lazily.
  - Any refusal, cancellation, or unverified physical stop raises and halts progression.
  - After an interrupted inward approach/press, stowing or carriage motion is refused
    until explicit `retract_arm(side)` succeeds along the verified panel normal.
  - The current label-only detector does not read button indicator lights: successful
    strokes return `stroke_complete_unconfirmed` / `verify_button_activation -> "unknown"`,
    and `press_button` refuses automatic repeats unless `allow_repeat=True` is passed.

## Runtime contract

- **Pulsed lidar base control (`rax_move_base`):** Separates rotation from translation,
  checks full `travel_joints` posture before every pulse, dispatches short `evo_drive`
  pulses carrying an absolute `valid_until_us` deadline (Evo stops expired commands
  independently), and waits for measured stop + newer lidar evidence before the next
  pulse. Results report `crossing_state` (`before`, `straddling`, `after`) for the full
  compact robot envelope.
- **Lidar heading & doorway tracking:** Fits local wall planes constraining both planar
  axes (parallel walls alone are refused; wheel yaw is never substituted on a rejected
  fit; loss of reference requires restart). Doorway opening requires multi-height jamb
  support, beyond-aperture returns, valid width, and stable repeated captures; shrinking
  aperture reports `closing` and missing evidence never authorizes motion.
- **Button targeting:** `press_offsets` maps label-box center to the physical press point
  (in box widths/heights) and requires **both** panel-plane intersection and local lidar
  point-cloud support (no RGB-only depth fallback; wrist RGB-D is not wired into
  `elevator.scene`). Swept-envelope checks are not a general arm-to-scene collision model.

## Configuration (in Evo `evo_agent_backend.elevator`)

Omit `elevator` (or set `null`) to keep these services disabled. RAX adds no extra backend
options beyond `control_socket` / `socket_timeout_s`. Build Evo and prepare local model
caches before leaving network coverage (`KB_EXECUTION=local ./kb build packages/evo_orchestrator`,
`kb prepare models`). The perception client binds strictly to the local robot router
(multicast/gossip disabled; remote Zenoh overrides fail startup). Current lidar topic is
`/unilidar/cloud` and detector service is `/button_recognition/detect`.

Hard software ceilings (supply stricter site-qualified values in Evo config):
- Cloud age ≤ `0.5 s`, source skew ≤ `0.05 s`, cloud/joint match ≤ `0.02 s`
- Floor grid `0.025–0.1 m`, floor height tolerance ≤ `0.03 m`
- Per-action move ≤ `2 m` / `π rad`, speed ≤ `0.15 m/s` / `0.15 rad/s`, timeout ≤ `90 s`
- Press depth beyond surface ≤ `0.03 m`, dwell ≤ `2 s`

## Verification

- **RAX offline unit tests:** `python3 -m pytest -q tests/unit/test_elevator.py tests/unit/test_elevator_runtime.py`
  (exercises real frontend, schema validation, Unix sockets, stale/uncalibrated refusals,
  cancellations, late door closure, and unconfirmed activation).
- **Evo Rust tests:** `KB_EXECUTION=local ./kb test packages/evo_agent_backend packages/evo_orchestrator`.
- Physical calibration, sensor-fed replay with moving doors, and supervised trials remain
  planned under [Elevator robot test plan](ELEVATOR_ROBOT_TEST_PLAN.md).
