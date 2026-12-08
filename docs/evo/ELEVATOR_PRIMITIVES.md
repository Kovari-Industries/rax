# Elevator primitives

Opt-in local lidar base alignment, button pressing, and doorway traversal (`evo_agent_backend.elevator`). Requires a station advertising `evo_capabilities.scene.configured: true` with fresh `PointCloud2` clouds and local button-detector models (`kb prepare models` in Evo). Not qualified for physical elevator operation.

## Python API (`api.base`, `api.elevator`)

Workspace sessions import `Base` from `api.base` and `Elevator`, `ElevatorSettings`, `ArmProfile` from `api.elevator` (metres/radians; `PrimitiveResult` retains evidence; refusals or unverified stops raise and halt progression; an interrupted inward approach blocks stow/carriage moves until explicit retraction). Doorway methods work without `button_detection`.

- **`Base` (`sdk/base.py`):** `rotate_base`, `translate_base`, `align_base_angle`, `align_base_distance`, `align_base_lateral`.
- **`Elevator` (`tasks/elevator/elevator.py`):** `orient_base_to_panel`, `prepare_button_view`, `search_button`, `observe_button`, `select_press_arm`, `prepare_press_arm`, `align_carriage_height`, `align_arm_to_button`, `approach_button`, `press_button(..., allow_repeat=False)` (no automatic repeat after uncertain press), `retract_arm`, `verify_button_activation` (reports `unknown` with label-only detector), `press_elevator_button`, `observe_doorway`, `wait_for_door_open`, `align_to_doorway`, `navigate_into_elevator`, `navigate_out_of_elevator`.

## Runtime contract & configuration

- **MCP tools (`rax/robots/evo_v4/elevator_tools.json`):** `rax_scene`, `rax_base_preview`, `rax_move_base` (pure rotation OR pure translation, short deadline-bounded `evo_drive` pulses verified after each stop against newer lidar evidence and full `travel_joints`), `rax_detect_buttons` (RGB + lidar panel depth support; not wrist RGB-D), `rax_camera_ray`.
- **Lidar heading & swept envelope:** Wall-normal registration constrains both planar translation directions (refuses parallel walls alone; never falls back to wheel yaw; lost reference requires restart). Doorway tracking requires multi-height jamb support and stable repeated open captures; missing evidence never authorizes motion.
- **Offline operation:** Local Zenoh router only (no multicast/gossip or remote endpoints; no cloud/LLM dependency). Configure `evo_agent_backend.elevator.{scene,button_service}` in Evo (RAX needs only `control_socket` / `socket_timeout_s`).

| Software ceiling (not operating targets — supply stricter calibrated values) | Limit |
|---|---:|
| Cloud age / source skew / cloud-joint association | 0.5 s / 0.05 s / 0.02 s |
| Floor sampling interval / height tolerance | 0.025–0.1 m / 0.03 m |
| Per-action translation / rotation / base timeout | 2 m / π rad / 90 s |
| Linear / angular speed | 0.15 m/s / 0.15 rad/s |
| Press depth beyond measured surface / dwell | 0.03 m / 2 s |

## Verification

- Offline unit tests: `python3 -m pytest -q tests/unit/test_elevator.py tests/unit/test_elevator_runtime.py`
- Evo Rust checks (in Evo checkout): `KB_EXECUTION=local ./kb test packages/evo_agent_backend packages/evo_orchestrator`
- Physical commissioning stages & fault gates: [Elevator robot test plan](ELEVATOR_ROBOT_TEST_PLAN.md)
