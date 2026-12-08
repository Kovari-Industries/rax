# Elevator robot test plan

Status: **planned** (no physical test completion or qualified limits recorded). Start on a
lab button panel and mock doorway before a reserved elevator; record exact RAX and Evo
revisions for every run. See [Elevator primitives](ELEVATOR_PRIMITIVES.md) for interfaces,
runtime contract, and software ceilings.

## Command sizes & control behavior

Use task-scale high-level primitive goals (do not treat software ceilings as operating
targets, and do not split valid goals into arbitrary tiny operator commands):

| Primitive | Main trial command | Basis for extension |
|---|---|---|
| Base translation | 0.25–0.5 m (forward, reverse, lateral) | Extend to alignment/crossing distance within configured limits. |
| Base rotation | 30–90° (both directions) | Extend to exterior/interior panel turns. |
| Carriage / arm view | Full target height & calibrated bent-elbow pose | Verify tracking, swept path, and wrist view across range. |
| Button approach & press | Clear-space approach, short observed steps near contact, measured stroke | Qualify contact on a compliant fixture before an elevator panel. |

Because the base controller stops between lidar-verified pulses, measure travel time,
pulse count, vibration, steering behavior, and tracking error; stop and review the
controller rather than bypassing freshness/deadline/stop checks if pulsing is unreliable.

## Preparation & isolated replay

- Validate a dedicated live agent profile (shipped agent profile uses mock hardware):
  actuator modes, joint limits, collision exclusions, exclusive ownership, recorder
  coverage of all cameras/clouds, and `session_root` / socket.
- Measure and record camera intrinsics, sensor/tip transforms, label-to-press offsets,
  viewing poses, carriage targets, and complete compact envelope (including attachments).
- Pre-stage Evo build, sensor drivers, detector caches, and profiles before disconnecting
  network; run stored Python tasks without cloud models.
- Assign an operator to stop controls and an observer to clearance/external measurements.
- Run isolated sensor replay before live motion. Note the current local router port
  mismatch (elevator perception loopback `7447` vs. generic sim profile `17447`) — use an
  isolated host or network namespace rather than allowing remote endpoints.

## Test stages and gates

| Stage | Procedure | Gate to proceed |
|---|---|---|
| 1. Offline startup & replay | Disconnect internet; start services; query sensors/detector/status; replay moving doors and missing evidence. | All assets load locally; missing/invalid evidence refuses cleanly. |
| 2. Stationary sensing | Disarmed: compare panel pose, doorway width, floor height, and button positions against independent measurements. | Correct labels/directions; zero false-open; lidar walls constrain heading. |
| 3. Tracking & stops | Check stationary holds, free-space arm/carriage moves, independent tip error, cancel, and disarm. | Acceptable tracking, no drift, physical stop verified by feedback and observer. |
| 4. Base alignment | Compact posture: test translation/rotation goals and `align_base_*`. | Independent pose/yaw within tolerance; lost lidar stops without wheel-yaw fallback. |
| 5. Wrist views & arm selection | Test `prepare_button_view`, `search_button`, `select_press_arm` across both/one/neither feasible arms. | Correct label/press point; approach/press/retract previews pass or refuse cleanly. |
| 6. Fixture button press | Compliant fixture with force gauge: align, approach, single press, retract; test pre-contact and near-contact interruption. | Loads/targeting within limits; normal retraction; no stow/carriage/base move while contact unresolved; no auto-repeat. |
| 7. Mock doorway | Test `wait_for_door_open`, alignment, entry, exit, and controlled closure during traversal (never close a real elevator door on the robot). | Starts only on stable open; closure/obstruction/lost evidence stops; full-envelope clearance verified. |
| 8. Reserved elevator | Exterior panel first, entry/exit with facility door-hold, then interior turn/view/press. | Repeatable contact-free completion; operator confirms activation and floor arrival. |

## Fault tests and recovery

Inject each fault in replay first, then during bounded clear-space motion after Stage 3:

| Fault | Required response |
|---|---|
| Stale/missing cloud, bad frame, lost lidar reference | Refuse next pulse or stop; never switch to wheel-only arrival. |
| Missing/delayed/unavailable detector | Refuse targeting; must not block cancel or hold. |
| RAX disconnect, lost lease, or expired drive deadline | Evo stops independently; no stale pulse refresh or auto-resume. |
| Recorder loss or disarm | Withdraw authority and verify physical stop. |
| Cancel while dispatch pending | Reconcile late acceptance, stop, and halt progression. |
| Door closes or obstacle enters path | Stop and fail; never report success while straddling. |
| Unconfirmed stop or interrupted press | Halt progression; inspect clearance and retract explicitly before stow/carriage/base motion; no auto-repeat. |

## Commissioning acceptance & evidence

| Gate item | Requirement |
|---|---:|
| Consecutive passes per tested condition (both directions/arms, entry & exit) | 5 |
| Wrong-button selections / false-open decisions / unverified stops / auto-repeats | 0 |

Retain per attempt: robot/site/revisions/config/calibration/limits, MCAP + detector images
+ scene/action IDs + residuals + stop receipts, independent measurements + clearance +
contact loads, and separate pass/fail/not-run records (note software reports
`stroke_complete_unconfirmed` even when an operator confirms activation).
