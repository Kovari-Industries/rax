# Elevator robot test plan

**Status: planned** (not physically qualified; requires a station with configured lidar `scene` and fresh point clouds). See the [Evo v4 optional scene interface](../EVO_V4.md#optional-scene-and-mapping-tools) for runtime capabilities. Record deployed RAX/Evo revisions, calibration IDs, and acceptance limits for every run.

## Preparation

- Validate a dedicated live agent profile (real actuators, measured camera/lidar/tip transforms, complete compact `travel_joints` envelope, local detector models staged offline).
- Keep replay isolated from the robot. Note router port mismatch: elevator perception client uses loopback port `7447`, while the generic agent simulation profile uses `17447`.
- Use task-scale goals (base translation 0.25–0.5 m, rotation 30–90°, full carriage/arm viewing poses, clear-space approach then observed contact steps) within calibrated speeds/accelerations. Base pulses stop between lidar updates — measure total time, pulse count, and steering oscillation without bypassing freshness/stop checks.

### Software ceilings

Use stricter calibrated values at the fixture. Configure local lidar scene data and button detection on Evo. A label detection alone cannot confirm button activation.

| Software ceiling (not operating targets — supply stricter calibrated values) | Limit |
|---|---:|
| Cloud age / source skew / cloud-joint association | 0.5 s / 0.05 s / 0.02 s |
| Floor sampling interval / height tolerance | 0.025–0.1 m / 0.03 m |
| Per-action translation / rotation / base timeout | 2 m / π rad / 90 s |
| Linear / angular speed | 0.15 m/s / 0.15 rad/s |
| Press depth beyond measured surface / dwell | 0.03 m / 2 s |

## Qualification stages

| Stage | Procedure | Gate |
|---|---|---|
| 1. Offline replay | Disconnect internet; start services; replay changing doors & missing sensor inputs. | Assets load locally; missing/invalid evidence refuses motion. |
| 2. Stationary sensing | While disarmed, compare panel pose, doorway width, floor height, and button detections against physical measurements across open/closed/obstructed doors. | Correct labels/frames; zero false-open; wall geometry constrains heading. |
| 3. Tracking & stops | Free-space carriage/arm/base moves; test cancel and disarm mid-motion. | Independent tip/base measurements match; physical stop verified. |
| 4. Base alignment | Compact posture; test translations, rotations, and `align_base_*`. | Independent pose/yaw within tolerance; lost lidar stops without wheel-yaw fallback. |
| 5. Wrist views & arm selection | Test `prepare_button_view`, `search_button`, `select_press_arm` across both arms, sides, and heights. | Correct label/press point; previews pass or cleanly request reposition. |
| 6. Fixture button press | Compliant force-instrumented fixture; test align, approach, single press, retract, and mid-approach interruption. | Contact loads within limit; retracts along panel normal; zero automatic repeat; no stow/carriage/base motion before explicit retract. |
| 7. Mock doorway | Test `wait_for_door_open`, alignment, entry/exit, and injected closure/obstruction. | Moves only on stable open evidence; stops on closure/obstruction; full envelope clears sill. |
| 8. Reserved elevator | Exterior panel first, held-open entry/exit, then interior panel; combine only passed stages. | Repeatable contact-free completion (operator confirms activation/floor). |

## Fault tests (inject in replay first, then clear-space motion)

Verify safe refusal/stop on: (1) stale/missing cloud, bad frame, or lost lidar reference; (2) missing/delayed detector (never blocks cancel/hold); (3) RAX disconnect/lease loss (no resume on reconnect); (4) expired drive deadline; (5) recorder loss or disarm; (6) cancel during pending dispatch; (7) door closing or obstacle entering path; (8) unconfirmed stop or interrupted press (blocks progression until checked recovery).

## Commissioning acceptance

5 consecutive passes per tested condition (both directions/arms, entry & exit), 0 wrong-button selections, 0 false-open decisions, 0 unverified stops accepted, 0 automatic retries on uncertain press (`allow_repeat=False`). Retain MCAPs, detector images, action/stop receipts, independent measurements, and operator activation notes (`stroke_complete_unconfirmed` never proves activation).
