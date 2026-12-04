# Physical Evo v3 towel campaign

Fold a flat rectangular towel once. Bring the two near corners to the corresponding far corners, release the towel and withdraw both hands. The camera images, encoder readings and Evo recording from each placement are the evidence. A candidate remains a draft until it passes the independent runs.

## Session design

Appendix C.1 charges every practice start and rehearsal to one ledger. A coding agent writes and revises programs in its workspace. C.2 runs a frozen program alone on a new rehearsal scene and then on unseen evaluation scenes. The physical Evo campaign uses one robot, one motion owner and operator-staged evaluation placements. It keeps code and practice notes between work blocks. The paper shares a $10 Gemini budget between exploration and evaluation. The Sol allocation below is a usage proxy for a signed-in Codex account. [RAX paper, Appendix C, p. 38](https://arxiv.org/pdf/2610.22496#page=38)

| Item | Station setting |
|---|---:|
| Practice starts, including rehearsals | 20 maximum |
| Held-out placements | 5 |
| Passing score | At least 4 of 5 |
| Active time per placement | 30 min |
| Active time per autonomous reset | 10 min |
| Default active time per work block | 4 h |
| Sol image inspections across the campaign | 64 maximum |
| Weighted token allowance | 1,650,000 |
| Reserved for evaluation | 10 inspections and 250,000 weighted tokens |

Each reported input token counts once. Each output token counts five times. The host reserves 25,000 weighted tokens before a call and reconciles the reservation against the CLI usage report. An interrupted call with unknown usage retains its reservation. The host stops admitting new calls at the allowance. A single completed call can exceed its reservation. This meter covers the image inspector. The coding agent has a separate session clock.

| Role | Model | Reasoning effort | Service tier |
|---|---|---|---|
| Lead coding agent (default) | `gpt-6.2-sol` | `xhigh` | `ultrafast` |
| Lead coding agent with `--agent-model gpt-6.2-astra` | `gpt-6.2-astra` | `xhigh` | `fast` |
| Asynchronous recorded-image review | `gpt-6.2-sol` | `low` | `ultrafast` |

The operator prepares a fixed order of distinct offsets from a marked, reachable towel center. Check reach from the actual placement. Practice and rehearsal check the start and run a guarded reset after the fold. Operator staging waits for confirmation before the trial timer starts. The ledger persists across service restarts. A rehearsal consumes a practice placement. A successful rehearsal pins the candidate. The first evaluation start closes practice.

```mermaid
flowchart LR
  A[Guarded practice reset] --> B[Observe and act]
  B --> C[Review first divergence]
  C --> D[Change one decision]
  D --> A
  C --> E[Freeze controller and calibration]
  E --> F[Guarded reset and frozen rehearsal]
  F -->|Pass| G[Operator stages each held-out placement]
  F -->|Revise| D
  B -->|Fault, heat or repeated sensor stops| H[Verify stop and check conditions for resuming]
  H -->|Thermal or non-fault pause with live telemetry| P[Release jaw or return arm to configured REST]
  P -->|Check action receipt| H
  H -->|All resume checks pass| B
  H -->|A resume check fails| H
```

## Physical setup

1. Start the physical exclusive Evo profile for this robot. Match the RAX session root to Evo's trusted session root. Check that the native profile and loaded robot model use the actual station arm/gripper hardware. The local profile supports `mode: sim` for `neck`, `carriage`, and `drivetrain` alongside relaxed joint tracking tolerances. For any simulated subsystem, `TowelGuard` blocks its targets in previews and motion commands. Use the fixed head camera and both wrist cameras. Use the station's supported-arm startup and emergency-stop procedure. [Evo startup](../../../docs/EVO_V3.md)
2. Start the head stream and the two station wrist RGB-D producers. Each external wrist producer must publish a complete atomic EVR1 file. The camera map specifies `left` and `right`, each with a `serial` and a `target` file. Keep a synchronized joint-state log for contact comparison. Inspect the current jaw range, table contact samples and wrist-to-palm calibration before using metric contact motions. [Calibration and policy fitting](README.md)
3. Create the operator station file outside the agent workspace. Use the station's actual trip and resume limits. The generator accepts a shared pair and the JSON supports a separate pair for each motor. Monitor both MOS and rotor temperature. On Jetson-105 the earlier shoulder monitor uses 60 °C. The December configuration uses that conservative trip for every arm and gripper and selects 55 °C as the resume threshold.
4. Start the passive temperature reader and prepare a session. Set these shell variables to station paths before running the commands. Use the same artifact root for configuration, execution and inspection.

```sh
export RAX_ARTIFACT_ROOT="$HOME/.local/share/rax"
python3 scripts/towel_campaign_station.py prepare "$station" "$campaign_id" "$temperatures" \
  --wrist-map "$camera_map" --sensors-file "$joint_log" --trip "$trip_c" --resume "$resume_c" \
  --x-mm 50 --y-mm 60 --yaw-deg 20
python3 scripts/towel_joint_temperatures.py "$temperatures" --interface canarms
```

The three envelope flags set positive integer limits on either side of the marked center. The example shows the defaults. The generator reserves the center and one pose in each XY quadrant for evaluation, with both signs of yaw. It distributes the practice poses across the remaining grid positions and angles. Use the same `--seed` and limits to reproduce the split and order. To supply operator-qualified placements in a fixed order, use `--placements-file "$placements"`. Its JSON object must contain a `practice` array of 20 IDs and an `evaluation` array of 5 IDs, all distinct across both arrays.

The optional `--sensors-file` takes the absolute path to the synchronized joint JSONL file. The launcher gives the agent read access to its parent directory. Leave the temperature reader running. In a second terminal, create the operator configuration and start the agent. To select Astra as the lead, add `--agent-model gpt-6.2-astra` to the configuration command. The frontend reads each configured joint, its drive status and its measurement time before it admits motion. The temperature reader requires access to the station CAN socket.

```sh
config=$(python3 scripts/configure_session.py --cli codex --task fold_towel \
  --towel-station "$station" --towel-profile "$robot_active_yaml" --control-socket "$native_socket")
bash scripts/start_session.sh --config "$config" --non-interactive
```

## Practice and autoresearch

The lead agent uses `robot-interface` and `whole-body-control` for native preview, motion and measured stops. `object-localization` supplies the camera geometry. `grasping` and `cloth-handling` supply pickup, support and release checks. `manual-robot-control`, `autonomous-control` and `continual-learning` guide the transition from one measured step to a reusable program. The campaign installs an executable `fold-towel-in-half` skill. [Fold skill](../../../prompts/skills/control/evo-v3/fold-towel-in-half/SKILL.md)

Start with a staged placement. Localize the four corners, two working pads and support plane. Test each grasp by checking that the same material moves during a lift and a short pull. Observe retention through transfer. Use measured support and alignment before opening either jaw. Withdraw and inspect the released towel from fresh views.

A task tolerance can guide another action. After a refused geometric preview, the metric runner can preview smaller relative steps from the measured pose. Brief occlusion triggers a fresh exposure. A detected slip can trigger a supported release and a new pickup. Every issued command still needs native acceptance and a measured stop. When local retries are exhausted, the practice block records the fold and starts a guarded reset. Record the first divergence, the camera evidence, the proposed change and the result in the session notes. Change one decision at a time. Fit or replay recorded evidence before running that revision on a new placement. File a new skill-library revision when the observed behavior warrants it.

### Cycle execution and review

Run a full fold and reset in one Python process with one session context.
Group cleared approach, pull, carry, or park segments between observation and
grip checks. Send `evo_move_body` with `waypoints: [{targets, duration_s}, ...]`.
Use 1–32 waypoints. C² blending keeps joints moving through interior waypoints
when they continue in the same direction. For small segments, use 0.5 s or
more where joint rate limits permit. On a qualified ridge-calibrated setup,
use one `contact_stop` touchdown. Verify contact and the measured stop before
one bounded `evo_normal_slide` along the support.

```text
observe → grasp → fold and place → release and withdraw → score → reset → verify next start
                                                                  ↓
                                                     persist cycle outcome
                                                                  ↓
                                                    sample for offline review
```

| Phase | Default and evidence | Deadline (s) | Fallback |
|---|---|---:|---|
| Observe | Measure the support, hands, and towel corners | 45 | Reset if a new view cannot establish a start |
| Grasp | Approach each observed corner and verify cloth lift and pull | 360 | Support the cloth and reacquire after a measured miss |
| Fold and place | Move retained corners to reflected targets and measure the gap | 240 | Reset after a slip or exhausted correction |
| Release and withdraw | Open on support, lift each hand, measure any hem rise | 120 | Score the observed failure or uncertainty, then reset |
| Score | Check the registered footprint, open hands and settled cloth | 30 | Record failed or unknown and go to reset |
| Reset | Unfold, spread or translate from the measured pose | 600 | End the attempt if a repeated intervention fails |
| Verify next start | Confirm flat reachable cloth and clear hands in distinct exposures | 45 within reset time | End the attempt if the placement stays uncertain |

Each phase permits one extra observation for ambiguity and one physical retry after an observed failure. The first entry starts its deadline. Re-entry keeps the counters and deadline. Multiple trajectory steps can complete a measured movement. A preview or proposed step supplies no success evidence.

The campaign records the attempt before staging. Each cycle has separate fold and reset outcomes. A background process reviews at most one closed cycle per ten development starts. Interrupted starts count. The first slot prioritizes a predicted effect that disagrees with observation. Every second slot is reserved for a randomly selected apparent success. The worker asks one question using one view or two exposures of one camera. Its 20-second deadline includes image preparation and CLI startup. The worker pins the CLI model catalog and disables request and stream retries. The review log records the requested tier. It records the provider tier only when a completion event supplies it. A permanent claim prevents a second call after a crash. Each selected slot reserves one call. Errors, timeouts and completed unknown verdicts end the review. Read the result when developing a future revision.

Use `python scripts/towel_campaign_station.py report STATION.json` for fold and reset counts, confirmed autonomous cycles per wall-clock hour, review durations, and requested and provider-reported tiers. A null provider tier means the CLI supplied no confirmation. The rate uses the interval from the first attempted cycle to the most recent finish or active cycle.

## Stop and resume

The host monitor runs during motion, image inspection and agent deliberation. A missing or stale temperature, a drive fault, a heat trip, or loss of feedback or recording starts a pause during a trial or reset. An unverified stop or an unknown action failure also starts a pause.

For a tracking timeout with a verified stop on healthy hardware, the host measures joint travel. Travel of at least 0.005 rad clears the stall count and permits recovery from the measured pose. Evo clears retained grips on timeout. Check each held edge in fresh views and re-assert each confirmed grip before continuing. Support and reacquire slipped fabric. Four consecutive timeouts below the travel threshold start a pause.

On healthy hardware, a failed force action with a verified stop can leave the
campaign open. Known reasons include stale or missing motor effort, unavailable
arm feedback for force control, and a missing, uncertain, or out-of-range force
sample. The host records the reason and cleared grips in `soft_action_stop`.
The fourth consecutive stop starts a pause. A successful action clears both
the sensor-stop and tracking-timeout counts.

The host requests a hold if it cannot verify the stop. During a thermal or
non-fault pause, the active trial or reset can release a jaw or return an arm
to REST once the host verifies the stop. Both commands require configured
`rest_targets`, fresh CAN and robot feedback, recording, and arming. For jaw
release, send the measured open angle with `evo_gripper` or with
`evo_set_grip(retain=False)`. The angle controls jaw motion. For REST, send
`evo_move_joints` or a continuous `evo_move_body` path with arm joints only.
The last target for each of the seven joints on every selected arm must match
REST within 0.001 rad. Omit `contact_stop`. The monitor lets the authorized
action finish while the motors cool. A fault, an unverified stop, or loss
of CAN, feedback, recording, or the backend connection revokes this permission.

The host clears the pause when every motor is below its resume limit and the
armed, idle robot has fresh feedback, recording, and no fault. Get a new
three-camera observation before resuming normal motion. The launcher credits
the pause against the placement and work-block clocks.

## Rehearsal, evaluation and scoring

Fit the reviewed policy revision with the station manifest. The station training manifest in this repository covers partial one-arm work. A full independent run requires the measured metric calibration and contact samples for both arms. Supply a JSON object in `$fold_inputs` with four absolute paths named `bundle`, `left`, `right` and `sensors`. The last three point to the live wrist files and synchronized joint log. Apply reviewed practice changes to the operator checkout before freezing.

Start a fresh session configuration for each independent placement. The host saves the exact bundle and Python sources under `campaigns/<id>/bundles/<sha256>/`, verifies the hashes and runs the entry point directly. The coding agent does not participate. The operator stages each evaluation placement before the trial. Keep each trial journal, recording path and outcome in the ledger.

For practice and rehearsal, use `--reset-mode auto` (default) or `--reset-mode operator` on the fold runner. In auto mode the runner first reads the start placement. When the start is ready, the runner records the measured placement with its assigned ID. If the start needs recovery, the runner skips the fold. After it records the fold outcome, `api.towel_reset` opens one guarded reset and records its outcome. A failed reset ends the block. The operator stages the first placement for every held-out evaluation.

```sh
bash scripts/start_session.sh --config "$rehearsal_config" --fold-trial rehearsal --fold-inputs "$fold_inputs"
bash scripts/start_session.sh --config "$evaluation_config" --fold-trial evaluation --fold-inputs "$fold_inputs"
```

| Success measurement | Required evidence |
|---|---|
| Folded footprint | Rectified head-view intersection over union with the original far half ≥ 0.80 |
| Corner registration | Larger of the two paired corner gaps ≤ 30 mm |
| Settling after release | Two views at least 250 ms apart, maximum corner travel ≤ 3 mm |
| Fold and withdrawal | Image evidence for a single fold, overlapping halves and both hands clear |
| Independence | Matching rehearsal revision, recording, observation ID and no assistance during the fold |

Record `indeterminate` for missing visual proof. Record the failed phase for a physical failure. A held-out start consumes its placement. The ledger computes the pass result after all five placements have outcomes.


## Autonomous practice and replay

A cycle records the fold result before it starts the reset. Each reset receipt names its parent trial. The next trial records the measured starting corners, center and yaw. If the operator helps during reset, exclude that cycle from the autonomous success count.

```text
observe → acquire both corners → carry → lay down → release → score
   ↑                                                           ↓
   └──────────── confirmed staged placement ← unfold and flatten
```

Each autonomous reset checks the head and both wrist exposure times and the measured body pose before and after each motion preview.

```text
capture → check pose and image age → preview → check again → send motion
                                                  ↓ refusal
                                      discard target and observe again
```

A reset can use one extra observation to plan again. If the check fails again, the reset ends without sending that command. The reset receipt records the observation ID and the reason for each refusal.

Run the calibrated practice block through the session launcher with `--fold-trial practice --fold-inputs "$fold_inputs" --cycles 2`. Development sampling is automatic. Frozen rehearsal and evaluation use geometry with model tools disabled. The optional `environment` path in the inputs selects the reviewed directory containing `pyproject.toml`, `uv.lock` and `.python-version` to freeze. The default uses the checkout's files.

The metric wrist templates accept a material mark named `near_mid` for the center hem. A missing mark gives a null middle-gap measurement. The two corner gaps, observed release and withdrawal windows, settled footprint, jaw opening, and clear hands still supply the campaign score. For calibrated head edge margins, supply `station.table_bounds` as the base-frame x and y intervals corresponding to the rectified tabletop. Camera and sensor paths are station inputs.

Use `evo_pixel_fold.py replay BUNDLE JOURNAL NEW_REPORT --freeze-first-vision` to replay the first RGB-D exposure against successive measured states and the recorded command prefix. The first changed proposal ends the comparison. Use `scripts/evo_towel_checkpoint_replay.py --help` for historical checkpoint sessions backed by ROS 2 MCAPs. Keep each reset and following trial in the same placement split.

### Evidence from the December trials

| Development observation | Policy decision |
|---|---|
| A plow raised a ridge outside the jaw. | Require a material point between the measured pads before closure. Confirm that cloth moves with the hand during lift. |
| The Trial 4 prototype measured the ridge and jaw in one RGB-D exposure. Its initial plow, lift and side pull still used fixed displacements in the robot frame. | Use the measured near-to-far and left-to-right cloth directions. Recompute the error from the current hand on each exposure. Keep insertion depth, clearance and proof travel as local distances. |
| The Trial 4 retreat displaced the towel. | Release on support. Lift one hand vertically, check the hem, then lift the other hand. Record the peak visible hem rise in each window. |
| The development anchor-and-iron function closes both jaws and returns a planned sweep. | The reset runner executes a measured spread with grasp, support and a new observation. When table bounds are supplied, its endpoint must clear all four edges by 55 mm. |
| The towel reached the front edge in Trial 3. | Use the segmented contour to measure clearance. Stop when the fixed-base workspace cannot contain the cloth. |

The simulator tracks the moving hem through release and compares replay with fixed camera input. RAX uses the same questions with time-stamped camera and encoder evidence. A peak in a camera window is a sampled peak. Events between exposures can go unseen. [evo-sim PR 16](https://github.com/Kovari-Industries/evo-sim/pull/16)

### Development review prompt for Evo v3

Review the head and wrist sequences beside the issued actions. Identify the first observation where the cloth response differs from the prediction. Name the observation, hand, phase and visible material point. Compare it with a successful attempt from another placement. Use existing RAX skill functions for a candidate correction. Replay the same action prefix with the original images and with the first images held fixed. Record which proposal changes first. Freeze the candidate and its dependency lock for independent execution. [Pixel Code Policy, Appendix C.2](https://jianghanxiao.github.io/pixel-code-policy/assets/files/pixel_code_policy.pdf)

| Skill | Pseudocode | Main tools |
|---|---|---|
| Observe | Rectify the table. Segment cloth. Locate material marks in registered wrist depth and transform them into the base frame. | OpenCV perspective transform, contour extraction and template matching, NumPy |
| Acquire and carry | Compute corner minus pad position in the current cloth frame. Verify lift. Carry both retained corners to reflected targets. Check the last gap before release. | NumPy vectors and the existing fold planner |
| Release and score | Observe supported cloth. Open each jaw. Inspect the hem during vertical withdrawal. Compare the settled footprint with the original far half. | OpenCV polygon masks, NumPy reductions |
| Reset and stage | Classify the current footprint. Unfold along its measured span, spread raised material, or move it inward. Confirm clear hands and the next placement in two views. | NumPy vector math and OpenCV contours |

For experiments with ambiguous material marks, SciPy's `linear_sum_assignment` can match multiple observed candidates to their predicted positions in one frame. Validate this on video before replacing the current unique-template check.

### Station wrist map and reset options

Set `wrist_model_map` in the policy station when FK requires encoder correction.
These are the Jetson-105 coefficients for `model_angle = scale * encoder_angle + offset`.

| Joint | Scale | Offset (rad) |
|---|---:|---:|
| left_joint5 | -1 | 0 |
| left_joint6 | -1 | 0 |
| left_joint7 | -1 | 0.205116 |

```json
{
  "wrist_model_map": {
    "left_joint5": {"scale": -1},
    "left_joint6": {"scale": -1},
    "left_joint7": {"scale": -1, "offset": 0.205116}
  }
}
```

Set `flatten_method` to `anchor_and_iron` to select the closed-pad sweep.
Supply measured `table_bounds` in base-frame metres. The sweep keeps at least
55 mm from each edge. The iron lifts 60 mm before the anchor lifts.
The default method is `spread`. During reset, the controller measures corner separation as it opens the fold. It measures the height of raised material and the footprint as it flattens the towel. A stroke that makes progress keeps the retry available.

With a calibrated tabletop, a thermal rest requires a visible support plane and both pad tips before the first lift. The temperature report identifies the hottest motor and the motor with the least headroom. A thermal rest uses one arm at a time. The controller lifts the extended arm,
parks it, and checks its encoders before it moves the other arm.
To configure REST, pass `--rest-targets "$poses"` to the station `prepare`
command. The JSON file has two objects, `left` and `right`. Each maps all seven
joint names on that side to measured encoder radians. The generator copies
them into `rest_targets`. An existing campaign can add this field at restart
if the other station settings match. The ledger then fixes both poses.
