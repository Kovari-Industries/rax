# Evo towel half-fold policy

Run the Python policy from the RAX checkout on the `real/evo-v3` stack. The program uses head RGB, registered wrist RGB-D, joint encoders and issued RAX actions. It runs without a model call. An operator arms physical execution through the usual RAX interface.

```text
before exposure + encoders → policy decision → RAX preview → issued action
                                 ↑                               ↓
                           next exposure ← measured stop + cloth effect
```

## Fit and review a revision (example Jetson-105 layout)

Use a Python environment with NumPy and OpenCV. Run these commands from the RAX checkout, substituting your station recording root and trial directory for the Jetson-105 example paths below. The files under `sessions` are the original RAX trials. The output files must have new names for each revision.

```sh
run="$HOME/evo_ws/src/evo/profile-runs/jetson-105/towel-retention-20261130"
root="$run/artifacts/sessions"
python scripts/evo_pixel_fold.py fit tasks/fold_towel/towel-pixel/station-train.json "$root" policy.json
python scripts/evo_pixel_fold.py review policy.json tasks/fold_towel/towel-pixel/station-review.json "$root" review.json
python scripts/evo_pixel_fold.py shadow-recording policy.json \
  "$root/20261130T204815Z_towel-bare-strip_e1bf2e/trials/free-jaw-reobserved" first-decision.json
```

`fit` saves a bundle with the code hashes, training manifest hash, input image hashes, source journal hashes, known camera pose, measured joint states, issued actions, and missing phases. Each example uses a before exposure and a later exposure from one trial. Failure examples can qualify an effect as uncertain. Only an accepted action with measured success and a verified stop can supply a positive motion example.

`shadow-recording` proposes one action at the start of an episode. `review` scores what happened after a historical command. Its phase labels select the measurement to audit. The runtime derives its own phase. Preserve whole placements for independent evaluation when more data are available. All four reviewed actions were excluded from the four fit examples. Earlier inspection of this station informed the stitch detector. These results measure regression on known recordings.

## Two sources of motion

The Jetson station supplies nine recorded stops for the approach. The policy reads both arms, joins the nearest recorded segment, and moves one arm at a time. From a different hold it starts with the left forearm lift. Each update uses the measured position and advances up to 0.14 rad on the joint with the largest remaining error. The route uses the poses the robot actually reached. A native tracking timeout can still produce a useful increment when the encoders show progress and Evo verifies the stop. The last three references raise the working shoulder until the side view shows the pad near the table lip. Each update uses only joints commanded in that reference. At the final waypoint, the program records the difference from the reference wrist image and depth map.

For pickup, the program can recover a jaw opening from the measured aperture immediately before a successful retained closure. It opens in increments up to 0.05 rad and reads the encoder after each verified stop. If the jaw remains stationary, the journal records the result for inspection.

During dispatch, RAX acquires the operator's session on the first action. The policy checks the head and both wrist exposures before and after native preview. Every exposure must be at most 1 s old. The robot must report fresh feedback and no active action. The measured pose must stay within 0.02 rad per rotary joint and 5 mm at the carriage of the capture pose and the pose used to prepare the request. Replay reports a failed check or a refused preview with its reason. After the approach, the station retrieves recorded pickup actions from head and wrist views and encoders. A phase with no demonstrated action yields a reviewable outcome. The side-view stitch measurement applies to the recorded closed-gripper pose and observer camera serial.

With a calibrated station, the geometric controller generates the pickup and bimanual carry from current material and fingertip observations. It does not require a successful two-arm fold demonstration. It opens one jaw, puts its working tip on bare table, slides toward the hem, checks material between the tips, closes, then checks cloth travel on a lift and a lateral pull. It repeats with the other arm. The existing RAX half-fold planner supplies paired carry waypoints. Each waypoint generates relative joint updates from Evo forward kinematics at the measured pose. Evo previews and executes each joint command. After release and withdrawal, the controller checks two material corner gaps, overlap with the far half, and settling across two exposures. A matched head footprint alone has a separate outcome.

For this mode add a `metric` object to `station` in the fit manifest. Provide `jaws` with `open` and `close` angles in radians for each arm. Each entry under `mounts` identifies the wrist by side and serial and supplies its measured `camera_in_palm` translation in metres and unit `rotation` in xyzw order. Set `contact_validated` from the station qualification. The Jetson-105 right-wrist file used for the trial was qualified for direction only.

Under `marks`, enter observations of `table`, `near_left`, `near_right`, `far_left`, `far_right`, `left_tip`, `right_tip`, `left_upper`, and `right_upper`. Near and far labels identify persistent material points. Each mark has a relative trial directory, `when` equal to `before` or `after`, a wrist `camera`, a landmark `name`, and `pixel_640` in the 640 × 400 view. Fit from a distinctive textured region at the landmark. Live registration requires a unique current match and a consistent depth patch. Missing or ambiguous points produce an explicit outcome. A moving wrist uses its capture-time palm transform. For table contact, supply reviewed `contact_examples` under `metric`. Each example gives `arm`, `surface` (`free` or `table`), `trial`, `when`, and the joint JSONL path `sensors`, relative to the recording root. Include at least two independent samples of each condition at similar joint positions and speeds. The program compares the measured torque vector against both reference groups. Pass the current joint log with `--sensors` during a run. A fingertip close to the depth plane with inconclusive joint evidence yields `bare_table_contact_unconfirmed`. The model assumes a horizontal table. Image coordinates, calibration and fit examples are station-specific.

## Execute and replay

For a new RAX session, supply its agent workspace, both external atomic EVR1 wrist capture paths (`$left_wrist`, `$right_wrist`, written by the station wrist producers separately from `evo_observe`'s own registered wrist depth PNGs), and a new output directory. The default run captures observations and logs one decision. `--execute` lets the frozen program dispatch through the armed, recording RAX session. Keep the session MCAP with the trial directories. The live command uses `RAX_MCP_SOCKET`.

```sh
python scripts/evo_pixel_fold.py run policy.json "$workspace" "$left_wrist" "$right_wrist" "$new_trial"
python scripts/evo_pixel_fold.py replay policy.json "$new_trial" replay.json
```

Use `run --execute --approach-only` for a supervised lift to the table edge. This records the final approach view and ends before jaw actuation. On Jetson-105 the working wrist saw the bare tabletop and white hem from this pose. The opposite wrist showed the pad and table edge in profile.

A replay uses recorded inputs, FK queries and action receipts. It stops at the first changed proposal, or at an unissued command. A changed command needs a new rollout for its physical effect to be observed. Keep the previous bundle with each rollout. Use `evo_trial_views.py` for paired head, wrist, depth, and joint panels.

## Trial evidence

| Jetson-105 observation | Code change |
|---|---|
| In the second lift, the pad and the stitched edge each rose 10 pixels in the stationary side view. | Verify upward material travel as well as pad travel. |
| The gap was 24.5 pixels before the recorded pull and 21 pixels after it. | Recheck the grasp before dispatch after a hold. |
| The free jaw changed from −0.1253 to −0.1254 rad on a request to reach −0.2003 rad. | Compare observed jaw angle with the requested opening. |
| During the approach from the tucked hold, the elbow stopped 2.8° short of an intermediate waypoint. A second command produced no measurable travel. | Use 0.055 rad (3.15°) as the waypoint tolerance. Record a small unresolved intermediate error and continue from the observed stop. |

The known recordings cover partial single-arm pickup. The two-arm software test uses an ideal kinematic plant and persistent material identities. Physical folding, changing-view landmark tracking across a full fold, and transfer to a new placement remain unverified.

The policy adopts the causal observation, issued-action callback and immutable candidate from the Pixel Code Policy appendix. Evo uses relative joint commands and measured RAX stops in place of RoboTwin RAW16 chunks. AMP's practice loop motivates preserving the recording, failure interpretation and revised code between attempts. [Pixel Code Policy, appendix C](https://jianghanxiao.github.io/pixel-code-policy/assets/files/pixel_code_policy.pdf) · [On Agentic Manipulation Policies, section 2C](https://arxiv.org/html/2611.09892v4)
