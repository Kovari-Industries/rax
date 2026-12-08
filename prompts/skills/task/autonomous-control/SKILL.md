---
name: autonomous-control
description: Run and debug Python robot control, then turn what worked by hand into a modular, closed-loop controller with causal state, reliable perception checks, and stable execution, and test it on the real scene with operator resets. Use for closed-loop scripts, switching between your script and direct control, and test runs.
---

# Autonomous control

Follow the workflow in AGENTS.md. The robot and Gemini are external services,
reachable only through MCP. The deliverable is a controller that completes the task
reliably from fresh observations—combining stable motion execution with targeted
verification where task outcomes matter.

## Keep perception grounded without brittle gates

Real scenes shift: objects move on contact, lighting changes, and arms temporarily
occlude targets. Design perception and checks so they catch real failures without
interrupting nominal execution:

- **Verify task outcomes, not just command completion.** Each step returns its
  measurements and `frame_id`s so you can verify meaningful effects (grasp held,
  object seated, release clear) directly{% if gemini %} or with Gemini{% endif %} at
  decisive transitions (before tight contact, before release, or on failure). Chain
  steps autonomously once their checks prove reliable.
- **Keep safety strict; avoid brittle runtime gates.** Use approximate task
  constraints to improve targeting and trajectory accuracy rather than turning them
  into hair-trigger runtime aborts. Temporary occlusion, noisy single-frame
  detections, or minor deviations should not abort supported nominal execution.
  Missing evidence is *unknown* (re-observe or check another view), not automatic
  failure or automatic success.
- **Maintain causal, confidence-aware state across occlusion.** Track the source,
  age, and confidence of localized object geometry:
  - Update estimates when new observations have consistent geometric and visual
    support; avoid large motion jumps triggered by a single uncertain frame.
  - Preserve previously reliable estimates across brief occlusion (for example when
    an arm or wrist blocks the target right before grasp) rather than immediately
    aborting.
  - Invalidate or refresh stored estimates after a base move, contact that may have
    shifted the object, or stronger contradictory evidence—never present stale
    geometry as a fresh detection.
- Record in `memory/RUNS.md` what you checked, what failed, and what you changed.

### Who perceives what

- **Semantically rich perception**: what the objects are and which one is
  the target, whether the gripper is around the object, whether it slipped or tipped,
  whether the scene still matches what the step assumes, why a step failed. These are
  judgements from images, not rules to hard-code.
{% if subagent_cap and agent_cli != 'claude' %}
{% if agent_cli == 'agy' %}
  Use Antigravity's `invoke_subagent` with `research` for
  read-only analysis.
{% else %}
  Use Codex subagents for parallel perception and analysis.
{% endif %}
  Give each subagent the frame paths and a precise question. Check its answer
  against measured geometry. Keep one agent commanding the robot at a time.
{% elif subagent_cap %}
  Hand them to a
  subagent (the Agent tool) with the frame paths and one precise question:
  - **structured perception on a fast model** (e.g. `haiku`): checks with a fixed
    answer form — is X visible (yes / no), where (pixel), how many, is the path clear,
    are both fingertips below the edge. Use one at key checkpoints; run several in
    parallel when you need several answers.
  - **open-ended understanding on a stronger model** (e.g. `sonnet` or `opus`): what is
    going on in this frame, what changed between these two, why did this grasp fail.

  Their answers are evidence, not decisions: you decide, and when a subagent and the
  geometry disagree, observe again before acting. A perception subagent only looks:
  tell it not to call motion tools.
{% else %}
{% if towel_campaign %}
  Record the observation ID and measured cloth travel for asynchronous development review.
{% else %}
  This session has no
  subagents: make these judgements yourself from the images{% if gemini %} or with
  Gemini{% endif %}.
{% endif %}
{% endif %}
- Each step's code returns the frames (and optional checkpoint question) so you can
  inspect decisive points without re-reading the code.

{% if subagent_cap %}
### Document perception checkpoints

Every subagent checkpoint in your controller should be easy to find without
reverse-engineering the code. A step that ends at a checkpoint returns, next to `ok`,
`measured` and `why`:

```python
"checkpoint": {
    "subagent": "fast",                     # fast model for structured checks; strong for diagnosis
    "frames": ["runtime/frames/<id>/{{ robot.overview_camera }}.jpg"],
    "question": "Are both fingertips below the box's top edge, one at each end face?",
    "answer": "yes | no, plus the pixel of each fingertip",
    "pass_if": "yes for both fingertips",
    "on_fail": "back off 3 cm outward, re-localize the end faces, retry once; then stop",
}
```

and `code/<project>/README.md` has a **Perception checkpoints** table (step, viewer/model,
frames, question, expected answer, pass criterion, action on fail). Write each question so
a reader who knows nothing else about the task can answer it from the frames alone.
{% else %}
### Document decisive checkpoints

Keep checkpoint reporting lightweight: have each step return `frames` alongside
`{ok, measured, why}` at decisive points (before tight contact, before release, or on
failure) and note the checks in `code/<project>/README.md`.
{% endif %}

## Start from your successful manual run

Read the saved successful strategy and decisive frames in `memory/`. Create a project
under `code/<project>/` and turn one useful maneuver into a Python function that
receives `ctx` and explicit inputs. Test it on the current scene using the ordinary
Python example below. Inspect its final images and logs, correct it, and repeat before
composing the full `main(ctx)`.

Separate reusable motion logic from scene-specific inputs: reacquire object locations
from current observations instead of embedding one layout's positions.

## Turn successful control into automated scripts

After succeeding through direct robot control, reproduce the decisions that made it
work in an observation–decision–action script, step by step, keeping the checkpoints
above. Use
current observations to adapt to new layouts, rather than blindly replaying one run's
actions.

{% if robot.move %}
- Hard-code reusable motion functions and decision rules on the MCP tools
  (`{{ robot.move }}`, `{{ robot.move_joints }}`{% if robot.gripper %}, `{{ robot.gripper }}`{% endif %}) when suitable;
  {% if robot.cameras %}[robot-interface](../robot-interface/SKILL.md) has the frames and limits.
  {% else %}read `MCP_CONTRACT.json` for the supported inputs.
  {% endif %}
{% else %}
- This backend has no motion tool yet. Compile and test observation and analysis steps only.
  Do not replace a missing tool with direct hardware or shell commands.
{% endif %}
{% if gemini %}
- **For perception in code, read the [gemini skill](../gemini/SKILL.md) before you write
  any detector.** Gemini identifies, points at and segments objects in a few seconds;
  use its helper module `vlm.py`. Use {% if camera_geometry %}registered depth (`{{ robot.pixel }}`), calibrated rays,{% else %}calibrated rays{% endif %} and measured joints for geometry.
{% endif %}
- Practise and debug functions on the current scene, using direct robot calls to
  rearrange objects into the test conditions you need where that is safe, rather than
  asking for a reset every time.

Combine these approaches as needed, and test the resulting closed-loop script on the
current scene before the end-to-end test runs below.

## Model the invariant motion; perceive what changes

Write the controller so a new layout, a changed scene, or a new task needs new
**perception and parameters**, not new motion code.

- **Separate the invariant from the variable.** The motion recipe is what stays the same
  across scenes: approach along the object's surface normal from a standoff, the grasp
  offsets and contact strategy, the lift and carry posture, the place-and-release
  sequence. Express it **in the object's or the target's frame** (relative offsets,
  directions, clearances), never as base-frame coordinates from one run. What changes —
  where the object is, its size and orientation, the support surface height, obstacles,
  which arm can reach — is measured fresh by perception on every run and fed in as
  inputs.
- **A perception layer with a fixed output.** One function turns the current scene into a
  small scene description the motions consume, for example `{target: {pose, size, kind},
  support: {height, edge}, obstacles: [...], free_space: ...}`. Use {% if camera_geometry %}registered depth, calibrated rays, or a measured surface{% else %}calibrated observations and a measured surface or triangulated point{% endif %} for metric geometry.
  {% if subagent_cap %}Ask perception subagents to identify the target and inspect the support.{% endif %} A new environment
  or object type plugs in a different perception implementation or object description;
  the motions do not change.
- **Plug-in structure for new tasks.** Keep three layers in separate modules: perception
  (scene -> description), motion primitives (description + parameters -> robot motion,
  each with its checks), and a short task script that chains them. A new task is a new
  task script, plus new primitives only for motions that do not exist yet; reuse
  primitives from the [skill library](../continual-learning/SKILL.md) where they exist.
- **Parameters as data.** Object descriptions (size ranges, grasp side, how to recognise
  it), tolerances and per-environment settings live in a small config dict or file, not
  scattered constants, each with the range it was tested on. When a scene falls outside
  the tested range, inspect and adapt rather than extrapolating blindly.
{% if robot.cameras %}
- **Choose at run time, not at writing time.** Decide which arm, which approach side,
  and whether the base or carriage must move. Check reach from the measured joint
  positions (and preview the selected path when checking tight clearances or IK; see
  [robot-interface](../robot-interface/SKILL.md)), so the same code handles the object
  to the left, to the right, nearer or further.
- **Plan with perception-based heuristics, not brute-force search.** Do not grid-search
  stances, routes, approach angles or IK seeds. Look at the scene, then pick a few
  candidates by reasoning: face the object along its free side, approach straight along
  the surface normal, keep the path through floor you can see is clear, prefer the arm on
  the object's side. Check each candidate against measured clearance and the robot's planning tools
  ([robot-interface](../robot-interface/SKILL.md)) and take the first that passes. If none pass, observe again or move the
  viewpoint rather than widening the search. A heuristic you can explain from an image is
  easier to verify, debug and reuse than a search result.

{% endif %}

## Reliable perception and stable execution

- **Validate perception across saved frames before tuning control hacks.** Do not accept
  a visual or depth heuristic just because it worked on one or two frames. Test
  candidate detectors, masks, and geometry fits offline across multiple saved captures
  under `{{ vocab.frames }}` (varying pose, viewpoint, occlusion, and lighting). Prefer
  a smaller set of reliable, discriminative features over many noisy ones; if a feature
  is unreliable, improve or replace the perception logic instead of masking errors with
  ad-hoc offsets or loose completion thresholds.
- **Prioritize stable segment execution over jittery replanning.** Plan cleanly at each
  step boundary from the current causal state and measured joints, then let the planned
  segment run consistently rather than regenerating trajectories on every minor tracking
  deviation or noisy frame. Track execution progress from measured robot state and
  actually issued commands—never confuse an issued command with physical attainment.
  Use continuous visual feedback where it clearly helps (such as close-range final
  alignment).
- **Distinguish continuing from restarting.** If a motion stops slightly short or
  partially completes, continue from the live measured state when valid instead of
  automatically resetting completed progress and restarting the whole step. Avoid
  arbitrary fixed retry caps that block supported recovery; prevent unproductive loops
  with lack-of-progress checks, unsupported-state checks, and explicit attempt budgets.

## Pressure-test across layouts

Do not stop at one success. The operator can reset the scene to new layouts on
request; reacquire objects and adapt approach poses instead of reusing layout-specific
coordinates. Vary what the invariants claim not to depend on — position, orientation,
distance, side, distractors nearby, lighting — and record which variations each run
covered; a variation that breaks the code shows which quantity was not perceived. Refresh observations after anything moved. Record each tested layout,
outcome, failure and fix in memory; you stepping in is debugging, not an autonomous
success. Add observation-driven recovery for expected perception or grasp failures
(re-observe, re-localize, retry from a safe height). Do not claim untested
generalization.

## Code you can read and resume

- Split the pipeline into steps, each with an observable precondition and completion
  check.
- Give each step a function `fn(ctx, ...)` that checks its preconditions from fresh
  observations, acts, verifies the result, and returns a small dict with `ok`, what it
  measured and, on failure, why. It returns instead of improvising when the scene is
  outside what it was tested on, leaving the robot in a safe state (no held object
  dropped mid-air, arm lifted clear, nothing left moving).
- Make the pipeline resumable at any step, and give every motion that can fail a
  fallback.
- Keep tunable values as named constants at the top of a module, with the range you
  tested.

`controller.py:main(ctx)` chains the same steps end to end and stops at the first one
that fails, returning a report. `code/<project>/README.md` says how to run the whole
controller and each step from ordinary Python, with their preconditions; record
reusable tips as [experience-memory](../experience-memory/SKILL.md) describes.

## Compiled policy bundles and zero magic numbers

When promoting a working script into a reusable manipulation policy (for unattended
execution via `--run-policy <bundle>` or `revise-between` multi-trial learning),
separate **structure**, **fitted parameters**, and **perception** using
`api.policy_contract` and `api.perception`:

- **Dedicated bundle directory:** Place `policy.json`, `policy.py`, `fit.py`, and
  `structure.json` inside their own subdirectory (e.g., `code/<project>_policy/`),
  never at the root of the workspace. The policy runner mounts that directory
  read-only inside Bubblewrap (`--run-policy`) and copies it cleanly for
  `revise-between` sessions.
- **No scattered magic numbers:** Fit thresholds, offsets, and gains from recorded
  trial evidence in `fit.py` using `api.policy_contract.fit_bundle(...)`. Save
  them as explicit data in `policy.json` alongside `provenance`, `structure`
  (step graph and milestones), and SHA-256 `source_hashes`.
- **Runner entrypoint and receipt.** Set the entrypoint to `policy.py:run`.
  Define `run(ctx, parameters, *, workspace=None, execute=False, output_dir=None)`.
  Observe and preview in both modes. Command motion only when `execute=True`.
  Return `PolicyStepResult` with the measured result, frame paths, and observation
  IDs. For a failed check, set `ok=False` and give the reason in `why`.
  The policy runner uses this evidence to write a failure bundle.

  ```text
                    +-- Dry run --> Report preview result
  Observe -> Preview
                    +-- Live -----> Execute -> Verify -> Report outcome
  ```

  Park after live motion only when the current state and the path are safe.
  Follow the robot's stop and recovery procedure after a fault.

- Run `python -m api.policy_contract check <bundle_dir> --capabilities caps.json`
  to check source hashes, the call signature, rotations, and physical margins.
  Read `errors` for the parameter paths that failed. Use `--live` to read current
  limits through the managed session.
- **Verify offline before touching hardware:** Test every edit against saved
  observations or recorded episodes with `api.policy_contract.replay_policy(...)`
  before running live on the robot.
- **Reuse general perception primitives and CLI:** Use `api.perception.fit_dominant_plane`,
  `api.perception.backproject_depth`, `api.perception.render_table_geometry_overlay`, and
  `api.perception.measure_background_compensated_change` in Python—or invoke the
  workspace perception CLI (`python -m api.perception observe|project|overlay|plane-fit|diff|sam`)
  over `RAX_MCP_SOCKET` for compact typed JSON instead of re-inventing ad-hoc scripts.
- Before dispatch, project capture-time FK palms, jaw tips, the support plane and planned 3D waypoints onto brightened calibrated images. Compare against observed pixels in another view, especially with RGB-only wrists.
  Use `python -m api.perception overlay --image frame.jpg --calibration cam.json --geometry scene.json --output overlay.png`.
  Supply `k` and optional `distortion` and `t_cam_from_world` in `cam.json`.
  For example, `{"points":[{"xyz":[0,0,0.4],"label":"target"}]}` draws one point.
  Select `"frame":"optical"` or `"frame":"base_link"` when using `--obs <id> --camera <camera>`.
- For staged vision tools, use the measured warm latency in the workspace tool
  menu to select a check that fits the control interval. Use a second view when
  the first leaves metric scale ambiguous. Keep the calibrated scale until
  a reprojection residual or independent measurement confirms the error.
- **Structured failure bundles:** If an unattended policy run hits a failure,
  inspect its `failure.json` and any saved frames offline. For a learning trial,
  also inspect the trial's `digest.json`. Update code or refit parameters inside
  the bundle, run `replay_policy`, and then re-test live.

## Ordinary Python

Python runs in this workspace with normal files, stdout and stderr. Write reusable
functions against a supplied context `ctx`; the entrypoint is the same for single
steps and full runs:

```python
# code/stack/controller.py
def main(ctx):
    reply = ctx.value("{{ robot.observe }}"{% if robot.observe == 'evo_observe' %}, include_images=False{% endif %})
    # Your observation–decision–action loop, e.g.:
    # {{ robot.motion_example }}
{% if robot.grasp_example %}
    # {{ robot.grasp_example }}
{% endif %}
    return {"ok": True}


if __name__ == "__main__":
    import json
    from api.runtime import Context
    with Context() as session:
        print(json.dumps(main(session), indent=1))
```

Run it from the workspace root (`python code/stack/controller.py`, with stdout and
stderr redirected to a log under `output/runs/<timestamp>/`). `main(ctx)` and its
helpers use the supplied context unchanged, passing `ctx` down: no new `Context()`.
`Context()` connects to the same robot service as your direct tool calls. Return
whenever you want to inspect images and choose new actions yourself; the scene keeps
the script's actions.

Robot calls run one at a time, but a script does not hold the robot: other calls can
come between its calls. Run one controller at a time, and stop it before acting
directly. Interrupting Python does not cancel a motion already dispatched: after an
interruption or an ambiguous motion error, check `{{ robot.status }}` and a fresh
observation before continuing.

## MCP and files

`ctx.call(tool_name, **arguments)` uses the live tool schemas and returns MCP content
blocks; `ctx.value(...)` decodes the JSON text block. Images remain image blocks.
Inspect current tool schemas (`MCP_SESSION.md`) instead of inventing arguments. Calls
reporting an MCP error raise `RuntimeError` with the error JSON (stage, reason,
`robot_state` where the arm stopped); handle refusals in code rather than blindly
retrying the same motion. Observations save full-resolution frames under
`{{ vocab.frames }}<frame_id>/`; save script replies, decisions and prints to files under
`output/` for debugging.

## End-to-end test runs

There is no formal evaluation: you judge the controller by running it end to end on
the real scene.

1. Bring the robot to a neutral state ({{ robot.neutral }}), then call `request_operator` with kind `reset` and say what you need, e.g.
   "please put the cubes back at new positions on the table". Wait for the answer.
2. Commit the controller version (`git` inside `code/<project>/`) and run it once,
   unattended: no direct robot calls while it runs. If it fails, read its report, log
   and frames, fix the code and go back to step 1; do not hand-finish a run and count
   it as a success.
3. Record each run in `memory/RUNS.md`: code version, scene description, outcome,
   duration, failure step and cause.

Aim for several consecutive clean successes on varied layouts before calling it done.
Reserve `request_operator` kind `help` for genuine external blocks outside your control
(an object out of reach, a robot fault, unclear task wording)—not for station calibration
shortcuts, grasp angles, or strategy hints while the robot is healthy and session budget
remains. If a help request times out with no operator present and the scene is safe,
re-observe and continue autonomously with a different approach rather than ending the run.
