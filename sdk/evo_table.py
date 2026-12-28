"""Execute and journal one compiled table-frame step in the caller's Evo trial."""

import json
import math

from .evo import Evo
from .geometry import as_vector


def execute_step(trial, step, *, movement, observe, cancelled=None):
    """Observe returns timestamped pad, cloth and sensor evidence in step.frame.

    movement is a compiled relative joint delta or an Evo palm path. Use the
    same TrialContext and arming session for pickup, pull, carry and release.
    """
    if step["schema"] != "evo.cloth.table-step/1" or step["arm"] not in ("left", "right"):
        raise ValueError("unsupported table action")
    side = step["arm"]
    before = observe(trial, step)

    def log(name, item):
        trial.annotate(name, json.dumps(item, allow_nan=False))

    def evidence(sample):
        if (
            not sample["observation_id"]
            or not sample["clock"]
            or sample["delivered_ns"] < sample["acquired_ns"]
            or sample["frame_id"] != step["frame"]["observation_id"]
            or sample["clock"] != step["frame"]["clock"]
            or sample["arm"] != side
            or sample["pad"] != step["pad"]
            or not 0 <= sample["delivered_ns"] - sample["acquired_ns"] <= 300_000_000
            or sample["placement"] != step["placement"]
        ):
            raise ValueError("unmatched table observation")

    evidence(before)
    log("table_request", dict(step=step, movement=movement, before=before))
    robot = Evo(trial)
    arm_prefix = side + "_joint"
    kind = movement["kind"]
    if step["phase"] == "close" and (kind != "set_grip" or step["jaw"]["retain"] is not True):
        raise ValueError("close must establish an owned grip")
    if kind == "relative_joints":
        deltas = movement["deltas_rad"]
        if (
            not all(math.isfinite(v) for v in deltas.values())
            or not deltas
            or any(k not in {arm_prefix + str(i) for i in range(1, 8)} for k in deltas)
        ):
            raise ValueError("relative pickup uses the selected arm")
        args = {"targets": {k: before["positions_rad"][k] + d for k, d in deltas.items()}}
        tool = "evo_move_joints"
    elif kind == "follow_path":
        args = movement["arguments"]
        if args["frame"] != "base_link" or any(
            set(w) != {side, "duration_s"} for w in args["waypoints"]
        ):
            raise ValueError("single-arm tip path required")
        tool = "evo_follow_path"
    elif kind == "normal_slide":
        args = movement["arguments"]
        if step["phase"] != "insert" or args["side"] != side:
            raise ValueError("normal slide is an insertion on the selected arm")
        tool = "evo_normal_slide"
    elif kind == "set_grip":
        args = dict(side=side, **step["jaw"])
        tool = "evo_set_grip"
    else:
        raise ValueError("unknown table motion")
    if (
        kind == "set_grip"
        and step["phase"] == "close"
        and before.get("cloth_between_pads") is not True
    ):
        raise ValueError("need observed cloth between pads before closure")
    try:
        result = robot.execute(tool, cancelled=cancelled, **args)
        after = observe(trial, step)
        evidence(after)
        if (
            after["acquired_ns"] <= before["acquired_ns"]
            or after["observation_id"] == before["observation_id"]
        ):
            raise ValueError("post-motion observation did not advance")
        residual = None
        if after.get("tip_m") is not None:
            try:
                tip_after = as_vector(after["tip_m"], 3)
                tip_target = as_vector(step["position_m"], 3)
            except ValueError as exc:
                raise ValueError("expected a 3-D fingertip") from exc
            residual = (tip_after - tip_target).tolist()
        report = dict(
            before=before,
            action_id=result["action_id"],
            physical_stop_verified=result["physical_stop_verified"],
            result=result,
            after=after,
            residual_table_m=residual,
        )
        log("table_result", report)
        return report
    except Exception as exc:
        log("table_interrupted", dict(reason=str(exc), result=getattr(exc, "result", None)))
        raise


class TableFold:
    """Bind the portable fold to one RAX session and station observations.

    The station supplies fresh observations, pad calibration, paths for approach
    and withdrawal, and independent cloth evidence. Evo owns each physical stop.
    """

    def __init__(self, trial, station, *, cancelled=None):
        self.trial = trial
        self.station = station
        self.cancelled = cancelled
        self.evo = Evo(trial)

    def pickup(self, arm):
        from task_primitives.towel_table import pickup_steps, TableFrame
        from task_primitives.towel_edge_pickup import EdgePickup

        config = dict(self.station.locate_edge(arm))
        pickup = EdgePickup(**config.pop("pickup"))
        frame = TableFrame.from_pickup(
            pickup, clock=config.pop("clock"), source=config.pop("source")
        )
        return pickup_steps(pickup, frame=frame, **config)

    def perform(self, step):
        from task_primitives.towel_table import rax_path

        phase, side = step["phase"], step["arm"]
        if phase == "hover":
            self.evo.execute("evo_set_grip", side=side, **step["jaw"], cancelled=self.cancelled)
        if phase == "close":
            movement = {"kind": "set_grip"}
        else:
            movement = self.station.movement(step)
            if movement is None:
                movement = {
                    "kind": "follow_path",
                    "arguments": rax_path(step, self.station.tools[side]),
                }
        return execute_step(
            self.trial,
            step,
            movement=movement,
            observe=self.station.observe,
            cancelled=self.cancelled,
        )

    def reacquire(self, arm):
        args = self.station.recovery(arm)
        self.evo.execute(
            "evo_set_grip",
            side=arm,
            position_rad=args["open_rad"],
            retain=False,
            cancelled=self.cancelled,
        )
        return self.evo.execute("evo_follow_path", **args["withdraw"], cancelled=self.cancelled)

    def pair_scene(self):
        return self.station.pair_scene()

    def move_pair(self, phase, path):
        result = self.evo.execute("evo_move_pair", **path, cancelled=self.cancelled)
        return {
            **self.station.inspect_pair(phase),
            "action_id": result["action_id"],
            "physical_stop_verified": result["physical_stop_verified"],
        }

    def release_and_withdraw(self):
        for arm in ("left", "right"):
            self.evo.execute(
                "evo_set_grip",
                side=arm,
                position_rad=self.station.open_rad[arm],
                retain=False,
                cancelled=self.cancelled,
            )
        return self.evo.execute(
            "evo_move_pair", **self.station.withdraw_pair(), cancelled=self.cancelled
        )

    def observe_settled(self):
        return self.station.observe_settled()

    def run(self):
        from task_primitives.towel_table import FoldJournal, run_table_fold

        with FoldJournal(self.trial.directory / "fold.jsonl", self) as journal:
            return run_table_fold(journal)


def move_until(trial, side, deltas_rad, observe, *, cancelled=None):
    """Run a relative joint move until a sensor reports reached or unseen.

    observe() returns a timestamped sample with decision advance, reached or
    unseen. An observation failure during motion requests a measured stop.
    """
    from .evo import EvoActionFailed

    names = {f"{side}_joint{i}" for i in range(1, 8)}
    if (
        side not in ("left", "right")
        or not deltas_rad
        or set(deltas_rad) - names
        or not all(math.isfinite(v) for v in deltas_rad.values())
    ):
        raise ValueError("expected finite relative positions for one arm")
    decision = None
    stamp = None

    def check():
        nonlocal decision, stamp
        if cancelled is not None and cancelled():
            decision = "cancelled"
            return True
        try:
            sample = observe()
            acquired = sample["acquired_ns"]
            if (
                type(acquired) is not int
                or not sample["observation_id"]
                or (stamp is not None and acquired < stamp)
            ):
                raise ValueError("sensor clock or frame identity changed")
            decision = sample["decision"]
            if decision not in ("advance", "reached", "unseen"):
                raise ValueError("unknown observation decision")
            if acquired != stamp:
                trial.annotate("motion_observation", json.dumps(sample, allow_nan=False))
            stamp = acquired
        except Exception as exc:
            decision = "unseen"
            # Return to the stop path even if the trial log has failed.
            try:
                trial.annotate("motion_observation_error", str(exc))
            except Exception:
                pass
        return decision != "advance"

    if check():
        return dict(outcome=decision, dispatched=False)
    state = trial.value("evo_status")
    if (
        not state["armed"]
        or not state["feedback_fresh"]
        or not state["recording"]
        or state["active_action"]
    ):
        raise ValueError("need an armed recorded hold with fresh feedback")
    targets = {k: state["state"]["positions"][k] + d for k, d in deltas_rad.items()}
    preview = trial.value("evo_preview", action={"kind": "move_joints", "targets": targets})
    if preview.get("valid") is not True:
        raise ValueError("invalid relative joint path")
    if check():
        return dict(outcome=decision, dispatched=False)
    accepted = trial.value("evo_move_joints", targets=targets)
    try:
        result = Evo(trial).wait(accepted, cancelled=check)
    except EvoActionFailed as exc:
        result = exc.result
        if result.get("state") != "cancelled" or not result.get("physical_stop_verified"):
            raise
    except Exception:
        if getattr(trial, "failed", False) is True:
            trial.stop_after_log_failure(accepted["action_id"])
        raise
    if result.get("physical_stop_verified") is not True:
        raise EvoActionFailed(result)
    # A terminal action can arrive between the last two camera frames.
    if decision == "advance":
        check()
    outcome = decision if decision != "advance" else "target_not_observed"
    report = dict(outcome=outcome, dispatched=True, result=result)
    trial.annotate("observed_move_result", json.dumps(report, allow_nan=False))
    return report
