"""Fit, review, or execute the same Evo towel policy from recorded RGB-D and joints."""

import argparse
import hashlib
import json
import math
import sys
import struct
import time
from pathlib import Path

import cv2
import numpy as np

from evo_trial_views import read_capture, wrist
from evo_trial_joints import at_capture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "auto_research_agent"))
from api.cloth_trial import TrialContext
from api.evo import Evo
from api.evo_wrist_capture import record_wrist_pair
from api.runtime import Context
from api import towel_pixel_policy as policy
from api import towel_fold_geometry as geometry
from api import towel_planner

MAX_DISPATCH_AGE_NS = 1_000_000_000
MAX_JOINT_DRIFT_RAD = 0.02
MAX_CARRIAGE_DRIFT_M = 0.005


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature():
    return {
        p.name: digest(p)
        for p in (
            Path(__file__),
            Path(policy.__file__),
            Path(geometry.__file__),
            Path(towel_planner.__file__),
            Path(policy.__file__).with_name("evo_wrist_capture.py"),
            Path(__file__).with_name("evo_trial_views.py"),
            Path(__file__).with_name("evo_trial_joints.py"),
        )
    }


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def events(directory):
    return [json.loads(s) for s in (directory / "events.jsonl").read_text().splitlines()]


def outline_and_crop(head, station):
    h, w = head.shape[:2]
    table = np.float32(station["head_table_far_to_near"]) * [w, h]
    canonical = np.float32([[0, 0], [319, 0], [319, 199], [0, 199]])
    M = cv2.getPerspectiveTransform(table.astype(np.float32), canonical)
    top = cv2.warpPerspective(head, M, (320, 200))
    lab = cv2.cvtColor(top, cv2.COLOR_BGR2LAB).astype(float)
    bg = np.median(lab[5:15, 35:275], axis=(0, 1))
    # Fit cloth color from the station reference, so a shifted folded towel can still be seen.
    fg = np.asarray(station["cloth_lab"])
    mask = np.uint8(
        (np.linalg.norm(lab - fg, axis=2) < 46)
        & (np.linalg.norm(lab - fg, axis=2) < np.linalg.norm(lab - bg, axis=2))
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, top
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    box = cv2.boxPoints(cv2.minAreaRect(c))
    if not (0.06 < area / mask.size < 0.9 and area > 0.76 * cv2.contourArea(box)):
        return None, top
    far, near = np.split(box[np.argsort(box[:, 1])], 2)
    return [*near[np.argsort(near[:, 0])].tolist(), *far[np.argsort(-far[:, 0])].tolist()], top


def stitch_gap(color, depth, anchor):
    """Closed left pad and stitched face, observed by the calibrated right side view."""
    bgr = cv2.resize(color, (640, 400), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yy, xx = np.indices(gray.shape)
    u, v = anchor
    region = (abs(xx - u) < 78) & (abs(yy - v) < 40) & (yy < 161 + (xx - 230) * 0.076)

    def ends(mask):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask & region))
        points = []
        for i in range(1, count):
            _, _, w, h, size = stats[i]
            if 50 <= size <= 2600 and 8 <= w <= 85 and 5 <= h <= 53:
                y, x = np.where(labels == i)
                points.append((float(np.median(x[y >= y.max() - 1])), int(y.max())))
        return points

    oranges = ends(cv2.inRange(hsv, (5, 42, 75), (38, 255, 255)) > 0)
    blacks = ends(gray < 68)
    pairs = [
        (abs(x - bx - 6) + 2 * abs(y - by), x, y)
        for x, y in oranges
        for bx, by in blacks
        if -3 < x - bx < 15 and abs(y - by) < 7
    ]
    if not pairs:
        return None
    _, x, y = min(pairs)
    edges = []
    for col in range(int(x) + 3, int(x) + 22):
        candidates = []
        for row in range(y - 4, 164):
            gradient = int(gray[row - 2, col]) - int(gray[row + 2, col])
            if hsv[row + 2, col, 1] > 85 or gray[row - 2, col] < 130 or gradient < 16:
                continue
            a, b = 2 * (row + 2), 2 * col
            z = depth[a - 1 : a + 2, b - 1 : b + 2]
            valid = z[z > 0]
            if (
                valid.size >= 5
                and z[1, 1] > 0
                and np.ptp(np.percentile(valid, [10, 90])) < 0.015
                and 0.26 < np.median(valid) < 0.50
            ):
                candidates.append((gradient, row))
        if candidates:
            edges.append(max(candidates)[1])
    if len(edges) < 9:
        return None
    edge_y = float(np.percentile(edges, 25))
    return dict(tip_y_px=y, stitch_y_px=edge_y, gap_px=edge_y - y)


def fit_landmarks(station, root):
    metric = station.get("metric")
    if metric is None:
        return
    contact = {side: [] for side in policy.SIDES}
    for ref in metric.pop("contact_examples", []):
        _, _, _, wrists = read_capture(root / ref["trial"], ref["when"])
        side = ref["arm"]
        if ref["surface"] not in ("free", "table"):
            raise ValueError("unknown contact reference label")
        sample = at_capture(root / ref["sensors"], wrists[side]["capture_ns"])["arms"][side]
        contact[side].append(
            dict(surface=ref["surface"], sample=sample, source=wrists[side]["sha256"])
        )
    metric["contact"] = contact
    templates = []
    for mark in metric.pop("marks"):
        directory = root / mark["trial"]
        _, _, _, refs = read_capture(directory, mark["when"])
        side = mark["camera"]
        color, _ = wrist(directory, refs[side])
        image = cv2.resize(color, (640, 400), interpolation=cv2.INTER_AREA)
        u, v = mark["pixel_640"]
        if not (8 <= u < 632 and 8 <= v < 392):
            raise ValueError("landmark lies outside the fitting frame")
        patch = cv2.cvtColor(image[v - 8 : v + 9, u - 8 : u + 9], cv2.COLOR_BGR2GRAY)
        if np.std(patch) < 8:
            raise ValueError("landmark has too little texture for unique correspondence")
        mount = metric["mounts"][side]
        if refs[side]["serial"] != mount["serial"] or mount.get("contact_validated") is not True:
            raise ValueError("metric motion requires contact-validated wrist extrinsics")
        templates.append(
            dict(name=mark["name"], camera=side, patch=patch.tolist(), source=refs[side]["sha256"])
        )
    metric["templates"] = templates


def features(directory, when, station, fk=None):
    ident, head, camera, refs = read_capture(directory, when)
    positions = camera["capture_time_state"]["positions"]
    if abs(camera["capture_time_state"]["source_us"] - camera["capture_us"]) > 100_000:
        raise ValueError("head and encoder exposures differ by over 100 ms")
    outline, top = outline_and_crop(head, station)
    obs = dict(
        id=ident,
        capture_us=camera["capture_us"],
        outline=outline,
        serials={},
        positions={k: float(positions[k]) for k in policy.JOINTS + policy.JAWS},
        head=cv2.resize(top, (12, 8), interpolation=cv2.INTER_AREA).ravel().tolist(),
        left_stitch=None,
        hashes={"head": camera["trial_sha256"]},
    )
    obs["body_positions"] = positions
    obs["points"] = {}
    obs["contact"] = {}
    contact_path = directory / ("proprio-" + when + ".json")
    if station.get("metric") and contact_path.exists():
        paired = read(contact_path)
        for arm in policy.SIDES:
            if paired[arm]["wrist_sha256"] != refs[arm]["sha256"]:
                raise ValueError("proprioception does not match wrist exposure")
            obs["contact"][arm] = geometry.table_contact(
                station["metric"]["contact"][arm], paired[arm]["sample"]["arms"][arm]
            )
    metric = station.get("metric")
    palms = fk(positions) if metric and fk is not None else None
    if not all(np.isfinite(list(obs["positions"].values()))):
        raise ValueError("nonfinite encoders")
    if set(refs) != set(policy.SIDES):
        raise ValueError("need both wrist records")
    for side, ref in refs.items():
        if not ref["registered"] or not 0 <= ref["age_ns"] <= 300_000_000:
            raise ValueError("missing fresh registered wrist frame")
        color, depth = wrist(directory, ref)
        obs["serials"][side] = ref["serial"]
        obs["hashes"][side] = ref["sha256"]
        obs[side] = cv2.resize(color, (12, 8), interpolation=cv2.INTER_AREA).ravel().tolist()
        mm = np.minimum(depth, 1.2) * 1000
        obs[side + "_depth"] = (
            cv2.resize(mm, (12, 8), interpolation=cv2.INTER_AREA).round().ravel().tolist()
        )
        if palms and side in metric["mounts"]:
            wall_ns = ref.get("capture_wall_estimate_ns")
            if wall_ns is None or abs(wall_ns / 1000 - camera["capture_us"]) > 100_000:
                raise ValueError("wrist and encoder pose need a common capture time")
            mount = metric["mounts"][side]
            if mount["serial"] != ref["serial"] or mount.get("contact_validated") is not True:
                raise ValueError("wrist calibration identity mismatch")
            with (directory / ref["path"]).open("rb") as stream:
                _, size, _, _ = struct.unpack("<4I", stream.read(16))
                meta = json.loads(stream.read(size))
            gray = cv2.cvtColor(
                cv2.resize(color, (640, 400), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            )
            for item in metric["templates"]:
                if item["camera"] == side:
                    xyz = geometry.localize(
                        gray,
                        depth,
                        meta,
                        item["patch"],
                        palms[side + "_palm"],
                        mount["camera_in_palm"],
                    )
                    if xyz is not None:
                        k = item["name"]
                        if (
                            k in obs["points"]
                            and np.linalg.norm(np.subtract(xyz, obs["points"][k])) > 0.005
                        ):
                            raise ValueError("camera views disagree on landmark " + k)
                        obs["points"][k] = xyz
        if (
            side == "right"
            and ref["serial"] == station["side_serial"]
            and depth.shape == (800, 1280)
            and max(abs(positions[k] - v) for k, v in station["observer_q_rad"].items()) < 0.035
        ):
            obs["left_stitch"] = stitch_gap(color, depth, station["closed_pad_anchor_px"])
    return obs


def recorded_action(directory):
    log = events(directory)
    requests = [
        e for e in log if e.get("tool") in ("evo_move_joints", "evo_set_grip", "evo_gripper")
    ]
    if len(requests) != 1:
        raise ValueError(f"need one issued motion in {directory.name}")
    (cmd,) = requests
    by_id = {e["id"]: e.get("value", {}) for e in log if e["kind"] == "result"}
    (accepted,) = [e["value"] for e in log if e.get("kind") == "result" and e["id"] == cmd["id"]]
    ident = accepted["action_id"]
    terminal = [
        e["value"]
        for e in log
        if isinstance(e.get("value"), dict)
        and e["value"].get("action_id") == ident
        and e["value"].get("state") in ("succeeded", "failed", "cancelled")
    ]
    if not terminal:
        raise ValueError(f"no terminal result for {ident}")
    # The policy records its command's start pose before preview. A second status
    # check can admit the same command, but it does not change those arguments.
    start_index = next((i for i, e in enumerate(log) if e.get("outcome") == "dispatch_observation"), len(log))
    statuses = [
        by_id[e["id"]] for e in log[:start_index] if e.get("tool") == "evo_status" and e["id"] < cmd["id"]
    ]
    start = statuses[-1]["state"]["positions"] if statuses else None
    return cmd, terminal[-1], start


def example(directory, entry, station):
    before = features(directory, "before", station)
    after = features(directory, "after", station)
    cmd, result, start = recorded_action(directory)
    if not before["capture_us"] * 1000 <= cmd["time_ns"] < after["capture_us"] * 1000:
        raise ValueError("action and camera exposures are out of order")
    # Historical one-shot openings can inform review, but must keep their tool semantics.
    action = policy.relative_action(
        cmd["tool"], cmd["arguments"], start or before["positions"], entry["phase"]
    )
    return dict(
        id=result["action_id"],
        phase=entry["phase"],
        action=action,
        command_reference="pre_command_feedback" if start else "capture_encoders",
        before=before,
        after=after,
        result={k: result[k] for k in ("action_id", "state", "physical_stop_verified")},
        journal_sha256=digest(directory / "events.jsonl"),
    )


def fit_approach(entries, root, station):
    """Teach free-space waypoints from achieved encoders and the corresponding views."""
    route = []
    for entry in entries:
        directory = root / entry["trial"]
        side = entry["arm"]
        cmd, result, _ = recorded_action(directory)
        if (
            side not in policy.SIDES
            or cmd["tool"] != "evo_move_joints"
            or not cmd["arguments"]["targets"]
            or not all(
                k in policy.JOINTS and k.startswith(side + "_") for k in cmd["arguments"]["targets"]
            )
            or not result.get("physical_stop_verified")
            or not (
                result["state"] == "succeeded"
                or (
                    result["state"] == "failed"
                    and result.get("reason") == "target tracking timeout"
                )
            )
        ):
            raise ValueError("approach waypoint needs a measured single-arm stop")
        before, after = [
            features(directory, timepoint, station) for timepoint in ("before", "after")
        ]
        if after["capture_us"] <= before["capture_us"] or after["serials"] != before["serials"]:
            raise ValueError("approach exposures do not match")
        route.append(
            dict(
                arm=side,
                joints=sorted(cmd["arguments"]["targets"]),
                name=directory.name,
                before=before,
                after=after,
                action_id=result["action_id"],
                recorded_result=result["state"],
                journal_sha256=digest(directory / "events.jsonl"),
            )
        )
    return route


def fit(manifest, root, output):
    spec = read(manifest)
    fit_landmarks(spec["station"], root)
    examples = []
    used = set()
    for entry in spec["examples"]:
        if entry["phase"] not in policy.PHASES or entry["effect"] not in ("achieved", "failed"):
            raise ValueError("invalid phase label")
        sample = example(root / entry["trial"], entry, spec["station"])
        if sample["id"] in used:
            raise ValueError("duplicate demonstration action")
        if entry["effect"] == "achieved" and (
            sample["result"]["state"] != "succeeded"
            or not sample["result"]["physical_stop_verified"]
        ):
            raise ValueError("positive reference requires completed motion and physical stop")
        used.add(sample["id"])
        examples.append(dict(**sample, effect=entry["effect"], trial=entry["trial"]))
    save(
        output,
        dict(
            schema="rax.towel-pixel-fold/1",
            source=signature(),
            manifest_sha256=digest(manifest),
            station=spec["station"],
            approach_route=fit_approach(spec.get("approach_route", []), root, spec["station"]),
            examples=examples,
            missing_phases=[
                p
                for p in policy.PHASES
                if not any(e["phase"] == p and e["effect"] == "achieved" for e in examples)
            ],
        ),
    )


def load(bundle):
    data = read(bundle)
    if data["schema"] != "rax.towel-pixel-fold/1" or data["source"] != signature():
        raise ValueError("policy source changed; fit a new revision")
    return data, policy.Policy(data["examples"], data.get("approach_route", ()))


def review(bundle, manifest, root, output):
    data, candidate = load(bundle)
    report = []
    trained = {e["id"] for e in data["examples"]}
    for entry in read(manifest)["examples"]:
        row = example(root / entry["trial"], entry, data["station"])
        outcome = candidate.evaluate(
            row["phase"], row["before"], row["after"], row["action"], row["result"]
        )
        report.append(
            dict(
                trial=entry["trial"],
                action_id=row["id"],
                phase=row["phase"],
                fit_member=row["id"] in trained,
                result=row["result"],
                outcome=outcome,
                observations=[s["id"] for s in (row["before"], row["after"])],
                left_stitch=[s["left_stitch"] for s in (row["before"], row["after"])],
                action=row["action"],
                actual_jaw_rad=[
                    sample["positions"].get(
                        row["action"].get("arguments", {}).get("side", "") + "_finger_joint1"
                    )
                    for sample in (row["before"], row["after"])
                ]
                if row["action"]["tool"] != "evo_move_joints"
                else None,
                before_hashes=row["before"]["hashes"],
                after_hashes=row["after"]["hashes"],
            )
        )
    save(output, dict(bundle_sha256=digest(bundle), mode="recorded_actions", reviews=report))


def shadow_recording(bundle, directory, output):
    """Bootstrap from one real before-frame; the historical action is invisible here."""
    data, candidate = load(bundle)
    if data["station"].get("metric"):
        raise ValueError("use replay on a metric policy journal with its FK samples")
    before = features(directory, "before", data["station"])
    save(
        output,
        dict(
            mode="shadow_recording",
            bundle_sha256=digest(bundle),
            observation_id=before["id"],
            hashes=before["hashes"],
            decision=candidate.predict(before),
        ),
    )


def replay(bundle, directory, output):
    """Rerun the candidate on archived inputs. A different proposal ends the trace."""
    data, candidate = load(bundle)
    metric = data["station"].get("metric")
    if metric:
        candidate = geometry.GeometryFold(metric["jaws"])
    records = []
    for step in sorted(directory.glob("step-*"), key=lambda p: int(p.name.split("-")[-1])):
        log = events(step)
        results = {e["id"]: e["value"] for e in log if e.get("kind") == "result"}
        calls = [e for e in log if e.get("tool") == "evo_fk" and e["id"] in results]

        def fk(q):
            for call in calls:
                if call["arguments"]["joints"] == q:
                    return results[call["id"]]["poses"]
            raise ValueError("no recorded FK result for requested configuration")

        before = features(step, "before", data["station"], fk if metric else None)
        proposal = (
            candidate.predict(before, lambda q: fk({**before["body_positions"], **q}))
            if metric
            else candidate.predict(before)
        )
        (decision,) = [json.loads(e["note"]) for e in log if e.get("outcome") == "pixel_policy"]
        row = dict(step=step.name, observation_id=before["id"], proposal=proposal)
        records.append(row)
        if decision["decision"] != proposal:
            row["outcome"] = "proposal_diverged"
            break
        if proposal["outcome"] == "observe_next":
            continue
        if proposal["outcome"] != "propose":
            break
        dispatched = [e for e in log if e.get("tool") == proposal["action"]["tool"]]
        if not dispatched:
            row["outcome"] = "unissued"
            preview_ids = {e["id"] for e in log if e.get("tool") == "evo_preview"}
            for e in log:
                if e.get("id") in preview_ids and e["kind"] == "error":
                    row.update(outcome="preview_refused", reason=e["error"])
                if e.get("outcome") == "preview_refused":
                    row.update(outcome="preview_refused", reason=e["note"])
                if e.get("outcome") == "dispatch_refused":
                    row.update(outcome="dispatch_refused", **json.loads(e["note"]))
            break
        if dispatched[0]["id"] not in results:
            row["outcome"] = "dispatch_unconfirmed"
            for e in log:
                if e.get("id") == dispatched[0]["id"] and e["kind"] == "error":
                    row.update(outcome="dispatch_error", reason=e["error"])
            break
        cmd, terminal, start = recorded_action(step)
        action = proposal["action"]
        if cmd["arguments"] != policy.arguments(action, start or before["positions"]):
            row["outcome"] = "different_issued_action"
            break
        candidate.on_action_issued(proposal, before, terminal["action_id"])
        after = features(step, "after", data["station"], fk if metric else None)
        row["outcome"] = candidate.on_result(after, terminal)
        if row["outcome"] not in ("achieved", "waypoint_skipped_no_progress"):
            break
    if not records:
        raise ValueError("no policy decisions in rollout")
    save(output, dict(bundle_sha256=digest(bundle), mode="policy_replay", steps=records))


def check_dispatch(trial, before, wrists, *, preview_positions=None):
    """Require current images and a measured pose that still matches the decision."""
    status = trial.value("evo_status")
    positions = (status.get("state") or {}).get("positions", {})
    monotonic_ns = time.monotonic_ns()
    ages_ns = {side: monotonic_ns - wrists[side]["capture_ns"] for side in policy.SIDES}
    ages_ns["head"] = time.time_ns() - before["capture_us"] * 1000
    detail = dict(
        stage="before_preview" if preview_positions is None else "after_preview",
        image_age_s={camera: age / 1e9 for camera, age in ages_ns.items()},
        feedback_fresh=status.get("feedback_fresh"),
        native_owner=status.get("owner"),
    )
    if not status.get("recording"):
        return positions, detail, "recorder_inactive"
    if status.get("feedback_fresh") is not True or status.get("active_action") is not None:
        return positions, detail, "fresh idle robot feedback is unavailable"
    if any(not 0 <= age <= MAX_DISPATCH_AGE_NS for age in ages_ns.values()):
        return positions, detail, "camera exposures are stale or future-dated"

    capture_positions = before["body_positions"]
    angular_drift = 0.0
    carriage_drift = 0.0
    for joint, captured in capture_positions.items():
        current = positions.get(joint)
        if type(current) not in (int, float) or not math.isfinite(current) or not math.isfinite(captured):
            return positions, detail, f"invalid measured position for {joint}"
        drift = abs(current - captured)
        if preview_positions is not None:
            drift = max(drift, abs(current - preview_positions[joint]))
        if joint == "carriage_joint":
            carriage_drift = drift
        else:
            angular_drift = max(angular_drift, drift)
    detail.update(pose_drift_rad=angular_drift, carriage_drift_m=carriage_drift)
    if angular_drift > MAX_JOINT_DRIFT_RAD or carriage_drift > MAX_CARRIAGE_DRIFT_M:
        return positions, detail, "measured pose changed since capture or preview"
    return positions, detail, None


def live(args):
    data, candidate = load(args.bundle)
    metric = data["station"].get("metric")
    if metric:
        candidate = geometry.GeometryFold(metric["jaws"])
    bundle_hash = digest(args.bundle)
    with Context() as ctx:
        for index in range(650):
            trial = TrialContext(ctx, args.output / f"step-{index:02}", workspace=args.workspace)
            try:

                def fk(positions):
                    return trial.value(
                        "evo_fk", joints=positions, links=["left_palm", "right_palm"]
                    )["poses"]

                def sample(when):
                    head = trial.value("evo_observe")
                    wrists = record_wrist_pair(
                        trial,
                        when,
                        head_observation_id=head["observation_id"],
                        left=args.left,
                        right=args.right,
                    )
                    if getattr(args, "sensors", None):
                        paired = {
                            side: dict(
                                wrist_sha256=ref["sha256"],
                                sample=at_capture(args.sensors, ref["capture_ns"]),
                            )
                            for side, ref in wrists.items()
                        }
                        save(trial.directory / ("proprio-" + when + ".json"), paired)
                    return features(trial.directory, when, data["station"], fk if metric else None), wrists

                before, wrists = sample("before")
                proposal = (
                    candidate.predict(before, lambda q: fk({**before["body_positions"], **q}))
                    if metric
                    else candidate.predict(before)
                )
                trial.annotate(
                    "pixel_policy",
                    json.dumps(
                        dict(
                            bundle_sha256=bundle_hash,
                            observation_id=before["id"],
                            decision=proposal,
                        )
                    ),
                )
                if (
                    args.execute
                    and getattr(args, "approach_only", False)
                    and proposal.get("phase") == "left.approach"
                    and proposal["outcome"] == "observe_next"
                ):
                    trial.annotate("phase_boundary", "left.approach")
                    return dict(
                        outcome="approach_complete",
                        phase=proposal["phase"],
                        observation_id=before["id"],
                    )
                if (
                    getattr(args, "approach_only", False)
                    and proposal.get("phase") != "left.approach"
                ):
                    return proposal
                if proposal["outcome"] == "observe_next" and args.execute:
                    if proposal["phase"] == "inspect":
                        time.sleep(0.25)
                    continue
                if proposal["outcome"] != "propose" or not args.execute:
                    return proposal
                # RAX acquires the operator's lease on the first dispatched action.
                # Native status can show owner=null and armed=false until then.
                positions, detail, refusal = check_dispatch(trial, before, wrists)
                if refusal:
                    trial.annotate("dispatch_refused", json.dumps({**detail, "reason": refusal}))
                    outcome = "recorder_inactive" if refusal == "recorder_inactive" else "dispatch_refused"
                    return dict(outcome=outcome, phase=proposal["phase"], reason=refusal)
                trial.annotate("dispatch_observation", json.dumps(detail))
                action = proposal["action"]
                request = policy.arguments(action, positions)
                tool = action["tool"]
                try:
                    preview = trial.value("evo_preview", action={"kind": tool[4:], **request})
                except RuntimeError as error:
                    return dict(
                        outcome="preview_refused", phase=proposal["phase"], reason=str(error)
                    )
                if preview.get("valid") is not True:
                    reason = json.dumps(preview)
                    trial.annotate("preview_refused", reason)
                    return dict(outcome="preview_refused", phase=proposal["phase"], reason=reason)
                _, detail, refusal = check_dispatch(trial, before, wrists, preview_positions=positions)
                if refusal:
                    trial.annotate("dispatch_refused", json.dumps({**detail, "reason": refusal}))
                    return dict(outcome="dispatch_refused", phase=proposal["phase"], reason=refusal)
                try:
                    accepted = trial.value(tool, **request)
                except RuntimeError as error:
                    return dict(
                        outcome="dispatch_error", phase=proposal["phase"], reason=str(error)
                    )
                try:
                    candidate.on_action_issued(proposal, before, accepted["action_id"])
                    result = Evo(trial).wait(accepted)
                except BaseException:
                    Evo(ctx)._stop_and_wait(accepted["action_id"])
                    raise
                after, _ = sample("after")
                effect = candidate.on_result(after, result)
                trial.annotate(
                    "pixel_effect",
                    json.dumps(
                        dict(effect=effect, after=after["id"], action_id=accepted["action_id"])
                    ),
                )
                if effect not in ("achieved", "waypoint_skipped_no_progress"):
                    return dict(
                        outcome=effect, phase=proposal["phase"], action_id=accepted["action_id"]
                    )
            finally:
                trial.close()
    return dict(outcome="episode_budget_exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("fit", "review"):
        p = sub.add_parser(mode)
        if mode == "review":
            p.add_argument("bundle", type=Path)
        p.add_argument("manifest", type=Path)
        p.add_argument("root", type=Path)
        p.add_argument("output", type=Path)
    for mode in ("shadow-recording", "replay"):
        p = sub.add_parser(mode)
        for key in ("bundle", "directory", "output"):
            p.add_argument(key, type=Path)
    p = sub.add_parser("run")
    for arg in ("bundle", "workspace", "left", "right", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--sensors", type=Path, help="synchronized RAX trial joint JSONL for contact comparison"
    )
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--approach-only",
        action="store_true",
        help="Run only the recorded left approach. End the episode before operating a jaw.",
    )
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.manifest, args.root, args.output)
    elif args.mode == "review":
        review(args.bundle, args.manifest, args.root, args.output)
    elif args.mode == "shadow-recording":
        shadow_recording(args.bundle, args.directory, args.output)
    elif args.mode == "replay":
        replay(args.bundle, args.directory, args.output)
    else:
        print(json.dumps(live(args), allow_nan=False))


if __name__ == "__main__":
    main()
