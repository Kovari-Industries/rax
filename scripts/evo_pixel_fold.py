"""Fit, review, or execute the same Evo towel policy from recorded RGB-D and joints."""

import argparse
import hashlib
import json
import math
from contextlib import closing, nullcontext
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
from api import towel_evidence, towel_phases
from api import towel_pixel_policy as policy
from api import towel_fold_geometry as geometry
from api import towel_planner, towel_reset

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
            Path(policy.__file__), Path(towel_evidence.__file__), Path(towel_phases.__file__),
            Path(geometry.__file__),
            Path(towel_planner.__file__),
            Path(towel_reset.__file__), Path(policy.__file__).with_name("evo_kinematics.py"),
            Path(policy.__file__).with_name("evo.py"),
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


def outline_and_crop(head, station, evidence=None):
    h, w = head.shape[:2]
    table = np.float32(station["head_table_far_to_near"]) * [w, h]
    canonical = np.float32([[0, 0], [319, 0], [319, 199], [0, 199]])
    M = cv2.getPerspectiveTransform(table.astype(np.float32), canonical)
    top = cv2.warpPerspective(head, M, (320, 200))
    if "cloth_hsv_range" in station:
        low, high = station["cloth_hsv_range"]
        mask = cv2.inRange(cv2.cvtColor(top, cv2.COLOR_BGR2HSV), tuple(low), tuple(high))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    else:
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
        if evidence is not None:
            evidence.update(cloth_visible=False, image_area=mask.size)
        return None, top
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if evidence is not None:
        evidence.update(cloth_visible=area / mask.size >= station.get("min_cloth_fraction", .005), image_area=mask.size)
        if evidence["cloth_visible"]:
            evidence["cloth_contour"] = cv2.approxPolyDP(c, 1., True).reshape(-1, 2).tolist()
        if evidence["cloth_visible"] and "table_bounds" in station:
            # Rectified image order is far-left, far-right, near-right, near-left.
            bounds = towel_reset._bounds(station["table_bounds"])
            length, width = np.diff(bounds, axis=1).ravel()
            x, y, w, h = cv2.boundingRect(c)
            evidence["table_margins_m"] = dict(front=(199 - (y+h-1)) * length / 199,
                far=y * length / 199, left=x * width / 319, right=(319 - (x+w-1)) * width / 319)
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


def features(directory, when, station, fk=None, *, image_override=None):
    ident, head, camera, refs = read_capture(directory, when)
    positions = camera["capture_time_state"]["positions"]
    if abs(camera["capture_time_state"]["source_us"] - camera["capture_us"]) > 100_000:
        raise ValueError("head and encoder exposures differ by over 100 ms")
    if image_override is not None:
        head = image_override["head"]
    cloth_evidence = {}
    outline, top = outline_and_crop(head, station, cloth_evidence)
    obs = dict(
        **cloth_evidence,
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
        color, depth = wrist(directory, ref) if image_override is None else image_override[side]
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
    # Convert the bare strip in the rectified table image to metres along +X.
    if outline is not None and all(k in obs["points"] for k in towel_reset.CORNERS):
        near, far = (np.mean([obs["points"][edge + "_" + s] for s in policy.SIDES], axis=0)
                     for edge in ("near", "far"))
        depth_px = np.mean(np.array(outline)[:2, 1]) - np.mean(np.array(outline)[2:, 1])
        if depth_px > 1 and far[0] > near[0]:
            obs["bare_front_margin_m"] = float((top.shape[0] - 1 - max(p[1] for p in outline))
                                              * (far[0] - near[0]) / depth_px)
    return obs


def recorded_action(directory, request_id=None):
    log = events(directory)
    requests = [
        e for e in log if e.get("tool") in ("evo_move_joints", "evo_set_grip", "evo_gripper")
        and (request_id is None or e["id"] == request_id)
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


def replay_adjusted_action(proposal, positions, log, cmd):
    """Recompute the smaller step using only preview replies recorded before dispatch."""
    prefix = log[:next(i for i, e in enumerate(log) if e.get("tool") and e["id"] == cmd["id"])]
    start = max((i for i, e in enumerate(prefix) if e.get("outcome") == "dispatch_observation"), default=-1)
    prefix = prefix[start+1:]
    replies = {e["id"]: e for e in prefix if e.get("kind") in ("result", "error")}
    calls = iter(e for e in prefix if e.get("tool") in ("evo_preview", "evo_capabilities"))

    def reply(tool, arguments):
        call = next(calls)
        if call["tool"] != tool or call["arguments"] != arguments:
            raise ValueError("recorded preview differs")
        result = replies[call["id"]]
        if result["kind"] == "error":
            raise MotionRefusal(result["error"])
        return result["value"]

    def preview(attempt):
        request = policy.arguments(attempt, positions)
        value = reply("evo_preview", dict(action={"kind": attempt["tool"][4:], **request}))
        if value.get("valid") is not True:
            raise MotionRefusal(json.dumps(value))
        if request != cmd["arguments"]:
            raise ValueError("accepted preview differs from issued command")

    try:
        _, action = choose_preview(proposal["action"], positions, True, preview,
            lambda: reply("evo_capabilities", {}).get("model", {}).get("limits", {}), lambda reason: None)
    except (KeyError, StopIteration, MotionRefusal, ValueError):
        return None
    return action if next(calls, None) is None else None


def replay(bundle, directory, output, *, freeze_first_vision=False):
    """Rerun the candidate on archived inputs. A different proposal ends the trace."""
    data, candidate = load(bundle)
    metric = data["station"].get("metric")
    if metric:
        candidate = geometry.GeometryFold(metric["jaws"])
    records = []
    limits = towel_phases.PhaseBudget(clock=lambda: 0.)  # Replay the recorded decisions without wall-clock delays.
    frozen_frames = None
    source_observation = None
    for step in sorted(directory.glob("step-*"), key=lambda p: int(p.name.split("-")[-1])):
        log = events(step)
        results = {e["id"]: e["value"] for e in log if e.get("kind") == "result"}
        calls = [e for e in log if e.get("tool") == "evo_fk" and e["id"] in results]

        def fk(q):
            q = towel_reset.apply_wrist_model_map(q, data["station"].get("wrist_model_map"))
            for call in calls:
                if call["arguments"]["joints"] == q:
                    return results[call["id"]]["poses"]
            raise ValueError("no recorded FK result for requested configuration")

        def frame(when):
            nonlocal frozen_frames, source_observation
            dirs = [step / f"{when}-retry-{e['note']}" for e in log if e.get("outcome") == when + "_retry"]
            folder = dirs[-1] if dirs else step
            if when == "after" and any(e.get("outcome") == "effect_view" for e in log):
                folder = step / "after-effect"
            if freeze_first_vision and frozen_frames is None:
                source_observation, head, _, refs = read_capture(folder, when)
                frozen_frames = {side: wrist(folder, ref) for side, ref in refs.items()}
                frozen_frames["head"] = head
            if frozen_frames is not None:
                return features(folder, when, data["station"], fk if metric else None, image_override=frozen_frames)
            return features(folder, when, data["station"], fk if metric else None)

        decisions = [json.loads(e["note"]) for e in log if e.get("outcome") == "pixel_policy"]
        if not decisions:
            if any(e.get("outcome") in ("startup_robot_ready", "startup_thermal_rest") for e in log):
                # The policy starts its first decision on the next measured frame.
                records.append(dict(step=step.name, outcome="recorded_startup_adjustment"))
                continue
            records.append(dict(step=step.name, outcome="decision_unavailable"))
            break
        decision, = decisions
        if metric:
            candidate.allow_recovery = decision.get("campaign_trial") is not None
        before = frame("before")
        if metric:
            limits.enter(towel_phases.fold_phase(candidate))
        proposal = (
            candidate.predict(before, lambda q: fk({**before["body_positions"], **q}))
            if metric
            else candidate.predict(before)
        )
        if metric and candidate.initial and limits.phase == "observe" and proposal["outcome"] == "propose":
            limits.enter("grasp")

        def recorded_retry(effect):
            if not metric or not candidate.allow_recovery:
                return False
            if not any(e.get("outcome") == "physical_retry" and e["note"] == effect for e in log):
                return False
            if not limits.take("retry"):
                return False
            if limits.phase == "grasp" and not candidate.recovery:
                candidate.start_recovery(effect)
            elif limits.phase in ("fold_place", "release_withdraw"):
                candidate.failure = None
            else:
                return False
            row["retry"] = effect
            return True

        row = dict(step=step.name, observation_id=before["id"], proposal=proposal)
        records.append(row)
        if decision["decision"] != proposal:
            row["outcome"] = "proposal_diverged"
            break
        if any(e.get("outcome") == "interrupted_action" for e in log):
            row["outcome"] = "interrupted_action"
            break
        if proposal["outcome"] == "observe_next":
            continue
        if proposal["outcome"] != "propose":
            if recorded_retry(proposal["outcome"]):
                continue
            if metric and any(e.get("outcome") == "ambiguity_view" and e["note"] == proposal["outcome"]
                              for e in log) and limits.take("ambiguity"):
                continue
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
        effect_ids = {json.loads(e["note"])["action_id"] for e in log if e.get("outcome") == "pixel_effect"}
        primary = [cmd for cmd in dispatched if results.get(cmd["id"], {}).get("action_id") in effect_ids]
        if primary:
            dispatched = primary
        elif any(e.get("outcome") in ("clearance_retract", "carriage_recovery") for e in log):
            row["outcome"] = "recovery_motion"
            break
        if dispatched[0]["id"] not in results:
            row["outcome"] = "dispatch_unconfirmed"
            for e in log:
                if e.get("id") == dispatched[0]["id"] and e["kind"] == "error":
                    row.update(outcome="dispatch_error", reason=e["error"])
            break
        cmd, terminal, start = recorded_action(step, request_id=dispatched[0]["id"])
        action = proposal["action"]
        positions = start or before["positions"]
        issued = proposal
        if cmd["arguments"] != policy.arguments(action, positions):
            adjusted = (replay_adjusted_action(proposal, positions, log, cmd)
                        if metric and candidate.allow_recovery else None)
            if adjusted is None:
                row["outcome"] = "different_issued_action"
                break
            row["issued_action"] = adjusted
            issued = dict(proposal, action=adjusted)
        candidate.on_action_issued(issued, before, terminal["action_id"])
        after = frame("after")
        row["outcome"] = candidate.on_result(after, terminal)
        if row["outcome"] not in ("achieved", "waypoint_skipped_no_progress", "tracking_timeout_progress"):
            if recorded_retry(row["outcome"]):
                continue
            break
    if not records:
        raise ValueError("no policy decisions in rollout")
    save(output, dict(bundle_sha256=digest(bundle), mode="policy_replay", steps=records,
                      frozen_vision_source=source_observation))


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


def cached_fk(trial, station=None):
    cache = {}

    def fk(positions):
        model_map = (station or {}).get("wrist_model_map")
        if model_map:
            positions = towel_reset.apply_wrist_model_map(positions, model_map)
        key = tuple(sorted(positions.items()))
        if key not in cache:
            cache[key] = trial.value("evo_fk", joints=positions, links=["left_palm", "right_palm"])["poses"]
        return cache[key]

    return fk


def sample_frame(trial, args, station, fk, when):
    head = trial.value("evo_observe")
    wrists = record_wrist_pair(
        trial,
        when,
        head_observation_id=head["observation_id"],
        head_cameras=head.get("cameras"),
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
    return features(trial.directory, when, station, fk if station.get("metric") else None), wrists


class FrameUnavailable(RuntimeError):
    pass


def campaign_frame(trial, args, station, fk, when, *, phase_budget, newer_than=None):
    for retry in range(2):
        source = (closing(TrialContext(trial.context, trial.directory / f"{when}-retry-{retry}",
                                      workspace=args.workspace)) if retry else nullcontext(trial))
        with source as view:
            try:
                sample = sample_frame(view, args, station, fk, when)
                obs, _ = sample
                if newer_than and (obs["id"] == newer_than["id"] or obs["capture_us"] <= newer_than["capture_us"]):
                    raise ValueError("same exposure after motion")
                if retry:
                    trial.annotate(when + "_retry", str(retry))
                return sample
            except (ValueError, RuntimeError) as exc:
                if not any(word in str(exc).lower() for word in (
                        "stale", "unsynchronized", "predates", "exposures differ", "common capture time",
                        "missing fresh registered wrist", "fresh wrist exposures", "same exposure after motion")):
                    raise
                trial.annotate("frame_refused", str(exc))
                if retry or not phase_budget.take("ambiguity"):
                    raise FrameUnavailable(str(exc)) from exc


def reset_placement(trial, args, data, *, guarded, target_xy=None, reason="between_trials",
                    reference_outline=None, placement_index=None, flat_reference=None, observe_only=False):
    station = data["station"]
    metric = station.get("metric") or {}
    if reference_outline is None:
        reference_outline = next((e["before"]["outline"] for e in data["examples"]
                                  if e["phase"] == "left.approach" and e["before"].get("outline")), None)
    index = 0
    fk = cached_fk(trial)

    def observe():
        nonlocal index, fk
        index += 1
        with closing(TrialContext(trial.context, trial.directory / f"view-{index}", workspace=args.workspace)) as view:
            fk = cached_fk(trial)
            def measured_fk(q):
                return fk(towel_reset.apply_wrist_model_map(q, station.get("wrist_model_map")))
            obs, _ = sample_frame(view, args, station, measured_fk, "before")
        if placement_index is not None:
            obs["placement_index"] = placement_index
        if flat_reference:
            obs["flat_reference"] = flat_reference
        obs["reference_outline"] = reference_outline if reference_outline is not None else station.get("reference_outline")
        for name in ("expected_aspect", "flat_depth_m", "reach_bounds", "table_bounds"):
            if name in metric or name in station:
                obs[name] = metric.get(name, station.get(name))
        return obs

    if observe_only:
        limits = getattr(args, "phase_budget", None) or towel_phases.PhaseBudget()
        return towel_reset.observe_start(observe, metric.get("reach_bounds", station.get("reach_bounds")),
                                        metric.get("jaws", {}), limits)
    return towel_reset.autonomous_reset(trial, observe, lambda q: fk(q), jaws=metric.get("jaws", {}),
                                        reach_bounds=metric.get("reach_bounds", station.get("reach_bounds")), target_xy=target_xy,
                                        guarded=guarded, reason=reason, wrist_model_map=station.get("wrist_model_map"),
                                        rest_targets=station.get("rest_targets"), flatten_method=station.get("flatten_method", "spread"))


TRANSIENT_DISPATCH = {"camera exposures are stale or future-dated",
                      "measured pose changed since capture or preview"}


class DispatchRefusal(RuntimeError):
    pass


class MotionRefusal(RuntimeError):
    pass


def reach_refusal(reason):
    return any(word in reason.lower() for word in ("reach", "workspace", "ik", "kinematic"))


def checked_request(trial, before, wrists, tool, request, positions):
    try:
        preview = trial.value("evo_preview", action={"kind": tool[4:], **request})
    except (RuntimeError, ValueError) as exc:
        trial.annotate("preview_refused", str(exc))
        raise MotionRefusal(str(exc)) from exc
    if preview.get("valid") is not True:
        trial.annotate("preview_refused", json.dumps(preview))
        raise MotionRefusal(json.dumps(preview))
    _, detail, reason = check_dispatch(trial, before, wrists, preview_positions=positions)
    if reason:
        trial.annotate("dispatch_refused", json.dumps({**detail, "reason": reason}))
        raise DispatchRefusal(reason)
    try:
        limits = getattr(trial, "phase_budget", None)
        if limits:
            limits.check()
        return trial.value(tool, **request)
    except ValueError as exc:
        # Direct native contexts use EvoRefused (ValueError); MCP wraps it in RuntimeError.
        raise RuntimeError(str(exc)) from exc


def issue_proposal(trial, before, wrists, action, campaign):
    positions, detail, reason = check_dispatch(trial, before, wrists)
    if reason:
        trial.annotate("dispatch_refused", json.dumps({**detail, "reason": reason}))
        raise DispatchRefusal(reason)
    trial.annotate("dispatch_observation", json.dumps(detail))
    def dispatch(attempt):
        return checked_request(trial, before, wrists, action["tool"], policy.arguments(attempt, positions), positions)

    accepted, attempted = choose_preview(action, positions, campaign, dispatch,
        lambda: trial.value("evo_capabilities").get("model", {}).get("limits", {}),
        lambda reason: trial.annotate("motion_refused", reason))
    if attempted != action:
        trial.annotate("revised_preview", json.dumps(attempted))
    return accepted, attempted


def choose_preview(action, positions, campaign, dispatch, get_limits, refused):
    deltas = action.get("deltas_rad")
    scales = (1.0, 0.5, 0.25) if campaign and deltas else (1.0,)
    refusal = ""
    for scale in scales:
        attempt = dict(action, deltas_rad={k: v * scale for k, v in deltas.items()}) if deltas else action
        try:
            return dispatch(attempt), attempt
        except DispatchRefusal:
            raise
        except RuntimeError as exc:
            refusal = str(exc)
            refused(refusal)
            if not campaign or not isinstance(exc, MotionRefusal):
                raise
    if "joint" in refusal.lower() and "limit" in refusal.lower() and deltas:
        limits = get_limits()
        if not deltas.keys() <= limits.keys():
            raise MotionRefusal(refusal)
        projected = {}
        for k, d in deltas.items():
            q = positions[k]
            limit = limits[k]
            target = np.clip(q + 0.25 * d, limit["lower"], limit["upper"])
            if abs(target - q) > 1e-6:
                projected[k] = float(target - q)
        if projected and projected != attempt["deltas_rad"]:
            attempt = dict(action, deltas_rad=projected)
            return dispatch(attempt), attempt
    raise MotionRefusal(refusal)


def motion_limit(reason):
    return reach_refusal(reason) or any(w in reason.lower() for w in ("limit", "collision", "authority"))


def wait_issued(trial, accepted):
    try:
        limits = getattr(trial, "phase_budget", None)
        timeout = max(.001, min(40., limits.remaining())) if limits else 40.
        return Evo(trial).wait(accepted, timeout_s=timeout)
    except (RuntimeError, TimeoutError, OSError):
        return Evo(trial.context)._stop_and_wait(accepted["action_id"])
    except BaseException:
        Evo(trial.context)._stop_and_wait(accepted["action_id"])
        raise


def restore_grips(trial, after, arms, jaws, insertion_bonus_m=0.0):
    pts = after["points"]
    for arm in arms:
        if not geometry.at_pad(pts, arm, insertion_bonus_m):
            return False
    for arm in arms:
        ok, result, reason = towel_reset.preview_and_execute(trial, "evo_set_grip",
            dict(side=arm, position_rad=jaws[arm]["close"], retain=True))
        trial.annotate("restore_grip", json.dumps(dict(side=arm, result=result, reason=reason)))
        if not ok:
            return False
    return True


def live(args, context=None, campaign_trial=None):
    data, candidate = load(args.bundle)
    metric = data["station"].get("metric")
    if metric:
        candidate = geometry.GeometryFold(metric["jaws"], recover=campaign_trial is not None)
    bundle_hash = digest(args.bundle)
    recovering = campaign_trial is not None and bool(metric)
    bounds = (metric or {}).get("reach_bounds", data["station"].get("reach_bounds"))
    capture = sample_frame if campaign_trial is None else campaign_frame
    first_divergence = None
    limits = getattr(args, "phase_budget", None) or towel_phases.PhaseBudget()
    paused = resumed = False
    completed_pauses = None
    startup_ready = False
    thermal_phase = None
    interrupted_targets = None
    contradiction = None

    def recover(reason):
        if not recovering or limits.phase != "grasp" or candidate.recovery or not limits.take("retry"):
            return False
        note(reason)
        trial.annotate("physical_retry", reason)
        candidate.start_recovery(reason)
        return True

    def end(outcome, verdict="unknown", **evidence):
        return dict(outcome=outcome, fold_verdict=verdict, first_divergence=first_divergence,
                    contradiction=contradiction, phase_budget=limits.visits, **evidence)

    def note(reason):
        nonlocal first_divergence
        if first_divergence is None:
            first_divergence = reason
        trial.annotate("divergence", reason)

    with (nullcontext(context) if context is not None else Context()) as ctx:
        index = 0
        while campaign_trial is not None or index < 650:
            if campaign_trial is not None:
                budget = ctx.value("status")["towel_campaign"]
                paused = False
                while budget["cooldown"]:
                    paused = True
                    try:
                        limits.enter(limits.phase)
                    except towel_phases.PhaseExpired:
                        return end("phase_deadline", phase=limits.phase)
                    time.sleep(min(5., max(0., limits.remaining())))
                    budget = ctx.value("status")["towel_campaign"]
                if not budget["trial"] or budget["trial"]["id"] != campaign_trial or budget["remaining_active_s"] <= 0:
                    return end("attempt_ended")
                resumed = completed_pauses is not None and budget["pauses_completed"] != completed_pauses
                completed_pauses = budget["pauses_completed"]
            trial = TrialContext(ctx, args.output / f"step-{index:02}", workspace=args.workspace)
            index += 1
            try:
                limits.enter(towel_phases.fold_phase(candidate) if metric else "grasp")
                trial.phase_budget = limits
                options = {"phase_budget": limits} if campaign_trial is not None else {}
                fk = cached_fk(trial, data["station"])
                before, wrists = capture(trial, args, data["station"], fk, "before", **options)
                limits.check()
                phase_key = (limits.phase, candidate.phase) if metric else candidate.index
                new_phase = phase_key != thermal_phase
                # For a standalone nonmetric run, check at the first transition.
                check_thermal = bool(metric or campaign_trial is not None or thermal_phase is not None)
                thermal_phase = phase_key
                if args.execute and new_phase and check_thermal:
                    campaign = budget if campaign_trial is not None else (ctx.value("status").get("towel_campaign") or {})
                    if towel_reset.thermal_rest_needed(campaign.get("thermal")):
                        if not metric:
                            return end("thermal_reset_required", phase=limits.phase)
                        station = data["station"]
                        table = metric.get("table_bounds", station.get("table_bounds"))
                        before["table_bounds"] = table
                        view_index = 0

                        def rest_view():
                            nonlocal view_index
                            view_index += 1
                            folder = trial.directory / f"thermal-view-{view_index}"
                            with closing(TrialContext(ctx, folder, workspace=args.workspace)) as view:
                                frame, _ = capture(view, args, station, fk, "before", **options)
                            frame["table_bounds"] = table
                            return frame

                        rest = towel_reset.ensure_thermal_headroom(
                            trial, rest_targets=station.get("rest_targets"), wrist_model_map=station.get("wrist_model_map"),
                            obs=before, jaws=metric["jaws"], observe_fn=rest_view)
                        if rest["cooled"]:
                            if startup_ready or candidate.initial:
                                return end("thermal_rest_interrupted_fold", phase=limits.phase)
                            trial.annotate("startup_thermal_rest", json.dumps(rest))
                            continue
                if args.execute and not startup_ready:
                    robot_adj = towel_reset.ensure_robot_ready(trial, obs=before)
                    startup_ready = True
                    if robot_adj["adjusted"]:
                        trial.annotate("startup_robot_ready", json.dumps(robot_adj["moved_joints"]))
                        continue
                if paused or resumed:
                    candidate.clear_pending()
                    if recovering and candidate.steps[candidate.phase][1] not in ("withdraw", "inspect"):
                        return end("interrupted_phase", observation_id=before["id"])
                    if recovering:
                        candidate.resume_after_pause(before)
                if recovering and candidate.initial is None and not candidate.recovery:
                    placement = towel_reset.assess_towel(before, reach_bounds=bounds)
                    if placement["state"] in ("needs_reposition", "flat_out_of_bounds", "folded"):
                        return end("start_state_failed", "failed", observation_id=before["id"], reason=placement["reason"])
                try:
                    proposal = (candidate.predict(before, lambda q: fk({**before["body_positions"], **q}))
                                if metric else candidate.predict(before))
                except ValueError as exc:
                    if not recovering or not motion_limit(str(exc)):
                        raise
                    side, phase = candidate.steps[candidate.phase]
                    proposal = dict(outcome="motion_refused", side=side, phase=phase, reason=str(exc))
                if interrupted_targets is not None and proposal["outcome"] in ("propose", "observe_next"):
                    targets, prior_id = interrupted_targets
                    interrupted_targets = None
                    measured = before["positions"]
                    if not all(j in measured for j in targets):
                        return end("withdrawal_unseen", phase=limits.phase, observation_id=before["id"])
                    next_joints = proposal.get("action", {}).get("deltas_rad", {})
                    if any(abs(measured[j] - targets[j]) > .004 for j in targets.keys() & next_joints.keys()):
                        contradiction = dict(effect="withdrawal_incomplete", phase="withdraw",
                                             before=prior_id, after=before["id"])
                        if not limits.take("retry"):
                            return end("withdrawal_incomplete", "failed", phase=limits.phase, observation_id=before["id"])
                        trial.annotate("physical_retry", "withdrawal_incomplete")
                if metric and limits.phase == "observe" and candidate.initial and proposal["outcome"] == "propose":
                    limits.enter("grasp")
                trial.annotate(
                    "pixel_policy",
                    json.dumps(
                        dict(
                            bundle_sha256=bundle_hash,
                            observation_id=before["id"],
                            decision=proposal,
                            campaign_trial=campaign_trial,
                        )
                    ),
                )
                if metric and candidate.initial and proposal.get("phase") in ("carry", "release", "withdraw", "inspect"):
                    gaps = towel_evidence.landing_gaps(candidate.initial[0], before["points"])
                    trial.annotate("hem_gap_m", json.dumps(dict(observation=before["id"], gaps=gaps)))
                if campaign_trial is not None:
                    phase = proposal.get("phase", proposal["outcome"])
                    ctx.value("towel_checkpoint", ident=campaign_trial, phase=phase)
                    outcome = proposal["outcome"]
                    if outcome == "folded":
                        if metric:
                            proposal["flat_reference"] = {k: candidate.initial[0][k].tolist() for k in towel_reset.CORNERS}
                        return dict(proposal, observation_id=before["id"], first_divergence=first_divergence,
                                    contradiction=contradiction, phase_budget=limits.visits)
                    if outcome in ("landmarks_unseen", "flat_towel_unseen", "recovery_view_required",
                                   "new_observation_required", "settling_unconfirmed", "bare_table_contact_unconfirmed",
                                   "invalid_landmarks", "laydown_unconfirmed", "hem_laydown_unconfirmed"):
                        note(outcome)
                        if limits.take("ambiguity"):
                            trial.annotate("ambiguity_view", outcome)
                            continue
                        return end(outcome, phase=phase, observation_id=before["id"])
                    if outcome in ("retention_lost", "insertion_unconfirmed", "material_travel_unconfirmed",
                                   "cloth_supported_before_alignment", "alignment_unconfirmed"):
                        contradiction = dict(effect=outcome, after=before["id"], phase=phase,
                                             side=proposal.get("arm", proposal.get("side")))
                        if recover(outcome):
                            continue
                        return end(outcome, "failed", phase=phase, observation_id=before["id"])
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
                if proposal["outcome"] not in ("propose", "motion_refused") or not args.execute:
                    return dict(proposal, first_divergence=first_divergence) if campaign_trial is not None else proposal
                action = proposal.get("action", {})
                try:
                    if proposal["outcome"] == "motion_refused":
                        raise MotionRefusal(proposal["reason"])
                    limits.check()
                    accepted, attempted = issue_proposal(trial, before, wrists, action, campaign_trial is not None)
                except DispatchRefusal:
                    raise
                except RuntimeError as exc:
                    if campaign_trial is not None and ctx.value("status")["towel_campaign"]["cooldown"]:
                        note(str(exc))
                        continue
                    return end("preview_refused" if isinstance(exc, MotionRefusal) else "dispatch_error",
                               phase=proposal["phase"], reason=str(exc), observation_id=before["id"])
                try:
                    issued = dict(proposal, action=attempted) if metric else proposal
                    candidate.on_action_issued(issued, before, accepted["action_id"])
                except BaseException:
                    Evo(ctx)._stop_and_wait(accepted["action_id"])
                    raise
                result = wait_issued(trial, accepted)
                if campaign_trial is not None and ctx.value("status")["towel_campaign"]["cooldown"]:
                    if metric and proposal["phase"] == "withdraw":
                        if not result.get("physical_stop_verified"):
                            return end("stop_unconfirmed", phase=limits.phase)
                        interrupted_targets = ({j: before["positions"][j] + d for j, d in
                                                attempted["deltas_rad"].items()}, before["id"])
                    candidate.clear_pending()
                    trial.annotate("interrupted_action", json.dumps(result))
                    note(result.get("reason") or "robot stopped")
                    continue
                freshness = {"newer_than": before} if campaign_trial is not None else {}
                after, _ = capture(trial, args, data["station"], fk, "after", **options, **freshness)
                limits.check()
                if metric and proposal["phase"] in ("lift", "pull", "carry"):
                    arms = policy.SIDES if proposal["side"] == "pair" else (proposal["side"],)
                    required = {k for arm in arms for k in ("near_"+arm, arm+"_tip")}
                    if required - after["points"].keys() and limits.take("ambiguity"):
                        with closing(TrialContext(ctx, trial.directory / "after-effect", workspace=args.workspace)) as view:
                            after, _ = capture(view, args, data["station"], fk, "after", **options,
                                               **({"newer_than": after} if campaign_trial is not None else {}))
                        trial.annotate("effect_view", "after-effect")
                        limits.check()
                effect = candidate.on_result(after, result)
                trial.annotate(
                    "pixel_effect",
                    json.dumps(
                        dict(effect=effect, after=after["id"], action_id=accepted["action_id"])
                    ),
                )
                if recovering and towel_reset.tracking_timeout(result):
                    arms = [] if proposal["phase"] == "recover_open" else candidate.holding_arms(after)
                    # An open/release or a move of the free hand can also clear the other grip.
                    if effect in ("tracking_timeout_holding", "tracking_timeout_progress", "achieved"):
                        if any(k not in after["points"] for arm in arms for k in ("near_"+arm, arm+"_tip")):
                            return end("retention_unseen", phase=phase, observation_id=after["id"])
                        if not all(geometry.at_pad(after["points"], arm, candidate.insertion_bonus_m) for arm in arms):
                            contradiction = dict(effect="retention_lost", before=before["id"], after=after["id"], phase=phase, side=proposal.get("side"))
                            if recover("tracking_timeout_slip"):
                                continue
                            return end("tracking_timeout_slip", "failed", phase=phase, observation_id=after["id"])
                        if arms:
                            if not limits.take("retry") or not restore_grips(trial, after, arms, metric["jaws"],
                                                                             candidate.insertion_bonus_m):
                                return end("retention_unconfirmed", phase=phase, observation_id=after["id"])
                        if effect == "tracking_timeout_holding":
                            if proposal["phase"] == "close":
                                candidate.advance()
                            continue
                if effect not in ("achieved", "waypoint_skipped_no_progress", "tracking_timeout_progress"):
                    observed_failure = effect in ("retention_unconfirmed", "material_travel_unconfirmed",
                                                  "tracking_timeout_no_progress", "jaw_opening_unconfirmed",
                                                  "no_measured_motion", "closure_unconfirmed")
                    if observed_failure:
                        contradiction = dict(effect=effect, before=before["id"], after=after["id"], phase=proposal["phase"], side=proposal.get("side"))
                        if recover(effect):
                            continue
                        if (limits.phase in ("fold_place", "release_withdraw") and
                                effect in ("jaw_opening_unconfirmed", "no_measured_motion", "tracking_timeout_no_progress")
                                and limits.take("retry")):
                            trial.annotate("physical_retry", effect)
                            candidate.failure = None  # Recompute from a fresh measured pose.
                            continue
                    return end(effect, "failed" if observed_failure else "unknown", phase=proposal["phase"],
                               action_id=accepted["action_id"], observation_id=after["id"])
            except towel_phases.PhaseExpired:
                return end("phase_deadline", phase=limits.phase)
            except DispatchRefusal as exc:
                if campaign_trial is not None and str(exc) in TRANSIENT_DISPATCH and limits.take("ambiguity"):
                    continue
                return end("recorder_inactive" if str(exc) == "recorder_inactive" else "dispatch_refused",
                           phase=limits.phase, reason=str(exc))
            except FrameUnavailable as exc:
                candidate.clear_pending()
                note(str(exc))
                if ctx.value("status")["towel_campaign"]["cooldown"]:
                    continue
                return end("observation_unconfirmed", phase=limits.phase, reason=str(exc))
            except (OSError, RuntimeError, ValueError, TimeoutError) as error:
                if campaign_trial is not None and ctx.value("status")["towel_campaign"]["cooldown"]:
                    candidate.clear_pending()
                    note(str(error))
                    continue
                raise
            finally:
                trial.close()
    return dict(outcome="episode_budget_exhausted")


def campaign_run(args, *, ready=None):
    data, _ = load(args.bundle)
    independent = args.trial_kind in ("rehearsal", "evaluation")
    if args.revision:
        sys.path.insert(0, str(ROOT))
        from services.controller.towel_revision import revision
        if args.revision != revision(args.bundle):
            raise ValueError("Frozen program or calibrated bundle changed after launch")
    if not args.execute or (independent and (args.approach_only or not args.sensors or
                                               not data["station"].get("metric"))):
        raise ValueError("Independent runs need a calibrated metric bundle, proprioception and full execution")
    with Context() as ctx:
        budget = ctx.value("status")["towel_campaign"]
        row = budget["trial"]
        revision_id = args.revision or digest(args.bundle)
        if row and (row["kind"] != args.trial_kind or row["bundle"] != revision_id):
            raise ValueError("Resume the active trial with its original controller")
        if row:
            if budget["cooldown"]:
                towel_reset.active_status(ctx)
            # A process restart loses the in-memory grasp and phase state.
            # Do not replay pickup against a towel that might still be held.
            status = ctx.value("evo_status")
            if status.get("active_action"):
                raise ValueError("Resolve the previous action before restarting the controller")
            if row["phase"] != "observe" or row.get("dispatched"):
                return ctx.value("towel_finish", ident=row["id"], outcome="indeterminate",
                                 evidence=dict(outcome="controller_restarted", phase=row["phase"]))
        reset_mode = "operator" if args.trial_kind == "evaluation" else (args.reset_mode or "auto")
        if row is None:
            staging = dict(reset_mode=reset_mode)
            if reset_mode == "auto" and ready is None:
                directory = args.output / "reset"
                if directory.exists():
                    directory = args.output / f"reset-{time.time_ns()}"
                with closing(TrialContext(ctx, directory, workspace=args.workspace)) as trial:
                    options = {}
                    if "practice_starts" in budget:
                        options["placement_index"] = budget["practice_starts"]
                    reset = reset_placement(trial, args, data, guarded=False, observe_only=True, **options)
                if reset["outcome"] != "ready":
                    return reset
                ready = reset
            if ready is not None:
                staging["measured_placement"] = ready["measured_placement"]
            row = ctx.value("towel_start", kind=args.trial_kind, bundle=revision_id, **staging)
        try:
            result = live(args, ctx, row["id"])
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            result = dict(outcome="execution_unconfirmed", fold_verdict="unknown", reason=str(exc))
        placement = (ready or {}).get("measured_placement") or row.get("measured_placement") or {}
        if placement.get("coordinate_frame") == "base_link" and len(placement.get("corners", [])) == 4:
            result.setdefault("flat_reference", dict(zip(towel_reset.CORNERS, placement["corners"])))
        result["recording"] = ctx.value("evo_history").get("recording")
        result["journal"] = str(args.output)
        outcome = "failure" if result.get("fold_verdict") == "failed" else "indeterminate"
        if result["outcome"] == "folded":
            verified = (result.get("hands_clear") is True and result.get("release_verdict") == "clear"
                        and result.get("settled") is True and result.get("footprint_iou", 0.) >= .8
                        and result.get("max_corner_gap_m", float("inf")) <= .030
                        and bool(result.get("observation_id") and result.get("recording")))
            mid = result.get("hem_gap_m", {}).get("mid")
            verified = verified and (mid is None or abs(mid) <= .030)
            result["operator_intervention"] = bool(ctx.value("status")["towel_campaign"]["trial"].get("operator_intervention"))
            outcome = "success" if verified and not (independent and result["operator_intervention"]) else "indeterminate"
            if result.get("release_verdict") == "hem_followed_pad":
                outcome = "failure"

        if result["outcome"] == "phase_deadline" and ctx.value("status")["towel_campaign"].get("cooldown"):
            towel_reset.active_status(ctx)  # End the phase before waiting for permission to close its receipt.
        return ctx.value("towel_finish", ident=row["id"], outcome=outcome, evidence=result)


def practice_block(args):
    """Record each fold before resetting. Reuse the confirmed reset for the next start."""
    from copy import copy

    if not args.execute:
        return campaign_run(args)
    data, _ = load(args.bundle)
    metric = data["station"].get("metric")
    if not metric or not args.sensors or args.approach_only:
        raise ValueError("Autonomous fold cycles need a calibrated metric bundle for both arms and synchronized sensors")
    if metric.get("reach_bounds", data["station"].get("reach_bounds")) is None:
        raise ValueError("Autonomous staging needs measured fixed-base reach bounds")
    attempts = []
    ready = None
    with Context() as ctx:
        for index in range(args.cycles):
            budget = ctx.value("status")["towel_campaign"]
            if budget.get("trial") or budget.get("reset"):
                # A restart loses deadlines and counters. Close the original receipt without reissuing motion.
                pending = budget.get("cycle")
                if pending and pending["kind"] != args.trial_kind:
                    raise ValueError("Resume the interrupted cycle with its original controller")
                towel_reset.active_status(ctx)
                evidence = dict(reason="cycle controller restarted", outcome="interrupted", reset_verdict="unknown")
                if budget.get("reset"):
                    ctx.value("towel_reset_finish", outcome="aborted", evidence=evidence)
                else:
                    old = budget["trial"]
                    if old["bundle"] != (args.revision or digest(args.bundle)) or old["kind"] != args.trial_kind:
                        raise ValueError("Resume the interrupted trial with its original controller")
                    ctx.value("towel_finish", ident=old["id"], outcome="indeterminate", evidence=evidence)
                    if pending:
                        with closing(TrialContext(ctx, args.output / f"recovered-reset-{pending['id']}-{time.time_ns()}",
                                                  workspace=args.workspace)) as trial:
                            reset_placement(trial, args, data, guarded=True, reason=f"after_trial_{old['id']}",
                                            placement_index=budget["practice_starts"])
                if pending:
                    receipt = ctx.value("towel_cycle_finish", ident=pending["id"])
                    attempts.append(dict(cycle=pending["id"], fold=receipt["fold"], reset=receipt["reset"]))
                break
            if args.trial_kind != "evaluation" and (budget["evaluations"] or
                    (not budget["trial"] and budget["practice_remaining"] <= 0)):
                break
            run = copy(args)
            run.output = args.output / f"cycle-{index + 1:03}-{time.time_ns()}"
            run.phase_budget = towel_phases.PhaseBudget()
            key = run.output.name
            cycle = ctx.value("towel_cycle_start", key=key, kind=args.trial_kind)
            try:
                row = campaign_run(run, ready=ready)
                reason = f"after_trial_{row['id']}" if "end" in row else "start_state_recovery"
                # The between-cycle thermal rest runs inside this reset receipt,
                # after its fresh observation and before any staging motion.
                with closing(TrialContext(ctx, run.output / "after-fold-reset", workspace=args.workspace)) as trial:
                    ready = reset_placement(trial, run, data, guarded=True, reason=reason,
                                            flat_reference=row.get("evidence", {}).get("flat_reference"),
                                            placement_index=ctx.value("status")["towel_campaign"]["practice_starts"])
            finally:
                receipt = ctx.value("towel_cycle_finish", ident=cycle["id"])
                run.output.mkdir(parents=True, exist_ok=True)
                save(run.output / "cycle.json", receipt)
            attempts.append(dict(trial=row.get("id"), fold=receipt["fold"], reset=receipt["reset"],
                                 journal=str(run.output)))
            if ready["outcome"] != "ready":
                break
    return dict(attempts=attempts)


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
        if mode == "replay":
            p.add_argument("--freeze-first-vision", action="store_true", help="Use first RGB-D with each measured robot state")
        for key in ("bundle", "directory", "output"):
            p.add_argument(key, type=Path)
    p = sub.add_parser("run")
    for arg in ("bundle", "workspace", "left", "right", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--sensors", type=Path, help="synchronized RAX trial joint JSONL for contact comparison"
    )
    p.add_argument("--execute", action="store_true")
    p.add_argument("--trial-kind", choices=("practice","rehearsal","evaluation"))
    p.add_argument("--reset-mode", choices=("auto", "operator"), help="How to stage the campaign placement")
    p.add_argument("--cycles", type=int, help="Fold-reset cycles in one autonomous practice block")
    p.add_argument("--sol-review", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--revision", help=argparse.SUPPRESS)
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
        replay(args.bundle, args.directory, args.output, freeze_first_vision=args.freeze_first_vision)
    else:
        if args.cycles is None:
            args.cycles = 2 if args.trial_kind == "practice" and args.reset_mode != "operator" else 1
        if args.cycles < 1 or (args.cycles > 1 and (args.trial_kind != "practice" or args.reset_mode == "operator")):
            parser.error("Multiple cycles require autonomous practice")
        if args.sol_review and args.trial_kind != "practice":
            parser.error("--sol-review is available in practice only")
        result = practice_block(args) if args.trial_kind else live(args)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
