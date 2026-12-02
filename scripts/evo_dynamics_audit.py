"""Audit one closed ROS 2 MCAP on disk. Only actuator and controller topics are decoded."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auto_research_agent.api.dynamics_impedance import ActuatorImpedanceConfig, identify_jaw_impedance

SIDES = ("left", "right")
MOTORS = tuple(f"{s}_joint{i}" for s in SIDES for i in (1, 4))


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def statistics(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return None
    return dict(n=len(a), mean=float(a.mean()), rms=float(np.sqrt(np.mean(a*a))),
                peak_abs=float(max(abs(a))))


def thermal_ramps(rows):
    """Fit a line to each temperature in successive five-second load windows."""
    if not rows:
        return None
    a = np.array(rows)
    bins = ((a[:, 0] - a[0, 0]) / 5).astype(int)
    windows = []
    for group in np.split(a, np.flatnonzero(np.diff(bins)) + 1):
        t = group[:, 0] - group[0, 0]
        if t[-1] < 1 or len(t) < 3:
            continue
        slopes = np.linalg.lstsq(np.column_stack([t, np.ones(len(t))]), group[:, 2:4], rcond=None)[0][0]
        windows.append([np.mean(abs(group[:, 1])), *(slopes * 60)])
    return dict(columns=["mean_abs_torque_nm", "rotor_c_min", "mos_c_min"],
                windows=np.round(windows, 4).tolist())


def jaw_profiles(rows):
    """Split closing/holding intervals at a measured opening command, excluding release."""
    if not rows:
        return dict(samples=0, profiles=[])
    a = np.array(rows)
    profiles = []
    start = peak = 0

    def finish(stop):
        stroke = a[start:stop]
        if not len(stroke) or stroke[:, 2].max() - stroke[0, 2] < .02:
            return
        samples = [dict(zip(("stamp_s", "position_rad", "command_rad", "effort_nm"), row)) for row in stroke]
        profiles.append(dict(start_s=stroke[0, 0], end_s=stroke[-1, 0], **identify_jaw_impedance(samples)))

    for i, command in enumerate(a[:, 2]):
        if command < a[peak, 2] - .015:
            finish(peak + 1)
            start = peak = i
        elif command >= a[peak, 2]:
            peak = i
        elif a[peak, 2] - a[start, 2] < .02 and command < a[start, 2]:
            start = peak = i
    finish(len(a))
    return dict(samples=len(a), command_range_rad=[float(a[:, 2].min()), float(a[:, 2].max())],
                peak_effort_nm=float(max(abs(a[:, 3]))), profiles=profiles)


def audit(path):
    requested = ["/joint_states"]
    for side in SIDES:
        requested.extend([f"/{side}_arm/{suffix}" for suffix in ("damiao/config", "damiao/telemetry", "controller_state")])
        requested.append(f"/{side}_gripper_controller/commands")
    counts, config = Counter(), dict.fromkeys(SIDES)
    feedback, residuals, still = defaultdict(list), defaultdict(list), defaultdict(list)
    native_residuals, native_still = defaultdict(list), defaultdict(list)
    jaws, commands, temperature = defaultdict(list), {}, defaultdict(list)
    telemetry_time = {}
    static_load_deflection = defaultdict(list)
    compliance_per_nm = {}
    with Path(path).open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        summary = reader.get_summary()
        if summary is None:
            raise ValueError("Expected a closed, indexed MCAP")
        for _, channel, message, msg in reader.iter_decoded_messages(topics=requested):
            topic = channel.topic
            counts[topic] += 1
            if topic == "/joint_states":
                for idx, name in enumerate(msg.name):
                    if idx >= len(msg.effort):
                        continue
                    effort = msg.effort[idx]
                    if name in MOTORS:
                        feedback[name].append(effort)
                    elif name.endswith("_finger_joint1") and idx < len(msg.position):
                        side = name.split("_", 1)[0]
                        command = commands.get(side)
                        if command is not None and np.isfinite(effort) and np.isfinite(msg.position[idx]):
                            jaws[side].append((seconds(msg.header.stamp), msg.position[idx], command, effort))
                continue
            side = topic[1:].split("_", 1)[0]
            if topic.endswith("/commands"):
                if len(msg.data) == 1 and np.isfinite(msg.data[0]):
                    commands[side] = msg.data[0]
            elif topic.endswith("/config"):
                config[side] = ActuatorImpedanceConfig.from_damiao_config(
                    dict(actuators=[{key: getattr(a, key) for key in
                         ("joint_name", "configured_control_mode", "verified_control_mode", "control_mode_verified",
                          "mit_kp", "mit_kd", "mit_torque_feedforward_scale")} for a in msg.actuators]))
                cfg = config[side]
                compliance_per_nm.update({name: (1.-alpha)/kp if mit else None for name, mit, alpha, kp in
                                          zip(cfg.joint_names, cfg.mit, cfg.tau_ff_scale, cfg.kq)})
            elif topic.endswith("/controller_state"):
                for i, (name, ref, q) in enumerate(zip(msg.joint_names, msg.reference.positions, msg.feedback.positions)):
                    error = ref - q
                    residuals[name].append(error)
                    if (i < len(msg.reference.velocities) and i < len(msg.feedback.velocities) and
                            max(abs(msg.reference.velocities[i]), abs(msg.feedback.velocities[i])) <= .025):
                        still[name].append(error)
            else:
                for a in msg.actuators:
                    name = a.joint_name
                    stamp = seconds(a.feedback_stamp)
                    if (not a.feedback_valid or a.feedback_missing or a.feedback_stale or a.feedback_faulted
                            or stamp <= telemetry_time.get(name, -np.inf)):
                        continue
                    telemetry_time[name] = stamp
                    if a.command_valid and np.isfinite(a.command_position):
                        error = a.command_position - a.position
                        native_residuals[name].append(error)
                        if abs(a.velocity) <= .025 and (not np.isfinite(a.command_velocity) or abs(a.command_velocity) <= .025):
                            native_still[name].append(error)
                            gain = compliance_per_nm.get(name)
                            if gain is not None and np.isfinite(a.reported_effort):
                                static_load_deflection[name].append(gain * a.reported_effort)
                    row = (stamp, a.reported_effort, a.rotor_temperature_c, a.mos_temperature_c)
                    if name in MOTORS and np.isfinite(row).all():
                        temperature[name].append(row)
    tracking = {}
    for name in sorted(set(residuals) | set(native_residuals)):
        native = bool(native_residuals[name])
        tracking[name] = dict(source="damiao/telemetry" if native else "controller_state",
                              error_rad=statistics((native_residuals if native else residuals)[name]),
                              static_error_rad=statistics((native_still if native else still)[name]))
    stats = summary.statistics
    duration_s = (stats.message_end_time - stats.message_start_time) * 1e-9 if stats else None
    return dict(file=Path(path).name, duration_s=duration_s, topic_counts={topic: counts[topic] for topic in requested},
                active_config={side: vars(cfg) if cfg else None for side, cfg in config.items()},
                tracking=tracking, gravity_sag=dict(
                    observed_proxy="static_error_rad is reference minus feedback at <=0.025 rad/s",
                    static_load_model_rad={n: statistics(v) for n,v in static_load_deflection.items()} or None,
                    static_load_assumption="At low speed, reported MIT effort approximates unloaded gravity torque.",
                    isolated_gravity_sag_rad=None, reason="Gravity torque is not independently measured by these topics."),
                jaws={side: jaw_profiles(jaws[side]) for side in SIDES},
                motors={n: dict(torque_nm=statistics(feedback[n] or [row[1] for row in temperature[n]]),
                                thermal_ramps=thermal_ramps(temperature[n])) for n in MOTORS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcap", type=Path)
    print(json.dumps(audit(parser.parse_args().mcap), indent=2, allow_nan=False))
