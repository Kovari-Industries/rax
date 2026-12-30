"""Proprioceptive estimates in base_link. These functions never command actuators."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvalsh

from sdk.evo import arm_joints


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite data with shape {shape}")
    return a


@dataclass
class ActuatorImpedanceConfig:
    joint_names: tuple
    control_mode: tuple
    mit_kp: tuple
    mit_kd: tuple
    tau_ff_scale: tuple
    coulomb_friction_nm: tuple
    pos_force_equiv_kp: tuple = (85., 70., 85., 85., 85., 85., 85.)
    pos_force_equiv_kd: tuple = (5.,) * 7
    source: str = "provided"

    def __post_init__(self):
        self.joint_names = tuple(self.joint_names)
        self.control_mode = tuple(self.control_mode)
        if (len(set(self.joint_names)) != 7 or len(self.joint_names) != 7 or
                len(self.control_mode) != 7 or set(self.control_mode) - {"mit", "pos_force"}):
            raise ValueError("Expected seven distinct joints with known control modes")
        for key in ("mit_kp", "mit_kd", "tau_ff_scale", "coulomb_friction_nm",
                    "pos_force_equiv_kp", "pos_force_equiv_kd"):
            values = _array(getattr(self, key), (7,))
            setattr(self, key, tuple(values.tolist()))
        if (np.min(self.kq) <= 0 or np.min(self.dq) <= 0 or min(self.coulomb_friction_nm) < 0):
            raise ValueError("Effective joint gains must be positive and friction nonnegative")

    @property
    def mit(self):
        return np.array(self.control_mode) == "mit"

    @property
    def kq(self):
        return np.where(self.mit, self.mit_kp, self.pos_force_equiv_kp)

    @property
    def dq(self):
        return np.where(self.mit, self.mit_kd, self.pos_force_equiv_kd)

    @classmethod
    def jetson105_default(cls, side):
        """Jetson-105 live per-arm gains (edge-restart/gains.yaml, #1437) and unloaded Coulomb calibration."""
        if side not in ("left", "right"):
            raise ValueError(f"Unknown arm side: {side!r}")
        names = arm_joints(side)
        if side == "left":
            kp = (0., 0., 37.5, 60.0, 12.5, 200.0, 15.0)
            kd = (0., 0., 4.0, 5.0, 1.0, 2.5, 0.8)
            ff = (0., 0., 0.43, 0.43, 0.52, 0.0, 0.632421)
            friction = (.6923, 1.4133, .1927, .3415, .2035)
        else:
            kp = (0., 0., 25.0, 100.0, 10.0, 200.0, 18.75)
            kd = (0., 0., 4.0, 5.0, 0.9, 2.5, 0.9)
            ff = (0., 0., 0.43, 0.50, 0.52, 0.0, 0.68)
            friction = (.6142, 1.3525, .1933, .2539, .2152)
        return cls(names, ("pos_force",)*2 + ("mit",)*5, kp, kd, ff,
                   (0., 0., *friction), source="jetson105_live_gains")

    @classmethod
    def from_damiao_config(cls, msg_dict):
        """Decode DamiaoConfig.actuators. Ignore inapplicable MIT fields on POS_FORCE."""
        rows = {a["joint_name"]: a for a in msg_dict["actuators"]}
        if len(rows) != 7 or len(msg_dict["actuators"]) != 7:
            raise ValueError("Expected one seven-joint DamiaoConfig")
        names = arm_joints(next(iter(rows)).partition("_")[0])
        if set(names) != rows.keys():
            raise ValueError("DamiaoConfig must describe one complete arm")
        modes, kp, kd, ff = [], [], [], []
        for name in names:
            row = rows[name]
            mode = row["verified_control_mode"] if row.get("control_mode_verified") else row["configured_control_mode"]
            if mode not in (1, 4, "mit", "pos_force"):
                raise ValueError(f"Unknown control mode for {name}")
            mit = mode in (1, "mit")
            modes.append("mit" if mit else "pos_force")
            kp.append(row["mit_kp"] if mit else 0.)
            kd.append(row["mit_kd"] if mit else 0.)
            ff.append(row["mit_torque_feedforward_scale"] if mit else 0.)
        # DamiaoConfig contains no friction identification or firmware stiffness measurement.
        return cls(
            names,
            tuple(modes),
            tuple(kp),
            tuple(kd),
            tuple(ff),
            tuple(rows[n].get("coulomb_friction_nm", 0.) for n in names),
            source="damiao_config",
        )

    @classmethod
    def from_evo_dynamics(cls, side, payload):
        """Build impedance config from live ``evo_dynamics`` gain arrays, or ``None`` if unavailable."""
        if side not in ("left", "right"):
            raise ValueError(f"Unknown arm side: {side!r}")
        if not isinstance(payload, dict):
            return None
        names = arm_joints(side)
        raw_names = payload.get("joint_names")
        if raw_names is not None and tuple(raw_names) != names:
            raise ValueError("evo_dynamics joint_names do not match arm side")
        raw_modes = payload.get("control_modes")
        raw_kp = payload.get("mit_kp")
        raw_kd = payload.get("mit_kd")
        raw_ff = payload.get("tau_ff_scale")
        if not all(isinstance(v, (list, tuple)) and len(v) == 7 for v in (raw_modes, raw_kp, raw_kd, raw_ff)):
            return None
        modes, kp, kd, ff = [], [], [], []
        for mode_raw, kp_raw, kd_raw, ff_raw in zip(raw_modes, raw_kp, raw_kd, raw_ff):
            mode = str(mode_raw).strip().lower()
            if mode not in ("mit", "pos_force"):
                return None
            modes.append(mode)
            if mode == "mit":
                if any(v is None or isinstance(v, bool) for v in (kp_raw, kd_raw, ff_raw)):
                    return None
                kp_f, kd_f, ff_f = float(kp_raw), float(kd_raw), float(ff_raw)
                if not (np.isfinite(kp_f) and kp_f > 0 and np.isfinite(kd_f) and kd_f > 0 and np.isfinite(ff_f)):
                    return None
                kp.append(kp_f)
                kd.append(kd_f)
                ff.append(ff_f)
            else:
                kp.append(0.0)
                kd.append(0.0)
                ff.append(0.0)
        source = str(payload.get("geometry_gain_source") or payload.get("gain_source") or "evo_dynamics")
        return cls(names, tuple(modes), tuple(kp), tuple(kd), tuple(ff), (0.0,) * 7, source=source)


jetson105_default = ActuatorImpedanceConfig.jetson105_default


def _sym(mat):
    a = np.asarray(mat, float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a finite square matrix")
    return (a + a.T) * .5


def _spectral(mat, fn):
    w, v = np.linalg.eigh(_sym(mat))
    return _sym((v * fn(w)) @ v.T)


def spd_project(mat, min_eig=1e-6):
    if not np.isfinite(min_eig) or min_eig <= 0:
        raise ValueError("Expected a positive eigenvalue floor")
    return _spectral(mat, lambda w: np.maximum(w, min_eig))


def _positive(w):
    if w.min() <= 0:
        raise ValueError("Expected a positive definite matrix")
    return w


def spd_log(mat):
    return _spectral(mat, lambda w: np.log(_positive(w)))


def spd_exp(mat):
    return _spectral(mat, np.exp)


def spd_distance(a, b):
    """Affine-invariant Riemannian distance."""
    return float(np.linalg.norm(np.log(_positive(eigvalsh(_sym(b), _sym(a))))))


def spd_geodesic(a, b, t):
    """Affine-invariant geodesic, with endpoints at zero and one."""
    root = _spectral(a, lambda w: np.sqrt(_positive(w)))
    inv = np.linalg.inv(root)
    return _sym(root @ spd_exp(t * spd_log(inv @ _sym(b) @ inv)) @ root)


def native_impedance_matrix(payload, field, size):
    """Prefer the native coupled matrix. A diagonal-only report carries no coupling data."""
    raw = payload.get(f"{field}_{size}x{size}")
    if raw is not None:
        matrix = _array(raw, (size, size))
        if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-9) or np.linalg.eigvalsh(matrix)[0] <= 0:
            raise ValueError(f"Expected symmetric positive definite {field}")
        return _sym(matrix)
    diagonal = payload.get(f"{field}_diagonal")
    if diagonal is None:
        return None
    values = _array(diagonal, (size,))
    if np.any(values <= 0):
        raise ValueError(f"Expected positive {field} diagonal")
    return np.diag(values)


def compute_task_impedance(jacobian_6x7, config, *, damping=1e-5, native=None):
    """Use Evo's reported matrices when supplied, estimating only missing quantities."""
    j = _array(jacobian_6x7, (6, 7))
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("Expected positive compliance regularization")
    cx = (j / config.kq) @ j.T
    dc = (j / config.dq) @ j.T

    def invert(c):
        return _sym(np.linalg.solve(c + damping * np.eye(len(c)), np.eye(len(c))))

    native = native or {}
    native_source = str(native.get("geometry_gain_source") or native.get("gain_source") or "evo_dynamics")
    estimated = f"offline_estimate:{config.source}"
    matrices, sources, diagonal_only = {}, {}, []
    for name, field, compliance in (
        ("K_trans", "translational_stiffness", cx[:3, :3]),
        ("D_trans", "translational_damping", dc[:3, :3]),
        ("K_x", "cartesian_stiffness", cx),
        ("D_x", "cartesian_damping", dc),
    ):
        size = len(compliance)
        matrix = native_impedance_matrix(native, field, size)
        if matrix is None:
            matrices[name] = invert(compliance)
            sources[name] = estimated
        else:
            matrices[name] = matrix
            sources[name] = native_source
            if native.get(f"{field}_{size}x{size}") is None:
                diagonal_only.append(name)

    # C_x is the unregularized compliance. Only a full K_x determines it.
    sources["C_x"] = estimated
    if native.get("cartesian_stiffness_6x6") is not None:
        cx = _sym(np.linalg.solve(matrices["K_x"], np.eye(6))) - damping * np.eye(6)
        sources["C_x"] = native_source
    principal, chol = {}, {}
    for name, matrix in matrices.items():
        values, axes = np.linalg.eigh(matrix)
        principal[name] = dict(values=values[::-1], axes=axes[:, ::-1])
        chol[name] = np.linalg.cholesky(matrix)
    return dict(C_x=cx, **matrices, principal=principal, cholesky=chol,
                matrix_sources=sources, diagonal_only=diagonal_only, stiffness_source=sources["K_trans"],
                condition_number=float(np.linalg.cond(matrices["K_x"])),
                jacobian_rank=int(np.linalg.matrix_rank(j)), regularization=damping,
                mit_joints=[n for n, mit in zip(config.joint_names, config.mit) if mit],
                pos_force_joints=[n for n, mit in zip(config.joint_names, config.mit) if not mit],
                config_source=config.source)


def predict_gravity_sag(jacobian_6x7, tau_gravity, config):
    """Static deflection (actual minus commanded) from uncompensated gravity. POS_FORCE sag is unidentified."""
    j, tau = _array(jacobian_6x7, (6, 7)), _array(tau_gravity, (7,))
    q = np.where(config.mit, -(1.0 - np.asarray(config.tau_ff_scale)) * tau / config.kq, 0.0)
    x = j @ q
    return dict(joint_sag_rad=q, sag_m=x[:3], sag_mm=1000*x[:3], angular_sag_rad=x[3:],
                frame="base_link", pos_force_joints=[n for n,m in zip(config.joint_names, config.mit) if not m],
                j1_torque_nm=float(tau[0]), j4_torque_nm=float(tau[3]),
                # Family continuous torque ratings for DM8009 and DM4340.
                high_thermal_load=bool(abs(tau[0]) >= 20. or abs(tau[3]) >= 9.),
                config_source=config.source)


def estimate_external_wrench(jacobian_6x7, tau_meas, tau_gravity, velocities=None, config=None, damping=1e-2):
    """Quasi-static estimate. Dynamic accelerations also contribute to the residual."""
    j = _array(jacobian_6x7, (6, 7))
    ext = _array(tau_meas, (7,)) - _array(tau_gravity, (7,))
    if velocities is not None and config is not None:
        ext -= config.coulomb_friction_nm * np.tanh(_array(velocities, (7,)) / .002)
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("Expected nonnegative wrench damping")
    w = np.linalg.lstsq(np.vstack([j.T, damping * np.eye(6)]), np.r_[ext, np.zeros(6)], rcond=None)[0]
    return dict(wrench_base=w, calibrated_force=False, tau_ext_nm=ext,
                residual_torque_norm_nm=float(np.linalg.norm(ext - j.T @ w)))


def _stamps(samples):
    stamps = _array([s["stamp_s"] for s in samples], (len(samples),))
    if np.any(np.diff(stamps) < 0):
        raise ValueError("Expected time-ordered samples")
    return stamps


def _first_drop(force, moving, eligible, floor):
    """First one-sample loss of at least 35% while loaded and moving."""
    drops = (force[:-1] - force[1:]) / np.maximum(force[:-1], floor)
    hits = np.flatnonzero((force[:-1] >= floor) & (drops >= .35) & moving[1:] & eligible[1:])
    return (int(hits[0]+1), float(drops[hits[0]])) if hits.size else (None, 0.)


def identify_contact_impedance(samples, normal_axis=(0., 0., 1.)):
    """Fit force change from the first unloaded sample. Coefficients are apparent magnitudes."""
    stamps = _stamps(samples)
    axis = _array(normal_axis, (3,))
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        raise ValueError("Expected a nonzero surface normal")
    axis = axis / norm
    out = dict(contact_detected=False, onset_stamp_s=None, peak_normal_n=0., peak_lateral_n=0.,
               k_env_n_m=None, d_env_ns_m=None, slip_detected=False, slip_stamp_s=None, drop_ratio=0.)
    if not len(stamps):
        return out
    p, v, f = [_array([s[key] for s in samples], (len(stamps), size))
               for key, size in (("pos_m", 3), ("vel_m_s", 3), ("wrench_base", 6))]
    force = f[:, :3] - f[0, :3]
    normal = force @ axis
    lateral = np.linalg.norm(force - normal[:, None] * axis, axis=1)
    hit = np.flatnonzero(abs(normal) >= .5)
    out.update(peak_normal_n=float(max(abs(normal))), peak_lateral_n=float(max(lateral)))
    if not hit.size:
        return out
    start = int(hit[0])
    out.update(contact_detected=True, onset_stamp_s=samples[start]["stamp_s"])
    active = abs(normal) >= .5
    # An intercept absorbs the unknown surface position and the baseline force.
    x = np.column_stack(((p[active] - p[start]) @ axis, v[active] @ axis, np.ones(active.sum())))
    beta, _, rank, _ = np.linalg.lstsq(x, normal[active], rcond=None)
    # A constant velocity still identifies stiffness. Report each coefficient
    # only if its column adds independent excitation to the fit.
    for column, name in enumerate(("k_env_n_m", "d_env_ns_m")):
        if rank > np.linalg.matrix_rank(np.delete(x, column, axis=1)):
            out[name] = float(abs(beta[column]))
    speed = np.linalg.norm(v - (v @ axis)[:, None] * axis, axis=1)
    i, ratio = _first_drop(lateral, speed > .001, active, .5)
    if i is not None:
        out.update(slip_detected=True, slip_stamp_s=samples[i]["stamp_s"], drop_ratio=ratio)
    return out


def identify_jaw_impedance(jaw_samples, *, empty_baseline_rad=-.043):
    """Positive angles close the jaw. Fit effort versus measured closure during loading."""
    stamps = _stamps(jaw_samples)
    if not len(stamps):
        raise ValueError("Expected at least one jaw sample")
    q, cmd, effort = _array([[s[k] for s in jaw_samples] for k in
                             ("position_rad", "command_rad", "effort_nm")], (3, len(stamps)))
    force = abs(effort)
    peak = int(np.argmax(force))
    loaded = (force >= .08) & (cmd >= q - .015)
    hits = np.flatnonzero(loaded)
    onset = int(hits[0]) if hits.size else None
    stiffness = None
    if onset is not None:
        mask = loaded & (np.arange(len(q)) <= peak)
        if mask.any() and np.ptp(q[mask]) > .001:
            stiffness = float(abs(np.polyfit(q[mask], force[mask], 1)[0]))
    # An opening command explains a torque drop. A maintained closure does not.
    maintained = np.r_[False, np.diff(cmd) >= -.002] & (cmd >= q - .015)
    i, ratio = _first_drop(force, maintained, maintained, .15)
    gap = float(empty_baseline_rad - q[peak])
    label = "empty"
    if onset is not None and gap > .01:
        label = "high_friction_hitch" if gap >= .08 and force[peak] >= .45 else "cloth_bite"
    if i is not None:
        label = "slip_detected"
    return dict(classification=label, jaw_stiffness_nm_rad=stiffness,
                onset_angle_rad=None if onset is None else float(q[onset]),
                peak_effort_nm=float(force[peak]), gap_at_peak_rad=gap, slip_detected=i is not None,
                slip_stamp_s=None if i is None else jaw_samples[i]["stamp_s"], drop_ratio=ratio)


def build_action_dynamics_digest(samples, config, *, jaw_samples=None, temperatures_c=None,
                                 normal_axis=(0., 0., 1.)):
    """Return a JSON-ready action summary. Joint samples use jacobian_6x7, tau_meas,
    tau_gravity and optional velocities. Contact uses pos_m, vel_m_s and wrench_base.
    The peak event is the largest force norm. Each F pair is [peak, peak minus first].
    K/D and axis quaternions (xyzw, columns in descending principal order) describe
    translational impedance at that event. Sag uses measured minus reference position
    (matching Evo gravity_sag).
    modes uses M (MIT) and P (POS_FORCE regularization) in config.joint_names order.
    T_c is [peak, headroom to 60 C] for raw temperatures or uses supplied headroom.
    """
    from scipy.spatial.transform import Rotation

    if not len(samples):
        raise ValueError("Expected action samples")
    _stamps(samples)
    contact_samples, forces = [], []
    for s in samples:
        w = s.get("wrench_base")
        if w is None:
            w = estimate_external_wrench(s["jacobian_6x7"], s["tau_meas"], s["tau_gravity"],
                                         s.get("velocities"), config)["wrench_base"]
        w = _array(w, (6,))
        forces.append(w[:3])
        if "pos_m" in s and "vel_m_s" in s:
            contact_samples.append(dict(s, wrench_base=w))
    f = np.array(forces)
    idx = int(np.argmax(np.linalg.norm(f, axis=1)))
    peak = samples[idx]
    j = peak["jacobian_6x7"]
    impedance = compute_task_impedance(j, config)

    def compact(values):
        return [float(format(v, ".3g")) for v in values]

    def axes(key):
        basis = impedance["principal"][key]["axes"].copy()
        basis[:, -1] *= np.sign(np.linalg.det(basis))
        return compact(Rotation.from_matrix(basis).as_quat(canonical=True))

    def peak_delta(a):
        value = a[np.argmax(abs(a))]
        return compact([value, value - a[0]])

    sag = (predict_gravity_sag(j, peak["tau_gravity"], config)["sag_mm"]
           if "tau_gravity" in peak else None)
    measured = peak.get("measured_sag_mm")
    if measured is None and "reference_pos_m" in peak and "pos_m" in peak:
        measured = 1000 * (_array(peak["pos_m"], (3,)) - _array(peak["reference_pos_m"], (3,)))
    contact = identify_contact_impedance(contact_samples, normal_axis)
    jaw = identify_jaw_impedance(jaw_samples) if jaw_samples else {}
    thermal = None
    if temperatures_c is not None:
        if isinstance(temperatures_c, dict) and "headroom_c" in temperatures_c:
            thermal = compact([temperatures_c["max_c"], temperatures_c["headroom_c"]])
        else:
            values = list(temperatures_c.values()) if isinstance(temperatures_c, dict) else temperatures_c
            temp = np.max(values)
            if not np.isfinite(temp):
                raise ValueError("Expected finite temperatures")
            thermal = compact([temp, 60. - temp])
    return dict(peak_event_stamp_s=peak["stamp_s"], K_N_m=compact(impedance["K_trans"].diagonal()),
                D_Ns_m=compact(impedance["D_trans"].diagonal()), K_axes=axes("K_trans"), D_axes=axes("D_trans"),
                sag_mm=[None if sag is None else compact(sag), None if measured is None else compact(measured)],
                Fz_N=peak_delta(f[:, 2]), Fxy_N=peak_delta(np.linalg.norm(f[:, :2], axis=1)),
                contact_N_m=None if contact["k_env_n_m"] is None else compact([contact["k_env_n_m"]])[0],
                jaw_Nm_rad=None if jaw.get("jaw_stiffness_nm_rad") is None else compact([jaw["jaw_stiffness_nm_rad"]])[0],
                modes="".join("M" if m else "P" for m in config.mit), jaw=jaw.get("classification"),
                contact_slip=contact["slip_detected"], T_c=thermal, calibrated_force=False)
