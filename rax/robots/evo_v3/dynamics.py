"""Read-only dynamics query for native and FK-only Evo runtimes."""
import numpy as np

from scipy.spatial.transform import Rotation

from sdk.evo import arm_joints

from .dynamics_impedance import (
    ActuatorImpedanceConfig,
    compute_task_impedance,
    jetson105_default,
    predict_gravity_sag,
)
from .options import arm_directions


def finite_difference_jacobian(fk, positions, side, *, link=None, eps=1e-4):
    """Central-difference 6x7 geometric Jacobian from FK poses."""
    target = link or f"{side}_palm"

    def pose(joint, delta):
        q = dict(positions)
        q[joint] = float(q[joint]) + delta
        p = fk(q)[target]
        return np.asarray(p["position"], float), Rotation.from_quat(p["quaternion_xyzw"])

    cols = []
    for joint in arm_joints(side):
        plus, rp = pose(joint, eps)
        minus, rm = pose(joint, -eps)
        cols.append(np.r_[plus - minus, (rp * rm.inv()).as_rotvec()] / (2.0 * eps))
    jac = np.column_stack(cols)
    if jac.shape != (6, 7) or not np.isfinite(jac).all():
        raise ValueError("Invalid FK pose for Jacobian")
    return jac


def query_dynamics(ctx, side, *, joints=None, config=None):
    """Query the palm in base_link. Inputs and returned Jacobian columns use encoder coordinates."""
    names = arm_joints(side)
    explicit_config = config
    if explicit_config is not None and tuple(explicit_config.joint_names) != names:
        raise ValueError("Configuration and Jacobian joint order differ")
    caps = ctx.value("evo_capabilities")
    arm_directions(caps.get("model", {}))
    tools = caps.get("tools", ())
    advertised = {t["name"]: t.get("inputSchema", {}) for t in tools if isinstance(t, dict)}
    advertised.update({t: {} for t in tools if isinstance(t, str)})

    def measured_joints():
        return {**ctx.value("evo_status")["state"]["positions"], **(joints or {})}

    if "evo_dynamics" in advertised:
        tool_schema = advertised["evo_dynamics"]
        if not tool_schema and joints is not None and hasattr(ctx, "list_tools"):
            tool_schema = next(
                (t["inputSchema"] for t in ctx.list_tools(scope="full") if t["name"] == "evo_dynamics"),
                {},
            )
        schema = tool_schema.get("properties", {})
        args = {"side": side}
        if joints is not None:
            args["joints"] = joints
        if "joints" not in args or not schema or "joints" in schema:
            result = dict(ctx.value("evo_dynamics", **args))
            if "jacobian_6x7" not in result:
                return result
            active_config = (
                explicit_config
                or ActuatorImpedanceConfig.from_evo_dynamics(side, result)
                or jetson105_default(side)
            )
            jac = np.asarray(result["jacobian_6x7"], float)
            damping = float(result.get("compliance_regularizer", 1e-5))
            result.update(
                source="evo_dynamics",
                jacobian_6x7=jac,
                impedance=compute_task_impedance(
                    jac, active_config, damping=damping, native=result if explicit_config is None else None,
                ),
            )
            raw_tau = result.get("gravity_nm") if result.get("gravity_nm") is not None else result.get("tau_gravity")
            if raw_tau is not None:
                tau = np.asarray(raw_tau, float)
                sag = predict_gravity_sag(jac, tau, active_config)
                native_sag = result.get("gravity_sag")
                if (
                    explicit_config is None
                    and isinstance(native_sag, dict)
                    and native_sag.get("cartesian_mm") is not None
                ):
                    native_mm = np.asarray(native_sag["cartesian_mm"], float)
                    native_q = np.asarray(
                        [0.0 if v is None else float(v) for v in native_sag.get("joint_rad", [None] * 7)],
                        float,
                    )
                    sag.update(
                        joint_sag_rad=native_q,
                        sag_m=native_mm / 1000.0,
                        sag_mm=native_mm,
                        angular_sag_rad=jac[3:] @ native_q,
                        config_source=str(
                            result.get("geometry_gain_source")
                            or result.get("gain_source")
                            or "evo_dynamics"
                        ),
                    )
                result.update(tau_gravity=tau, sag=sag)
            return result

    active_config = explicit_config or jetson105_default(side)
    positions = measured_joints()
    link = side + "_palm"

    def fk(q):
        return ctx.value("evo_fk", joints=q, links=[link])["poses"]

    jac = finite_difference_jacobian(fk, positions, side)
    return dict(source="finite_difference_fk", frame="base_link", joints=positions,
                joint_names=names, jacobian_6x7=jac, tau_gravity=None,
                impedance=compute_task_impedance(jac, active_config))
