"""Read-only dynamics query for native and FK-only Evo runtimes."""
import numpy as np

from sdk.evo import apply_wrist_model_map, arm_joints, finite_difference_jacobian
from sdk.dynamics_impedance import compute_task_impedance, jetson105_default, predict_gravity_sag


def query_dynamics(ctx, side, *, joints=None, config=None, wrist_model_map=None):
    """Query the palm in base_link. Inputs and returned Jacobian columns use encoder coordinates."""
    names = arm_joints(side)
    config = config or jetson105_default(side)
    if tuple(config.joint_names) != names:
        raise ValueError("Configuration and Jacobian joint order differ")
    tools = ctx.value("evo_capabilities").get("tools", ())
    advertised = {t["name"]: t.get("inputSchema", {}) for t in tools if isinstance(t, dict)}
    advertised.update({t: {} for t in tools if isinstance(t, str)})
    model_map = {n: v for n,v in (wrist_model_map or {}).items() if n in names}

    def measured_joints():
        return {**ctx.value("evo_status")["state"]["positions"], **(joints or {})}

    if "evo_dynamics" in advertised:
        tool_schema = advertised["evo_dynamics"]
        if not tool_schema and (model_map or joints is not None) and hasattr(ctx, "list_tools"):
            tool_schema = next(
                (t["inputSchema"] for t in ctx.list_tools(scope="full") if t["name"] == "evo_dynamics"),
                {},
            )
        schema = tool_schema.get("properties", {})
        args = {"side": side}
        scales = np.ones(7)
        if model_map and "wrist_model_map" in schema:
            args["wrist_model_map"] = model_map
        elif model_map:
            # Request dynamics at the model pose. Pull the twist Jacobian and
            # gravity covector back to encoder coordinates by virtual work.
            args["joints"] = apply_wrist_model_map(measured_joints(), model_map)
            scales = np.array([model_map.get(n, {}).get("scale", 1.) for n in names])
        if joints is not None and "joints" not in args:
            args["joints"] = joints
        if "joints" not in args or not schema or "joints" in schema:
            result = dict(ctx.value("evo_dynamics", **args))
            if "jacobian_6x7" not in result:
                if model_map and "wrist_model_map" not in args:
                    raise ValueError("Native dynamics did not supply a Jacobian for the wrist map")
                return result
            jac = np.asarray(result["jacobian_6x7"], float) * scales
            result.update(source="evo_dynamics", jacobian_6x7=jac, impedance=compute_task_impedance(jac, config))
            raw_tau = result.get("gravity_nm") if result.get("gravity_nm") is not None else result.get("tau_gravity")
            if raw_tau is not None:
                tau = np.asarray(raw_tau, float) * scales
                result.update(tau_gravity=tau, sag=predict_gravity_sag(jac, tau, config))
            return result

    positions = measured_joints()
    link = side + "_palm"

    def fk(q):
        return ctx.value("evo_fk", joints=q, links=[link])["poses"]

    jac = finite_difference_jacobian(fk, positions, side, wrist_model_map=model_map)
    return dict(source="finite_difference_fk", frame="base_link", joints=positions,
                joint_names=names, jacobian_6x7=jac, tau_gravity=None,
                impedance=compute_task_impedance(jac, config))
