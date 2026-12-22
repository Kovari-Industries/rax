import json
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sdk import dynamics_impedance as dyn
from sdk.evo import Evo, EvoActionFailed
from rax.robots.evo_v3.backend import EvoV3Backend
from rax.robots.evo_v3.dynamics import finite_difference_jacobian, query_dynamics


def test_spd_geometry_and_affine_invariance():
    a = np.array([[4., 2., 0.], [2., 3., 1.], [0., 1., 2.]])
    b = np.array([[1., .3, 0.], [.3, 3., .5], [0., .5, 2.]])
    assert np.linalg.eigvalsh(dyn.spd_project(np.diag([-2., 0., 1.]))).min() == pytest.approx(1e-6)
    np.testing.assert_allclose(dyn.spd_exp(dyn.spd_log(a)), a, atol=1e-12)
    mid = dyn.spd_geodesic(a, b, .5)
    assert dyn.spd_distance(a, mid) == pytest.approx(dyn.spd_distance(mid, b))
    assert dyn.spd_distance(a, b) == pytest.approx(2*dyn.spd_distance(a, mid))
    np.testing.assert_allclose(dyn.spd_geodesic(a, b, 1), b, atol=1e-12)
    transform = np.tril(np.full((3,3), .5)) + np.eye(3)
    assert dyn.spd_distance(transform @ a @ transform.T, transform @ b @ transform.T) == pytest.approx(dyn.spd_distance(a,b))
    with pytest.raises(ValueError):
        dyn.spd_log(np.diag([-1, 1]))


def config_message(side="left"):
    cfg = dyn.jetson105_default(side)
    return dict(actuators=[dict(joint_name=n, configured_control_mode=1, control_mode_verified=True,
                                verified_control_mode=1 if m else 4,
                                mit_kp=kp if m else float("nan"), mit_kd=kd if m else float("nan"),
                                mit_torque_feedforward_scale=ff if m else float("nan"))
                           for n,m,kp,kd,ff in reversed(list(zip(cfg.joint_names, cfg.mit, cfg.mit_kp,
                                                                cfg.mit_kd, cfg.tau_ff_scale)))])


def test_actual_damiao_message_and_singular_jacobian():
    cfg = dyn.ActuatorImpedanceConfig.from_damiao_config(config_message())
    assert cfg.joint_names[0] == "left_joint1"
    assert cfg.control_mode[:2] == ("pos_force","pos_force")
    assert cfg.kq[:2].tolist() == [85.,70.] and cfg.mit_kp[:2] == (0.,0.)
    j = np.eye(6, 7)
    j[5] = j[2]
    m = dyn.compute_task_impedance(j, cfg)
    assert m["mit_joints"] == list(cfg.joint_names[2:])
    assert m["pos_force_joints"] == list(cfg.joint_names[:2])
    assert 1 < m["condition_number"] < 1e8
    np.testing.assert_allclose(m["C_x"], j @ np.diag(1 / cfg.kq) @ j.T)
    assert m["K_trans"][2,2] == pytest.approx(1/(1/cfg.kq[2] + 1e-5))
    for name in ("K_trans", "D_trans", "K_x", "D_x"):
        v, u = m["principal"][name].values()
        assert min(v) > 0
        np.testing.assert_allclose((u * v) @ u.T, m[name], atol=1e-8)
        np.testing.assert_allclose(m["cholesky"][name] @ m["cholesky"][name].T, m[name], atol=1e-8)


def test_sag_and_friction_compensated_wrench():
    cfg = dyn.jetson105_default("right")
    j = np.random.default_rng(4).normal(size=(6,7))
    gravity = np.array([21.,-.4,2.,-9.,1.,.5,-.2])
    sag = dyn.predict_gravity_sag(j, gravity, cfg)
    expected = np.r_[0., 0., -gravity[2:] * (1 - np.array(cfg.tau_ff_scale[2:])) / cfg.kq[2:]]
    np.testing.assert_allclose(sag["joint_sag_rad"], expected)
    np.testing.assert_allclose(sag["sag_mm"], 1000 * j[:3] @ expected)
    assert sag["high_thermal_load"] is True and sag["j4_torque_nm"] == -9.
    w = np.array([-1.,4.,3.,.24,-.35,.4])
    speed = np.arange(-3,4)*.001
    tau = gravity + j.T @ w + cfg.coulomb_friction_nm * np.tanh(speed/.002)
    estimate = dyn.estimate_external_wrench(j, tau, gravity, speed, cfg, damping=1e-6)
    np.testing.assert_allclose(estimate["wrench_base"], w)
    assert estimate["residual_torque_norm_nm"] < 1e-8 and estimate["calibrated_force"] is False
    rank_zero = dyn.estimate_external_wrench(j*0, tau, gravity)
    assert not np.any(rank_zero["wrench_base"]) and rank_zero["residual_torque_norm_nm"] > 0


def contact_samples():
    samples = []
    for i in range(32):
        x = max(i-3,0) * .001
        v = (.015 + .01*np.sin(i)) if x else 0.
        lateral = 2. if 10 <= i < 20 else 0.
        samples.append(dict(stamp_s=1796195861.123456 + .1*i, pos_m=[i*.001,0,x], vel_m_s=[.01,0,v],
                            wrench_base=[lateral,0,820*x+9*v,0,0,0]))
    return samples


def test_contact_onset_fit_and_slip_require_motion():
    rows = contact_samples()
    report = dyn.identify_contact_impedance(rows, (0,0,4))
    assert report["contact_detected"] and report["onset_stamp_s"] == rows[4]["stamp_s"]
    assert report["k_env_n_m"] == pytest.approx(820)
    assert report["d_env_ns_m"] == pytest.approx(9)
    assert report["peak_lateral_n"] == 2
    assert report["slip_stamp_s"] == rows[20]["stamp_s"] and report["drop_ratio"] == 1
    rows[20]["vel_m_s"][0] = 0.
    assert not dyn.identify_contact_impedance(rows)["slip_detected"]
    assert not dyn.identify_contact_impedance(rows[:4])["contact_detected"]
    assert dyn.identify_contact_impedance(rows[4:6])["k_env_n_m"] is None


def jaw_samples(end=-.09, peak=.35, slip=False):
    rows = [dict(stamp_s=i, position_rad=q, command_rad=-.02, effort_nm=peak*i/9)
            for i, q in enumerate(np.linspace(end-.06, end, 10))]
    if slip:
        rows.append(dict(rows[-1], stamp_s=10, effort_nm=.05))
    return rows


@pytest.mark.parametrize("end,peak,slip,label", [
    (-.043,.1,False,"empty"), (-.09,.35,False,"cloth_bite"),
    (-.22,.65,False,"high_friction_hitch"), (-.09,.35,True,"slip_detected")])
def test_jaw_impedance_and_classes(end, peak, slip, label):
    rows = jaw_samples(end,peak,slip)
    r = dyn.identify_jaw_impedance(rows)
    assert r["classification"] == label and r["peak_effort_nm"] == peak
    assert r["onset_angle_rad"] <= end
    assert r["jaw_stiffness_nm_rad"] == pytest.approx(peak/.06)
    assert r["slip_stamp_s"] == (10 if slip else None)
    r = dyn.identify_jaw_impedance([*rows[:10], dict(rows[9], stamp_s=10, command_rad=-.8, effort_nm=.001)])
    assert not r["slip_detected"]


def test_digest_compact_recoverable_axes_and_exact_peak_stamp():
    rows = contact_samples()
    j = np.random.default_rng(12).normal(size=(6,7))
    for s in rows:
        s.update(jacobian_6x7=j, tau_gravity=np.ones(7), reference_pos_m=np.array(s["pos_m"])+.003)
    cfg = dyn.jetson105_default("left")
    digest = dyn.build_action_dynamics_digest(rows,cfg,jaw_samples=jaw_samples(), temperatures_c={"left_joint1":49})
    encoded = json.dumps(digest, separators=(",",":"), allow_nan=False)
    assert len(encoded) <= 500
    assert digest["peak_event_stamp_s"] == rows[-1]["stamp_s"]
    assert digest["T_c"] == [49,11] and digest["contact_N_m"] == 820
    assert digest["sag_mm"][1] == [-3,-3,-3]
    axes = dyn.compute_task_impedance(j,cfg)["principal"]["K_trans"]["axes"]
    np.testing.assert_allclose(abs(axes.T @ Rotation.from_quat(digest["K_axes"]).as_matrix()), np.eye(3), atol=.002)


def test_finite_difference_base_axes_and_runtime_fallback():
    cfg = dyn.jetson105_default("left")
    q = dict.fromkeys(cfg.joint_names, 0.)
    q["carriage_joint"] = .2
    def fk(p):
        r = Rotation.from_euler("z", np.pi/2) * Rotation.from_rotvec([p["left_joint5"], 0, 0])
        return {"left_palm":dict(position=[p["left_joint1"],p["left_joint5"],p["carriage_joint"]],
                                 quaternion_xyzw=r.as_quat())}
    j = finite_difference_jacobian(fk,q,"left")
    np.testing.assert_allclose(j[:,4], [0,1,0,0,1,0], atol=1e-10)
    calls = []
    native = False
    def value(name, **kw):
        calls.append(name)
        if name == "evo_capabilities":
            return dict(tools=[dict(name="evo_dynamics")] if native else [])
        if name == "evo_status":
            return dict(state=dict(positions=q))
        if name == "evo_dynamics":
            assert kw == dict(side="left", joints=q)
            return {"native":True}
        assert name == "evo_fk" and kw["links"] == ["left_palm"]
        return dict(poses=fk(kw["joints"]))
    ctx = SimpleNamespace(value=value)
    result = query_dynamics(ctx,"left")
    np.testing.assert_allclose(result["jacobian_6x7"],j)
    assert calls.count("evo_fk") == 14 and q["left_joint5"] == 0
    calls.clear()
    native = True
    assert query_dynamics(ctx,"left", joints=q) == {"native":True}
    assert calls == ["evo_capabilities","evo_dynamics"]


CONTACT_STOP = dict(side="left", normal_base=[0, 0, -1], max_normal_n=3., min_z_score=2., debounce_ticks=3)


@pytest.mark.parametrize("options", [{}, {"speed_scale": 0.4}, {"duration_s": 2.0}])
def test_move_body_preview_and_dispatch(tmp_path, monkeypatch, options):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    monkeypatch.setattr(backend.lease, "ensure", Mock())
    status = dict(state="succeeded", physical_stop_verified=True)
    responses = {"preview": {"valid": True}, "move_body": {"state": "accepted", "action_id": "offline"},
                 "action_status": status}
    rpc = Mock(side_effect=lambda method, args, **kw: responses[method])
    monkeypatch.setattr(backend.lease, "rpc", rpc)
    evo = Evo(SimpleNamespace(value=lambda tool, **args: backend.call(tool, args)[0]))
    payload = dict(targets={"left_joint3": .15}, **options)
    assert evo.move_body(preview=True, **payload) == status
    assert rpc.call_args_list == [
        call("preview", {"action": dict(kind="move_body", **payload)}, timeout=20.0),
        call("move_body", payload, request_id=ANY, timeout=20.0),
        call("action_status", {"action_id": "offline"}),
    ]
    status["physical_stop_verified"] = False
    with pytest.raises(EvoActionFailed):
        evo.move_body(**payload)


@pytest.mark.parametrize("options", [
    {}, {"sag_compensation": True}, {"contact_stop": CONTACT_STOP},
    {"sag_compensation": True, "contact_stop": CONTACT_STOP},
])
def test_follow_path_contact_and_sag_options_reach_the_action(options):
    evo = Evo(Mock())
    evo.execute = Mock()
    evo.follow_path("base_link", [], **options)
    evo.execute.assert_called_once_with("evo_follow_path", frame="base_link", waypoints=[], **options)


@pytest.mark.parametrize("option,value", [
    ("sag_compensation", 1), ("contact_stop", {}),
    ("contact_stop", CONTACT_STOP | {"normal_base": [0, 0, 0]}),
    ("contact_stop", CONTACT_STOP | {"debounce_ticks": 0}),
])
def test_follow_path_validates_contact_and_sag_before_preview(option, value):
    ctx = Mock()
    with pytest.raises(ValueError, match=option):
        Evo(ctx).follow_path("base_link", [], preview=True, **{option: value})
    ctx.value.assert_not_called()


@pytest.mark.parametrize("args", [
    {"targets": {}}, {"targets": {"left_joint1": True}}, {"targets": {"left_joint1": float("inf")}},
    {"targets": {"left_joint1": 10**400}}, {"targets": {1: 0}}, {"targets": {"left_joint1": 0}, "speed_scale": 0},
    {"targets": {"left_joint1": 0}, "duration_s": 30}, {"waypoints": [{"targets": {"left_joint1": 0}}]},
    {"targets": {"left_joint1": 0}, "contact_stop": CONTACT_STOP}, {"targets": {"left_joint1": 0}, "sag_compensation": True},
])
def test_move_body_rejects_invalid_requests_before_preview(args):
    ctx = Mock()
    with pytest.raises((ValueError, TypeError)):
        Evo(ctx).move_body(preview=True, **args)
    ctx.value.assert_not_called()


def test_backend_discovers_optional_contract_validates_and_uses_lease(tmp_path, monkeypatch):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    names = ("evo_dynamics","evo_set_impedance")
    optional = [dict(name=n, inputSchema=dict(type="object", properties=dict(side={"enum":["left","right"]}),
                                              required=["side"], additionalProperties=False)) for n in names]
    leased, calls = [], []
    def rpc(method, args):
        calls.append(method)
        return dict(tools=optional) if method == "capabilities" else dict(ok=True)
    monkeypatch.setattr(backend.lease, "rpc", rpc)
    monkeypatch.setattr(backend.lease, "ensure", lambda: leased.append(True))
    assert set(names) <= {t["name"] for t in backend.call("evo_capabilities", {})[0]["tools"]}
    for n in names:
        with pytest.raises(ValueError):
            backend.call(n,dict(side="both"))
        assert backend.call(n,dict(side="right"))[0] == {"ok":True}
    assert leased == [True]
    assert calls == ["capabilities","dynamics","set_impedance"]


def test_mcap_audit_config_and_thermal_ramps(tmp_path):
    from mcap_ros2.writer import Writer
    from rax.operator.dynamics_audit import audit
    from rax.operator.digest import build_digest
    path = tmp_path / "actuators.mcap"
    separator = "\n" + "=" * 80 + "\n"
    with path.open("wb") as stream, Writer(stream) as writer:
        config_schema = writer.register_msgdef("evo_interfaces/msg/DamiaoConfig",
            "evo_interfaces/ConfigJoint[] actuators" + separator + "MSG: evo_interfaces/ConfigJoint\n"
            "string joint_name\nuint8 configured_control_mode\nuint8 verified_control_mode\n"
            "bool control_mode_verified\nfloat64 mit_kp\nfloat64 mit_kd\nfloat64 mit_torque_feedforward_scale\n")
        writer.write_message("/left_arm/damiao/config", config_schema, config_message(), log_time=1)
        telemetry = writer.register_msgdef("evo_interfaces/msg/DamiaoTelemetry",
            "evo_interfaces/Actuator[] actuators" + separator + "MSG: evo_interfaces/Actuator\n"
            "string joint_name\nbuiltin_interfaces/Time feedback_stamp\nbool feedback_valid\nbool feedback_stale\n"
            "bool feedback_faulted\nbool feedback_missing\nbool command_valid\nfloat64 command_position\n"
            "float64 command_velocity\nfloat64 position\nfloat64 velocity\nfloat64 reported_effort\n"
            "float64 rotor_temperature_c\nfloat64 mos_temperature_c\n" + separator +
            "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n")
        for t in range(5):
            row = dict(joint_name="left_joint4",feedback_stamp=dict(sec=t,nanosec=0), feedback_valid=True,
                       feedback_stale=False,feedback_missing=False,feedback_faulted=False, command_valid=True,
                       command_position=.31,command_velocity=0.,position=.3,velocity=0.,reported_effort=-5.,
                       rotor_temperature_c=30.+t*.1,mos_temperature_c=32.+t*.05)
            writer.write_message("/left_arm/damiao/telemetry",telemetry,dict(actuators=[row]), log_time=t+2)
    result = audit(path)
    assert result["active_config"]["left"]["control_mode"][:2] == ("pos_force","pos_force")
    assert result["active_config"]["right"] is None
    assert build_digest(tmp_path)["telemetry"]["mcap_audit"] == result
    assert build_digest(tmp_path / "digest", mcap_path=path)["telemetry"]["mcap_audit"] == result
    assert result["motors"]["left_joint4"]["thermal_ramps"]["windows"][0] == pytest.approx([5.,6.,3.])
    assert result["tracking"]["left_joint4"]["static_error_rad"]["mean"] == pytest.approx(.01)
    assert result["gravity_sag"]["static_load_model_rad"]["left_joint4"]["mean"] == pytest.approx(-5*.57/60)
    assert result["topic_counts"]["/joint_states"] == 0


def test_jetson105_default_sag_is_diagnostic_only():
    left = dyn.jetson105_default("left")
    right = dyn.jetson105_default("right")
    assert left.mit_kp == (0., 0., 37.5, 60.0, 12.5, 200.0, 15.0)
    assert right.mit_kp == (0., 0., 25.0, 100.0, 10.0, 200.0, 18.75)
    assert left.tau_ff_scale[5] == 0.0 and right.tau_ff_scale[5] == 0.0
    tau_g = np.array([3.2, -1.9, -0.8, -3.8, -0.1, -0.08, -0.74])
    sag = dyn.predict_gravity_sag(np.eye(6, 7), tau_g, right)
    assert sag["joint_sag_rad"][6] == pytest.approx(-(1 - 0.68) * (-0.74) / 18.75)
    assert sag["joint_sag_rad"][5] == pytest.approx(-(-0.08) / 200.0)
    assert sag["config_source"] == "jetson105_live_gains"
    assert "q_cmd" not in sag
    assert not hasattr(dyn, "compensate_gravity_sag")


def test_from_evo_dynamics_and_native_sag_passthrough():
    jac = np.eye(6, 7)
    jac[0, 3] = 0.5
    payload = {
        "frame": "base_link",
        "joint_names": list(dyn.arm_joints("left")),
        "control_modes": ["POS_FORCE", "POS_FORCE", "MIT", "MIT", "MIT", "MIT", "MIT"],
        "mit_kp": [None, None, 45.0, 80.0, 25.0, 200.0, 25.0],
        "mit_kd": [None, None, 4.0, 5.0, 1.2, 2.5, 0.9],
        "tau_ff_scale": [None, None, 0.43, 0.43, 0.5, 0.0, 0.62],
        "gain_source": "actuator_config",
        "geometry_gain_source": "last_transmitted_mit_frame",
        "jacobian_6x7": jac.tolist(),
        "gravity_nm": [8.8, 0.05, -0.01, 3.05, 0.02, -0.10, -0.22],
        "gravity_sag": {
            "cartesian_mm": [-10.335, -0.112, -2.140],
            "joint_rad": [None, None, 0.00017, -0.02174, -0.00038, 0.00051, 0.00332],
        },
        "translational_stiffness_diagonal": [26355.05, 3750.64, 647425.78],
    }
    cfg = dyn.ActuatorImpedanceConfig.from_evo_dynamics("left", payload)
    assert cfg is not None
    assert cfg.mit_kp == (0.0, 0.0, 45.0, 80.0, 25.0, 200.0, 25.0)
    assert cfg.source == "last_transmitted_mit_frame"
    offline_sag = dyn.predict_gravity_sag(jac, payload["gravity_nm"], cfg)
    assert offline_sag["joint_sag_rad"][3] == pytest.approx(-(1.0 - 0.43) * 3.05 / 80.0)
    assert offline_sag["sag_mm"][0] == pytest.approx(1000.0 * 0.5 * (-(1.0 - 0.43) * 3.05 / 80.0))

    def value(tool, **kw):
        if tool == "evo_capabilities":
            return {"tools": ["evo_dynamics"]}
        return payload

    res = query_dynamics(SimpleNamespace(value=value), "left")
    assert res["impedance"]["config_source"] == "last_transmitted_mit_frame"
    np.testing.assert_allclose(res["impedance"]["K_trans"], np.diag(payload["translational_stiffness_diagonal"]))
    assert res["impedance"]["diagonal_only"] == ["K_trans"]
    assert res["impedance"]["matrix_sources"]["K_x"] == "offline_estimate:last_transmitted_mit_frame"
    np.testing.assert_allclose(res["sag"]["sag_mm"], [-10.335, -0.112, -2.140])
    assert res["sag"]["joint_sag_rad"][3] == pytest.approx(-0.02174)
    assert res["sag"]["config_source"] == "last_transmitted_mit_frame"
    # Without native gravity_sag, query_dynamics still uses Evo's live gains (80.0, not 60.0).
    no_native_sag = {k: v for k, v in payload.items() if k != "gravity_sag"}
    res_no_sag = query_dynamics(
        SimpleNamespace(value=lambda tool, **kw: {"tools": ["evo_dynamics"]} if tool == "evo_capabilities" else no_native_sag),
        "left",
    )
    assert res_no_sag["sag"]["joint_sag_rad"][3] == pytest.approx(-(1.0 - 0.43) * 3.05 / 80.0)
    # Missing/incomplete live gains gracefully return None.
    assert dyn.ActuatorImpedanceConfig.from_evo_dynamics("left", {"control_modes": ["MIT"] * 7, "mit_kp": [None] * 7}) is None


def test_native_impedance_and_cli_share_coupled_matrices_and_provenance():
    from sdk.perception.cli import cli_dynamics

    cfg = dyn.jetson105_default("right")
    jac = np.eye(6, 7)
    k = np.array([[900., 31., -7.], [31., 3751.91, 13.], [-7., 13., 750.]])
    expected = {"K_trans": k, "D_trans": k / 10, "K_x": np.kron(np.eye(2), k), "D_x": np.eye(6) * 3}
    payload = dict(
        jacobian_6x7=jac.tolist(), gain_source="device", compliance_regularizer=1e-6,
        translational_stiffness_3x3=k.tolist(), translational_stiffness_diagonal=[900., 3752., 750.],
        translational_damping_3x3=expected["D_trans"].tolist(),
        cartesian_stiffness_6x6=expected["K_x"].tolist(), cartesian_damping_6x6=expected["D_x"].tolist(),
    )
    ctx = SimpleNamespace(value=lambda tool, **kw: {"tools": ["evo_dynamics"]} if tool == "evo_capabilities" else payload)
    imp = query_dynamics(ctx, "right")["impedance"]
    cli = cli_dynamics(ctx, side="right")
    assert imp["stiffness_source"] == cli["stiffness_source"] == "device"
    assert imp["diagonal_only"] == []
    assert cli["stiffness_n_m"] == [900., 3751.91, 750.]
    for name, matrix in expected.items():
        assert imp["matrix_sources"][name] == "device"
        np.testing.assert_allclose(imp[name], matrix)
        axes = imp["principal"][name]["axes"]
        np.testing.assert_allclose((axes * imp["principal"][name]["values"]) @ axes.T, matrix, atol=1e-9)
        factor = imp["cholesky"][name]
        np.testing.assert_allclose(factor @ factor.T, matrix, atol=1e-9)
    np.testing.assert_allclose((imp["C_x"] + 1e-6 * np.eye(6)) @ imp["K_x"], np.eye(6), atol=1e-10)
    assert imp["condition_number"] == pytest.approx(np.linalg.cond(expected["K_x"]))

    explicit = query_dynamics(ctx, "right", config=cfg)["impedance"]
    assert explicit["stiffness_source"] == f"offline_estimate:{cfg.source}"
    np.testing.assert_allclose(explicit["K_trans"], dyn.compute_task_impedance(jac, cfg, damping=1e-6)["K_trans"])


@pytest.mark.parametrize("bad", [np.eye(2), np.diag([1., 0., 3.]), np.diag([1., np.nan, 1.]), np.triu(np.ones((3, 3)))])
def test_native_impedance_rejects_invalid_matrices(bad):
    with pytest.raises(ValueError):
        dyn.native_impedance_matrix({"translational_stiffness_3x3": bad}, "translational_stiffness", 3)


def test_effective_speed_scale_and_slowdown_never_exceed_requested():
    from sdk.evo import effective_speed_scale, scale_pair_waypoints, slow_down_pair_waypoints

    limits = {"left_joint1": 0.30, "right_joint1": 0.075}
    assert effective_speed_scale(0.15, limits) == pytest.approx(0.15)
    assert effective_speed_scale(0.03, limits) == pytest.approx(0.03)
    assert effective_speed_scale(1.5, limits) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        effective_speed_scale(0.0, limits)
    wps = scale_pair_waypoints([{"speed_scale": 0.15}, {"speed_scale": 0.55}], limits)
    assert [wp["speed_scale"] for wp in wps] == [0.15, 0.55]
    # Rate-limit slowdown must never raise a speed already below min_speed_scale.
    slower = slow_down_pair_waypoints([{"speed_scale": 0.10}], speed_factor=0.65, min_speed_scale=0.15)
    assert slower[0]["speed_scale"] == pytest.approx(0.10)


@pytest.mark.parametrize("gravity", [
    {"tau_gravity": [2.] * 7},
    {"gravity_nm": None, "tau_gravity": [2.] * 7},
    {"gravity_nm": [2.] * 7},
    {"gravity_nm": [2.] * 7, "tau_gravity": [0.] * 7},
])
def test_native_gravity_and_jacobian_use_encoder_coordinates(gravity):
    cfg = dyn.jetson105_default("left")
    q = dict.fromkeys(cfg.joint_names, .1)
    def value(tool, **kw):
        if tool == "evo_capabilities":
            return {"tools": ["evo_dynamics"], "model": {
                "arm_joint_calibration": {"left_joint5": {"scale": -1, "offset": 0.0}}
            }}
        assert tool == "evo_dynamics" and kw == {"side": "left", "joints": q}
        return dict(jacobian_6x7=np.eye(6,7).tolist(), **gravity)
    result = query_dynamics(SimpleNamespace(value=value), "left", joints=q)
    assert result["tau_gravity"][4] == 2. and result["jacobian_6x7"][4,4] == 1.
    expected = dyn.predict_gravity_sag(result["jacobian_6x7"], [2.] * 7, cfg)
    np.testing.assert_allclose(result["sag"]["joint_sag_rad"], expected["joint_sag_rad"])


def test_dynamics_refuses_native_offsets_and_removed_sdk_overrides():
    rules = {"left_joint5": {"scale": -1, "offset": 0.02}}
    ctx = SimpleNamespace(value=Mock(return_value={"model": {"arm_joint_calibration": rules}}))
    with pytest.raises(ValueError, match="offset"):
        query_dynamics(ctx, "left")
    with pytest.raises(TypeError, match="wrist_model_map"):
        query_dynamics(ctx, "left", wrist_model_map=rules)
    with pytest.raises(TypeError, match="wrist_model_map"):
        finite_difference_jacobian(None, {}, "left", wrist_model_map=rules)
    ctx.value.assert_called_once_with("evo_capabilities")


def test_digest_estimates_from_torques_without_inventing_sag_measurements():
    j = np.eye(6,7)
    cfg = dyn.jetson105_default("right")
    rows = [dict(stamp_s=i, jacobian_6x7=j, tau_meas=[1.,0,2.*i,0,0,0,0], tau_gravity=np.zeros(7),
                 velocities=np.zeros(7)) for i in range(3)]
    digest = dyn.build_action_dynamics_digest(rows,cfg,temperatures_c={"max_c":62,"headroom_c":8})
    assert digest["Fz_N"] == [4.,4.] and digest["T_c"] == [62.,8.]
    assert digest["sag_mm"] == [[0.,0.,0.],None] and digest["modes"] == "PPMMMMM"
    assert digest["peak_event_stamp_s"] == 2


def test_sample_ik_and_select_ik_candidate_respect_bounds_and_preferences():
    from sdk.evo import select_ik_candidate

    cands = [
        {"joints": {"left_joint6": 0.82, "left_joint4": 1.2}, "min_limit_margin_rad": 0.02, "distance_from_current_rad": 0.1, "gravity_torque_norm_nm": 4.0, "seed_label": "primary"},
        {"joints": {"left_joint6": 0.20, "left_joint4": 1.0}, "min_limit_margin_rad": 0.35, "distance_from_current_rad": 0.4, "gravity_torque_norm_nm": 9.5, "seed_label": "swivel_1"},
        {"joints": {"left_joint6": -0.10, "left_joint4": 0.9}, "min_limit_margin_rad": 0.25, "distance_from_current_rad": 0.5, "gravity_torque_norm_nm": 3.2, "seed_label": "swivel_2"},
    ]
    ctx = Mock()
    ctx.value.return_value = {"joints": cands[0]["joints"], "candidates": cands}
    got = Evo(ctx).sample_ik(
        left={"position": [0.55, 0.15, 0.80], "quaternion_xyzw": [0, 0, 0, 1]},
        seed_joints={"left_joint3": 0.2},
        max_candidates=6,
        joint_bounds={"left_joint6": [-0.8, 0.75]},
    )
    assert len(got) == 3
    ctx.value.assert_called_once_with(
        "evo_ik",
        frame="base_link",
        left={"position": [0.55, 0.15, 0.80], "quaternion_xyzw": [0, 0, 0, 1]},
        seed_joints={"left_joint3": 0.2},
        max_candidates=6,
        joint_bounds={"left_joint6": [-0.8, 0.75]},
    )
    # Filtering out left_joint6=0.82 > 0.75 leaves swivel_1 and swivel_2.
    bounds = {"left_joint6": (-0.8, 0.75)}
    assert select_ik_candidate(got, preference="closest", joint_bounds=bounds)["seed_label"] == "swivel_1"
    assert select_ik_candidate(got, preference="margin", joint_bounds=bounds)["seed_label"] == "swivel_1"
    assert select_ik_candidate(got, preference="low_torque", joint_bounds=bounds)["seed_label"] == "swivel_2"
    assert select_ik_candidate(got, preference="balanced", joint_bounds=bounds)["seed_label"] == "swivel_2"


def test_set_impedance_preset_forwards_per_side_gain_and_stiffness_overrides():
    calls = []
    def value(tool, **kw):
        calls.append((tool, kw))
        return {"ok": True, "side": kw["side"], "valid_for_s": kw["valid_for_s"]}
    trace = []
    Evo(SimpleNamespace(value=value)).set_impedance_preset(
        "compliant_surface",
        required=True,
        sides=("left", "right"),
        valid_for_s=20.0,
        kp_scale={"left_joint4": 1.15, "right_joint4": 1.10},
        kd_scale={"left_joint4": 1.25},
        target_stiffness_xyz_n_m=[450.0, 450.0, 120.0],
        trace=trace,
    )
    assert len(calls) == 2
    assert calls[0][1]["kp_scale"] == {"left_joint4": 1.15}
    assert calls[0][1]["kd_scale"] == {"left_joint4": 1.25}
    assert calls[0][1]["target_stiffness_xyz_n_m"] == [450.0, 450.0, 120.0]
    assert calls[1][1]["kp_scale"] == {"right_joint4": 1.10}
    assert "kd_scale" not in calls[1][1]
    assert trace[0]["target_stiffness_xyz_n_m"] == [450.0, 450.0, 120.0]


def test_solve_pair_ik_forwards_orientation_tolerance_and_joint_bounds():
    calls = []
    joints = {f"{s}_joint{i}": 0.1 for s in ("left", "right") for i in range(1, 8)}

    def value(tool, **kw):
        calls.append((tool, kw))
        return {"joints": joints}

    wp = {
        "midpoint": [0.55, 0.0, 0.80],
        "separation": [0.0, 0.30, 0.0],
        "left_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "right_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "left_orientation_tolerance_rad": [0.05, 0.55, 0.05],
        "right_orientation_tolerance_rad": [0.05, 0.45, 0.05],
    }
    sol, err, _ = Evo(SimpleNamespace(value=value)).solve_pair_ik(
        wp, joint_bounds={"left_joint6": [-0.8, 0.75], "right_joint7": [-1.57, 1.12]}
    )
    assert err == "" and sol is not None
    assert calls[0][0] == "evo_ik"
    assert calls[0][1]["left"]["orientation_tolerance_rad"] == [0.05, 0.55, 0.05]
    assert calls[0][1]["right"]["orientation_tolerance_rad"] == [0.05, 0.45, 0.05]
    assert calls[0][1]["joint_bounds"] == {"left_joint6": [-0.8, 0.75], "right_joint7": [-1.57, 1.12]}


def test_camera_aim_geometry_and_rotation_matrix_roundtrip():
    import math
    import numpy as np
    from sdk.geometry import (
        camera_look_at_pose,
        palm_target_for_camera_aim,
        pose_to_se3,
        quat_to_rotation_matrix,
        rotation_matrix_to_quat_xyzw,
    )

    # All 4 Shepperd branches: identity, 180 deg around X, Y, Z, and oblique rotation.
    mats = [
        np.eye(3),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
        quat_to_rotation_matrix([-0.092686, -0.092459, 0.691918, 0.710007]),
    ]
    for mat in mats:
        q = rotation_matrix_to_quat_xyzw(mat)
        assert np.allclose(quat_to_rotation_matrix(q), mat, atol=1e-6)

    # Camera aiming + straight-down singularity fallback.
    cam_in_palm = {
        "position": [0.041856, -0.011312, -0.007442],
        "quaternion_xyzw": [-0.092686, -0.092459, 0.691918, 0.710007],
    }
    for cam_pos, tgt_pos in (([0.42, 0.22, 0.90], [0.68, 0.02, 0.72]), ([0.50, 0.20, 0.95], [0.50, 0.20, 0.72])):
        t_bc = camera_look_at_pose(cam_pos, tgt_pos)
        expected_dir = (np.asarray(tgt_pos) - np.asarray(cam_pos))
        expected_dir = expected_dir / np.linalg.norm(expected_dir)
        assert np.allclose(t_bc[:3, 2], expected_dir, atol=1e-6)
        assert np.isclose(np.linalg.det(t_bc[:3, :3]), 1.0, atol=1e-6)

        palm = palm_target_for_camera_aim(cam_pos, tgt_pos, cam_in_palm, cone_tol_rad=0.20, roll_tol_rad=1.20)
        recomposed = pose_to_se3(palm) @ pose_to_se3(cam_in_palm)
        assert np.allclose(recomposed[:3, 3], cam_pos, atol=1e-4)
        assert np.allclose(recomposed[:3, 2], expected_dir, atol=1e-4)
        tol = palm["orientation_tolerance_rad"]
        assert len(tol) == 3 and all(0.0 <= v <= math.pi for v in tol)
        assert tol[2] > 1.0  # optical Z roll freedom maps strongly onto palm Z


def test_parse_ik_failure_solve_ik_retry_and_aim_wrist_camera():
    import json
    from sdk.evo import DEFAULT_IK_ORIENTATION_TOL_RAD, parse_ik_failure

    # 1) Parse structured EvoRefused + MCP wrapper + legacy plain string.
    structured_err = {
        "code": "refused",
        "message": "model: IK target unreachable within tolerance and joint margin (left: pos_err=0.4mm[ok], ori_excess=0.280rad, limiting=left_joint6@upper)",
        "details": {
            "kind": "ik_unreachable",
            "joint_margin_rad": 0.04,
            "sides": {
                "left": {
                    "position_err_m": 0.0004,
                    "orientation_err_rad": [0.28, -0.01, 0.02],
                    "orientation_excess_rad": 0.28,
                    "position_ok": True,
                    "orientation_ok": False,
                    "limiting_joint": "left_joint6",
                    "limit_side": "upper",
                    "margin_to_bound_rad": 0.0,
                    "at_limit": True,
                }
            },
        },
    }
    parsed = parse_ik_failure(RuntimeError("Evo refused operation: " + json.dumps(structured_err)))
    assert parsed["kind"] == "ik_unreachable"
    assert parsed["position_ok"] is True and parsed["orientation_ok"] is False
    assert parsed["limiting_joint"] == "left_joint6" and parsed["limit_side"] == "upper"
    assert parsed["max_position_err_m"] == 0.0004

    wrapped = parse_ik_failure(
        RuntimeError("MCP tool failed: " + json.dumps({"reason": "Evo refused operation: " + json.dumps(structured_err)}))
    )
    assert wrapped["limiting_joint"] == "left_joint6" and wrapped["position_ok"] is True

    legacy = parse_ik_failure(RuntimeError('Evo refused operation: {"code":"refused","message":"IK target unreachable within tolerance"}'))
    assert legacy["kind"] == "ik_unreachable" and legacy["details"] is None

    # 2) solve_ik attaches default orientation_tolerance_rad, performs 1 diagnostic-guided retry when
    #    position_ok=True & orientation_ok=False, and picks the best candidate.
    calls = []
    good_cand = {
        "joints": {f"left_joint{i}": 0.1 for i in range(1, 8)},
        "min_limit_margin_rad": 0.25,
        "tightest_joint": "left_joint4",
        "distance_from_current_rad": 0.4,
        "gravity_torque_norm_nm": 6.0,
    }

    def value_retry(tool, **kw):
        calls.append((tool, kw))
        if len(calls) == 1:
            raise RuntimeError("Evo refused operation: " + json.dumps(structured_err))
        return {"joints": good_cand["joints"], "candidates": [good_cand]}

    res = Evo(SimpleNamespace(value=value_retry)).solve_ik(
        left={"position": [0.45, 0.22, 0.78], "quaternion_xyzw": [0, 0, 0, 1]},
        joint_margin_rad=0.04,
    )
    assert res["ok"] is True and res["attempts"] == 2
    assert calls[0][1]["left"]["orientation_tolerance_rad"] == list(DEFAULT_IK_ORIENTATION_TOL_RAD)
    assert calls[0][1]["max_candidates"] == 4
    # Retry widened axis 0 (0.28 + 0.04 = 0.32 > 0.12) and stepped margin to 0.025.
    assert calls[1][1]["left"]["orientation_tolerance_rad"][0] >= 0.319
    assert calls[1][1]["joint_margin_rad"] == 0.025

    # 3) No blind retry when position itself is out of reach (position_ok=False, not at_limit).
    far_calls = []
    far_err = {
        "code": "refused",
        "message": "model: IK target unreachable (left: pos_err=450.0mm)",
        "details": {
            "kind": "ik_unreachable",
            "sides": {
                "left": {
                    "position_err_m": 0.45,
                    "orientation_err_rad": [0.0, 0.0, 0.0],
                    "orientation_excess_rad": 0.0,
                    "position_ok": False,
                    "orientation_ok": True,
                    "limiting_joint": "left_joint4",
                    "limit_side": "lower",
                    "margin_to_bound_rad": 0.2,
                    "at_limit": False,
                }
            },
        },
    }

    def value_far(tool, **kw):
        far_calls.append((tool, kw))
        raise RuntimeError("Evo refused operation: " + json.dumps(far_err))

    far_res = Evo(SimpleNamespace(value=value_far)).solve_ik(
        left={"position": [2.0, 0.2, 0.8], "quaternion_xyzw": [0, 0, 0, 1]},
    )
    assert far_res["ok"] is False and far_res["attempts"] == 1 and len(far_calls) == 1
    assert far_res["failure"]["max_position_err_m"] == 0.45

    # 4) aim_wrist_camera solves in one relaxed call with camera-cone tolerance mapped into palm frame.
    aim_calls = []

    def value_aim(tool, **kw):
        aim_calls.append((tool, kw))
        return {"joints": good_cand["joints"], "candidates": [good_cand]}

    cam_in_palm = {
        "position": [0.041856, -0.011312, -0.007442],
        "quaternion_xyzw": [-0.092686, -0.092459, 0.691918, 0.710007],
    }
    aim_res = Evo(SimpleNamespace(value=value_aim)).aim_wrist_camera(
        "left", [0.42, 0.22, 0.90], [0.68, 0.02, 0.72], cam_in_palm
    )
    assert aim_res["ok"] is True and len(aim_calls) == 1
    assert aim_calls[0][1]["left"]["orientation_tolerance_rad"][2] > 1.0


def test_transit_eef_chunks_large_move_and_impedance_retries_stationary_settle():
    # 1) transit_eef solves relaxed IK and chunks a large rest-to-pose move via move_body_safe.
    calls = []
    solved_q = {f"left_joint{i}": 0.0 for i in range(1, 8)}
    solved_q["left_joint4"] = 1.6  # large jump from 0.0 at slow velocity cap -> requires chunking

    def value_transit(tool, **kw):
        calls.append((tool, kw))
        if tool == "evo_ik":
            return {"joints": solved_q, "candidates": [{"joints": solved_q, "min_limit_margin_rad": 0.2}]}
        if tool == "evo_status":
            return {"state": {"positions": {f"left_joint{i}": 0.0 for i in range(1, 8)}}}
        if tool == "evo_move_body":
            return {"action_id": f"act-{len(calls)}", "state": "accepted"}
        if tool in ("rax_wait_action", "evo_action_status"):
            return {"action_id": kw["action_id"], "state": "succeeded", "physical_stop_verified": True}
        raise AssertionError(f"unexpected tool {tool}")

    res = Evo(SimpleNamespace(value=value_transit)).transit_eef(
        left={"position": [0.40, 0.22, 0.76], "quaternion_xyzw": [0, 0, 0, 1]},
        speed_scale=0.5,
        joint_vel_limits={"left_joint4": 0.1},
        max_horizon_s=15.0,
    )
    assert res["ok"] is True
    move_calls = [kw for tool, kw in calls if tool == "evo_move_body"]
    assert len(move_calls) >= 2  # split automatically instead of hitting a single-segment horizon/velocity error
    assert move_calls[-1]["targets"]["left_joint4"] == 1.6

    # 2) set_impedance_preset retries transient post-stop stationary refusal without masking faults.
    imp_calls = []
    trace = []

    def value_imp(tool, **kw):
        imp_calls.append((tool, kw))
        if len(imp_calls) == 1:
            raise RuntimeError('Evo refused operation: {"code":"refused","message":"impedance requires stationary robot and ready actuators"}')
        return {"ok": True, "side": kw["side"], "valid_for_s": kw["valid_for_s"]}

    Evo(SimpleNamespace(value=value_imp)).set_impedance_preset(
        "nominal",
        required=True,
        sides=("left",),
        valid_for_s=8.0,
        stationary_backoff_s=(0.0, 0.0),
        trace=trace,
    )
    assert len(imp_calls) == 2
    assert any(ev.get("event") == "set_impedance_settle_retry" for ev in trace)


def test_calibrated_contact_stop_validation_probe_dynamics_and_probe_surface():
    # 1) _validate_contact_stop enforces exact calibrated keys and rejects legacy tare fields.
    for bad in (
        CONTACT_STOP | {"mode": "relative_tare"},
        CONTACT_STOP | {"max_normal_lag_m": 0.005},
        CONTACT_STOP | {"tare_samples": 3},
        {k: v for k, v in CONTACT_STOP.items() if k != "min_z_score"},
        CONTACT_STOP | {"min_z_score": 0.5},
    ):
        with pytest.raises(ValueError, match="contact_stop"):
            Evo(Mock()).follow_path("base_link", [], preview=True, contact_stop=bad)

    # 2) probe_dynamics accepts calibrated dynamics_overlay force without micro_dynamics.
    overlay = {"configured": True}
    def value_overlay(tool, **kw):
        assert tool == "evo_dynamics"
        return {
            "dynamics_overlay": overlay,
            "external_wrench": {
                "wrench_base": [0.1, -0.2, 0.3, 0.0, 0.0, 0.0],
                "tau_ext_nm": [0.0] * 7,
                "residual_torque_norm_nm": 0.05,
                "calibrated_force": True,
                "force_uncertainty_n": [0.9, 0.8, 0.7],
            }
        }

    caps = {"tools": [{"name": "evo_dynamics"}], "calibrated_force": True, "dynamics_overlay": overlay}
    def stale(tool, **kw):
        reply = value_overlay(tool, **kw)
        reply["external_wrench"]["calibrated_force"] = False
        return reply

    assert not Evo(SimpleNamespace(value=stale)).probe_dynamics(
        caps, sag=False, contact=True, strict=True, require_calibrated_contact=True
    )[1]
    eff_sag, eff_contact, err = Evo(SimpleNamespace(value=value_overlay)).probe_dynamics(
        caps, sag=False, contact=True, strict=True, require_calibrated_contact=True
    )
    assert eff_sag is False and eff_contact is True and err is None
    eff_sag2, eff_contact2, err2 = Evo(SimpleNamespace(value=value_overlay)).probe_dynamics(
        caps, sag=True, contact=True, strict=False, require_calibrated_contact=True
    )
    assert eff_sag2 is False and eff_contact2 is True and err2 is None

    # 3) probe_surface rejects unsafe fast speed_scale before calling any tool.
    ctx_bad = Mock()
    with pytest.raises(ValueError, match="speed_scale"):
        Evo(ctx_bad).probe_surface("left", speed_scale=0.5)
    for offset in (None, [0., 0., 0.]):
        with pytest.raises(ValueError, match="contact_in_palm_m"):
            Evo(ctx_bad).probe_surface("left", contact_in_palm_m=offset)
    with pytest.raises(ValueError, match="min_travel_m"):
        Evo(ctx_bad).probe_surface("left", max_descent_m=0.02, min_travel_m=0.03, contact_in_palm_m=[0., 0., -.04])
    ctx_bad.value.assert_not_called()

    # 4) probe_surface preview=True previews calibrated contact_stop without impedance or motion.
    prev_calls = []

    def value_prev(tool, **kw):
        prev_calls.append((tool, kw))
        if tool == "evo_fk":
            return {"poses": {"left_palm": {"position": [0.45, 0.2, 0.80], "quaternion_xyzw": [0, 0, 0, 1]}}}
        if tool == "evo_preview":
            return {"valid": True}
        raise AssertionError(f"unexpected tool {tool}")

    prev_res = Evo(SimpleNamespace(value=value_prev)).probe_surface("left", preview=True, contact_in_palm_m=[0., 0., -.04])
    assert prev_res["ok"] is True and prev_res["preview_only"] is True
    assert [t for t, _ in prev_calls] == ["evo_fk", "evo_preview"]
    cs = prev_calls[1][1]["action"]["contact_stop"]
    assert set(cs) == {"side", "normal_base", "max_normal_n", "min_z_score", "debounce_ticks"}
    assert cs["max_normal_n"] == pytest.approx(4.0)
    assert cs["min_z_score"] == pytest.approx(3.5)
    assert cs["debounce_ticks"] == 3

    # 5) Live probe_surface applies compliant_surface, descends with calibrated contact_stop, backs off, and transforms Z.
    live_calls = []
    contact_pose = {"position": [0.45, 0.2, 0.762], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}

    def value_live(tool, **kw):
        live_calls.append((tool, kw))
        if tool == "evo_fk":
            z = [0.80, 0.761, 0.7625][sum(t == "evo_follow_path" for t, _ in live_calls)]
            return {"poses": {"left_palm": {"position": [0.45, 0.2, z], "quaternion_xyzw": [0, 0, 0, 1]}}}
        if tool == "evo_set_impedance":
            return {"ok": True, "side": kw["side"], "valid_for_s": kw["valid_for_s"]}
        if tool == "evo_follow_path":
            return {"action_id": f"act-{len(live_calls)}", "state": "accepted"}
        if tool in ("rax_wait_action", "evo_action_status"):
            if kw["action_id"] == "act-3":
                return {
                    "action_id": kw["action_id"],
                    "state": "succeeded",
                    "reason": "contact_detected",
                    "physical_stop_verified": True,
                    "contact_stop": {
                        "source_us": 123456,
                        "side": "left",
                        "normal_force_n": 4.4,
                        "uncertainty_n": 0.8,
                        "z_score": 5.5,
                        "ridge_adapted": False,
                        "force_source": "dynamics_overlay",
                        "consecutive_hits": 3,
                        "contact_pose_base": contact_pose,
                    },
                }
            return {
                "action_id": kw["action_id"],
                "state": "succeeded",
                "reason": "completed",
                "physical_stop_verified": True,
            }
        raise AssertionError(f"unexpected tool {tool}")

    res = Evo(SimpleNamespace(value=value_live)).probe_surface(
        "left",
        max_descent_m=0.06,
        backoff_m=0.002,
        contact_in_palm_m=[0.0, 0.0, -0.04],
    )
    assert res["ok"] is True and res["contact_detected"] is True and res["confirmed_surface"] is True
    assert res["palm_z_m"] == pytest.approx(0.762)
    assert res["surface_z_m"] == pytest.approx(0.722)
    assert res["travel_m"] == pytest.approx(0.038)
    assert res["palm_travel_m"] == pytest.approx(0.038)
    assert res["normal_force_n"] == pytest.approx(4.4)
    assert res["uncertainty_n"] == pytest.approx(0.8)
    assert res["z_score"] == pytest.approx(5.5)
    assert res["backed_off_m"] == pytest.approx(0.0015)
    imp = [kw for t, kw in live_calls if t == "evo_set_impedance"]
    assert [k["preset"] for k in imp] == ["compliant_surface"] * 2
    moves = [kw for t, kw in live_calls if t == "evo_follow_path"]
    assert len(moves) == 2
    assert "mode" not in moves[0]["contact_stop"]
    assert moves[1]["waypoints"][0]["left"]["position"][2] == pytest.approx(0.763)

    # 6) No-contact completion returns ok=False without backing off.
    no_hit_moves = []

    def value_miss(tool, **kw):
        if tool == "evo_fk":
            return {"poses": {"right_palm": {"position": [0.45, -0.2, 0.80], "quaternion_xyzw": [0, 0, 0, 1]}}}
        if tool == "evo_set_impedance":
            return {"ok": True, "side": kw["side"], "valid_for_s": kw["valid_for_s"]}
        if tool == "evo_follow_path":
            no_hit_moves.append(kw)
            return {"action_id": "miss-1", "state": "accepted"}
        if tool in ("rax_wait_action", "evo_action_status"):
            return {
                "action_id": "miss-1",
                "state": "succeeded",
                "reason": "completed",
                "physical_stop_verified": True,
                "contact_stop": None,
            }
        raise AssertionError(f"unexpected tool {tool}")

    miss = Evo(SimpleNamespace(value=value_miss)).probe_surface("right", contact_in_palm_m=[0., 0., -.04])
    assert miss["ok"] is False and miss["contact_detected"] is False and miss["confirmed_surface"] is False
    assert miss["backed_off_m"] == 0.0
    assert len(no_hit_moves) == 1
    assert miss["surface_z_m"] is None and miss["surface_point_base"] is None and miss["contact_pose_base"] is None

    # 7) Free-space force trigger with zero/upward palm travel preserves stop evidence but rejects surface measurement.
    false_moves = []

    def value_false_trigger(tool, **kw):
        if tool == "evo_fk":
            return {"poses": {"left_palm": {"position": [0.5066, 0.2965, 0.8870], "quaternion_xyzw": [0, 0, 0, 1]}}}
        if tool == "evo_set_impedance":
            return {"ok": True, "side": kw["side"], "valid_for_s": kw["valid_for_s"]}
        if tool == "evo_follow_path":
            false_moves.append(kw)
            return {"action_id": "false-1", "state": "accepted"}
        if tool in ("rax_wait_action", "evo_action_status"):
            return {
                "action_id": "false-1",
                "state": "succeeded",
                "reason": "contact_detected",
                "physical_stop_verified": True,
                "contact_stop": {
                    "source_us": 123456,
                    "side": "left",
                    "normal_force_n": 6.9,
                    "uncertainty_n": 1.8,
                    "z_score": 3.83,
                    "ridge_adapted": False,
                    "force_source": "dynamics_overlay",
                    "consecutive_hits": 3,
                    "contact_pose_base": {
                        "position": [0.5080, 0.2967, 0.8882],
                        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    },
                },
            }
        raise AssertionError(f"unexpected tool {tool}")

    false_res = Evo(SimpleNamespace(value=value_false_trigger)).probe_surface(
        "left", max_descent_m=0.10, backoff_m=0.002, contact_in_palm_m=[0., 0., -.04],
    )
    assert false_res["ok"] is False
    assert false_res["contact_detected"] is True
    assert false_res["confirmed_surface"] is False
    assert false_res["reason"] == "unconfirmed_free_space_trigger"
    assert false_res["surface_z_m"] is None and false_res["surface_point_base"] is None
    assert false_res["travel_m"] == pytest.approx(-0.0012)
    assert false_res["palm_travel_m"] == pytest.approx(-0.0012)
    assert false_res["backed_off_m"] == 0.0
    assert len(false_moves) == 1


@pytest.mark.parametrize("reason", ["path preparation exceeded time budget", "preparation horizon", "joint velocity limit"])
@pytest.mark.parametrize("length", [1, 2])
def test_guarded_pair_refusal_never_executes_an_unguarded_prefix(monkeypatch, reason, length):
    model = Evo(Mock())
    calls = []

    def refuse(frame, waypoints, **kw):
        calls.append(kw["contact_stop"])
        raise RuntimeError(reason)

    monkeypatch.setattr(model, "move_pair", refuse)
    with pytest.raises(RuntimeError, match=reason):
        model.move_pair_safe([{"speed_scale": .2}] * length, contact_stop=CONTACT_STOP)
    assert calls == [CONTACT_STOP]
