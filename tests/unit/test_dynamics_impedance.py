import json
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rax.robots.evo_v3 import dynamics_impedance as dyn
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


def test_calibrated_contact_stop_validation_move_eef_and_native_probe_surface():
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

    # 2) move_eef forwards server-side IK preference, bounds, and speed_scale options cleanly.
    eef_calls = []

    def value_eef(tool, **kw):
        eef_calls.append((tool, kw))
        if tool == "evo_move_eef":
            return {"action_id": "eef-1", "state": "accepted"}
        if tool == "evo_action_status":
            return {"action_id": "eef-1", "state": "succeeded", "physical_stop_verified": True}
        raise AssertionError(f"unexpected tool {tool}")

    res_eef = Evo(SimpleNamespace(value=value_eef)).move_eef(
        "base_link",
        left={"position": [0.45, 0.22, 0.78], "quaternion_xyzw": [0, 0, 0, 1]},
        speed_scale=0.35,
        joint_margin_rad=0.05,
        joint_bounds={"left_joint6": [-0.8, 0.75]},
        max_candidates=6,
        preference="balanced",
    )
    assert res_eef["state"] == "succeeded"
    assert eef_calls[0] == (
        "evo_move_eef",
        {
            "frame": "base_link",
            "left": {"position": [0.45, 0.22, 0.78], "quaternion_xyzw": [0, 0, 0, 1]},
            "speed_scale": 0.35,
            "joint_margin_rad": 0.05,
            "joint_bounds": {"left_joint6": [-0.8, 0.75]},
            "max_candidates": 6,
            "preference": "balanced",
        },
    )

    # 3) probe_surface rejects unsafe fast speed_scale, raw bool/float debounce_ticks, backoff_m, or invalid offsets before calling any tool.
    ctx_bad = Mock()
    with pytest.raises(TypeError):
        Evo(ctx_bad).probe_surface("left", backoff_m=0.002, contact_in_palm_m=[0.0, 0.0, -0.04])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="speed_scale"):
        Evo(ctx_bad).probe_surface("left", speed_scale=0.5, contact_in_palm_m=[0.0, 0.0, -0.04])
    for offset in (None, [0.0, 0.0, 0.0]):
        with pytest.raises(ValueError, match="contact_in_palm_m"):
            Evo(ctx_bad).probe_surface("left", contact_in_palm_m=offset)
    with pytest.raises(ValueError, match="min_travel_m"):
        Evo(ctx_bad).probe_surface("left", max_descent_m=0.02, min_travel_m=0.03, contact_in_palm_m=[0.0, 0.0, -0.04])
    for bad_ticks in (True, 1.9, 0, 11):
        with pytest.raises(ValueError, match="debounce_ticks"):
            Evo(ctx_bad).probe_surface("left", debounce_ticks=bad_ticks, contact_in_palm_m=[0.0, 0.0, -0.04])
    with pytest.raises(ValueError, match="max_normal_n"):
        Evo(ctx_bad).probe_surface("left", max_normal_n=True, contact_in_palm_m=[0.0, 0.0, -0.04])
    with pytest.raises(ValueError, match="max_candidates"):
        Evo(ctx_bad).move_eef("base_link", left={"position": [0.45, 0.2, 0.8], "quaternion_xyzw": [0, 0, 0, 1]}, max_candidates=True)
    ctx_bad.value.assert_not_called()

    # 4) probe_surface preview_only=True previews native evo_probe_surface with zero impedance calls.
    prev_calls = []

    def value_prev(tool, **kw):
        prev_calls.append((tool, kw))
        assert tool == "evo_preview"
        return {"valid": True, "duration_s": 1.4}

    prev_res = Evo(SimpleNamespace(value=value_prev)).probe_surface(
        "left", preview_only=True, contact_in_palm_m=[0.0, 0.0, -0.04]
    )
    assert prev_res["ok"] is True and prev_res["preview_only"] is True and prev_res["duration_s"] == 1.4
    assert [t for t, _ in prev_calls] == ["evo_preview"]
    act = prev_calls[0][1]["action"]
    assert act["kind"] == "probe_surface" and act["side"] == "left" and "backoff_m" not in act
    assert act["max_normal_n"] == pytest.approx(4.0) and act["min_z_score"] == pytest.approx(3.5)
    assert act["debounce_ticks"] == 3 and act["contact_in_palm_m"] == [0.0, 0.0, -0.04]

    # 5) Replay frozen native Evo probe_surface response fixtures (qualified, insufficient_travel, completed_no_contact).
    from pathlib import Path
    fixtures = json.loads(Path("rax/robots/evo_v3/protocol_fixtures.json").read_text(encoding="utf-8"))
    probe_fixtures = fixtures["probe_surface_responses"]

    def _wrap_probe_receipt(action_id: str, ps: dict) -> dict:
        contact_stop = (
            {
                "source_us": 123456,
                "side": ps["side"],
                "normal_force_n": ps["normal_force_n"],
                "uncertainty_n": ps["uncertainty_n"],
                "z_score": ps["z_score"],
                "force_source": "dynamics_overlay",
                "consecutive_hits": 3,
                "contact_pose_base": ps["contact_pose_base"],
            }
            if ps.get("contact_detected")
            else None
        )
        return {
            "action_id": action_id,
            "state": "succeeded",
            "reason": "contact_detected" if ps.get("contact_detected") else "completed",
            "physical_stop_verified": True,
            "contact_stop": contact_stop,
            "probe_surface": ps,
        }

    live_calls = []

    def value_live(tool, **kw):
        live_calls.append((tool, kw))
        if tool == "evo_probe_surface":
            return {"action_id": "probe-1", "state": "accepted"}
        if tool == "evo_action_status":
            return _wrap_probe_receipt("probe-1", probe_fixtures["qualified_contact"])
        raise AssertionError(f"unexpected tool {tool}")

    res = Evo(SimpleNamespace(value=value_live)).probe_surface(
        "left", max_descent_m=0.06, contact_in_palm_m=[0.0, 0.0, -0.04]
    )
    assert res["ok"] is True and res["contact_detected"] is True
    assert res["contact_qualified"] is True and res["min_travel_met"] is True
    assert res["contact_z_m"] == pytest.approx(probe_fixtures["qualified_contact"]["contact_z_m"])
    assert res["travel_m"] == pytest.approx(probe_fixtures["qualified_contact"]["travel_m"])
    assert res["action_id"] == "probe-1"
    assert not any(t == "evo_set_impedance" for t, _ in live_calls)
    assert [t for t, _ in live_calls] == ["evo_probe_surface", "evo_action_status"]

    # 6) No-contact completion returns ok=False, contact_qualified=False, and contact_z_m=None.
    def value_miss(tool, **kw):
        if tool == "evo_probe_surface":
            return {"action_id": "miss-1", "state": "accepted"}
        if tool == "evo_action_status":
            return _wrap_probe_receipt("miss-1", probe_fixtures["completed_no_contact"])
        raise AssertionError(f"unexpected tool {tool}")

    miss = Evo(SimpleNamespace(value=value_miss)).probe_surface("right", contact_in_palm_m=[0.0, 0.0, -0.04])
    assert miss["ok"] is False and miss["contact_detected"] is False and miss["contact_qualified"] is False
    assert miss["contact_z_m"] is None

    # 7) Free-space force trigger before min_travel_m preserves stop evidence but rejects qualification.
    def value_false_trigger(tool, **kw):
        if tool == "evo_probe_surface":
            return {"action_id": "false-1", "state": "accepted"}
        if tool == "evo_action_status":
            return _wrap_probe_receipt("false-1", probe_fixtures["insufficient_travel"])
        raise AssertionError(f"unexpected tool {tool}")

    false_res = Evo(SimpleNamespace(value=value_false_trigger)).probe_surface(
        "left", max_descent_m=0.10, contact_in_palm_m=[0.0, 0.0, -0.04]
    )
    assert false_res["ok"] is False and false_res["contact_detected"] is True
    assert false_res["contact_qualified"] is False and false_res["min_travel_met"] is False
    assert false_res["reason"] == "insufficient_travel_before_contact"
    assert false_res["contact_z_m"] is None


@pytest.mark.parametrize("fixture_key", ["insufficient_travel", "completed_no_contact"])
def test_run_sequence_aborts_immediately_on_unqualified_probe_surface(fixture_key):
    from pathlib import Path

    fixtures = json.loads(Path("rax/robots/evo_v3/protocol_fixtures.json").read_text(encoding="utf-8"))
    ps = fixtures["probe_surface_responses"][fixture_key]
    probe_receipt = {
        "action_id": f"probe-{fixture_key}",
        "state": "succeeded",
        "reason": "contact_detected" if ps.get("contact_detected") else "completed",
        "physical_stop_verified": True,
        "contact_stop": {"side": ps["side"], "normal_force_n": ps["normal_force_n"], "z_score": ps["z_score"]} if ps.get("contact_detected") else None,
        "probe_surface": ps,
    }
    calls = []

    class SeqCtx:
        supports_wait_action = False

        def value(self, tool, **kw):
            calls.append(tool)
            if tool == "evo_status":
                return {"armed": True, "feedback_fresh": True, "motion_blocked": False, "active_action": None, "state": {}}
            if tool == "evo_probe_surface":
                return {"action_id": probe_receipt["action_id"], "state": "accepted"}
            if tool == "evo_action_status":
                return probe_receipt
            if tool == "evo_observe":
                return {"ok": True, "observation_id": "obs-after", "cameras": {}}
            raise AssertionError(f"Subsequent step must not run after unqualified probe; got {tool}")

    steps = [
        {"kind": "probe_surface", "side": "left", "max_descent_m": 0.06, "contact_in_palm_m": [0.0, 0.0, -0.04]},
        {"kind": "follow_path", "frame": "base_link", "waypoints": [{"left": {"position": [0.45, 0.2, 0.72], "quaternion_xyzw": [0, 0, 0, 1]}}]},
    ]
    out = Evo(SeqCtx()).run_sequence(steps)
    assert out["ok"] is False
    assert out["failed_step"] == 0 and out["failed_kind"] == "probe_surface"
    assert out["failure_result"]["probe_surface"] == ps
    if probe_receipt.get("contact_stop") is not None:
        assert out["failure_result"]["contact_stop"] == probe_receipt["contact_stop"]
    assert "evo_follow_path" not in calls
