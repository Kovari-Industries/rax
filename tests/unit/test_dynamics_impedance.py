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
    expected = np.r_[0., 0., gravity[2:] * (1 - np.array(cfg.tau_ff_scale[2:])) / cfg.kq[2:]]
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
    assert digest["sag_mm"][1] == [3,3,3]
    axes = dyn.compute_task_impedance(j,cfg)["principal"]["K_trans"]["axes"]
    np.testing.assert_allclose(abs(axes.T @ Rotation.from_quat(digest["K_axes"]).as_matrix()), np.eye(3), atol=.002)


def test_finite_difference_base_axes_and_runtime_fallback():
    cfg = dyn.jetson105_default("left")
    q = dict.fromkeys(cfg.joint_names, 0.)
    q["carriage_joint"] = .2
    model_map = {"left_joint5":dict(scale=-1, offset=.2)}
    def fk(p):
        r = Rotation.from_euler("z", np.pi/2) * Rotation.from_rotvec([p["left_joint5"], 0, 0])
        return {"left_palm":dict(position=[p["left_joint1"],p["left_joint5"],p["carriage_joint"]],
                                 quaternion_xyzw=r.as_quat())}
    j = finite_difference_jacobian(fk,q,"left",wrist_model_map=model_map)
    np.testing.assert_allclose(j[:,4], [0,-1,0,0,-1,0], atol=1e-10)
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
    result = query_dynamics(ctx,"left", wrist_model_map=model_map)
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


def test_jetson105_live_gains_and_bounded_sag_compensation():
    left = dyn.jetson105_default("left")
    right = dyn.jetson105_default("right")
    assert left.mit_kp == (0., 0., 37.5, 60.0, 12.5, 200.0, 15.0)
    assert right.mit_kp == (0., 0., 25.0, 100.0, 10.0, 200.0, 18.75)
    assert left.tau_ff_scale[5] == 0.0 and right.tau_ff_scale[5] == 0.0
    # Right J7 at REST: predict_gravity_sag predicts q_sag = (1-0.68)*(-0.74)/18.75 = -0.0126 rad;
    # compensate_gravity_sag cancels it with +0.0126 rad so q_cmd + q_sag == q_des!
    q_des = np.array([0.5, -0.16, 0.0, -0.96, 0.03, 0.04, -0.60])
    tau_g = np.array([3.2, -1.9, -0.8, -3.8, -0.1, -0.08, -0.74])
    comp = dyn.compensate_gravity_sag(q_des, tau_g, right, max_delta_rad=0.035)
    sag = dyn.predict_gravity_sag(np.eye(6, 7), tau_g, right)
    assert comp["delta_rad"][0] == 0.0 and comp["delta_rad"][1] == 0.0
    assert comp["delta_rad"][6] == pytest.approx(-(1 - 0.68) * (-0.74) / 18.75)
    assert comp["delta_rad"][5] == pytest.approx(-(-0.08) / 200.0)
    np.testing.assert_allclose(comp["q_cmd"][2:] + sag["joint_sag_rad"][2:], q_des[2:])
    assert not comp["clamped"]
    # Extreme torque gets safely clamped and respects joint bounds
    huge = dyn.compensate_gravity_sag(
        q_des, np.array([0., 0., -20., -20., -20., -20., -20.]), left,
        max_delta_rad=0.035, upper=q_des + 0.020,
    )
    assert huge["clamped"] is True
    assert np.all(huge["delta_rad"][2:] <= 0.020 + 1e-12)
    assert huge["delta_rad"][0] == 0.0 and huge["delta_rad"][1] == 0.0


@pytest.mark.parametrize("gravity", [
    {"tau_gravity": [2.] * 7},
    {"gravity_nm": None, "tau_gravity": [2.] * 7},
    {"gravity_nm": [2.] * 7},
    {"gravity_nm": [2.] * 7, "tau_gravity": [0.] * 7},
])
def test_native_mapped_gravity_and_jacobian_use_encoder_coordinates(gravity):
    cfg = dyn.jetson105_default("left")
    q = dict.fromkeys(cfg.joint_names, .1)
    def value(tool, **kw):
        if tool == "evo_capabilities":
            return {"tools":["evo_dynamics"]}
        if tool == "evo_status":
            return dict(state=dict(positions=q))
        assert tool == "evo_dynamics" and kw["joints"]["left_joint5"] == pytest.approx(-.08)
        return dict(jacobian_6x7=np.eye(6,7).tolist(), **gravity)
    result = query_dynamics(SimpleNamespace(value=value),"left",
                            wrist_model_map={"left_joint5":{"scale":-1.,"offset":.02}})
    assert result["tau_gravity"][4] == -2. and result["jacobian_6x7"][4,4] == -1.
    expected = dyn.predict_gravity_sag(result["jacobian_6x7"], [2., 2., 2., 2., -2., 2., 2.], cfg)
    np.testing.assert_allclose(result["sag"]["joint_sag_rad"], expected["joint_sag_rad"])


def test_compact_capabilities_resolve_native_wrist_map_schema():
    model_map = {"left_joint5": {"scale": -1, "offset": 0.02}}
    ctx = SimpleNamespace(
        value=Mock(side_effect=[{"tools": [{"name": "evo_dynamics"}]}, {"native": True}]),
        list_tools=Mock(return_value=[{
            "name": "evo_dynamics", "inputSchema": {"properties": {"wrist_model_map": {}}},
        }]),
    )
    assert query_dynamics(ctx, "left", wrist_model_map=model_map) == {"native": True}
    ctx.list_tools.assert_called_once_with(scope="full")
    ctx.value.assert_called_with("evo_dynamics", side="left", wrist_model_map=model_map)


def test_digest_estimates_from_torques_without_inventing_sag_measurements():
    j = np.eye(6,7)
    cfg = dyn.jetson105_default("right")
    rows = [dict(stamp_s=i, jacobian_6x7=j, tau_meas=[1.,0,2.*i,0,0,0,0], tau_gravity=np.zeros(7),
                 velocities=np.zeros(7)) for i in range(3)]
    digest = dyn.build_action_dynamics_digest(rows,cfg,temperatures_c={"max_c":62,"headroom_c":8})
    assert digest["Fz_N"] == [4.,4.] and digest["T_c"] == [62.,8.]
    assert digest["sag_mm"] == [[0.,0.,0.],None] and digest["modes"] == "PPMMMMM"
    assert digest["peak_event_stamp_s"] == 2
