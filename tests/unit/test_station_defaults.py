"""Exercise host calibration selection without connecting to a robot."""
import json
from pathlib import Path

import pytest

from rax.operator.cli import build_parser, main
from rax.operator.station_defaults import apply_station_defaults


@pytest.fixture
def calibration(artifact_root):
    path = artifact_root / "stations/evo-v3/backend-options.json"
    path.parent.mkdir(parents=True)
    devices = {
        side: {
            "file": str(artifact_root / side),
            "serial": f"{side}-serial",
            "geometry_validated": True,
            "camera_in_palm": {"position": [0.02, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]},
        }
        for side in ("left", "right")
    }
    path.write_text(json.dumps({"wrist_captures": devices, "joint_bounds": {"left_joint6": [-0.8, 0.75]}}))
    return path


def test_run_uses_station_by_default_and_records_the_options(calibration, capsys):
    assert main(["run", "fold_towel", "--dry-run"]) == 0
    cmd = json.loads(capsys.readouterr().out)["configure_cmd"]
    assert cmd[cmd.index("--backend-options") + 1] == str(calibration)
    assert main(["configure", "--task", "fold_towel", "--task-text", "Observe only."]) == 0
    saved = Path(capsys.readouterr().out.strip())
    assert json.loads(saved.read_text())["backend_options"] == json.loads(calibration.read_text())


@pytest.mark.parametrize("argv", [["learn", "fold_towel", "--trials", "1"], ["health"]])
def test_station_selected_for_local_commands(calibration, argv):
    args = build_parser().parse_args(argv)
    apply_station_defaults(args)
    assert args.backend_options == calibration


def test_capture_uses_paired_devices_only_when_requested(calibration):
    args = build_parser().parse_args(["capture", "fold_towel", "--name", "view", "--cameras", "left_arm"])
    apply_station_defaults(args)
    assert args.station_wrists["devices"]["left"]["serial"] == "left-serial"


@pytest.mark.parametrize("argv", [
    ["run", "fold_towel", "--robot", "mock"],
    ["run", "fold_towel", "--control-socket", "/other/robot.sock"],
    ["run", "fold_towel", "--resume", "/saved/operator-input.json"],
    ["configure", "--task", "fold_towel", "--backend-options", "manual.json"],
    ["health", "--socket", "/other/robot.sock"],
    ["health", "--wrist-captures", "manual.json"],
    ["capture", "fold_towel", "--name", "base"],
])
def test_local_file_does_not_affect_other_connections_or_overrides(calibration, argv):
    calibration.write_text("malformed")
    args = build_parser().parse_args(argv)
    before = vars(args).copy()
    apply_station_defaults(args)
    assert vars(args) == before


@pytest.mark.parametrize("change", ["serial", "geometry", "socket", "broken_link"])
def test_invalid_station_fails_before_session_configuration(calibration, change, capsys):
    data = json.loads(calibration.read_text())
    if change == "serial":
        data["wrist_captures"]["left"]["serial"] = "right-serial"
    if change == "geometry":
        data["wrist_captures"]["right"]["geometry_validated"] = False
    if change == "socket":
        data["control_socket"] = "/other/agent.sock"
    calibration.write_text(json.dumps(data))
    if change == "broken_link":
        calibration.unlink()
        calibration.symlink_to("missing")
    with pytest.raises(SystemExit, match="2"):
        main(["run", "fold_towel", "--dry-run"])
    assert "Station calibration" in capsys.readouterr().err
