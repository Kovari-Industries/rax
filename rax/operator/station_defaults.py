"""Select the operator-installed wrist calibration for new local Evo sessions."""
import argparse
import json

from rax.robots.evo_v3.options import DEFAULTS, EvoOptions
from rax.storage_root import artifact_root


def apply_station_defaults(args: argparse.Namespace) -> None:
    """Explicit options, saved sessions and other robots keep their own calibration."""
    if args.command not in {"configure", "run", "learn", "health", "capture"}:
        return
    if getattr(args, "robot", "evo-v3") != "evo-v3":
        return
    if any(getattr(args, key, None) is not None for key in ("resume", "backend_options", "wrist_captures")):
        return
    socket = getattr(args, "control_socket", None) or getattr(args, "socket", None)
    if socket is not None and str(socket) != DEFAULTS["control_socket"]:
        return
    if args.command == "capture" and not {"left_arm", "right_arm"}.intersection(args.cameras):
        return

    path = artifact_root() / "stations" / "evo-v3" / "backend-options.json"
    try:
        path.lstat()
    except FileNotFoundError:
        return
    # A broken installation must not silently drop a required wrist or its limits.
    if not path.is_file():
        raise ValueError(f"Expected a station calibration file at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "control_socket" in data:
        raise ValueError(f"Expected local backend options without a socket override in {path}")
    wrists = EvoOptions(data).wrist_captures
    if not wrists or not wrists["required"] or set(wrists["devices"]) != {"left", "right"}:
        raise ValueError(f"Expected two required wrist cameras in {path}")
    for side, device in wrists["devices"].items():
        if not device.get("camera_in_palm") or data["wrist_captures"][side].get("geometry_validated") is not True:
            raise ValueError(f"Missing validated {side} camera mount in {path}")
    if args.command == "capture":
        args.station_wrists = wrists
    else:
        args.backend_options = path
