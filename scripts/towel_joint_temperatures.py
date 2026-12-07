"""Publish temperatures for legacy single-bus, all-Damiao towel stations only.

The hybrid arms on jetson-112 require a station-specific telemetry source.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import struct
import threading
import uuid

# Legacy DaMiao send IDs 1..8 and 9..16, feedback at send ID + 0x10.
JOINTS = {0x11 + offset + i: side + ('_finger_joint1' if i == 7 else f'_joint{i+1}')
          for side, offset in [('left', 0), ('right', 8)] for i in range(8)}


def _write_snapshot(path: Path, samples: dict) -> None:
    """Atomically publish live telemetry without blocking the CAN reader on fsync."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(samples, stream, sort_keys=True)
            stream.write('\n')
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _publisher_loop(path: Path, samples: dict, stop: threading.Event) -> None:
    """Publish snapshots on a fixed 20 Hz timer independent of CAN traffic bursts."""
    while not stop.wait(0.05):
        snap = dict(samples)
        if snap:
            _write_snapshot(path, snap)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--interface', default='canarms')
    args = cli.parse_args()
    samples = {}
    stop = threading.Event()
    writer = threading.Thread(target=_publisher_loop, args=(args.output, samples, stop), daemon=True)
    writer.start()
    try:
        with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
            bus.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
            bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                           b''.join(struct.pack('=II', address, 0xc00007ff) for address in JOINTS))
            stamp_option = getattr(socket, 'SO_TIMESTAMPNS', 35)
            bus.setsockopt(socket.SOL_SOCKET, stamp_option, 1)
            bus.bind((args.interface,))
            unpack_id = struct.Struct('=I').unpack_from
            unpack_ts = struct.Struct('@ll').unpack
            while True:
                raw, ancillary, _, _ = bus.recvmsg(72, 128)
                address = unpack_id(raw)[0]
                if address not in JOINTS or raw[4] != 8:
                    continue
                stamp = None
                for level, kind, value in ancillary:
                    if level == socket.SOL_SOCKET and kind == stamp_option:
                        stamp = value
                        break
                if stamp is None:
                    continue
                sec, ns = unpack_ts(stamp)
                stamp_s = sec + ns * 1e-9
                joint = JOINTS[address]
                prev = samples.get(joint)
                if prev is not None and stamp_s < prev['stamp_s']:
                    continue
                status = raw[8] >> 4
                samples[joint] = dict(stamp_s=stamp_s, mos_c=raw[14], rotor_c=raw[15],
                                      valid=status in (0, 1), drive_status=status)
    finally:
        stop.set()
        writer.join(timeout=1.0)


if __name__ == '__main__':
    main()
