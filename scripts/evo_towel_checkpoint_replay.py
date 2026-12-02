"""Replay head perception on saved Evo checkpoint exposures and original ROS bag messages."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from evo_pixel_fold import outline_and_crop, towel_reset


def nearest(reader, topic, wanted_ns, max_skew_ns):
    candidates = []
    for _, _, _, msg in reader.iter_decoded_messages(
            topics=[topic], starting_at=wanted_ns - 100_000_000, ending_before=wanted_ns + 100_000_000):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if abs(stamp - wanted_ns) <= max_skew_ns:
            candidates.append((abs(stamp - wanted_ns), stamp, msg))
    return min(candidates, key=lambda row: row[0]) if candidates else None


def replay(bags, directories, station):
    pending = {}
    for directory in directories:
        for path in directory.rglob('capture.json'):
            capture = json.loads(path.read_text())
            head = capture['observation']['cameras']['base']['capture_us'] * 1000
            wrist = capture['wrists']['left']
            pending[str(path.resolve())] = head, wrist['capture_wall_us'] * 1000
    if not pending:
        raise ValueError('No checkpoint captures found')
    rows = {}
    for bag in bags:
        with bag.open('rb') as stream:
            reader = make_reader(stream, decoder_factories=[DecoderFactory()])
            summary = reader.get_summary()
            if not summary or not summary.statistics:
                raise ValueError(f'Need a closed indexed MCAP: {bag}')
            stats = summary.statistics
            for path, (head_ns, joint_ns) in list(pending.items()):
                if not stats.message_start_time <= head_ns <= stats.message_end_time:
                    continue
                head = nearest(reader, '/base/image/compressed', head_ns, 30_000_000)
                joints = nearest(reader, '/joint_states', joint_ns, 20_000_000)
                if not head or not joints:
                    continue
                frame = cv2.imdecode(np.frombuffer(head[2].data, np.uint8), cv2.IMREAD_COLOR)
                obs = {}
                obs['outline'], _ = outline_and_crop(frame, station, obs)
                assessment = towel_reset.assess_towel(obs)
                rows[path] = dict(checkpoint=Path(path).parent.name, bag=bag.name,
                                  head_stamp_ns=head[1], joint_stamp_ns=joints[1],
                                  head_skew_ms=head[0]/1e6, joint_skew_ms=joints[0]/1e6,
                                  margins_m=obs.get('table_margins_m'), scene=assessment['state'])
                del pending[path]
        if not pending:
            break
    return dict(checkpoints=list(rows.values()), unmatched=sorted(pending))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bags', type=Path, nargs='+', required=True)
    parser.add_argument('--captures', type=Path, nargs='+', required=True)
    parser.add_argument('--station', type=Path, required=True, help='Head calibration and cloth color model')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.bags, args.captures, json.loads(args.station.read_text()))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    if result['unmatched']:
        raise SystemExit(f"{len(result['unmatched'])} checkpoints did not match a bag frame and joint sample")
