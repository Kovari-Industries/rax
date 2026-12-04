"""Prepare a station or read its recorded cycle and review results."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.controller.towel_campaign import JOINTS, validate_station_settings, ledger_path, station_settings


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def stratified_placements(x_mm, y_mm, yaw_deg, seed):
    rng = random.Random(seed)
    # Keep integer offsets symmetric. A limit of one has three distinct levels.
    limits = (x_mm, y_mm, yaw_deg)
    midpoints = [(limit + 1) // 2 for limit in limits]
    levels = [sorted({-limit, -mid, 0, mid, limit}) for limit, mid in zip(limits, midpoints)]
    mid_x, mid_y, mid_yaw = midpoints

    # Reserve the center and one point per quadrant. Vary the corner diagonal
    # and distribute both signs of yaw across the four off-center points.
    sign = rng.choice((-1, 1))
    quadrants = [(-x_mm, -sign * y_mm), (x_mm, sign * y_mm),
                 (-mid_x, sign * mid_y), (mid_x, -sign * mid_y)]
    angles = [-yaw_deg, -mid_yaw, mid_yaw, yaw_deg]
    rng.shuffle(angles)
    evaluation = [(0, 0, 0)] + [(x, y, a) for (x, y), a in zip(quadrants, angles)]
    rng.shuffle(evaluation)

    # Fill the least-used XY cells first, then the least-used yaw levels.
    # Shuffling breaks ties reproducibly, including on a reduced integer grid.
    remaining = [pose for pose in product(*levels) if pose not in evaluation]
    rng.shuffle(remaining)
    cells = Counter((x, y) for x, y, _ in evaluation)
    yaws = Counter(a for _, _, a in evaluation)
    practice = []
    for _ in range(20):
        pose = min(remaining, key=lambda p: (cells[p[:2]], yaws[p[2]]))
        remaining.remove(pose)
        practice.append(pose)
        cells[pose[:2]] += 1
        yaws[pose[2]] += 1

    return {kind: [f'x{x:+d}mm_y{y:+d}mm_yaw{a:+d}deg' for x, y, a in poses]
            for kind, poses in [('practice', practice), ('evaluation', evaluation)]}


def prepare(args):
    if args.placements_file:
        placements = json.loads(args.placements_file.read_text())
        if not isinstance(placements, dict) or placements.keys() != {'practice', 'evaluation'}:
            raise ValueError('Placements file must contain practice and evaluation arrays')
    else:
        placements = stratified_placements(args.x_mm, args.y_mm, args.yaw_deg, args.seed)
    settings = dict(campaign_id=args.campaign, temperature_file=str(args.temperatures.resolve()),
                    limits_c={k: [args.trip, args.resume] for k in sorted(JOINTS)},
                    **placements)
    if args.sensors_file is not None:
        settings['sensors_file'] = str(args.sensors_file)
    if args.rest_targets is not None:
        settings['rest_targets'] = json.loads(args.rest_targets.read_text())
    if args.wrist_map:
        devices = json.loads(args.wrist_map.read_text())
        settings['wrists'] = {side: dict(serial=d['serial'], file=d['target']) for side,d in devices.items()}
    if not 0 < args.resume < args.trip or not args.campaign.replace('-', '').replace('_', '').isalnum():
        raise ValueError('Invalid campaign ID or thermal limits')
    validate_station_settings(settings)
    with args.station.open('x') as stream:
        json.dump(settings, stream, indent=2)


def report(station):
    path = ledger_path(station_settings(station))
    data = json.loads(path.read_text())
    rows = data.get('cycles', [])
    from services.controller.towel_campaign import cycle_metrics
    reviews = []
    for row in rows:
        if 'review_slot' in row:
            result = path.parent/'cycle-reviews'/str(row['id'])/'result.json'
            reviews.append(dict(cycle=row['id'], slot=row['review_slot'],
                                **(json.loads(result.read_text()) if result.exists() else {'outcome':'pending'})))
    import time
    print(json.dumps(dict(metrics=cycle_metrics(rows, time.time()), cycles=[
        dict(id=r['id'], fold=r['fold'], reset=r['reset'], interrupted=r.get('interrupted', 'end' not in r))
        for r in rows], reviews=reviews), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    make = sub.add_parser('prepare')
    make.add_argument('station', type=Path)
    make.add_argument('campaign')
    make.add_argument('temperatures', type=Path)
    make.add_argument('--wrist-map', type=Path, help='Station SDK camera map with serial and target per side')
    make.add_argument('--rest-targets', type=Path, help='JSON file with the seven measured REST joint angles per arm')
    make.add_argument('--trip', type=float, required=True)
    make.add_argument('--resume', type=float, required=True)
    make.add_argument('--seed', type=int, default=261022496)
    make.add_argument('--x-mm', type=positive_int, default=50, help='Maximum absolute X offset in mm (default 50)')
    make.add_argument('--y-mm', type=positive_int, default=60, help='Maximum absolute Y offset in mm (default 60)')
    make.add_argument('--yaw-deg', type=positive_int, default=20, help='Maximum absolute yaw in degrees (default 20)')
    make.add_argument('--placements-file', type=Path, help='Use the practice and evaluation arrays from this JSON file')
    make.add_argument('--sensors-file', type=Path, help='Absolute path to the synchronized joint JSONL file')
    check = sub.add_parser('report')
    check.add_argument('station', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args)
    else:
        report(args.station)
