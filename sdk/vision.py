"""Thin workspace clients and CLI for GPU vision models over `RAX_MCP_SOCKET`.

Zero ML dependencies inside the workspace:
- ``Vision`` wraps locally staged host TensorRT models (RF-DETR, DINOv3, SAM 2.1).
- ``Sam`` wraps Evo backend SAM 3.1 segmentation and video tracking jobs.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

from .runtime import Context


class Vision:
    """High-level wrapper for `vision_status`, `vision_detect`, `vision_segment`, `vision_dino_match`."""

    def __init__(self, context: Context):
        self.ctx = context

    def status(self) -> dict:
        return self.ctx.value('vision_status')

    def detect(
        self,
        image_path: str,
        *,
        score_threshold: float = 0.35,
        max_detections: int = 25,
        classes: list[str] | None = None,
    ) -> dict:
        args: dict[str, Any] = {
            'image_path': str(image_path),
            'score_threshold': float(score_threshold),
            'max_detections': int(max_detections),
        }
        if classes is not None:
            args['classes'] = list(classes)
        return self.ctx.value('vision_detect', **args)

    def segment(
        self,
        image_path: str,
        *,
        points_px: list[list[float]] | None = None,
        point_labels: list[int] | None = None,
        box_xyxy_px: list[float] | None = None,
        output_mask_path: str | None = None,
    ) -> dict:
        args: dict[str, Any] = {'image_path': str(image_path)}
        if points_px is not None:
            args['points_px'] = [[float(u), float(v)] for u, v in points_px]
        if point_labels is not None:
            args['point_labels'] = [int(v) for v in point_labels]
        if box_xyxy_px is not None:
            args['box_xyxy_px'] = [float(v) for v in box_xyxy_px]
        if output_mask_path is not None:
            args['output_mask_path'] = str(output_mask_path)
        return self.ctx.value('vision_segment', **args)

    def dino_match(
        self,
        source_image_path: str,
        target_image_path: str,
        points_px: list[list[float]],
        *,
        target_box_xyxy_px: list[float] | None = None,
        output_npz_path: str | None = None,
    ) -> dict:
        args: dict[str, Any] = {
            'source_image_path': str(source_image_path),
            'target_image_path': str(target_image_path),
            'points_px': [[float(u), float(v)] for u, v in points_px],
        }
        if target_box_xyxy_px is not None:
            args['target_box_xyxy_px'] = [float(v) for v in target_box_xyxy_px]
        if output_npz_path is not None:
            args['output_npz_path'] = str(output_npz_path)
        return self.ctx.value('vision_dino_match', **args)


class Sam:
    """Evo SAM 3.1 jobs through the same MCP interface as interactive tools.

    Masks supply pixel evidence only.
    """

    def __init__(self, context: Any):
        self.context = context

    def segment(self, observation_id: str, camera: str = 'base', **prompts: Any) -> dict:
        return self.context.value(
            'evo_sam_segment', observation_id=observation_id, camera=camera, **prompts
        )

    def track(self, observation_ids: Any, camera: str = 'base', **prompts: Any) -> dict:
        return self.context.value(
            'evo_sam_track',
            observation_ids=list(observation_ids),
            camera=camera,
            **prompts,
        )

    def cancel(self, job: dict[str, Any]) -> dict:
        return self.context.value('evo_sam_cancel', job_id=job['job_id'])

    def wait(self, job: dict[str, Any], timeout_s: float = 125) -> dict:
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('timeout_s must be finite and positive')
        deadline = time.monotonic() + timeout_s

        def check_deadline() -> None:
            if time.monotonic() >= deadline:
                try:
                    self.cancel(job)
                except Exception as error:
                    raise TimeoutError('SAM wait timed out; cancellation failed') from error
                raise TimeoutError('SAM wait timed out; cancellation requested')

        # Check each response boundary, including artifact retrieval. A synchronous
        # RPC cannot be interrupted here; use a separate Context for urgent calls.
        while True:
            check_deadline()
            status = self.context.value('evo_sam_result', job_id=job['job_id'])
            check_deadline()
            if status['state'] in ('cancelled', 'failed'):
                raise RuntimeError(f"SAM job {status['state']}: {status.get('error')}")
            if status['state'] == 'succeeded':
                count = status['frame_count']
                if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 64:
                    raise ValueError('invalid SAM frame count')
                frames = []
                for index in range(count):
                    check_deadline()
                    page = self.context.value('evo_sam_result', job_id=job['job_id'], frame_index=index)
                    check_deadline()
                    if page.get('state') != 'succeeded' or page.get('result') != status['result']:
                        raise ValueError('SAM result changed during retrieval')
                    frames.append(page['frame'])
                return {**status['result'], 'frames': frames}
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


def _parse_points(values: list[str]) -> list[list[float]]:
    points = []
    for raw in values:
        u, v = raw.split(',', 1)
        points.append([float(u), float(v)])
    return points


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    sub.add_parser('status', help='Show staged local GPU vision models and cache status')

    p_det = sub.add_parser('detect', help='Run RF-DETR detection on a workspace image')
    p_det.add_argument('image_path')
    p_det.add_argument('--score', type=float, default=0.35)
    p_det.add_argument('--max', dest='max_det', type=int, default=25)
    p_det.add_argument('--classes', nargs='+')

    p_seg = sub.add_parser('segment', help='Run SAM 2.1 segmentation on a workspace image')
    p_seg.add_argument('image_path')
    p_seg.add_argument('--points', nargs='+', help='u,v pixel pairs')
    p_seg.add_argument('--labels', nargs='+', type=int, help='1=fg 0=bg matching --points')
    p_seg.add_argument('--box', nargs=4, type=float, metavar=('X1', 'Y1', 'X2', 'Y2'))
    p_seg.add_argument('--output', dest='output_mask_path')

    p_match = sub.add_parser('match', help='Run DINOv3 dense correspondence between two images')
    p_match.add_argument('source_image_path')
    p_match.add_argument('target_image_path')
    p_match.add_argument('--points', nargs='+', required=True, help='u,v pixel pairs in source image')
    p_match.add_argument('--target-box', nargs=4, type=float, metavar=('X1', 'Y1', 'X2', 'Y2'))
    p_match.add_argument('--output-npz')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    with Context() as ctx:
        v = Vision(ctx)
        if args.cmd == 'status':
            out = v.status()
        elif args.cmd == 'detect':
            out = v.detect(
                args.image_path,
                score_threshold=args.score,
                max_detections=args.max_det,
                classes=args.classes,
            )
        elif args.cmd == 'segment':
            out = v.segment(
                args.image_path,
                points_px=_parse_points(args.points) if args.points else None,
                point_labels=args.labels,
                box_xyxy_px=args.box,
                output_mask_path=args.output_mask_path,
            )
        elif args.cmd == 'match':
            out = v.dino_match(
                args.source_image_path,
                args.target_image_path,
                _parse_points(args.points),
                target_box_xyxy_px=args.target_box,
                output_npz_path=args.output_npz,
            )
        else:
            raise ValueError(args.cmd)
    print(json.dumps(out, separators=(',', ':'), allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
