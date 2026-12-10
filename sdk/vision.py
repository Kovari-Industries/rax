"""Thin workspace client and CLI for locally staged TensorRT vision models (RF-DETR, DINOv3, SAM 2.1).

Zero ML dependencies inside the workspace: talks to the warm host GPU vision service
over `RAX_MCP_SOCKET` so calls stay sub-100 ms with zero downloads during runs.
"""
from __future__ import annotations

import argparse
import json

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
        args = {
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
        args = {'image_path': str(image_path)}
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
        args = {
            'source_image_path': str(source_image_path),
            'target_image_path': str(target_image_path),
            'points_px': [[float(u), float(v)] for u, v in points_px],
        }
        if target_box_xyxy_px is not None:
            args['target_box_xyxy_px'] = [float(v) for v in target_box_xyxy_px]
        if output_npz_path is not None:
            args['output_npz_path'] = str(output_npz_path)
        return self.ctx.value('vision_dino_match', **args)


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
            out = v.detect(args.image_path, score_threshold=args.score, max_detections=args.max_det,
                           classes=args.classes)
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
