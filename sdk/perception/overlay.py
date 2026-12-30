"""Fast OpenCV calibrated 3D-to-2D geometry and tabletop verification overlays."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from ..geometry import (
    as_intrinsics,
    as_vector,
    invert_se3,
    pose_to_se3,
    positive_number,
    quat_to_rotation_matrix,
    unit_vector,
)
from .camera import NEAR_M, camera_points, project_points_to_image, undistort_pixels
from .plane import height_above_plane, plane_tangent_basis


def _grid_segments(center: np.ndarray, u_hat: np.ndarray, v_hat: np.ndarray, half: float, offsets: np.ndarray) -> np.ndarray:
    """Return ``(4 * len(offsets), 3)`` interleaved start/end 3D points for a square metric grid."""
    u_centres = center[None, :] + offsets[:, None] * v_hat[None, :]
    v_centres = center[None, :] + offsets[:, None] * u_hat[None, :]
    u_starts, u_ends = u_centres - half * u_hat, u_centres + half * u_hat
    v_starts, v_ends = v_centres - half * v_hat, v_centres + half * v_hat
    u_pairs = np.stack((u_starts, u_ends), axis=1).reshape(-1, 3)
    v_pairs = np.stack((v_starts, v_ends), axis=1).reshape(-1, 3)
    return np.vstack((u_pairs, v_pairs))


def _plane_grid(plane: Mapping[str, Any]) -> list[np.ndarray]:
    origin = as_vector(plane["origin"], 3)
    normal = unit_vector(plane["normal"], 3)
    half = positive_number(plane.get("extent_m", 0.1), "extent_m") / 2.0
    steps = plane.get("grid_steps", 4)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("grid_steps must be a positive integer")
    u_hat, v_hat = plane_tangent_basis(normal)
    offsets = np.linspace(-half, half, steps + 1)
    grid = _grid_segments(origin, u_hat, v_hat, half, offsets)
    return [origin, origin + half * normal, *grid]


def _optical_field(
    k: np.ndarray,
    distortion: np.ndarray,
    width: int,
    height: int,
    distortion_model: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bound the optical rays that reach the image, before lens distortion."""
    u = np.linspace(-1, width, 33)
    v = np.linspace(-1, height, 33)
    border = np.vstack(
        [np.column_stack((u, np.full_like(u, y))) for y in (-1, height)]
        + [np.column_stack((np.full_like(v, x), v)) for x in (-1, width)]
    )
    rays = undistort_pixels(border, k, distortion, distortion_model=distortion_model)
    return rays.min(axis=0), rays.max(axis=0)


def _clip_optical_segment(a: np.ndarray, b: np.ndarray, field: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    """Clip in camera coordinates before division by Z or conversion to pixel integers."""
    lo, hi = field

    def distances(point: np.ndarray) -> tuple[float, ...]:
        xy, depth = point[:2], point[2]
        return (float(depth - NEAR_M), *(xy - lo * depth).tolist(), *(hi * depth - xy).tolist())

    enter, leave = 0.0, 1.0
    for da, db in zip(distances(a), distances(b)):
        if da < 0 and db < 0:
            return None
        if da < 0:
            enter = max(enter, da / (da - db))
        elif db < 0:
            leave = min(leave, da / (da - db))
    if enter > leave:
        return None
    return np.array([a + enter * (b - a), b + (1.0 - leave) * (a - b)], dtype=np.float64)


def render_geometry_overlay(
    image_bgr: np.ndarray,
    k: Any,
    *,
    distortion: Any = (),
    distortion_model: str | None = None,
    t_cam_from_world: Any = None,
    points: Sequence[Mapping[str, Any]] | None = None,
    polylines: Sequence[Mapping[str, Any]] | None = None,
    planes: Sequence[Mapping[str, Any]] | None = None,
    frames: Sequence[Mapping[str, Any]] | None = None,
    brighten_alpha: float = 1.15,
    brighten_beta: float = 12.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw calibrated geometry on a BGR copy. Counts refer to projected vertices.

    Plane extent is the full width of the square. Frame X/Y/Z colors are red/green/blue.
    Each projected entry retains input order and label. Undefined pixels are JSON null.
    """
    start = perf_counter()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError("image_bgr must be an 8-bit BGR image")
    if not np.isfinite([brighten_alpha, brighten_beta]).all():
        raise ValueError("Brightness must be finite")
    image = cv2.addWeighted(image_bgr, brighten_alpha, image_bgr, 0, brighten_beta)
    h, w = image.shape[:2]
    vertices: list[Any] = []
    objects: list[tuple[str, str, int, int, Any]] = []
    edges: list[tuple[int, int, Any, bool]] = []
    default_color = (0, 215, 255)

    def add(kind: str, item: Mapping[str, Any], xyz: Sequence[Any]) -> int:
        first = len(vertices)
        vertices.extend(xyz)
        objects.append((kind, item.get("label", ""), first, len(vertices), item.get("color_bgr", default_color)))
        return first

    for item in points or ():
        add("point", item, [item["xyz"]])
    for item in polylines or ():
        xyz = item["points"]
        first = add("polyline", item, xyz)
        color = item.get("color_bgr", default_color)
        edges.extend((i, i + 1, color, False) for i in range(first, first + len(xyz) - 1))
        if item.get("closed") and len(xyz) > 2:
            edges.append((len(vertices) - 1, first, color, False))
    for item in planes or ():
        first = add("plane", item, _plane_grid(item))
        edges.extend(
            (i, i + 1, item.get("color_bgr", default_color), i == first)
            for i in range(first, len(vertices), 2)
        )
    for item in frames or ():
        origin = as_vector(item["position"], 3)
        axis_len = positive_number(item.get("axis_length_m", 0.05), "axis_length_m")
        axes = quat_to_rotation_matrix(item["quaternion_xyzw"]).T * axis_len
        first = add("frame", item, [origin, *(origin + axes)])
        for offset, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0)), start=1):
            edges.append((first, first + offset, color, True))

    xyz = camera_points(vertices, t_cam_from_world)
    proj = project_points_to_image(
        xyz, k, distortion=distortion, distortion_model=distortion_model, image_hw=(h, w)
    )
    uv, front, visible = proj["uv_px"], proj["in_front"], proj["in_bounds"]
    px = np.rint(np.where(visible[:, None], uv, 0)).astype(np.int32).tolist()
    if edges:
        k_mat = as_intrinsics(k)
        dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
        field = _optical_field(k_mat, dist, w, h, distortion_model=distortion_model)
        zero = np.zeros(3, dtype=np.float64)
        for a, b, color, arrow in edges:
            if not (front[a] or front[b]):
                continue
            segment = _clip_optical_segment(xyz[a], xyz[b], field)
            if segment is None:
                continue
            # Distortion curves straight lines. Sample in ray coordinates after clipping.
            rays = segment / segment[:, 2:3]
            samples = np.linspace(rays[0], rays[1], 17) if (dist.any() or distortion_model == "equidistant") else rays
            if distortion_model == "equidistant":
                line = cv2.fisheye.projectPoints(samples.reshape(-1, 1, 3), zero, zero, k_mat, dist)[0].reshape(-1, 2)
            else:
                line = cv2.projectPoints(samples, zero, zero, k_mat, dist)[0].reshape(-1, 2)
            for i, (start_px, end_px) in enumerate(zip(line, line[1:]), 2):
                pair = np.array([start_px, end_px])
                if not np.isfinite(pair).all() or np.max(np.abs(pair)) >= 2**30:
                    continue
                p0, p1 = np.rint(pair).astype(np.int32).tolist()
                crosses, p0, p1 = cv2.clipLine((0, 0, w, h), p0, p1)
                if crosses:
                    draw = cv2.arrowedLine if arrow and visible[b] and i == len(line) else cv2.line
                    draw(image, p0, p1, color, 1, cv2.LINE_AA)
    pixels = [p if finite else None for p, finite in zip(uv.tolist(), np.isfinite(uv).all(axis=1))]
    projected = []
    for kind, label, first, end, color in objects:
        projected.append({"kind": kind, "label": label, "uv_px": pixels[first:end]})
        if first < end and visible[first]:
            if kind == "point":
                cv2.circle(image, px[first], 3, color, -1, cv2.LINE_AA)
            if label:
                x, y = px[first]
                cv2.putText(image, label, (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return image, {
        "projected": projected,
        "visible": int(visible.sum()),
        "behind_camera": int((~front).sum()),
        "out_of_bounds": int((front & ~visible).sum()),
        "render_ms": (perf_counter() - start) * 1000.0,
    }


def _normalize_labeled_points(
    points: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    frame: str,
) -> list[tuple[str, np.ndarray, str]]:
    if points is None:
        return []
    out: list[tuple[str, np.ndarray, str]] = []
    if isinstance(points, Mapping):
        for label, coords in points.items():
            out.append((str(label), as_vector(coords, 3), frame))
    else:
        for idx, item in enumerate(points):
            label = str(item.get("label", f"p{idx}"))
            raw = item["position"] if "position" in item else item["xyz"]
            out.append((label, as_vector(raw, 3), frame))
    return out


def _draw_outlined_text(
    canvas: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int],
    *,
    scale: float = 0.45,
    thickness: int = 1,
) -> None:
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_table_geometry_overlay(
    bgr: np.ndarray,
    *,
    k: Any,
    plane: Mapping[str, Any],
    output_path: str | Path,
    distortion: Any = (),
    distortion_model: str | None = None,
    points_cam: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    points_base: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    camera_to_base: Mapping[str, Any] | np.ndarray | None = None,
    waypoints_cam: Sequence[Any] | None = None,
    waypoints_base: Sequence[Any] | None = None,
    grid_origin_cam: Any | None = None,
    grid_extent_m: float = 0.16,
    grid_step_m: float = 0.04,
    normal_arrow_m: float = 0.08,
) -> dict[str, Any]:
    """Render a fast (< 5 ms) 3D-to-2D tabletop geometry verification overlay on RGB.

    Projects onto a copy of ``bgr``:
    - A metric grid lying on the fitted tabletop plane plus its surface normal arrow.
    - Every labeled 3D point (camera-frame or ``base_link`` when ``camera_to_base``
      is given) with its perpendicular drop-line onto the fitted plane and exact
      signed height label ``dz = +XX.Xmm``.
    - Optional planned waypoint polylines and their tabletop shadow projection.
    """
    t0 = perf_counter()
    if bgr is None or bgr.ndim != 3:
        raise ValueError("bgr must be an HxWx3 image array")
    k_mat = as_intrinsics(k)
    origin_raw = plane.get("origin", plane.get("origin_cam_m"))
    normal_raw = plane.get("normal", plane.get("normal_cam"))
    if origin_raw is None or normal_raw is None:
        raise ValueError("plane must define 'origin'/'normal' (or 'origin_cam_m'/'normal_cam')")
    plane_origin = as_vector(origin_raw, 3)
    plane_normal = unit_vector(normal_raw, 3)
    plane_mad_m = float(plane["mad_m"]) if plane.get("mad_m") is not None else None

    t_cam_from_base = invert_se3(pose_to_se3(camera_to_base)) if camera_to_base is not None else None
    if (points_base or waypoints_base) and t_cam_from_base is None:
        raise ValueError("camera_to_base is required to project base_link points or waypoints")

    entries = _normalize_labeled_points(points_cam, "camera")
    base_entries = _normalize_labeled_points(points_base, "base_link")
    if base_entries:
        assert t_cam_from_base is not None
        base_pts = camera_points([pt for _, pt, _ in base_entries], t_cam_from_base)
        for (label, _, frame), pt_cam in zip(base_entries, base_pts):
            entries.append((label, pt_cam, frame))

    wp_cam_list: list[np.ndarray] = [as_vector(raw, 3) for raw in (waypoints_cam or ())]
    if waypoints_base:
        assert t_cam_from_base is not None
        wp_base = np.asarray([as_vector(raw, 3) for raw in waypoints_base], dtype=np.float64)
        wp_cam_list.extend(camera_points(wp_base, t_cam_from_base))

    canvas = bgr.copy()
    h, w = canvas.shape[:2]

    def _project(pts_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        proj = project_points_to_image(
            pts_3d, k_mat, distortion=distortion, distortion_model=distortion_model, min_z_m=0.02
        )
        return proj["uv_px"], proj["in_bounds"]

    def _in_frame(uv_pt: np.ndarray, ok_flag: bool) -> bool:
        return bool(ok_flag and 0.0 <= uv_pt[0] < w and 0.0 <= uv_pt[1] < h)

    # Choose grid center: explicit origin -> mean foot of supplied points -> plane origin.
    if grid_origin_cam is not None:
        g_raw = as_vector(grid_origin_cam, 3)
        grid_center = g_raw - float(height_above_plane(g_raw, plane_origin, plane_normal)) * plane_normal
    elif entries:
        pts_all = np.asarray([pt for _, pt, _ in entries], dtype=np.float64)
        dz_all = height_above_plane(pts_all, plane_origin, plane_normal)
        grid_center = np.mean(pts_all - dz_all[:, None] * plane_normal[None, :], axis=0)
    else:
        grid_center = plane_origin

    # 1. Draw metric tabletop plane grid (blended subtly onto RGB so cloth stays crisp).
    u_hat, v_hat = plane_tangent_basis(plane_normal)
    step = max(float(grid_step_m), 1e-3)
    extent = max(float(grid_extent_m), step)
    n_steps = max(1, int(round(extent / step)))
    offsets = np.arange(-n_steps, n_steps + 1, dtype=np.float64) * step
    grid_layer = canvas.copy()
    grid_samples = _grid_segments(grid_center, u_hat, v_hat, extent, offsets)
    grid_uv, grid_valid = _project(grid_samples)
    for i0 in range(0, len(grid_samples), 2):
        i1 = i0 + 1
        if grid_valid[i0] and grid_valid[i1]:
            p0_px = (int(round(grid_uv[i0, 0])), int(round(grid_uv[i0, 1])))
            p1_px = (int(round(grid_uv[i1, 0])), int(round(grid_uv[i1, 1])))
            cv2.line(grid_layer, p0_px, p1_px, (180, 230, 80), 1, cv2.LINE_AA)
    cv2.addWeighted(grid_layer, 0.55, canvas, 0.45, 0.0, dst=canvas)

    # 2. Draw plane normal vector arrow at grid_center.
    arrow_uv, arrow_valid = _project(np.vstack([grid_center, grid_center + float(normal_arrow_m) * plane_normal]))
    if arrow_valid[0] and arrow_valid[1]:
        p0_px = (int(round(arrow_uv[0, 0])), int(round(arrow_uv[0, 1])))
        p1_px = (int(round(arrow_uv[1, 0])), int(round(arrow_uv[1, 1])))
        cv2.arrowedLine(canvas, p0_px, p1_px, (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.22)
        _draw_outlined_text(canvas, "N", (p1_px[0] + 4, p1_px[1] - 4), (255, 160, 255), scale=0.48)

    # 3. Draw optional waypoints polyline + plane shadow.
    waypoints_out: list[dict[str, Any]] = []
    if wp_cam_list:
        wp_arr = np.asarray(wp_cam_list, dtype=np.float64)
        wp_dz = height_above_plane(wp_arr, plane_origin, plane_normal)
        wp_feet = wp_arr - wp_dz[:, None] * plane_normal[None, :]
        wp_uv, wp_valid = _project(wp_arr)
        wf_uv, wf_valid = _project(wp_feet)
        for i in range(len(wp_arr) - 1):
            if wf_valid[i] and wf_valid[i + 1]:
                a = (int(round(wf_uv[i, 0])), int(round(wf_uv[i, 1])))
                b = (int(round(wf_uv[i + 1, 0])), int(round(wf_uv[i + 1, 1])))
                cv2.line(canvas, a, b, (90, 150, 220), 1, cv2.LINE_AA)
            if wp_valid[i] and wp_valid[i + 1]:
                a = (int(round(wp_uv[i, 0])), int(round(wp_uv[i, 1])))
                b = (int(round(wp_uv[i + 1, 0])), int(round(wp_uv[i + 1, 1])))
                cv2.arrowedLine(canvas, a, b, (0, 200, 255), 2, cv2.LINE_AA, tipLength=0.18)
        for i, pt in enumerate(wp_cam_list):
            dz_mm = float(wp_dz[i] * 1000.0)
            in_fr = _in_frame(wp_uv[i], bool(wp_valid[i]))
            if wp_valid[i]:
                px = (int(round(wp_uv[i, 0])), int(round(wp_uv[i, 1])))
                cv2.circle(canvas, px, 4, (0, 200, 255), -1, cv2.LINE_AA)
                _draw_outlined_text(canvas, f"w{i} ({dz_mm:+.1f}mm)", (px[0] + 6, px[1] - 4), (0, 220, 255), scale=0.4)
            waypoints_out.append(
                {
                    "index": i,
                    "position_cam_m": [round(float(v), 5) for v in pt.tolist()],
                    "height_above_plane_mm": round(dz_mm, 2),
                    "uv": [round(float(wp_uv[i, 0]), 2), round(float(wp_uv[i, 1]), 2)] if wp_valid[i] else None,
                    "in_frame": in_fr,
                }
            )

    # 4. Draw labeled 3D points + perpendicular drop-lines to plane foot.
    points_out: list[dict[str, Any]] = []
    if entries:
        pts_arr = np.asarray([pt for _, pt, _ in entries], dtype=np.float64)
        dz_arr = height_above_plane(pts_arr, plane_origin, plane_normal)
        feet_arr = pts_arr - dz_arr[:, None] * plane_normal[None, :]
        pt_uv, pt_valid = _project(pts_arr)
        ft_uv, ft_valid = _project(feet_arr)
        for i, (label, pt, frame) in enumerate(entries):
            dz_mm = float(dz_arr[i] * 1000.0)
            color = (0, 255, 255) if dz_mm >= 0.0 else (0, 60, 255)
            if pt_valid[i] and ft_valid[i]:
                p_px = (int(round(pt_uv[i, 0])), int(round(pt_uv[i, 1])))
                f_px = (int(round(ft_uv[i, 0])), int(round(ft_uv[i, 1])))
                cv2.line(canvas, p_px, f_px, color, 2, cv2.LINE_AA)
                cv2.drawMarker(canvas, f_px, (180, 255, 180), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
            if pt_valid[i]:
                p_px = (int(round(pt_uv[i, 0])), int(round(pt_uv[i, 1])))
                cv2.circle(canvas, p_px, 5, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(canvas, p_px, 4, color, -1, cv2.LINE_AA)
                tx = min(max(4, p_px[0] + 7), max(4, w - 160))
                ty = min(max(18, p_px[1] - 6), max(18, h - 6))
                _draw_outlined_text(canvas, f"{label}: {dz_mm:+.1f}mm", (tx, ty), color, scale=0.44)
            points_out.append(
                {
                    "label": label,
                    "frame": frame,
                    "position_cam_m": [round(float(v), 5) for v in pt.tolist()],
                    "foot_cam_m": [round(float(v), 5) for v in feet_arr[i].tolist()],
                    "uv": [round(float(pt_uv[i, 0]), 2), round(float(pt_uv[i, 1]), 2)] if pt_valid[i] else None,
                    "foot_uv": [round(float(ft_uv[i, 0]), 2), round(float(ft_uv[i, 1]), 2)] if ft_valid[i] else None,
                    "height_above_plane_mm": round(dz_mm, 2),
                    "in_frame": _in_frame(pt_uv[i], bool(pt_valid[i])),
                }
            )

    # 5. Top-left HUD banner with plane normal, MAD scatter, and any support warnings.
    mad_str = f"MAD={plane_mad_m * 1000.0:.2f}mm  " if plane_mad_m is not None else ""
    hud = (
        f"{mad_str}n=[{plane_normal[0]:+.3f}, {plane_normal[1]:+.3f}, {plane_normal[2]:+.3f}]  "
        f"grid={int(round(step * 1000.0))}mm"
    )
    _draw_outlined_text(canvas, hud, (8, 20), (240, 255, 240), scale=0.45)
    plane_warnings = [str(item) for item in (plane.get("warnings") or ())]
    if plane_warnings:
        warn_text = "WARN: " + "; ".join(w_item.split(":", 1)[0] for w_item in plane_warnings)
        _draw_outlined_text(canvas, warn_text, (8, 38), (40, 140, 255), scale=0.45)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas):
        raise OSError(f"Failed to write overlay image: {out_path}")
    elapsed_ms = (perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "output_path": str(out_path),
        "plane_origin_cam_m": [round(float(v), 5) for v in plane_origin],
        "plane_normal_cam": [round(float(v), 5) for v in plane_normal],
        "plane_mad_m": round(plane_mad_m, 6) if plane_mad_m is not None else None,
        "broad_support": bool(plane.get("broad_support", not plane_warnings)),
        "plane_warnings": plane_warnings,
        "points": points_out,
        "waypoints": waypoints_out,
        "latency_ms": round(elapsed_ms, 2),
    }
