"""General RGB-D geometric perception, change detection, and agent workspace CLI.

Task-agnostic helpers usable both inside the RAX repository (``sdk.perception``)
and inside generated agent workspaces (``api.perception``):

- ``camera``: calibrated projection, depth back-projection, and capture-time extrinsics.
- ``plane``: deterministic RANSAC + SVD dominant-plane fit and height queries.
- ``overlay``: pure-OpenCV 3D-to-2D geometry and tabletop verification overlays.
- ``change``: masked ECC static-background registration and RGB-D change checks.
- ``cli``: workspace CLI (``python -m api.perception``).
"""
from .camera import (
    backproject_depth,
    camera_to_base,
    intersect_pixels_with_plane,
    pixel_ray_in_base,
    project_box_mask,
    project_optical_points as project_points_to_image,
    project_points_to_image as project_points,
)
from .change import (
    OPENARM_FINE_TIP_NIP_IN_PALM_M,
    align_frames_ransac,
    measure_background_compensated_change,
    measure_contact_adjacent_motion,
    merge_per_hand_evidence,
    register_static_background,
)
from .contour import (
    compute_hem_reanchor,
    detect_bimanual_receiving_hem,
    fit_robust_rectangle_2d,
    huber_line_fit_2d,
)
from .cli import (
    build_cli_parser,
    cli_diff,
    cli_dynamics,
    cli_observe,
    cli_plane_fit,
    cli_project,
    cli_ray_plane,
    cli_sam,
    cli_table_overlay,
    cli_triangulate,
    main,
)
from .overlay import render_geometry_overlay, render_table_geometry_overlay
from .plane import (
    fit_dominant_plane,
    fit_dominant_plane_multi,
    height_above_plane,
    plane_tangent_basis,
)

cli_overlay = cli_table_overlay

__all__ = [
    "OPENARM_FINE_TIP_NIP_IN_PALM_M",
    "align_frames_ransac",
    "backproject_depth",
    "build_cli_parser",
    "camera_to_base",
    "cli_diff",
    "cli_dynamics",
    "cli_observe",
    "cli_overlay",
    "cli_plane_fit",
    "cli_project",
    "cli_ray_plane",
    "cli_sam",
    "cli_table_overlay",
    "cli_triangulate",
    "compute_hem_reanchor",
    "detect_bimanual_receiving_hem",
    "fit_dominant_plane",
    "fit_dominant_plane_multi",
    "fit_robust_rectangle_2d",
    "height_above_plane",
    "huber_line_fit_2d",
    "intersect_pixels_with_plane",
    "main",
    "measure_background_compensated_change",
    "measure_contact_adjacent_motion",
    "merge_per_hand_evidence",
    "pixel_ray_in_base",
    "plane_tangent_basis",
    "project_box_mask",
    "project_points",
    "project_points_to_image",
    "register_static_background",
    "render_geometry_overlay",
    "render_table_geometry_overlay",
]
