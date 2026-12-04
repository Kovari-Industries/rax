import numpy as np
import pytest

from tasks.fold_towel.helpers.towel_pad_projection import fit_at_opening, project


def sample(angle, shift, jaw=-0.32):
    pose = np.eye(4)
    pose[0, 3] = shift
    return dict(arm_rad=[angle] + [0.0] * 6, jaw_rad=jaw, palm=pose,
                tips={"pad": [shift + 0.05, 0.02, 0.11]})


def test_repeated_hold_counts_once_and_reports_held_out_error():
    views = [sample(0, 0)] * 30 + [sample(0.1, 0.2), sample(0.2, 0.3)]
    fit = fit_at_opening(views)
    assert fit["poses"] == 3
    assert np.allclose(fit["tips"]["pad"]["heldout_max_axis_error_m"], 0)
    assert np.allclose(project(fit, views[-1]["palm"], -0.32)["pad"], [0.35, 0.02, 0.11])
    assert project(fit, views[-1]["palm"], -0.21) == {}


def test_rejects_unobserved_geometry_and_mixed_openings():
    with pytest.raises(ValueError, match="distinct"):
        fit_at_opening([sample(0, 0)] * 5)
    with pytest.raises(ValueError, match="openings"):
        fit_at_opening([sample(0, 0), sample(0.1, 0.2), sample(0.2, 0.3, -0.2)])

    with pytest.raises(ValueError, match="positive tolerances"):
        fit_at_opening([sample(0, 0)], distinct_pose_rad=float("nan"))
