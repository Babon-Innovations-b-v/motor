"""tools/commercial_landmarks: the commercial body's landmark set (`motor/landmarks/_table.py` COMMERCIAL_LANDMARKS,
#16) holds each arm landmark at its research place carried to the same bone and put on that bone's surface, every
other landmark's bone point the research body's (level 1 moves links, trusts and centres, never a bone point), and
every row and centre names a body of the commercial body; the carry itself worked by hand on a toy bone.

Breaks (each applied once, seen red, reverted), 2026-12-03:
- carried's `along * ratio * unit` made `along * unit`: the toy carry and the table's arm points red.
- landmark_rows' surface made the carried point itself: the clavicle's points 0.9 to 1.0 mm off the table's.
- CENTRE_SITES emptied: the AC centre carried to the scapula's origin, 20 mm off Seth's site.
- lee() returning the name as it is: the hand rows name MyoFullBody's phalanges.

Run: .venv/bin/python -m pytest tools/commercial_landmarks
"""
import pathlib
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _carry  # noqa: E402
from motor import following, myo, run  # noqa: E402
from motor.landmarks import _table  # noqa: E402

ON_SURFACE = 1e-5  # m: a bone point's rounding (5 decimals) and Warp's float32 query
SAME = 6e-6  # m: two points written to 5 decimals


@pytest.fixture(scope="module")
def built():
    return _carry.models(run.VENDORED)


def the_carry_scales_along_the_axis_and_turns_across_it(_):
    """A research bone from (0, 0, 0) to (0, -0.2, 0), a commercial one from (0.01, 0, 0) to (0.01, 0, 0.3): a point
    a quarter down the axis lands a quarter along the new one, (0.01, 0, 0.075); one 0.02 off the axis in x at the
    same place stays 0.02 off in x (the least turn, about x, leaves x where it was), (0.03, 0, 0.075); one 0.02 off
    in z turns with the axis to 0.02 off in y, (0.01, 0.02, 0.075)."""
    research, commercial = np.array([[0, 0, 0], [0, -0.2, 0.0]]), np.array([[0.01, 0, 0], [0.01, 0, 0.3]])
    wanted = {(0, -0.05, 0): (0.01, 0, 0.075), (0.02, -0.05, 0): (0.03, 0, 0.075),
              (0, -0.05, 0.02): (0.01, 0.02, 0.075)}
    return [f"{point} carried to {found}, not {place}" for point, place in wanted.items()
            if not np.allclose(found := _carry.carried(point, research, commercial)[0], place, atol=1e-12)]


def each_arm_bone_point_is_its_carried_place_on_the_bone(built):
    """Each arm landmark's bone point is the carry's, on its new bone's surface (`_carry.landmark_rows`), on Lee's
    and Seth's bone of the same name; its face, weights and segment the research row's."""
    rows, _ = _carry.landmark_rows(built, _table.RESEARCH_LANDMARKS)
    commercial = built[myo.COMMERCIAL][0]
    problems = []
    for name, row in _table.COMMERCIAL_LANDMARKS.items():
        research = _table.RESEARCH_LANDMARKS[name]
        if row[:3] != research[:3] or row[3] != _carry.lee(research[3]):
            problems.append(f"{name}: not the research row's face, weights, segment or bone")
        if np.linalg.norm(np.subtract(row[4], rows[name][4])) > SAME:
            problems.append(f"{name}: bone point {row[4]}, carried {rows[name][4]}")
        if _carry._bone(research[3]) is not None:
            surface = _carry.on_surface(commercial, row[3], np.array([row[4]], dtype=float))[0]
            if np.linalg.norm(surface - row[4]) > ON_SURFACE:
                problems.append(f"{name}: {np.linalg.norm(surface - row[4]) * 1000:.3f} mm off its bone")
    return problems + [f"missing: {name}" for name in set(_table.RESEARCH_LANDMARKS) - set(_table.COMMERCIAL_LANDMARKS)]


def every_centre_names_a_commercial_body(built):
    """Every commercial centre (the landmark set's and the measure's copy) names a body of the commercial body, the
    research body's names each; the AC centre is Seth's own AC site on the scapula and the finger tip is on Lee's
    distph3."""
    commercial, data = built[myo.COMMERCIAL]
    problems = []
    for research, table in ((_table.RESEARCH_CENTRES, _table.COMMERCIAL_CENTRES),
                            (following.RESEARCH_CENTRES, following.COMMERCIAL_CENTRES)):
        problems += [f"{name}: not a centre of both bodies" for name in set(research) ^ set(table)]
        problems += [f"{name}: {body} is not a commercial body" for name, (body, _) in table.items()
                     if mujoco.mj_name2id(commercial, mujoco.mjtObj.mjOBJ_BODY, body) < 0]
    for side in _carry.SIDES:
        site = _carry.joint_centre(commercial, data, "scapula", "acromioclavicular", side, _carry.CENTRE_SITES)
        body, local = _table.COMMERCIAL_CENTRES[f"acromioclavicular_{side}"]
        if body != f"scapula_{side}" or np.linalg.norm(site - local) > SAME:
            problems.append(f"acromioclavicular_{side}: {body} {local}, Seth's site {site}")
        for table in (_table.COMMERCIAL_CENTRES, following.COMMERCIAL_CENTRES):
            if table[f"finger_tip_{side}"][0] != f"distph3_{side}":
                problems.append(f"finger_tip_{side} on {table[f'finger_tip_{side}'][0]}")
    return problems


CASES = (the_carry_scales_along_the_axis_and_turns_across_it, each_arm_bone_point_is_its_carried_place_on_the_bone,
         every_centre_names_a_commercial_body)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_each_arm_landmark_stands_on_its_carried_place(case, built):
    assert case(built) == []
