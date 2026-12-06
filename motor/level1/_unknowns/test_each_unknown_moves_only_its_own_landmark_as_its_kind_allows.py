"""level1._unknowns: each unknown moves only its own landmark or end, as its kind allows and within its reach: a joint
link never along its bone, a right landmark or end its left one's move mirrored, a pair of group ends one unknown and a
middle one on the mid-plane, a middle segment end never sideways, each place's prior pulling it to its start, and the
Jacobian's pattern reaching only a landmark's own and neighbouring groups (a global weight every row). Pure numpy: any
Python with numpy and scipy runs it, in about a second.

Breaks (each applied once, seen red, reverted), in SCORE's `tuning` before the move (#23):
- (2026-10-29) layout's `if axis != LONG_AXIS` dropped: a joint-defining link slides along its bone.
- (2026-10-29) applied's `* paired(name)[1]` dropped: a right landmark's move is not mirrored.
- (2026-10-29) reached's `near.add(PARENT.get(segment, segment))` dropped: a landmark misses its parent group's rows.
- (2026-10-29) ended's `middles.get(start, (start,))` made `(start,)`: a hip's centre misses the Hips group it ends.
- (2026-11-01) offsets' `* float(factor[axis])` dropped: the right hip's centre takes the left's move unmirrored.
- (2026-11-01) layout's `paired(centre)[0]` made `centre`: each end its own unknown again, the sides apart.
- (2026-11-01) layout's `axis != LATERAL` made `True`: a middle end's centre moves off the mid-plane.
- (2026-10-29) bounds' "centre" reach dropped: a centre held within a link's 30 mm, not its 40.
- (2026-10-29) prior's `kind in MOVES` made `kind == "link"`: no prior pulls a centre to the model's own.
- (2026-11-03) _ends.mirrored_starts' `* SIDE_MIRROR` on the right's read dropped: a knee pair's start is not mirrored.
- (2026-11-03) _ends.shifts' `* float(factor[axis])` dropped: the right knee's shift takes the left's unmirrored.
- (2026-11-03) layout's `axis != SIDEWAYS` made `True`: a middle end's shift moves sideways.
- (2026-11-03) segment_ends' left-out middle (`continue`) dropped: the hips' middle counted beside both hips.
Break (applied once, seen red, reverted), in MOTOR, 2026-12-03:
- layout's `if axis != LONG_AXIS` dropped: a_joint_link_moves_only_across_its_bone red.
Break (applied once, seen red, reverted), 2026-12-06:
- layout's padded `VERTICAL` made `0`: a_held_pad_moves_only_through_the_sole red (the pad slides along the sole).
- sparsity's floor row back on the foot's region alone (`grounded` as `"foot" in regions`): the knee and PSIS miss
  it, a_landmark_reaches_its_parents_and_childrens_rows red.
"""
import numpy as np
import pytest

from motor import level1
from motor.bone_groups import groups

TABLE = {"knee_l": {"segment": "LeftLeg", "solver": True, "trust": 0.5, "link": [0, 0, 0]},
         "knee_r": {"segment": "RightLeg", "solver": True, "trust": 0.5, "link": [0, 0, 0]},
         "PSIS_l": {"segment": "Hips", "solver": True, "trust": 1.0, "link": [0, 0, 0]},
         "skip": {"segment": "Head", "solver": False, "trust": 1.0, "link": [0, 0, 0]}}
STARTS = {name: row["link"] for name, row in TABLE.items()}
ENTRIES = level1.layout(TABLE, held=(), joints={"knee_l", "knee_r"})
GROUPS = {"Hips": (("hipmid", "Spine1"), ("hipmid", "L5_S1"), "pelvis", ()),
          "LeftLeg": (("LeftLeg", "LeftShin"), ("hip_l", "knee_l"), "femur_l", ()),
          "RightLeg": (("RightLeg", "RightShin"), ("hip_r", "knee_r"), "femur_r", ())}
ENDS = level1.ended(GROUPS, {"hipmid": ("hip_l", "hip_r")})


def a_joint_link_moves_only_across_its_bone():
    axes = [axis for pool, kind, axis, _ in ENTRIES if pool == "knee_l" and kind == "link"]
    assert axes == [0, 2]
    assert sum(1 for pool, kind, _, _ in ENTRIES if kind == "trust") == 2  # knee_l/knee_r share, PSIS_l, no skip


def a_right_landmark_moves_mirrored():
    unknowns = np.zeros(len(ENTRIES))
    unknowns[[index for index, (pool, kind, axis, _) in enumerate(ENTRIES) if pool == "knee_l" and axis == 2]] = 1
    rows, _ = level1.applied(unknowns, ENTRIES, STARTS, TABLE, {"marker goal": 1.0, "end weight": 1.0})
    assert np.allclose(rows["knee_l"]["link"], [0, 0, level1.LINK_UNIT])
    assert np.allclose(rows["knee_r"]["link"], [0, 0, -level1.LINK_UNIT])


def a_landmark_reaches_its_parents_and_childrens_rows():
    near = level1.reached(["LeftLeg"])
    assert {"LeftLeg", "Hips", "LeftShin"} <= near and "LeftHand" not in near
    pattern = level1.sparsity(ENTRIES, [("turn", "Hips"), ("turn", "LeftHand"), ("skin", "thigh")], cases=2)
    knee = next(index for index, (pool, kind, _, _) in enumerate(ENTRIES) if pool == "knee_l" and kind == "trust")
    assert list(pattern[:6, knee]) == [1, 0, 1, 1, 0, 1]
    assert pattern[:6, -1].all()  # a global weight reaches every row
    # the floor row: the feet's lowest point rides the root and the legs, so a thigh or pelvis landmark reaches it, a
    # hand's does not (2026-12-06)
    hand = {"wrist_l": {"segment": "LeftHand", "solver": True, "trust": 1.0, "link": [0, 0, 0]}}
    entries = level1.layout({**TABLE, **hand}, held=(), joints={"knee_l", "knee_r"})
    floor = level1.sparsity(entries, [("floor", "foot")], cases=1)[0]
    reaching = {entries[index][0] for index in np.flatnonzero(floor) if entries[index][1] == "trust"}
    assert reaching == {"knee_l", "PSIS_l"}, reaching


def a_pair_of_group_ends_is_one_mirrored_unknown_a_middle_one_on_the_mid_plane_within_its_reach():
    assert ENDS == {"hip_l": ["Hips", "LeftLeg"], "hip_r": ["Hips", "RightLeg"]}
    ends = {**ENDS, "L5_S1": ["Hips", "Spine1"]}
    entries = level1.layout(TABLE, held=(), joints=set(), ends=ends)
    centres = [index for index, (_, kind, _, _) in enumerate(entries) if kind == "centre"]
    assert [entries[index][:3] for index in centres] == [("hip_l", "centre", axis) for axis in range(3)] + [
        ("L5_S1", "centre", axis) for axis in (0, 1)]
    assert entries[centres[0]][3] == ["Hips", "LeftLeg", "RightLeg"]  # the pair reaches both sides' rows
    unknowns = np.zeros(len(entries))
    unknowns[centres[0]], unknowns[centres[2]], unknowns[centres[4]] = 2, 1, 3  # the hips' x and z, L5_S1's y
    unit = level1.LINK_UNIT
    assert level1.offsets(unknowns, entries) == {"hip_l": [2 * unit, 0, unit], "hip_r": [2 * unit, 0, -unit],
                                                 "L5_S1": [0, 3 * unit, 0]}
    lower, upper = level1.bounds(entries)
    assert np.allclose(upper[centres], level1.END_REACH / level1.LINK_UNIT) and np.allclose(lower, -upper)
    assert len(level1.prior(unknowns, entries)) == len(centres) + sum(kind == "link" for _, kind, _, _ in entries)
    assert level1.LINK_UNIT / level1.PRIOR in level1.prior(unknowns, entries)


def a_segment_ends_shift_is_one_mirrored_unknown_a_middle_one_never_sideways():
    ends = level1.segment_ends(groups(), {"hipmid": ("LeftLeg", "RightLeg")})
    assert "hipmid" not in ends and ends["knee_l"] == ["LeftShin"] and ends["mid_cervical"] == ["Neck2"]
    entries = level1.layout(TABLE, held=set(), joints=set(), shifted=ends)
    shifted = [entry for entry in entries if entry[1] == "end"]
    assert {entry[0] for entry in shifted} == {end for end in ends if not end.endswith("_r")}  # a pair one unknown
    assert all(axis != level1.SIDEWAYS for pool, _, axis, _ in shifted if not pool.endswith("_l"))
    lower, upper = level1.bounds(entries)
    assert np.allclose(upper[[entries.index(entry) for entry in shifted]] * level1.LINK_UNIT, 0.040)
    starts = level1.mirrored_starts({"knee_l": (0.004, 0.006, -0.024), "knee_r": (-0.004, 0.004, -0.024),
                                     "T12_L1": (0.01, 0.004, -0.008)}, ends)
    assert np.allclose(starts["knee_l"], [0.004, 0.005, -0.024]) and np.allclose(starts["knee_r"], [-0.004, 0.005, -0.024])
    assert np.allclose(starts["T12_L1"], [0.0, 0.004, -0.008]) and np.allclose(starts["hip_l"], 0.0)
    unknowns = np.zeros(len(entries))
    unknowns[entries.index(("knee_l", "end", 0, ["LeftShin", "RightShin"]))] = 2.0
    moved = level1.shifts(unknowns, entries, starts, level1.LINK_UNIT)
    assert np.allclose(moved["knee_l"], [0.014, 0.005, -0.024]) and np.allclose(moved["knee_r"], [-0.014, 0.005, -0.024])
    assert len(level1.prior(unknowns, entries)) == sum(kind in ("link", "end") for _, kind, _, _ in entries)


def a_held_pad_moves_only_through_the_sole():
    pads = ("heel_plantar_l", "heel_plantar_r")
    table = {**TABLE, **{name: {"segment": segment, "solver": True, "trust": 1.0, "link": [0.01, -0.017, 0.02]}
                         for name, segment in zip(pads, ("LeftFoot", "RightFoot"))}}
    assert not [entry for entry in level1.layout(table, held=pads, joints=set()) if entry[0] == pads[0]
                and entry[1] == "link"]  # held: no link of its own
    entries = level1.layout(table, held=pads, joints=set(), padded=pads)
    links = [index for index, (pool, kind, _, _) in enumerate(entries) if pool == pads[0] and kind == "link"]
    assert [entries[index][2] for index in links] == [level1.VERTICAL]
    unknowns = np.zeros(len(entries))
    unknowns[links] = 2.0
    rows, _ = level1.applied(unknowns, entries, {name: row["link"] for name, row in table.items()}, table,
                             {"marker goal": 1.0, "end weight": 1.0})
    for name in pads:  # both sides the same height, nothing else of the link moved
        assert np.allclose(rows[name]["link"], [0.01, -0.017 + 2 * level1.LINK_UNIT, 0.02])


CASES = (a_joint_link_moves_only_across_its_bone, a_right_landmark_moves_mirrored,
         a_held_pad_moves_only_through_the_sole, a_landmark_reaches_its_parents_and_childrens_rows,
         a_pair_of_group_ends_is_one_mirrored_unknown_a_middle_one_on_the_mid_plane_within_its_reach,
         a_segment_ends_shift_is_one_mirrored_unknown_a_middle_one_never_sideways)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_each_unknown_moves_only_its_own_landmark_as_its_kind_allows(case):
    case()
