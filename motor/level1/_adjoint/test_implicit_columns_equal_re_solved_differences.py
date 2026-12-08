"""The implicit Jacobian equals central differences of re-solved inner fits on a toy two-level problem (frames' poses
and shared constants, residuals nonzero at the optimum so Gauss-Newton differs from the full Hessian), and an
unconverged inner fit is refused, and level 1's outer rows (a per-frame distance's root mean square)
equal differences of the measures they stand for.

Breaks (each applied once, seen red, reverted), in `tuning/_adjoint/__init__.py`: `GATE_SHARES` back at STEP and STEP/2 (the gate's references too coarse, #78) turns the columns test's gate red (3.8 % against a floor of 0); `rms_row` dropping its 1 / count
turns the outer rows test red; `case_rows` dropping its turns turns the case rows test red (2026-11-03); `TapedMeasures.region_rows` seeding a turn
without its 1 / frames turns the measures test red;
`TapedMeasures._measured` taping the joints' and turns' rows again turns the measures test's passes red (2026-11-01); dropping the mixed term
(`moved` set to zeros) turns the columns test red; `schur_solve` skipping the couplings' reduction (`reduced = corner`)
turns the Schur and columns tests red; removing the `Unconverged` check turns the refusal test red; `rowed_jacobian` dropping the given R_z term (`by_outer` alone) turns the given rows test red; `chained_jacobian` dropping level 2's term (R_c dc/dtheta) turns the level 2 chain test red; `chained_rows` dropping it the same way turns the given level 3 rows test red, and `adjoint_rows` its level 2 solve (`lowered` zeros) too; `stacked_jacobian` skipping `refused`
(no check before use) turns the stacked refusal test red; dropping the prior's block turns the stacked test red; in `_taped.py`, dropping `tape.zero()` (a second gradient adds onto the first's) turns the taped gradient test red; skipping
the turn rows' launch turns it red; dropping the followers' launch (couplings) turns it red; reading level 2's inside-joint gradient as zeros (`_Constants.gradient`) turns it red; reading only the first frame's copy of a constant
in a batched body (`_Constants.gradient` taking `[0]` in place of `.sum(axis=0)`) turns it red. `turned_offsets` turning a turn row's offset on the link's side (R_cal^T exp(-[w]x)) in place of the left turns it red (1.4e-3). Ignoring the outer
unknowns' trust (`TapedSites._evaluate` not assigning `self.weights` when `trusted`) turns it red. Assigning the trusts themselves when `ends` is given (`_weighed` returning `tail`) turns it red. Laying a batched body's weights site by site in place of copy by copy (`np.repeat` for `np.tile` in `_evaluate`) turns it red. In `_measures.py`,
skipping `self.centres.zero_()` (joint centres adding onto the last evaluation's) turns the taped measures test red.
Building the bone points without `requires_grad` (`_Skins.points`: no skin depth row reaches the pose) turns it red.
Cutting each seeded row from the first frame's block in place of its own (`_rows` with start 0) turns it red; `case_rows` laying a
skin point's block at frame 0 (`rms_row` ignoring `point_frames`) turns it red. `_real.level2_solved` returning its start path in place of the solved angles (what `constants_on` drops) turns the real level 2 test red. `fit/_constants.staged` without its `polished` step turns the real constant motion test red (its free gradient over 1e-9). `_real.level2_constants` laying every copy's free marks on the first copy's sites (the copy shift times 0) turns the real constants test red. `_bodies.level3_body`'s gradient without `pinned.gradient` (held rows not springs) turns it red; its `placed` ignoring theta turns it red too (theta gap 1). `TapedMeasures._constant_blocks` reading every frame's rows off the first copy's inside joints turns the taped measures test red (R_c 148 against 101). `_check_chained.py` with R_c dropped (`by_constants` zeroed) turns the real chained rows test red (1.01).
In `_bodies.py`, a copy's leaders not offset to its own pose (`copied_couplings`
without `copy * len(free)`) turns the copied couplings test red; `RootTurns.pulled` skipping the normalisation's
projection (`along` the raw turn gradient) turns the root chart test red; `RootTurns.pulled_rows` cutting each copy's fourth turn coordinate in place of pulling the row
through the chart turns it red; `Pinned.rows` keeping a held column turns the pinned test red; `Pinned.gradient` giving a held entry zero in place of its spring (a
singular frame block) turns the pinned test red. In `_level2.py`, `level2_body`'s gradient left in the Problem's order (no `to_body`) turns the constants-first level 2 test red; `pinned_mask` holding no bound-held entry turns it red; `level2_body` rebuilding the Problem on every gradient call (no `problem_of` cache) turns it red; `level2_arrow`'s couplings as J_q^T J_c alone (the second-order part of its pose steps dropped) turns the level 2 arrow test red. `_level2._cost_gradients` without its factor 2 (J^T dr/dc alone) turns the level 2 products test red (0.24). `_level2._free_site_columns` without the prior's cost squared on its diagonal turns the free-site products test red (0.11). `_level2.turned_frame_sites` turning on the site's link side (R_cal^T exp(-[w]x)) turns the calibration sites test red (0.016). `_level2.turned_frame_sites` turning on the site's link side (R_cal^T exp(-[w]x)) turns the calibration sites test red. In `_outer.py`, the trusts' derivative without its LOG_UNIT factor (`site_derivative`) turns the outer map test red; `picked_columns` laying a site's rows at its row among the known names in place of its place in `names` turns it red, and laying a trust at its row among the known names (with ends) turns it red; an end moved by its first part only (a middle end's second dropped) turns it red. `site_derivative`'s `factor[axis]` dropped (2026-11-01): a right end's centre moves unmirrored and turns it red. In `_real.py`, `solved_rows`
giving MuJoCo's order (no `newton_order`) turns the real body test red; `frame_couplings` zeroing
the projection's polynomials turns its per-frame model check red; `bound_held` holding nothing (bound-held coordinates left in the pose) turns its refused check red (4.12e-3); `joint_parts`
dropping the centres' scales turns its joints check red; `turn_groups` without the judged table (`evaluation._measure.judged_turn`) turns its turns check red; `skin_parts` without the geom's turn turns its skins check red (0.19 m). The case rows' derivative left over the full pose (no `RootTurns.pulled_rows`) turns its pulled check red. `trusted_outer` laying the landmarks' trusts out of their sites' order turns its trusted check red. `ends_of` without the holder's turn (R_body alone) turns its ends check red. (#78) `_real.soma_of` writing the person's file again without the constants (`_card_batch.cached_sized` in place of `sized`) turns it red: the per-frame model, built after it, misses the fitting's bodies (refused, 31 mm). (2026-11-01) `_taped._skin_cost` without `outside[point]` (every bone point's distance, inside too) turns the taped check's skin case red: every point reads outside. `TapedSites.hold_skin` leaving the skin's features found at every evaluation turns its crease case red (0.81).

The taped test runs `_taped` (Newton eval_fk on a wp.Tape) in Newton's own Python on the card, a four-link chain with three weighted sites and two link-frame turn rows, once on every coordinate and once with the last a follower of the second (a polynomial coupling, the pose the three free
coordinates), and once with level 2's constants (two free sites' moves and the third joint's place move after the pose), and once batched (two frames as two copies of the chain in one model, one launch, level 2's constants shared by both), and once with each site's trust an outer unknown, and once
with the last site a group end and the end weight and markers' goal outer unknowns, and once batched with a group end in each copy (`copies=2`, one frame's outer unknowns laid on both: its rows equal each copy's own frame's): its gradient, asked twice, equals central differences of its cost to 1e-3
of the largest entry; so does its outer gradient (`outer_gradient`: offsets summed over the copies, the trusts, end weight and goal through `_weighed`; red 0.14 with its sum's term dropped) on the group-end and batched ones. So does level 3's `products` (w^T dg/dtheta, two outer gradients a column) against w^T `mixed` on the group-end chain (red 0.61 with its |w| scale back dropped); so do they on the constants chain with its third site's offset moved by the inside joint's move (`level3_body(moved=)`, the ends laid again on level 2's bodies, #78; red 0.031 with `moved` left out of the products). With no Newton Python (this Python without newton and `MOTOR_NEWTON_PYTHON` unset) it fails; its run is `_check_taped.py`. The taped measures test runs (`_check_measures.py`) `_measures` on three copies of the chain (frames): two joints (one a MIDDLE of two parts), two turn
groups and two skin regions' bone points against a posed box skin per frame (some outside, some inside), fed through `case_rows`, equal central differences of `case_residuals` to 1 % of the largest entry; so do its rows over level 2's moves (R_c: a free mark's columns zero, an inside joint's); `joined_measured` gives both row sets exactly as the two calls, off one set of passes (red when its split reads the constants' columns as the pose's).

Moved from SCORE's `tuning/_adjoint` (#23); its six real-body checks are `python -m motor.level1._adjoint._runs`
(`MOTOR_ADJOINT_REAL`), never a suite test. Break (applied once, seen red, reverted), in MOTOR, 2026-12-03:
`rms_row` dropping its 1 / count: the_outer_rows_equal_differences_of_the_root_mean_square red. Breaks (each applied
once, seen red, reverted), 2026-12-06: `TapedMeasures.region_rows`' floor seed dropping its frame count, and seeding
the deepest frame alone (the old one-row-a-clip floor): the_taped_measures_rows_equal_differences_of_the_case_residuals
red. Breaks (each applied once, seen red, reverted), 2026-12-06: the floor row counting the frame held at a leg joint's
range end (`depths[~self.floor_kept] = 0.0` dropped, the frame count all frames), and its seed dividing by every frame
rather than the kept ones: the same check red.

Level 3 holding a connect (Seth's acromioclavicular joint, 2026-12-08; every commercial tuning body's block stopped
at "level 3's gradient 2.95e-05 at its solve over 1e-05": the plain gradient holds the connect's force): on a toy of
three frames, five coordinates and two gaps a frame (`_toys.ConnectedSites` through `_bodies.level3_body`), the KKT
columns (`implicit_jacobian`, and `_check_columns`' adjoint route: `adjoint_solve` then `transposed_mixed` off
`products`) equal central differences of the rows re-solved on the connect (BFGS over the coordinates the gaps leave
free) to 1e-4 of the largest entry (1.05e-5 measured), and along each outer unknown with the coordinates' implicit
derivative the gaps do not open (under 1e-6 a unit, 1.4e-11 measured; c alone opens them at 1); the plain gradient
there is 0.38, the free one under 1e-8, and the unconstrained columns with the tolerance waived sit 0.40 off. Breaks (each applied once, seen red, reverted), in
`_bodies.py`: `level3_body` holding no connect (the plain gradient, `Held` of 0 gaps) red (the toy's reshape
refuses its rows); its multipliers zeroed (`held_multipliers` times 0) red at the stationarity assert (0.38); the gaps left out of the gradient (zeros) red,
a singular KKT block; `products`' outer gradient without the multipliers red (0.48 against 1.45). In `_taped.py`
(`_check_taped`'s connect case: the Lagrangian's taped gradient over the pose and level 2's moves against central
differences, 6.1e-5; its gaps the points eval_fk places): `_connect_cost` without its multiplier term red (0.94),
the gap without its second point red (the gaps' assert).
Level 3 stopped short of its optimum (2026-12-08: the commercial short_kneel's block stopped at "level 3's gradient
2.93e-05 at its solve over 1e-05", the card's float32 solve 2e-5 to 4e-5 rad off the tape's stationary point on two
frames): the toy's poses 1e-5 off its re-solve, on the connect, are `_bodies.settled` by `level3_body` onto it (2.1e-9
off, its gradient 1.1e-9); `settled` giving the point back unchanged red (1.1e-5 off, gradient 7.0e-5)."""
import json

import numpy as np
import pytest

from motor import following
from motor.level1 import _adjoint
from motor.level1._adjoint import _runs as runs, _toys as toys
from motor.level1._adjoint._toys import CONSTANTS, FRAMES, OUTER, POSE


def implicit_columns_equal_re_solved_differences():
    inner = toys.solved(OUTER)
    implicit = _adjoint.implicit_jacobian(toys.residuals, toys.gradient, inner, OUTER, FRAMES, POSE, (1e-5, 1e-5), 1e-8)
    re_solved = _adjoint.by_columns(lambda point: toys.residuals(toys.solved(point), point), OUTER, 1e-4)
    assert np.allclose(implicit, re_solved, rtol=1e-4, atol=1e-6)
    # the gate (#78): a row whose cubic bend and a bump past 0.3 cancel at STEP and STEP/2, so both of those
    # references sit 3.8 % off its slope 1 and agree (floor 0); the finer steps read it under 2 %
    from motor.level1 import STEP

    def bent(move):
        return np.array([move + move ** 3 - 4.8 * np.sign(move) * max(abs(move) - 0.3, 0.0) ** 2, 0.5 * move])

    steps = _adjoint.gate_steps(STEP)
    sides = [[(bent(step), bent(-step)) for step in steps]] * 2
    exact = np.array([[1.0, 5.0], [0.5, 5.0]])  # the second column wrong, held: never judged, never passed
    lines, verdict = _adjoint.judged_columns(exact, sides, steps, held={1: "held by #79, not judged"})
    assert lines[0]["pass"] and min(lines[0]["gaps"].values()) < _adjoint.GATE_BAR
    assert lines[1] == {"column": 1, "held": "held by #79, not judged", "judged": False}
    assert verdict["GATE"] == "PASS" and verdict["judged"] == verdict["passed"] == 1 and "1" in verdict["held"]


def given_rows_give_the_implicit_columns_without_residual_calls():
    inner = toys.solved(OUTER)
    rowed = _adjoint.rowed_jacobian(toys.toy_rows(inner, OUTER), toys.gradient, inner, OUTER, FRAMES, POSE, (1e-5, 1e-5), 1e-8)
    re_solved = _adjoint.by_columns(lambda point: toys.residuals(toys.solved(point), point), OUTER, 1e-4)
    assert np.allclose(rowed, re_solved, rtol=1e-4, atol=1e-6)


def schur_solve_equals_the_dense_solve():
    inner = toys.solved(OUTER)
    blocks, couplings, corner = _adjoint.arrow_hessian(toys.gradient, inner, OUTER, FRAMES, POSE, 1e-5)
    dense = _adjoint.by_columns(lambda point: toys.gradient(point, OUTER), inner, 1e-5)
    right = np.random.default_rng(0).normal(size=(len(inner), 3))
    assert np.allclose(_adjoint.schur_solve(blocks, couplings, corner, right), np.linalg.solve(dense, right),
                       rtol=1e-5, atol=1e-7)


def an_unconverged_inner_fit_is_refused():
    with pytest.raises(_adjoint.Unconverged):
        _adjoint.implicit_jacobian(toys.residuals, toys.gradient, np.full(FRAMES * POSE + CONSTANTS, 0.2), OUTER, FRAMES,
                                   POSE, (1e-5, 1e-5), 1e-8)


def stacked_jacobian_is_each_body_then_the_prior():
    inner = toys.solved(OUTER)
    stacked = _adjoint.stacked_jacobian([toys.body("one", inner), toys.body("two", inner)], OUTER, toys.prior, (1e-5, 1e-5), 1e-8)
    one = _adjoint.implicit_jacobian(toys.residuals, toys.gradient, inner, OUTER, FRAMES, POSE, (1e-5, 1e-5), 1e-8)
    assert np.allclose(stacked, np.concatenate([one, one, np.diag(2 * OUTER)]), atol=1e-8)


def the_stacked_jacobian_names_every_unconverged_body():
    stopped = np.full(FRAMES * POSE + CONSTANTS, 0.2)
    with pytest.raises(_adjoint.Unconverged, match="two .*three"):
        _adjoint.stacked_jacobian([toys.body("one", toys.solved(OUTER)), toys.body("two", stopped), toys.body("three", stopped)],
                                  OUTER, toys.prior, (1e-5, 1e-5), 1e-8)


def the_outer_rows_equal_differences_of_the_root_mean_square():
    unknowns = np.array([0.3, 0.7, 1.1])
    rows = _adjoint.by_columns(lambda point: toys.differences(point).ravel(), unknowns, 1e-6).reshape(5, 3, 3)
    lengths, length_rows = _adjoint.distance_rows(toys.differences(unknowns), rows)
    root, root_row = _adjoint.rms_row(lengths, length_rows)
    expected = _adjoint.by_columns(toys.outer_values, unknowns, 1e-6)
    assert np.allclose([root], toys.outer_values(unknowns))
    assert np.allclose(root_row[None], expected, atol=1e-6)


def level_1_unknowns_map_onto_the_taped_outer_unknowns_with_their_derivative():
    from motor import level1 as tuning
    from motor.level1._adjoint import _outer
    entries = tuning.layout(toys.TABLE, set(), {"knee_l"}, {"LeftUpLeg": ["LeftUpLeg"], "Neck": ["Neck"]})
    unknowns = np.linspace(-0.6, 0.9, len(entries))
    assert np.allclose(_outer.site_unknowns(unknowns, entries, toys.LANDMARKS, toys.ENDS, toys.STARTS, toys.TABLE,
                                            toys.GLOBALS), toys.site_outer(unknowns, entries))
    derivative = _outer.site_derivative(unknowns, entries, toys.LANDMARKS, toys.ENDS, toys.TABLE, toys.GLOBALS)
    assert np.allclose(derivative, toys.site_outer_differences(unknowns, entries), atol=1e-6)
    paired = tuning.layout(toys.TABLE, set(), {"knee_l"}, {"hip_l": ["LeftUpLeg"], "hip_r": ["RightUpLeg"]})
    sided = [(np.zeros(3), {"hip_l": toys.TURN}), (np.ones(3), {"hip_r": toys.TURN.T})]  # one mirrored unknown

    def sited(point):
        return _outer.site_unknowns(point, paired, toys.LANDMARKS, sided, toys.STARTS, toys.TABLE, toys.GLOBALS)
    moved = np.linspace(-0.6, 0.9, len(paired))
    assert np.allclose(_outer.site_derivative(moved, paired, toys.LANDMARKS, sided, toys.TABLE, toys.GLOBALS),
                       _adjoint.by_columns(sited, moved, 1e-6), atol=1e-6)
    # a segment end's shift (owner, 2026-11-03): one mirrored unknown a pair, a middle end's never sideways, each
    # moving its end site by its shift turn
    ended = tuning.layout(toys.TABLE, set(), {"knee_l"}, shifted={"knee_l": ["LeftLeg"], "knee_r": ["RightLeg"],
                                                                  "C7_T1": ["Neck1"]})
    turns = [("knee_l", toys.TURN), ("C7_T1", 2.0 * np.eye(3))]
    two = [(np.zeros(3), {}), (np.ones(3), {})]

    def shifted_sites(point, shifting=turns):
        return _outer.site_unknowns(point, ended, toys.LANDMARKS, two, toys.STARTS, toys.TABLE, toys.GLOBALS, shifting)
    moved = np.linspace(-0.6, 0.9, len(ended))
    assert [entry[2] for entry in ended if entry[1] == "end"] == [0, 1, 2, 1, 2]
    assert np.allclose(_outer.site_derivative(moved, ended, toys.LANDMARKS, two, toys.TABLE, toys.GLOBALS, turns),
                       _adjoint.by_columns(shifted_sites, moved, 1e-6), atol=1e-6)
    left = tuning.shifts(moved, ended, {end: np.zeros(3) for end in ("knee_l", "knee_r", "C7_T1")}, 1.0)
    assert np.allclose(np.array(left["knee_r"]), np.array(left["knee_l"]) * [-1, 1, 1])
    assert np.allclose(shifted_sites(moved)[9:12] - shifted_sites(moved, ())[9:12],
                       toys.TURN @ (tuning.LINK_UNIT * np.array(left["knee_l"])))
    start = _outer.site_derivative(np.zeros(len(entries)), entries, ["hip", "knee_l"], toys.ENDS, toys.TABLE,
                                   toys.GLOBALS)  # picked: names' order, the ends last, an unknown name zero
    assert np.allclose(_outer.picked_columns(["x", "hip", "knee_l", "end", "mid"], range(len(entries)), entries,
                                             toys.TABLE, toys.GLOBALS, ends=toys.ENDS),
                       np.vstack([np.zeros((3, len(entries))), start[:12], np.zeros((1, len(entries))), start[12:]]))


def a_body_copied_per_frame_keeps_the_card_projection_couplings():
    from motor.level1._adjoint import _bodies
    poly = np.array([[0.1, 0.5, 0.2, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0, 0.0]])
    rows = np.random.default_rng(3).normal(size=(2, 11))
    rows[:, 9] = 0.4 + np.polyval(poly[0][::-1], rows[:, 7] - 0.2)  # led by a frozen coordinate: stays as solved
    rows[:, 10] = -0.3 + np.polyval(poly[1][::-1], rows[:, 8] - 0.1)
    couplings = _bodies.copied_couplings([9, 10], [7, 8], [0.4, -0.3], [0.2, 0.1], poly, [7], rows)
    pose = _bodies.pose_of(couplings, rows)
    assert len(pose) == 2 * 8
    assert np.allclose(toys.followed(couplings, pose), rows.reshape(-1))
    moved = pose + 0.05
    expanded = toys.followed(couplings, moved).reshape(2, 11)
    assert np.allclose(expanded[:, 10], -0.3 + np.polyval(poly[1][::-1], expanded[:, 8] - 0.1))
    with pytest.raises(ValueError):
        _bodies.copied_couplings([9, 10], [7, 9], [0.4, -0.3], [0.2, 0.1], poly, [], rows)


def the_root_turn_charted_as_three_tangent_dofs_pulls_back_the_gradient():
    from motor.level1._adjoint import _bodies
    rows = np.random.default_rng(5).normal(size=(2, 9))
    rows[:, 3:7] /= np.linalg.norm(rows[:, 3:7], axis=1, keepdims=True)
    chart = _bodies.RootTurns(rows.ravel(), 9)
    point = chart.reduced()
    assert point.size == 2 * 8 and np.allclose(chart.full(point), rows.ravel())
    cost = lambda pose: np.sum(np.sin(pose) * np.arange(1, pose.size + 1))
    moved = point + np.random.default_rng(6).normal(scale=0.1, size=point.size)
    pulled = chart.pulled(moved, np.cos(chart.full(moved)) * np.arange(1, 19))
    assert np.allclose(pulled, _adjoint.by_columns(lambda at: np.atleast_1d(cost(chart.full(at))), moved, 1e-6)[0], atol=1e-6)
    mix = np.random.default_rng(7).normal(size=(3, 18))
    pulled_rows = chart.pulled_rows(moved, mix * np.cos(chart.full(moved)))
    row_differences = _adjoint.by_columns(lambda at: mix @ np.sin(chart.full(at)), moved, 1e-6)
    assert pulled_rows.shape == (3, 16) and np.allclose(pulled_rows, row_differences, atol=1e-6)


def the_taped_gradient_equals_central_differences_of_the_cost():
    gap = float(runs.newton_ran("_check_taped.py").rsplit("GAP", 1)[1])
    assert gap < 1e-3


def the_taped_case_rows_equal_differences_of_the_case_residuals():
    from motor.level1 import case_residuals
    unknowns = np.array([0.3, 0.7, 1.1])
    measured = toys.measured(unknowns)
    rows = {kind: {key: _adjoint.by_columns(lambda point, kind=kind, key=key: np.ravel(toys.measured(point)[kind][key]),
                                            unknowns, 1e-6).reshape(*np.shape(value), 3)
                   for key, value in measured[kind].items()} for kind in measured}
    values, jacobian = _adjoint.case_rows({key: (value, rows["skins"][key]) for key, value in measured["skins"].items()},
                                          {key: (value, rows["turns"][key]) for key, value in measured["turns"].items()})
    assert np.allclose(values, case_residuals(toys.found(unknowns)))
    expected = _adjoint.by_columns(lambda point: case_residuals(toys.found(point)), unknowns, 1e-6)
    assert np.allclose(jacobian, expected, atol=1e-6)


def the_taped_measures_rows_equal_differences_of_the_case_residuals():
    from motor.level1 import case_residuals
    found = json.loads(runs.newton_ran("_check_measures.py").rsplit("JSON", 1)[1])
    taped = dict(zip(("joints", "turns", "skins"), toys.taped_parts(found, "taped")))
    assert all(np.abs(depths).max() > 1e-3 for depths, *_ in taped["skins"].values()), "no bone point outside the skin"
    # a frame's most entries: the skins' 12 link frame entries of each of a frame's 3 links (joints and turns untaped)
    assert found["passes"] == 12 * 3, found["passes"]
    assert all(rows.shape[-1] == 4 for _, rows, _ in taped["skins"].values())  # frame blocks
    values, jacobian = _adjoint.case_rows(taped["skins"], frames=3)  # the per-entry taping: skins only
    skin = len(taped["skins"])
    at = {kind: {key: value[0] for key, value in taped[kind].items()} for kind in taped}
    whole = case_residuals(toys.case_found(at["joints"], at["turns"], at["skins"]))
    assert np.allclose(values, whole[:skin], atol=1e-4)
    pose_expected = toys.nudged_differences(found["nudged"], found["step"])
    assert np.abs(jacobian - pose_expected[:skin]).max() < 1e-2 * np.abs(pose_expected).max()
    constant_jacobian = _adjoint.case_rows(toys.taped_parts(found, "constant_taped")[2])[1]  # R_c: a free mark, a joint
    expected = toys.nudged_differences(found["constant_nudged"], found["step"])
    assert np.all(constant_jacobian[:, :3] == 0) and np.abs(constant_jacobian - expected[:skin]).max() < 1e-2 * np.abs(expected).max()
    assert found["joined same"] and found["joined passes"] == found["separate passes"], found  # R_q and R_c, one taping
    # one backward pass a skin region or a turn group (a vector-Jacobian product) gives `case_rows`' rows of the
    # per-entry taping, and the turns' rows central differences of `case_residuals` (the owner's second term)
    regions = {tuple(name.split(" ", 1)): value for name, value in found["regions"].items()}
    values, by_pose = _adjoint.scaled_rows({name: (value, pose_row) for name, (value, pose_row, _) in regions.items()})
    _, by_constants = _adjoint.scaled_rows({name: (value, row) for name, (value, _, row) in regions.items()})
    poses = dict(zip(("joints", "turns", "skins"), toys.taped_parts(found, "joined_poses")))
    wanted_values, wanted_pose = _adjoint.case_rows(poses["skins"], frames=3)
    # (the regions are taped with level 2's moves laid, which move the skins but never a turn)
    assert found["region passes"] == len(regions) == len(whole) and np.allclose(values[skin:], whole[skin:], atol=1e-4)
    assert np.allclose(values[:skin], wanted_values, atol=1e-6)
    assert np.abs(by_pose[:skin] - wanted_pose).max() < 1e-4 * np.abs(wanted_pose).max()
    assert np.abs(by_pose[skin:] - pose_expected[skin:]).max() < 1e-2 * np.abs(pose_expected[skin:]).max()
    assert np.abs(by_constants[:skin] - constant_jacobian).max() < 1e-4 * np.abs(constant_jacobian).max()
    # the floor row (owner, 2026-12-06): each frame's lowest foot point's depth under that frame's floor, their root
    # mean square over the frames not held at a leg joint's range end (the third, under its floor, left out) as
    # `following.under_floor` measures it; its pose and level 2's rows central differences of it
    depth, floor_pose, floor_constants = found["floor row"]
    heights, floors = 1000 * np.array(found["floor heights"]), 1000 * np.array(found["floors"])
    assert heights[2] < floors[2] and np.isclose(depth, following.under_floor(heights, floors, found["floor held"]),
                                                 rtol=1e-5), (depth, heights, floors)
    differenced = (np.array(found["floor nudged"][0::2]) - np.array(found["floor nudged"][1::2])) / (2 * found["step"])
    floor_taped = np.concatenate([floor_pose, floor_constants])
    assert depth > 1.0 and np.abs(floor_taped - differenced).max() < 1e-2 * np.abs(differenced).max(), (
        depth, floor_taped, differenced)
    assert np.abs(by_constants[skin:] - expected[skin:]).max() < 1e-2 * np.abs(expected).max()


def a_pinned_held_entry_keeps_the_frame_blocks_and_equals_the_pose_with_it_dropped():
    from motor.level1._adjoint import _bodies
    inner = toys.solved(OUTER)
    held = np.zeros(inner.size, dtype=bool)
    held[[1, 4]] = True
    pinned = _bodies.Pinned(inner, held)
    gradient = lambda point, outer: pinned.gradient(point, toys.gradient(pinned.whole(point), outer))
    residuals = lambda point, outer: toys.residuals(pinned.whole(point), outer)
    kept = _adjoint.implicit_jacobian(residuals, gradient, inner, OUTER, FRAMES, POSE, (1e-5, 1e-5), 1e-8)
    assert np.allclose(kept, toys.held_dropped_jacobian(inner, held), rtol=1e-6, atol=1e-9)
    rows = np.ones((2, inner.size))
    assert not pinned.rows(rows)[:, held].any() and (pinned.rows(rows)[:, ~held] == 1.0).all()


def level_2_constants_outer_to_level_3_chain_to_re_solved_differences():
    level2, level3, untold = toys.chain_bodies()
    chained = _adjoint.chained_jacobian(level2, level3, OUTER, (1e-5, 1e-5), 1e-8)
    re_solved = _adjoint.by_columns(lambda point: toys.chain_re_solved(point, untold), OUTER, 1e-4)
    assert np.abs(re_solved).max() > 0.1
    assert np.abs(chained - re_solved).max() < 1e-4 * np.abs(re_solved).max()


def given_level_3_rows_chain_to_re_solved_differences():
    level2, level3, untold = toys.chain_bodies()
    joined = np.concatenate([OUTER, level2.inner[FRAMES * POSE:]])
    rows = toys.seen_rows(level3.inner, joined)
    re_solved = _adjoint.by_columns(lambda point: toys.chain_re_solved(point, untold), OUTER, 1e-4)
    for chain in (_adjoint.chained_rows, _adjoint.adjoint_rows):
        chained = chain(level2, level3, rows, OUTER, (1e-5, 1e-5), 1e-8)
        assert np.abs(chained - re_solved).max() < 1e-4 * np.abs(re_solved).max()


def level_2_body_off_a_constants_first_problem_moves_its_constants_as_re_solved():
    from motor.level1._adjoint import _level2
    outer = np.array([0.4, -0.3])
    solved, kept = toys.constants_first_solved(outer)
    assert abs(solved[3] - toys.ConstantsFirst.LOW) < 1e-9
    built = []
    body = _level2.level2_body(lambda point: built.append(1) or toys.ConstantsFirst(point),
                               lambda problem, unknowns: problem.jacobian(unknowns), solved, kept, outer)
    assert np.array_equal(_level2.to_problem(body.inner, 2), solved)
    moved = _adjoint.constant_motion(body, outer, (1e-5, 1e-5), 1e-8)
    assert len(built) == 1 + 2 * outer.size
    re_solved = _adjoint.by_columns(lambda point: toys.constants_first_solved(point)[0][:2], outer, 1e-4)
    assert np.abs(re_solved).max() > 0.1
    assert np.abs(moved - re_solved).max() < 1e-4 * np.abs(re_solved).max()


def level_2_arrow_off_j_and_r_equals_the_differenced_arrow():
    from motor.level1._adjoint import _level2
    outer = np.array([0.4, -0.3])
    solved, kept = toys.constants_first_solved(outer)
    problem, jacobian = toys.ConstantsFirst(outer), lambda problem, unknowns: problem.jacobian(unknowns)
    body = _level2.level2_body(lambda point: problem, jacobian, solved, kept, outer)
    wanted = _adjoint.arrow_hessian(body.gradient, body.inner, outer, body.frames, body.pose_size, 1e-5)
    for found, want in zip(_level2.level2_arrow(problem, jacobian, solved, kept, [], 1e-5), wanted):
        assert np.abs(found - want).max() < 1e-6 * np.abs(want).max()


def level_2_products_off_sited_costs_equal_the_differenced_mixed_term():
    from motor.level1._adjoint import _level2
    generator = np.random.default_rng(3)
    columns = generator.normal(size=(13, 3))
    columns[[1, 4, 5]] = 0.0
    trusted = np.concatenate([np.zeros(9), [0.8, 1.3, 0.5, 2.0]])
    at = _level2.sited_problem_at(toys.CostedSites(), columns, trusted, 1)
    solved = np.array([0.2, -0.1, 0.3, 0.1, -0.2, 0.4, 0.5, -0.3])
    body = _level2.level2_body(at, toys.costed_jacobian, solved, np.arange(8), np.zeros(3), sited=(columns, 1e-5))
    weights = generator.normal(size=(8, 2))
    wanted = weights.T @ _adjoint.mixed(body.gradient, body.inner, np.zeros(3), 1e-5)
    found = body.products(body.inner, np.zeros(3), weights)
    assert np.abs(found - wanted).max() < 1e-4 * np.abs(wanted).max()


def level_2_free_site_products_off_h_equal_the_differenced_mixed_term():
    from motor.level1._adjoint import _level2
    generator = np.random.default_rng(4)
    columns = generator.normal(size=(13, 3))
    trusted = np.concatenate([np.zeros(9), [0.8, 1.3, 0.5, 2.0]])
    problem = toys.FreeSites()
    at = _level2.sited_problem_at(problem, columns, trusted, 1)
    solved = np.array([0.2, -0.1, 0.3, 0.1, -0.2, 0.4, 0.5, -0.3])
    arrow = _level2.level2_arrow(at(np.zeros(3)), toys.costed_jacobian, solved, np.arange(8), [], 1e-5)
    body = _level2.level2_body(at, toys.costed_jacobian, solved, np.arange(8), np.zeros(3),
                               sited=(columns, 1e-5, arrow))
    weights = generator.normal(size=(8, 2))
    wanted = weights.T @ _adjoint.mixed(body.gradient, body.inner, np.zeros(3), 1e-5)
    found = body.products(body.inner, np.zeros(3), weights)
    assert np.abs(found - wanted).max() < 1e-4 * np.abs(wanted).max()


def level_2_calibration_sites_turn_as_the_recalibrated_table_and_are_put_back():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from motor.level1._adjoint import _level2
    calibration = Rotation.from_rotvec([0.3, -0.5, 0.2])
    kept = np.array([[1.0, 0, 0, 0], calibration.inv().as_quat(scalar_first=True), [1.0, 0, 0, 0]])
    fitting = SimpleNamespace(model=SimpleNamespace(site_quat=kept.copy()), groups=["Hips", "Spine"],
                              frame_sites=[2, 1])
    turn = np.array([0.04, -0.02, 0.03])
    seen = _level2.turned_frame_sites(fitting, {"Spine": turn}, lambda: fitting.model.site_quat.copy())
    site = Rotation.from_quat(seen[1], scalar_first=True)
    wanted = (calibration * Rotation.from_rotvec(turn)).as_matrix()
    assert np.abs(site.inv().as_matrix() - wanted).max() < 1e-12
    assert np.array_equal(seen[[0, 2]], kept[[0, 2]])
    assert np.array_equal(fitting.model.site_quat, kept)


def level_3_holding_a_connect_gives_the_columns_of_its_re_solves_on_the_connect():
    body, outer = toys.connected_body(), np.zeros(4)
    chart, multipliers = body.held.split(body.inner)
    plain = body.gradient(body.held.joined(chart, np.zeros(multipliers.size)), outer)
    assert np.abs(plain).max() > 0.1 and _adjoint.gradient_norm(body.gradient, body.inner, outer) < 1e-8
    re_solved = _adjoint.by_columns(toys.connected_re_solved, outer, 1e-4)
    implicit = _adjoint.implicit_jacobian(body.residuals, body.gradient, body.inner, outer, body.frames,
                                          body.pose_size, (1e-5, 1e-5), 1e-8)
    by_chart = _adjoint.by_columns(lambda point: body.residuals(body.held.joined(point, multipliers), outer), chart,
                                   1e-6)
    lifted = _adjoint.adjoint_solve(body, outer, body.held.rows(by_chart).T, (1e-5, 1e-5), 1e-8)
    direct = _adjoint.by_columns(lambda point: body.residuals(body.inner, point), outer, 1e-6)
    adjoint = direct - _adjoint.transposed_mixed(body, lifted, outer, 1e-5)  # `_check_columns`' route
    assert np.abs(re_solved[:, 3]).max() > 0.1  # the connect's own move (c) moves the rows
    for found in (implicit, adjoint):
        assert np.abs(found - re_solved).max() < 1e-4 * np.abs(re_solved).max()
    # the coordinates' derivative stays on the connect: along (dz/dtheta_j, e_j) the gaps do not open
    moved = -_adjoint.inner_motion(body.gradient, body.inner, outer, body.frames, body.pose_size, (1e-5, 1e-5), 1e-8)
    for unknown in range(outer.size):
        sides = [body.held.split(body.gradient(body.inner + sign * 1e-5 * moved[:, unknown],
                                               outer + sign * 1e-5 * np.eye(outer.size)[unknown]))[1]
                 for sign in (1, -1)]
        assert np.abs(sides[0] - sides[1]).max() / 2e-5 < 1e-6


def level_3_stopped_short_of_its_optimum_is_settled_onto_it():
    from motor.level1._adjoint._bodies import Pinned, level3_body
    solved = toys.connected_solved(np.zeros(4))
    short = solved.copy()  # the free coordinates 1e-5 off, put back on the connect as the card's poses are
    short[:, [1, 2, 4]] += 1e-5
    short[:, 0], short[:, 3] = np.sin(short[:, 1]) * short[:, 2], short[:, 1] * short[:, 2]
    pose = short.ravel()
    body = level3_body("short", toys.ConnectedSites(), toys.FlatChart(pose), Pinned(pose, np.zeros(pose.size, bool)),
                       lambda theta: toys.HELD_LAID + toys.HELD_COLUMNS @ theta, 3, toys.HELD_FRAMES)
    assert np.abs(body.held.split(body.inner)[0] - solved.ravel()).max() < 1e-7  # the re-solve's (2.1e-9 measured)
    assert _adjoint.gradient_norm(body.gradient, body.inner, np.zeros(4)) < 1e-8
    # a frame at its floor on a near-flat block keeps its point: its Newton step would raise its gradient
    from motor.level1._adjoint._bodies import settled

    def gradient(point):  # frame 0 a unit spring to 1, frame 1 at 1e-7 on a 1e-5 slope bending cubically
        return np.array([point[0] - 1.0, 1e-7 + 1e-5 * point[1] + point[1] ** 3])

    found = settled(gradient, np.array([1.0 + 1e-5, 0.0]), 2, 1)
    assert abs(found[0] - 1.0) < 1e-12 and found[1] == 0.0


CASES = (implicit_columns_equal_re_solved_differences,
         given_rows_give_the_implicit_columns_without_residual_calls,
         schur_solve_equals_the_dense_solve,
         an_unconverged_inner_fit_is_refused,
         stacked_jacobian_is_each_body_then_the_prior,
         the_stacked_jacobian_names_every_unconverged_body,
         the_outer_rows_equal_differences_of_the_root_mean_square,
         level_1_unknowns_map_onto_the_taped_outer_unknowns_with_their_derivative,
         a_body_copied_per_frame_keeps_the_card_projection_couplings,
         the_root_turn_charted_as_three_tangent_dofs_pulls_back_the_gradient,
         the_taped_gradient_equals_central_differences_of_the_cost,
         the_taped_case_rows_equal_differences_of_the_case_residuals,
         the_taped_measures_rows_equal_differences_of_the_case_residuals,
         a_pinned_held_entry_keeps_the_frame_blocks_and_equals_the_pose_with_it_dropped,
         level_2_constants_outer_to_level_3_chain_to_re_solved_differences,
         given_level_3_rows_chain_to_re_solved_differences,
         level_2_body_off_a_constants_first_problem_moves_its_constants_as_re_solved,
         level_2_arrow_off_j_and_r_equals_the_differenced_arrow,
         level_2_products_off_sited_costs_equal_the_differenced_mixed_term,
         level_2_free_site_products_off_h_equal_the_differenced_mixed_term,
         level_2_calibration_sites_turn_as_the_recalibrated_table_and_are_put_back,
         level_3_holding_a_connect_gives_the_columns_of_its_re_solves_on_the_connect,
         level_3_stopped_short_of_its_optimum_is_settled_onto_it)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_implicit_columns_equal_re_solved_differences(case):
    case()
