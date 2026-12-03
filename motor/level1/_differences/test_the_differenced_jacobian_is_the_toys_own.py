"""level1._differences: the Jacobian by differences is a toy's own however its columns are got: by ABSOLUTE steps from
0 although the toy's measures are rounded, columns sharing no row of the pattern stepped together, a step turned back
where its upper bound is nearer, a set the solve did not stop on asked once more on the other side (never past a
bound), every group's set in ONE call equal to one call each, and the hybrid taking its chosen columns from the
differences and the rest exact. Pure numpy: any Python with numpy runs it, in under a second.

Breaks (each applied once, seen red, reverted), in SCORE's `tuning` before the move (#23):
- (2026-10-29) grouped's `if not (used & rows).any()` made `if True`: columns sharing a row stepped together.
- (2026-10-29) signed_steps' flip dropped (always +step): a step passes the upper bound.
- (2026-10-29) nudged's `moved = unknowns.copy()` hoisted out of its loop: each batched set carries the groups
  before it, the one-call Jacobian differs from the serial one (card build step 6a).
- (2026-11-01) jacobian's retry of a failed set (`if failed:` made `if False:`): a nudged set the card's level 3 did
  not stop on (None) kills the Jacobian, as l1e's s00014 killed level 1.
- (2026-11-01) jacobian's retry stepping `steps` again (not `-steps`): the failed side is asked twice.
- (2026-10-30) hybrid's `merged[:, chosen] = differenced[:, chosen]` dropped: the hybrid keeps the exact Jacobian's
  chosen (centre) columns in place of their differences.
Break (applied once, seen red, reverted), in MOTOR, 2026-12-03:
- hybrid's `merged[:, chosen] = differenced[:, chosen]` dropped: the_hybrid_takes_its_chosen_columns red.
"""
import numpy as np
import pytest

from motor.level1 import _differences

STEP = 0.4  # the solver's absolute step (level1.STEP)
PATTERN = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 1]], dtype=np.int8)
MATRIX = np.array([[2.0, 0.0, 0.5], [0.0, -1.0, 0.25], [0.0, 0.0, 3.0]])


def rounded_linear(matrix, target):
    """A toy evaluation whose measures come back rounded to 0.001, as a fit's do: flat below that."""
    return lambda unknowns: np.round(matrix @ (np.asarray(unknowns) - target), 3)


def the_differences_step_a_fixed_amount_grouped_on_the_pattern_within_the_bounds():
    groups = _differences.grouped(PATTERN)
    assert groups == [[0, 1], [2]]  # 0 and 1 share no row: one evaluation steps both
    unknowns, upper = np.zeros(3), np.array([5.0, 0.2, 5.0])
    steps = _differences.signed_steps(unknowns, STEP, upper)
    assert list(steps) == [STEP, -STEP, STEP]  # 0.4 would pass the second's bound of 0.2
    residuals = rounded_linear(MATRIX, np.zeros(3))
    found = _differences.jacobian(_differences.serially(residuals), unknowns, residuals(unknowns), PATTERN, groups,
                                  steps)
    assert np.allclose(found, MATRIX, atol=0.01), found


def a_set_the_solve_did_not_stop_on_is_differenced_the_other_way_within_the_bounds():
    groups, unknowns = _differences.grouped(PATTERN), np.zeros(3)
    steps = _differences.signed_steps(unknowns, STEP, np.full(3, 5.0))
    asked = []

    def many(sets):  # a set moving column 2 up does not converge (a frame held on its bounds)
        asked.extend(moved.copy() for moved in sets)
        return [None if moved[2] > 0 else MATRIX @ moved for moved in sets]
    bounds = (np.full(3, -5.0), np.full(3, 5.0))
    found = _differences.jacobian(many, unknowns, np.zeros(3), PATTERN, groups, steps, bounds)
    assert np.allclose(found, MATRIX), found
    assert np.allclose(asked[-1], [0, 0, -STEP])  # asked once more, on the other side
    with pytest.raises(RuntimeError, match="bound"):
        _differences.jacobian(many, unknowns, np.zeros(3), PATTERN, groups, steps,
                              (np.array([-5.0, -5.0, -0.1]), bounds[1]))


def one_call_with_every_nudged_set_gives_the_serial_jacobian():
    size = 8
    coupling = np.eye(size) + 0.3 * np.ones((size, size))
    pattern = np.eye(size, dtype=np.int8) + np.eye(size, k=1, dtype=np.int8)
    calls, banded = [], coupling * pattern  # each column moves only its own rows of the pattern
    target = np.linspace(-1.0, 1.0, size)

    def residuals(unknowns):
        return banded @ (np.asarray(unknowns) - target)
    groups = _differences.grouped(pattern)
    assert max(len(group) for group in groups) > 1  # some sets move several columns: the batch must not mix them

    def many(sets):
        calls.append(len(sets))
        return [residuals(moved) for moved in sets]
    unknowns = np.full(size, 0.3)
    steps = _differences.signed_steps(unknowns, STEP, np.full(size, 6.0))
    one = _differences.jacobian(many, unknowns, residuals(unknowns), pattern, groups, steps)
    assert calls == [len(groups)], calls  # one call holds every group's set
    assert np.allclose(one, banded, atol=1e-9), np.abs(one - banded).max()


def the_hybrid_takes_its_chosen_columns_from_the_differences_and_the_rest_exact():
    exact, differenced = np.zeros((3, 3)), MATRIX
    merged = _differences.hybrid(exact, differenced, [1])
    assert np.array_equal(merged[:, 1], MATRIX[:, 1]) and not merged[:, [0, 2]].any()
    assert not exact.any()  # the exact Jacobian given is left as it was


CASES = (the_differences_step_a_fixed_amount_grouped_on_the_pattern_within_the_bounds,
         a_set_the_solve_did_not_stop_on_is_differenced_the_other_way_within_the_bounds,
         one_call_with_every_nudged_set_gives_the_serial_jacobian,
         the_hybrid_takes_its_chosen_columns_from_the_differences_and_the_rest_exact)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_the_differenced_jacobian_is_the_toys_own(case):
    case()
