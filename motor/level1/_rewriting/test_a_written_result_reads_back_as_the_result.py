"""level1._rewriting: level 1's result written into the source reads back as the result: a global weight's line, the
trusts relative to the largest (their ratios kept, the rows given left as they were) and each group end's centre
moved by its offset, other lines untouched. Pure: any Python runs it, in under a second.

Breaks (each applied once, seen red, reverted), in SCORE's `tuning` before the move (#23):
- (2026-10-29) weight_rewritten's `flags=re.MULTILINE` dropped: no global weight is written back.
- (2026-11-01) relative's `/ largest` dropped: a written trust stays over 1 (level 1's trusts float in scale).
- (2026-11-01) centres_rewritten's `float(value) + float(move)` made `float(move)`: a centre off its body's origin
  (C7_T1 on the torso) lands at its offset, not moved by it.
Break (applied once, seen red, reverted), in MOTOR, 2026-12-03:
- relative's `/ largest` dropped: written_trusts_keep_their_ratios_the_largest_one red.
"""
import pytest

from motor import level1


def a_global_weight_is_written_back_into_its_module():
    source = "MARKER_GOAL = 1.0\nOTHER_GOAL = 1.0\n"
    found = level1.weight_rewritten(source, "MARKER_GOAL", 2.5)
    assert found == "MARKER_GOAL = 2.5\nOTHER_GOAL = 1.0\n", found


def written_trusts_keep_their_ratios_the_largest_one():
    rows = {"a": {"trust": 2.4, "link": [0, 0, 0]}, "b": {"trust": 0.6, "link": [1, 0, 0]}}
    found = level1.relative(rows)
    assert found == {"a": {"trust": 1.0, "link": [0, 0, 0]}, "b": {"trust": 0.25, "link": [1, 0, 0]}}, found
    assert rows["a"]["trust"] == 2.4  # the rows given are left as they were


def a_group_ends_centre_is_moved_by_its_offset_in_both_tables():
    source = ('    "hip_l": ("femur_l", (0, 0, 0)),\n    "C7_T1": ("torso", (-0.03192, 0.39675, 0.00031)),\n'
              '    "L5_S1": ("lumbar5", (0, 0, 0)), "C0_C1": ("head", (-0.00763, 0.00738, 0.00005)),\n')
    found = level1.centres_rewritten(source, {"hip_l": [0.001, -0.002, 0.0], "C7_T1": [0.002, 0.0, -0.001],
                                              "C0_C1": [0.0, 0.001, 0.0]})
    assert found == ('    "hip_l": ("femur_l", (0.001, -0.002, 0)),\n    "C7_T1": ("torso", (-0.02992, 0.39675, -0.00069)),\n'
                     '    "L5_S1": ("lumbar5", (0, 0, 0)), "C0_C1": ("head", (-0.00763, 0.00838, 5e-05)),\n'), found


CASES = (a_global_weight_is_written_back_into_its_module, written_trusts_keep_their_ratios_the_largest_one,
         a_group_ends_centre_is_moved_by_its_offset_in_both_tables)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_a_written_result_reads_back_as_the_result(case):
    case()
