"""level1._rewriting: level 1's result written into the source reads back as the result: a global weight's line, the
trusts relative to the largest (their ratios kept, the rows given left as they were) and each group end's centre
moved by its offset, other lines untouched; each table written alone (#16, #29). Pure: any Python runs it, in under a second.

Breaks (each applied once, seen red, reverted), in SCORE's `tuning` before the move (#23):
- (2026-10-29) weight_rewritten's `flags=re.MULTILINE` dropped: no global weight is written back.
- (2026-11-01) relative's `/ largest` dropped: a written trust stays over 1 (level 1's trusts float in scale).
- (2026-11-01) centres_rewritten's `float(value) + float(move)` made `float(move)`: a centre off its body's origin
  (C7_T1 on the torso) lands at its offset, not moved by it.
Break (applied once, seen red, reverted), in MOTOR, 2026-12-03:
- relative's `/ largest` dropped: written_trusts_keep_their_ratios_the_largest_one red.
- (#16) rewritten writing over the whole source, not its named table: each_body_has_its_own_rows_written red (two
  rows of the name); the case is each_table_has_its_own_rows_written since #29 (one body, its tables beside others).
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
    source = ('CENTRES = {\n'
              '    "hip_l": ("femur_l", (0, 0, 0)),\n    "C7_T1": ("torso", (-0.03192, 0.39675, 0.00031)),\n'
              '    "L5_S1": ("lumbar5", (0, 0, 0)), "C0_C1": ("head", (-0.00763, 0.00738, 0.00005)),\n}\n')
    found = level1.centres_rewritten(source, {"hip_l": [0.001, -0.002, 0.0], "C7_T1": [0.002, 0.0, -0.001],
                                              "C0_C1": [0.0, 0.001, 0.0]})
    assert found == ('CENTRES = {\n'
                     '    "hip_l": ("femur_l", (0.001, -0.002, 0)),\n    "C7_T1": ("torso", (-0.02992, 0.39675, -0.00069)),\n'
                     '    "L5_S1": ("lumbar5", (0, 0, 0)), "C0_C1": ("head", (-0.00763, 0.00838, 5e-05)),\n}\n'), found


def each_table_has_its_own_rows_written():
    """A row and a centre of one name in `LANDMARKS`, `CENTRES` and another table (#16): the `LANDMARKS` and `CENTRES`
    ones written, the other table's as they were, and a source lacking the table refused."""
    row = ('    "MC2_head_r": (1, (0.2, 0.3, 0.5), "RightHand", "secondmc_r",\n'
           '        (0.00321, -0.03387, 0.00351), (0.001, 0.002, 0.003), 0.5, True),\n')
    centre = '    "wrist_r": ("lunate_r", (0, 0, 0)),\n'
    source = "".join(f"{prefix}{kind} = {{\n{line}}}\n" for prefix in ("OTHER_", "")
                     for kind, line in (("LANDMARKS", row), ("CENTRES", centre)))
    found = level1.rewritten(source, {"MC2_head_r": ((0.004, 0.0, -0.001), 0.25)})
    found = level1.centres_rewritten(found, {"wrist_r": [0.001, 0.0, 0.0]})
    written_row = row.replace("(0.001, 0.002, 0.003), 0.5", "(0.004, 0, -0.001), 0.25")
    written_centre = centre.replace("(0, 0, 0)", "(0.001, 0, 0)")
    assert found == (f"OTHER_LANDMARKS = {{\n{row}}}\nOTHER_CENTRES = {{\n{centre}}}\n"
                     f"LANDMARKS = {{\n{written_row}}}\n"
                     f"CENTRES = {{\n{written_centre}}}\n"), found
    with pytest.raises(ValueError, match="not a table"):
        level1.rewritten(f"OTHER_LANDMARKS = {{\n{row}}}\n", {"MC2_head_r": ((0, 0, 0), 1.0)})


CASES = (a_global_weight_is_written_back_into_its_module, written_trusts_keep_their_ratios_the_largest_one,
         a_group_ends_centre_is_moved_by_its_offset_in_both_tables, each_table_has_its_own_rows_written)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_a_written_result_reads_back_as_the_result(case):
    case()
