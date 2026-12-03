"""The run of one of the adjoint's Newton check scripts as its module in Newton's Python, and the six real-body
checks: `python -m motor.level1._adjoint._runs` runs them on the inputs `MOTOR_ADJOINT_REAL` names (a JSON {seeds,
set, reference, cases: {case: job}}, absolute paths: one tuning body's set and its card solve; a GPU and minutes a
check, so a tool run, never a suite test). Test support otherwise; never imported by the adjoint's modules."""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[3]  # the folder holding `motor`
NEWTON_PYTHON = "MOTOR_NEWTON_PYTHON"  # a Python with Newton, when this one has none
REAL = "MOTOR_ADJOINT_REAL"  # the real-body checks' inputs


def newton_python():
    """Newton's Python: `MOTOR_NEWTON_PYTHON`, else this one when it holds Newton; None when neither."""
    named = os.environ.get(NEWTON_PYTHON)
    if named:
        return pathlib.Path(named)
    return pathlib.Path(sys.executable) if importlib.util.find_spec("newton") else None


def newton_ran(script, *arguments, timeout=110):
    """`script` (a check beside this file, by its file name) run as its module in Newton's Python, this tree first on
    its path; its stdout. Raises without Newton's Python."""
    python = newton_python()
    if python is None:
        raise RuntimeError(f"no Newton Python: this one has no newton and {NEWTON_PYTHON} is not set")
    module = "motor.level1._adjoint." + pathlib.Path(script).stem
    ran = subprocess.run([str(python), "-B", "-m", module, *map(str, arguments)], capture_output=True, text=True,
                         timeout=timeout, env={**os.environ, "PYTHONPATH": str(PACKAGE_ROOT)})
    assert ran.returncode == 0, ran.stderr[-2000:]
    return ran.stdout


def real_inputs():
    """`MOTOR_ADJOINT_REAL`'s inputs and their cases as `<case>=<job>` arguments; raises without them."""
    named = os.environ.get(REAL)
    if newton_python() is None or not named:
        raise RuntimeError(f"the real-body checks need Newton's Python and {REAL}")
    given = json.loads(pathlib.Path(named).read_text())
    return given, [f"{case}={job}" for case, job in given["cases"].items()]


def last_json(stdout):
    """A check script's last line, its JSON result."""
    return json.loads(stdout.strip().splitlines()[-1])


LEVEL2_STATIONARY = 1e-2  # level 2's pinned gradient at its solve over the one at its start (heavy_kimodo, 2026-10-30: 1.6e-3)
MOTION_SHARE = 0.02  # a slot's implicit dc/dtheta off its settled re-solves, over the column's largest entry
CONSTANTS_SHARE = 1e-2  # the taped constants' gradient off central differences of the cost, over its largest entry


def one_real_body_builds_and_its_rows_equal_the_card_solve(tmp_path):
    """`real_inputs`: one tuning body's set and its card solve's angles (the real store's inputs)."""
    given, cases = real_inputs()
    found = last_json(newton_ran("_check_real.py", given["seeds"], given["set"], tmp_path, given["reference"],
                                           *cases, timeout=115))
    assert all(case["most"] < 1e-4 for case in found["cases"].values()), found
    assert found["fk"]["most"] < 1e-4, found
    assert found["taped"]["refused"] == {} and found["taped"]["frames"] == found["rows"], found
    assert found["taped"]["trusted"]["most"] < 1e-5 * found["taped"]["trusted"]["largest"], found  # weights taped
    assert found["measures"]["most"] < 1e-4 and found["measures"]["turn most"] < 1e-2, found
    assert found["measures"]["skin most"] < 1e-4, found
    assert found["measures"]["ends most"] < 1e-3 * found["measures"]["ends largest"], found  # ends_of's turns
    pulled = found["pulled"]
    assert pulled["charted"] == [pulled["full"][0], found["taped"]["inner"]] and pulled["finite"], found
    assert pulled["held columns most"] == 0.0, found


def level_2_on_one_real_body_is_stationary_at_its_solve(tmp_path):
    """`MOTOR_ADJOINT_REAL` as above: level 2 solved on its sampled frames (`_real.level2_solved`, the angles kept),
    `_level2.level2_body` on `_real.problem_at` at the solve, its pinned gradient far under the one at the start."""
    given, cases = real_inputs()
    found = last_json(newton_ran("_check_level2.py", given["set"], tmp_path, *cases, timeout=115))
    assert found["solved most"] < LEVEL2_STATIONARY * found["start most"], found


def level_2_constant_motion_on_one_real_body_equals_settled_re_solves(tmp_path):
    """`MOTOR_ADJOINT_REAL` as above: `constant_motion` on level 2 at its float64-settled solve against differences of
    level 2 re-solved at marker goal +-0.1, told, unpinned slots off their bounds (heavy_kimodo, 2026-10-30: 99 s)."""
    given, cases = real_inputs()
    found = last_json(newton_ran("_check_motion.py", given["set"], tmp_path, "0.1", *cases, timeout=300))
    assert found["off"] > 0 and found["free gradient"] < 1e-9, found
    assert found["most difference"] < MOTION_SHARE * found["top"], found


def level_2_constants_on_the_real_tape_equal_differences_of_its_cost(tmp_path):
    """`MOTOR_ADJOINT_REAL` as above: `_real.taped_sites(constants=_real.level2_constants(...))` at the solved rows,
    moves 0: its constants' gradient on its largest entries equals central differences of the cost, its pose part the
    constant-free gradient; level 3's g_q,c (`_bodies.level3_body`, `mixed` over the moves) equals the constants'
    gradient differenced over the pose (H's symmetry), its held rows zero, and its g_q,theta over a free mark's own
    site offset that mark's g_q,c column."""
    given, cases = real_inputs()
    found = last_json(newton_ran("_check_constants.py", given["seeds"], given["set"], tmp_path, *cases))
    assert found["pose most"] < 1e-6 * max(found["pose largest"], 1.0), found
    assert found["gap over largest"]["0.0001"] < CONSTANTS_SHARE, found
    assert found["cross symmetry"] < CONSTANTS_SHARE and found["cross held most"] == 0.0, found
    assert found["theta marks"] > 0 and found["theta gap"] < CONSTANTS_SHARE, found


def level_2_constants_rows_on_the_real_body_equal_differences_of_its_case_rows(tmp_path):
    """`MOTOR_ADJOINT_REAL` as above: R_c (`TapedMeasures.constant_measured` through `case_rows`) on its largest
    columns equals `case_rows` of the per-frame measures' central differences over level 2's moves, the medians'
    frames fixed (a move of every frame swaps the median's frame; that gap is reported, not judged). Red when a skin
    point's rows are read off its skin frame's index in place of its link's copy (2026-10-30: 1.57 of the largest)."""
    given, cases = real_inputs()
    found = last_json(newton_ran("_check_rows.py", given["seeds"], given["set"], tmp_path, *cases))
    assert found["finite"] and found["masked gap over largest"] < CONSTANTS_SHARE, found


def chained_rows_on_the_real_body_equal_both_levels_re_solved(tmp_path):
    """`MOTOR_ADJOINT_REAL` as above: `chained_rows` on one link column against `case_rows` of both levels re-solved at
    +-0.1, the medians' frames fixed (heavy_kimodo ASIS_l, 2026-10-30: 0.48 % of the largest, 366 s)."""
    given, cases = real_inputs()
    found = last_json(newton_ran("_check_chained.py", given["seeds"], given["set"], tmp_path, "0.1", *cases, timeout=600))
    assert found["gap over largest"] < MOTION_SHARE, found



CHECKS = (
    one_real_body_builds_and_its_rows_equal_the_card_solve,
    level_2_on_one_real_body_is_stationary_at_its_solve,
    level_2_constant_motion_on_one_real_body_equals_settled_re_solves,
    level_2_constants_on_the_real_tape_equal_differences_of_its_cost,
    level_2_constants_rows_on_the_real_body_equal_differences_of_its_case_rows,
    chained_rows_on_the_real_body_equal_both_levels_re_solved)


def main():
    """Every real-body check, each in a folder of its own deleted after it; one line a check."""
    for check in CHECKS:
        with tempfile.TemporaryDirectory() as folder:
            check(pathlib.Path(folder))
        print("ok", check.__name__, flush=True)


if __name__ == "__main__":
    main()
