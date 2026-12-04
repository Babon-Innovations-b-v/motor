"""level1: level 1 is one least_squares over every unknown at once: a toy whose every residual needs every unknown is
solved jointly to its minimum within the bounds, from every unknown at 0 although its measures are rounded, every
evaluation checkpointed and resumed from the best, the seconds waited for the card not counted against its limit, an
exact Jacobian used in place of the differences (the hybrid differencing only its chosen columns), every nudged set in
one call giving the solve one call each gives, a trial point no body converged on refused and the solve going on, a
clip with no skin rows leaving the others solved, the run stopping when the objective settles, the held-out check
scored every few iterations and at the end, and the command (`python -m motor.level1`) stacking each case's exact
block in sorted case order, its card calls as wide as --processes. Toys and stubs, no worker run: about 9 seconds.

Breaks (each applied once, seen red, reverted), in SCORE's `tuning` before the move (#23):
- (2026-10-29) resumed's `min(lines, ...)` made `lines[0]`: a resume starts from the first evaluation, not the best.
- (2026-10-29) solved's `jac=differenced` made scipy's `jac="2-point", jac_sparsity=pattern, diff_step=STEP`: at 0
  its relative step is 1.5e-8 (scipy 1.18.1), the measures' rounding reads as flat and nothing moves.
- (2026-10-30) solved's `if exact: return exact(unknowns)` dropped: the adjoint's Jacobian is ignored and the
  differences still run (card build step 6b).
- (2026-11-01) whole's `np.full(size, np.inf) if found is None` dropped: a trial point a body's level 3 did not
  stop on (l1e's tall_heavy, 10:5x) kills level 1 instead of being refused.
- (2026-11-01) evaluated's `if np.all(np.isfinite(found))` dropped: a refused trial is checkpointed at an infinite cost.
- (2026-11-01) whole's pattern made from the first case's labels again (`sparsity(entries, labels(first[names[0]]),
  len(names))`): a first clip with no unfolded skin frame (no rows) leaves the pattern no skin rows, the solve
  breaks its Jacobian (IndexError: the pattern 5 rows, the residuals 14).
- (2026-11-01) solved's `- paused()` dropped: the seconds level 1's evaluations waited for their card shares count
  against its limit.
- whole's `checks.append(("end", ...))` dropped: no held-out score at the end.
- (2026-11-02) level1.py's `most=given.processes` dropped from any card call: --processes 19 (every tuning body at
  once) runs at SET_PROCESSES.
- (2026-10-31) evaluation.blocked's second `run_all` over `again` dropped: a block the card refused once fails the
  whole step; blocked launching one process a case again (`by_body` dropped: level 2 solved from one clip, seven
  times a body); or not passing `shares` to run_all: no share taken.
- (2026-10-30) exact_stacked stacking the blocks in their given order and not sorted as whole's rows are: a case's
  exact rows land on another case's residuals.
Breaks (each applied once, seen red, reverted), in MOTOR, 2026-12-03:
- resumed's `min(lines, ...)` made `lines[0]`: the_unknowns_are_solved_together_and_resumed_from_the_best red.
- the command's (`__main__.py`) exact_stacked over `blocks` unsorted: the_exact_jacobian_stacks red.
- (2026-12-04) solved's `iteration_costs(checkpoint)` made `[]`: a resumed solve counts only its own iterations and a
  run cut into 4-hour cluster batches never settles; the_run_settles red.
"""
import importlib
import json
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

from motor import level1
from motor.level1 import _evaluation

command = importlib.import_module("motor.level1.__main__")  # `python -m motor.level1`

TABLE = {"knee_l": {"segment": "LeftLeg", "solver": True, "trust": 0.5, "link": [0, 0, 0]},
         "knee_r": {"segment": "RightLeg", "solver": True, "trust": 0.5, "link": [0, 0, 0]},
         "PSIS_l": {"segment": "Hips", "solver": True, "trust": 1.0, "link": [0, 0, 0]},
         "skip": {"segment": "Head", "solver": False, "trust": 1.0, "link": [0, 0, 0]}}
ENTRIES = level1.layout(TABLE, held=(), joints={"knee_l", "knee_r"})
TARGET = np.linspace(-1.0, 1.0, len(ENTRIES))
COUPLING = np.eye(len(ENTRIES)) + 0.3 * np.ones((len(ENTRIES), len(ENTRIES)))  # every unknown needs the others
FULL = np.ones((len(ENTRIES), len(ENTRIES)), dtype=np.int8)


def rounded_linear(matrix, target):
    """A toy evaluation whose measures come back rounded to 0.001, as a fit's do: flat below that."""
    return lambda unknowns: np.round(matrix @ (np.asarray(unknowns) - target), 3)


def the_unknowns_are_solved_together_and_resumed_from_the_best():
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = pathlib.Path(folder) / "checkpoint.jsonl"
        result = level1.solved(lambda unknowns: COUPLING @ (unknowns - TARGET), ENTRIES, FULL, checkpoint, 60,
                               start=np.zeros(len(ENTRIES)))
        assert np.allclose(result.x, TARGET, atol=1e-3)
        assert np.allclose(level1.resumed(checkpoint, len(ENTRIES)), result.x, atol=1e-3)
        lower, upper = level1.bounds(ENTRIES)
        assert (result.x >= lower).all() and (result.x <= upper).all()


def the_seconds_waited_for_the_card_are_not_the_solves_own():
    # a wait is counted as long as it really took, as CardShares.waited counts it, and the limit is half a second of
    # own time: the solve's own ~0.02 s with room for a loaded box, while the timed run's first iteration alone waits
    # about 1 s (its ten evaluations), so it stops there unsolved
    waited = [0.0]

    def waiting(unknowns):  # every evaluation waits 0.1 s for its card share
        began = time.monotonic()
        time.sleep(0.1)
        waited[0] += time.monotonic() - began
        return COUPLING @ (unknowns - TARGET)
    with tempfile.TemporaryDirectory() as folder:
        paused = level1.solved(waiting, ENTRIES, FULL, pathlib.Path(folder) / "a.jsonl", 0.5,
                               start=np.zeros(len(ENTRIES)), paused=lambda: waited[0])
        timed = level1.solved(waiting, ENTRIES, FULL, pathlib.Path(folder) / "b.jsonl", 0.5,
                              start=np.zeros(len(ENTRIES)))
    assert np.allclose(paused.x, TARGET, atol=1e-3)  # solved: its waits were no time of its own
    assert timed.nfev < paused.nfev and not np.allclose(timed.x, TARGET, atol=1e-3)  # stopped by the waits


def an_exact_jacobian_replaces_the_differences():
    called = []

    def never(sets):
        raise AssertionError("the differences ran beside an exact Jacobian")

    def exact(unknowns):
        called.append(1)
        return COUPLING

    with tempfile.TemporaryDirectory() as folder:
        result = level1.solved(lambda unknowns: COUPLING @ (unknowns - TARGET), ENTRIES, FULL,
                               pathlib.Path(folder) / "checkpoint.jsonl", 60, start=np.zeros(len(ENTRIES)),
                               many=never, exact=exact)
    assert called and np.allclose(result.x, TARGET, atol=1e-6)


def the_hybrid_differences_only_its_chosen_columns_and_keeps_the_rest_exact():
    wrong = COUPLING.copy()
    wrong[:, 1] = 0.0
    stepped = []

    def residuals(unknowns):
        return COUPLING @ (np.asarray(unknowns) - TARGET)

    def many(sets):
        stepped.extend(sets)
        return [residuals(moved) for moved in sets]

    with tempfile.TemporaryDirectory() as folder:
        result = level1.solved(residuals, ENTRIES, FULL, pathlib.Path(folder) / "checkpoint.jsonl", 60,
                               start=np.zeros(len(ENTRIES)), many=many, exact=lambda unknowns: wrong,
                               by_differences=[1])
    assert np.allclose(result.jac[:, 1], COUPLING[:, 1], atol=1e-6)
    assert np.allclose(np.delete(result.jac, 1, axis=1), np.delete(wrong, 1, axis=1))
    assert stepped and np.allclose(result.x, TARGET, atol=1e-6)


def a_trial_point_no_body_converged_on_is_refused_and_the_solve_goes_on():
    target = np.linspace(-0.5, 0.5, len(ENTRIES))
    calls = []

    def evaluate(unknowns):  # the first trial after the start: a body's level 3 did not stop (None)
        calls.append(np.asarray(unknowns).copy())
        if len(calls) == 2:
            return None
        moved = np.asarray(unknowns) - target
        return {"tall": {"per group deg": {}, "per joint mm": {}, "per group rms deg": {}, "per joint rms mm": {},
                         "bones outside depth mm": {f"r{index:02d}": float(value)
                                                    for index, value in enumerate(moved)}}}
    count = len(ENTRIES)
    places = [index for index, (_, kind, _, _) in enumerate(ENTRIES) if kind in level1.MOVES]
    exact = np.vstack([np.eye(count),  # raw rows, as `case_residuals`: `whole` weighs them
                       np.eye(count)[places] * level1.LINK_UNIT / level1.PRIOR])  # no differences: every call a trial
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = pathlib.Path(folder) / "checkpoint.jsonl"
        result, _ = level1.whole(evaluate, lambda unknowns: 0.0, ENTRIES, checkpoint, 60,
                                 start=np.zeros(len(ENTRIES)), every=100, exact=lambda unknowns: exact)
        costs = [json.loads(line)["cost"] for line in checkpoint.read_text().splitlines()]
    assert len(calls) > 2 and np.isfinite(result.cost) and np.all(np.isfinite(costs))
    assert result.cost < 0.5 * costs[0]  # the solve went on past the refused trial


def a_clip_with_no_skin_rows_leaves_the_others_solved():
    target = np.linspace(-0.5, 0.5, len(ENTRIES))
    empty = {"per group deg": {}, "per joint mm": {}, "per group rms deg": {}, "per joint rms mm": {}}

    def evaluate(unknowns):  # "a_folded" sorts first: every skin frame of it folds, so it has no skin depths
        moved = np.asarray(unknowns) - target
        return {"a_folded": {**empty, "bones outside depth mm": {}},
                "tall": {**empty, "bones outside depth mm": {f"r{index:02d}": float(value)
                                                             for index, value in enumerate(moved)}}}
    with tempfile.TemporaryDirectory() as folder:
        result, _ = level1.whole(evaluate, lambda unknowns: 0.0, ENTRIES, pathlib.Path(folder) / "checkpoint.jsonl",
                                 60, start=np.zeros(len(ENTRIES)), every=100)
    assert np.all(np.isfinite(result.fun)) and len(result.fun) == len(ENTRIES) + len(level1.prior(target, ENTRIES))
    assert result.cost < 0.5  # below the start's (its one term, 1 there, halved): it solved


def every_nudged_set_in_one_call_solves_as_one_call_each():
    residuals = rounded_linear(COUPLING, TARGET)
    with tempfile.TemporaryDirectory() as folder:
        batched = level1.solved(residuals, ENTRIES, FULL, pathlib.Path(folder) / "a.jsonl", 60,
                                start=np.zeros(len(ENTRIES)), many=level1._differences.serially(residuals))
        alone = level1.solved(residuals, ENTRIES, FULL, pathlib.Path(folder) / "b.jsonl", 60,
                              start=np.zeros(len(ENTRIES)))
    assert np.array_equal(batched.x, alone.x), (batched.x, alone.x)


def a_start_at_zero_moves_although_the_measures_are_rounded():
    with tempfile.TemporaryDirectory() as folder:
        result = level1.solved(rounded_linear(COUPLING, TARGET), ENTRIES, FULL,
                               pathlib.Path(folder) / "checkpoint.jsonl", 60, start=np.zeros(len(ENTRIES)))
    assert np.allclose(result.x, TARGET, atol=0.01), result.x


def the_run_settles_when_the_objective_stops_moving():
    assert level1.settled([10.0, 5.0, 4.99, 4.985, 4.98])
    assert not level1.settled([10.0, 5.0, 4.0, 3.0])
    with tempfile.TemporaryDirectory() as folder:  # a resumed solve counts the iterations its checkpoint holds
        def iterations(checkpoint):
            level1.solved(lambda unknowns: COUPLING @ (unknowns - TARGET), ENTRIES, FULL, checkpoint, 60,
                          start=0.5 * TARGET)
            return [json.loads(line) for line in checkpoint.read_text().splitlines()
                    if json.loads(line)["note"].startswith("iteration")]
        alone = iterations(pathlib.Path(folder) / "alone.jsonl")
        assert len(alone) > 1  # on its own the toy takes several iterations
        resumed = pathlib.Path(folder) / "resumed.jsonl"
        for number in (1, 2, 3):  # three earlier iterations at the cost its first will reach: settled after it
            level1.checkpointed(resumed, np.zeros(len(ENTRIES)), alone[0]["cost"], f"iteration {number}")
        assert [line["note"] for line in iterations(resumed)] == ["iteration 1", "iteration 2", "iteration 3",
                                                                  "iteration 4"]


def the_check_is_scored_every_few_iterations_and_at_the_end_and_never_evaluated():
    entries = [("a", "global", None, None), ("b", "global", None, None)]
    evaluated, checked = [], []
    found = {"tall_kimodo": {"per joint mm": {"knee_l": [10, 0]}, "per group deg": {"LeftLeg": [5, 0]},
                             "per joint rms mm": {"knee_l": 10}, "per group rms deg": {"LeftLeg": 5},
                             "bones outside depth mm": {"thigh": 10}}}

    def evaluate(unknowns):
        evaluated.append(np.array(unknowns))
        moved = {**found["tall_kimodo"], "per group rms deg": {"LeftLeg": 5 + 4 * (unknowns[0] - 1) ** 2},
                 "bones outside depth mm": {"thigh": 10 + 4 * (unknowns[1] + 1) ** 2}}
        return {"tall_kimodo": moved}

    def check(unknowns):
        checked.append(np.array(unknowns))
        return 1.0
    with tempfile.TemporaryDirectory() as folder:
        result, checks = level1.whole(evaluate, check, entries, pathlib.Path(folder) / "checkpoint.jsonl", 60,
                                      every=1)
    assert checks[-1][0] == "end" and len(checks) >= 2
    assert np.allclose(checked[-1], result.x)
    assert len(evaluated) > 1


def the_exact_jacobian_stacks_each_cases_own_block_in_whole_order_then_the_priors_columns():
    entries = [("ASIS_l", "link", 0, ("pelvis",)), ("ASIS_l", "trust", None, ("pelvis",)),
               ("Hips", "centre", 1, ("pelvis",))]
    cases = {"tall_kimodo": "/jobs/tall/kimodo.json", "heavy_kimodo": "/jobs/heavy/kimodo.json",
             "heavy_rigwalk": "/jobs/heavy/rig.json"}
    tries, taken = [], []
    with tempfile.TemporaryDirectory() as root:
        out = pathlib.Path(root) / "exact"

        def launch(body, given):
            tries.append((body, sorted(given)))
            if body == "heavy" and len(tries) <= 2:
                return subprocess.Popen(["false"])  # the card refused its context once
            for case, job in given.items():
                np.savez(out / f"{case}.npz", block=np.full((2, len(entries)), float(len(job))))
            return subprocess.Popen(["true"])
        shares = type("Shares", (), {"waited": 0.0, "take": lambda self, body: taken.append(body) or body,
                                     "give_back": lambda self, handle: taken.append(f"back {handle}")})()
        blocks = _evaluation.blocked({}, {}, {}, cases, out, "python", "/seeds", launch=launch, free_gb=0,
                                     shares=shares)
        jacobian = command.exact_stacked(blocks, np.zeros(len(entries)), entries)
    assert sorted(taken) == ["back heavy", "back heavy", "back tall", "heavy", "heavy", "tall"]  # one a process
    by_case = [len(cases[case]) for case in sorted(cases)]
    assert jacobian.shape == (6 + 2, len(entries))
    assert all((jacobian[2 * index:2 * index + 2] == length).all() for index, length in enumerate(by_case))
    assert np.allclose(jacobian[6:], [[level1.LINK_UNIT / level1.PRIOR, 0, 0],
                                      [0, 0, level1.LINK_UNIT / level1.PRIOR]])
    heavy = ["heavy_kimodo", "heavy_rigwalk"]  # one process a body, its every case in it, once more after a failure
    assert sorted(tries) == [("heavy", heavy), ("heavy", heavy), ("tall", ["tall_kimodo"])]
    assert widths(["--processes", "19"]) == {19} and widths([]) == {_evaluation.SET_PROCESSES}


def widths(extra):
    """The `most` every card call of the command gets, given `extra` arguments (its workers and solver stubbed)."""
    seen, stubs = set(), {
        (_evaluation, "measured_many"): lambda sets, *_, most, **__: seen.add(most) or [{"tall_kimodo": {}}] * len(sets),
        (_evaluation, "blocked"): lambda *_, most, **__: seen.add(most) or {},
        (command, "exact_stacked"): lambda *_: None,
        (_evaluation, "side_score"): lambda found: 1.0,
        (_evaluation, "reported"): lambda found: {"clips with no unfolded frame": []},
        (level1, "layout"): lambda *_, **__: [], (level1, "applied"): lambda *_: ({}, {}),
        (level1, "relative"): lambda rows: rows,
        (level1, "whole"): lambda evaluate, check, entries, *_, evaluate_many, exact, **__: (
            evaluate_many([np.zeros(0)]), exact(np.zeros(0)),
            (type("Result", (), {"x": np.zeros(0), "message": "stub"})(), [("end", 1.0)]))[-1]}
    before = {key: getattr(*key) for key in stubs}
    with tempfile.TemporaryDirectory() as root:
        run = pathlib.Path(root)
        for job in ("t", "h"):  # the jobs name no body: the research body's tables (`model_body`)
            (run / f"{job}.json").write_text("{}")
        for name, value in (("cases", {"tall_kimodo": str(run / "t.json"), "heavy_kimodo": str(run / "h.json")}),
                            ("split", {"tuning": ["tall"], "check": ["heavy"]}), ("table", {})):
            (run / f"{name}.json").write_text(json.dumps(value))
        argv, sys.argv = sys.argv, ["motor.level1", str(run), "--python", "python", "--card", root, "--exact", *extra]
        try:
            for (module, name), stub in stubs.items():
                setattr(module, name, stub)
            command.main()
        finally:
            sys.argv = argv
            for (module, name), value in before.items():
                setattr(module, name, value)
    return seen


CASES = (the_unknowns_are_solved_together_and_resumed_from_the_best, the_seconds_waited_for_the_card_are_not_the_solves_own,
         the_check_is_scored_every_few_iterations_and_at_the_end_and_never_evaluated,
         the_exact_jacobian_stacks_each_cases_own_block_in_whole_order_then_the_priors_columns,
         an_exact_jacobian_replaces_the_differences,
         the_hybrid_differences_only_its_chosen_columns_and_keeps_the_rest_exact,
         a_trial_point_no_body_converged_on_is_refused_and_the_solve_goes_on,
         a_clip_with_no_skin_rows_leaves_the_others_solved, every_nudged_set_in_one_call_solves_as_one_call_each,
         a_start_at_zero_moves_although_the_measures_are_rounded, the_run_settles_when_the_objective_stops_moving)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_one_optimisation_moves_every_unknown_together_within_its_bounds(case):
    case()
