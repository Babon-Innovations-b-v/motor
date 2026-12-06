"""level1._objective: the objective is the owner's terms (2026-11-03; the floor 2026-12-06), the feet under the floor,
the bones outside the skin and the segments' turns, each weighing 1 at level 1's start over every case holding it, so
they weigh alike; the floor row is the measures' own (`following.under_floor`, one-sided under each frame's floor:
its test); the joints' error is reported only, never a row. Pure numpy: any Python with numpy runs it, in under a second.

Breaks (each applied once, seen red, reverted), in SCORE's `tuning` before the move (#23):
- (2026-11-03) weights' `* means[kind]` dropped: a term is not over its own start value, the turns outweigh the skin.
- (2026-11-03) labels' turn rows dropped: the turns are no term (the owner's second term missing).
Break (applied once, seen red, reverted), in MOTOR, 2026-12-03:
- weights' `* means[kind]` dropped: "a term does not weigh 1 at the start".
Breaks (each applied once, seen red, reverted), 2026-12-06:
- labels' floor row dropped: the labels' kinds assert (the floor no term).
"""
import numpy as np

from motor import level1

FOUND = {"feet under floor mm": 3.0, "bones outside depth mm": {"arm": 2.0, "leg": 4.0},
         "per group deg": {"Hips": [9.0, 20.0]}, "per group rms deg": {"Hips": 6.0, "LeftLeg": 2.0},
         "per joint mm": {"knee_l": [7.0, 30.0]}, "per joint rms mm": {"knee_l": 3.0}}
OTHER = {**FOUND, "feet under floor mm": 0.0, "bones outside depth mm": {"arm": 1.0},
         "per group rms deg": {"Hips": 3.0, "LeftLeg": 1.0}}


def test_each_term_weighs_one_at_the_start():
    assert [kind for kind, _ in level1.labels(FOUND)] == ["floor", "skin", "skin", "turn", "turn"]
    start = {"a": FOUND, "b": OTHER}
    weights = level1.weights(start)
    for kind in level1.TERMS:  # each term's weighed sum of squares is 1 at the start: the terms weigh alike
        rows = [index for index, (label, _) in enumerate(level1.labels(start["a"])) if label == kind]
        total = sum(np.sum(np.square((weights[case] * level1.case_residuals(start[case]))[[
            index for index, (label, _) in enumerate(level1.labels(start[case])) if label == kind]])) for case in start)
        assert rows and np.isclose(total, 1.0), "a term does not weigh 1 at the start"
    worse = {**FOUND, "per joint rms mm": {"knee_l": 30.0}}  # the joints are reported, never tuned
    assert np.array_equal(level1.case_residuals(worse), level1.case_residuals(FOUND))
