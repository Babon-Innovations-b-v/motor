"""Level 1 of the fit (#70; CONTEXT.md "landmark set"; numpy and scipy): ONE joint optimisation of the landmark set
over every tuning body at once, never a round of pieces judged alone. The unknowns (`layout`): each landmark's link
on its bone (a joint-defining one only across the bone's long axis), its trust (log), each group end's centre on
MyoFullBody (its offset in its body's frame off the model's own: a left and right end one mirrored unknown, a middle
end's on the mid-plane, `centre_members`; 2026-11-01, the sides were poorly told apart: one knee on its bound, the
stage's own tests ask mirror symmetry within 2 mm and no sideways turn of a middle group), and the two global weights
(the markers' goal against the turns', a group end's weight); a left and a right landmark share their unknowns, the
right mirrored (`paired`); each segment end's shift (`_ends`, owner 2026-11-03: the group ends' markers shifted on
their holder bodies, never MyoFullBody's joint centres moved). The residuals (`case_residuals`, weighed by `weights`)
are the owner's two terms (2026-11-03: "aim at bones in skin, and segment orientation to bone group orientation
error, aswell"), from levels 2 and 3 run on each tuning case: each region's bones' depth outside SOMA's skin (true
value 0) and each SOMA segment's turn error against its bone group, each term over its own value at the start and the
two weighed alike; joint centre error is reported only (owner, 2026-11-01: "why should joint centres be a target at
all? we know at ultra accuracy they will be wrong"); never a landmark distance the solver pulls on. A prior (`prior`) pulls each link toward its anatomical start, each centre toward the model's own and each end shift toward its start. scipy's least_squares (trf) runs it
with finite differences of ABSOLUTE steps (`_differences`, STEP of each unknown's units) over a sparse pattern's column
groups (`sparsity`: a landmark reaches its own group and the groups next to it, a global weight everything), every
evaluation checkpointed (`checkpointed`) and the run stopped when the objective
settles (`settled`) or a wall-clock limit passes. `rewritten` writes the result into the landmark table's source."""
import json
import time

import numpy as np
from scipy.optimize import least_squares

from motor.level1._differences import chosen_groups, hybrid, jacobian, serially, signed_steps
from motor.calibration._ends import SIDEWAYS, mirrored_starts, segment_ends, shifts  # noqa: F401  (level 1's ends, read as level1.<name>)
from motor.level1._rewriting import centres_rewritten, relative, rewritten, weight_rewritten  # noqa: F401  (level 1's writers, read as level1.<name>)
from motor.level1._objective import TERMS, case_residuals, labels, weights  # noqa: F401  (read as level1.<name>)
from motor.level1._unknowns import (END_REACH, GLOBALS, LATERAL, LINK_UNIT, LOG_UNIT, LONG_AXIS, MIRROR,  # noqa: F401
                                    MOVES, PARENT, PRIOR, REACH, REGION, VERTICAL, WEIGHT_REACH, applied, bounds,
                                    centre_members, ended, layout, mirrored, offsets, paired, prior, reached,
                                    sparsity)

STEP = 0.4  # unknown's units: the ABSOLUTE finite-difference step (2 mm of link or centre, 0.1 of log weight)


def settled(costs, share=0.005, span=3):
    """True when the objective (one cost per iteration) changed under `share` over the last `span` iterations."""
    if len(costs) <= span:
        return False
    return abs(costs[-1 - span] - costs[-1]) <= share * abs(costs[-1 - span])


def checkpointed(path, unknowns, cost, note):
    """One evaluation appended to the checkpoint (JSON lines: time, note, cost, unknowns)."""
    with open(path, "a") as file:
        file.write(json.dumps({"time": round(time.time(), 1), "note": note, "cost": float(cost),
                               "unknowns": [float(value) for value in unknowns]}) + "\n")


def resumed(path, size):
    """The best unknowns the checkpoint holds (lowest cost; zeros, the start, when there is none)."""
    try:
        lines = [json.loads(line) for line in open(path) if line.strip()]
    except FileNotFoundError:
        return np.zeros(size)
    lines = [line for line in lines if line["note"] == "evaluation" and len(line["unknowns"]) == size]
    return np.asarray(min(lines, key=lambda line: line["cost"])["unknowns"]) if lines else np.zeros(size)


def iteration_costs(path):
    """The costs of the checkpoint's iterations so far, in order (none when there is no checkpoint): a resumed solve
    judges `settled` over them as well as its own (2026-12-04: a 4-hour cluster batch held about two iterations
    after its resume, so a run that counted only its own never settled)."""
    try:
        lines = [json.loads(line) for line in open(path) if line.strip()]
    except FileNotFoundError:
        return []
    return [float(line["cost"]) for line in lines if line["note"].startswith("iteration")]


def solved(residuals, entries, pattern, checkpoint, limit_seconds, every=None, start=None, many=None, exact=None,
           by_differences=(), paused=lambda: 0.0):
    """The one optimisation: least_squares over `residuals(unknowns)` (the cases' residuals then the prior's) from
    `start` (default: the checkpoint's best), its Jacobian by absolute steps of STEP over `pattern`'s column groups
    (`_differences`; every nudged set in one call of `many(sets)` when given, else one `residuals` each), every
    evaluation checkpointed; stopped when the objective settles or `limit_seconds` pass, less `paused()` (the
    seconds its evaluations waited for the card, `evaluation.CardShares.waited`: a wait is not level 1's time);
    `every` (iteration, unknowns) is called after each iteration (the check bodies' score, logged, never used to
    choose). `exact(unknowns)`, when given, is the Jacobian instead (`_adjoint.stacked_jacobian` over the bodies
    solved at `unknowns`); the differences stay the default and its check. With `exact`, the `by_differences`
    columns (level 1's centres, decided 2026-10-30) are differenced and the rest exact (`hybrid`). Returns scipy's
    result."""
    began, costs, last = time.time(), iteration_costs(checkpoint), {}
    start = resumed(checkpoint, len(entries)) if start is None else start
    lower, upper = bounds(entries)
    chosen = list(by_differences) if exact else list(range(pattern.shape[1]))
    groups = chosen_groups(pattern, chosen)

    def evaluated(unknowns):
        found = residuals(unknowns)
        if np.all(np.isfinite(found)):  # a refused trial (infinite) is no point to resume from
            checkpointed(checkpoint, unknowns, 0.5 * float(found @ found), "evaluation")
        last.clear()
        last[np.asarray(unknowns, dtype=float).tobytes()] = found
        return found

    def batched(sets):
        founds = many(sets)
        for moved, found in zip(sets, founds):
            if found is not None:  # a set level 3 did not stop on (`_differences.jacobian` steps it the other way)
                checkpointed(checkpoint, moved, 0.5 * float(found @ found), "evaluation")
        return founds

    def differenced(unknowns):
        if exact and not chosen:
            return exact(unknowns)
        found = last.get(np.asarray(unknowns, dtype=float).tobytes())
        found = evaluated(unknowns) if found is None else found
        columns = jacobian(batched if many else serially(evaluated), unknowns, found, pattern, groups,
                           signed_steps(unknowns, STEP, upper), (lower, upper))
        return hybrid(exact(unknowns), columns, chosen) if exact else columns

    def iterated(intermediate_result):
        costs.append(float(intermediate_result.cost))
        checkpointed(checkpoint, intermediate_result.x, intermediate_result.cost, f"iteration {len(costs)}")
        if every:
            every(len(costs), intermediate_result.x)
        if settled(costs) or time.time() - began - paused() > limit_seconds:
            raise StopIteration

    # x_scale "jac": the unknowns mix units (links, trusts, weights, centres) and start at 0, where x_scale 1.0 sets
    # trf's first trust radius to 1 (l1d, 2026-10-31: step 1 moved 263 unknowns a norm of 1.13 and took the cost only
    # 621 -> 587, the step held by the radius, not the model)
    return least_squares(evaluated, np.clip(start, lower, upper), jac=differenced, bounds=(lower, upper),
                         method="trf", x_scale="jac", callback=iterated)


def whole(evaluate, check, entries, checkpoint, limit_seconds, start=None, every=3, evaluate_many=None,
          exact=None, by_differences=(), paused=lambda: 0.0):
    """Level 1 entire: `solved` over every tuning case at once, `evaluate(unknowns)` ({case: measures} of levels 2
    and 3 on every tuning body, the evaluation runner's) giving each evaluation's residuals with the prior
    (`evaluate_many(sets)`, when given, every nudged set of a Jacobian at once: [{case: measures}]), and
    `evaluate` giving None (a trial point some body's level 3 did not stop on, `evaluation.read_back`) is refused:
    its residuals are infinite, so trf shrinks its trust region and steps again (scipy's own rule for a non-finite
    trial), never accepting it; the start itself must evaluate. Every case's rows are weighed by `weights` of the
    measures at level 1's start (every unknown 0; evaluated again when resuming from elsewhere, the store keeps it),
    so a resumed run weighs as the first did; `exact(unknowns)`'s rows are raw like `case_residuals`' and weighed the
    same. `check(unknowns)` (the held-out bodies' score) logged every `every` iterations and at the end, never used to
    choose; `exact`, `by_differences` and `paused` go to `solved` (level 1's hybrid Jacobian; the card waits left
    off its clock). Returns (scipy's result,
    [(iteration, check score)])."""
    start = resumed(checkpoint, len(entries)) if start is None else start
    first = evaluate(start)
    if first is None:
        raise RuntimeError("level 1's start did not evaluate: a body's level 3 did not stop on it")
    origin = first if not np.any(start) else evaluate(np.zeros(len(entries)))
    if origin is None:
        raise RuntimeError("level 1's start point did not evaluate: a body's level 3 did not stop on it")
    names = sorted(first)
    scaled = weights(origin)
    if sorted(scaled) != names:
        raise RuntimeError("level 1's start point and resumed point measured other cases")
    row_weights = np.concatenate([scaled[case] for case in names])
    pattern = sparsity(entries, sum((labels(first[name]) for name in names), []), 1)  # a clip with no unfolded
    # skin frame has no rows: its folds are SOMA's alone, so its rows stay none at every evaluation
    kept = {start.tobytes(): first}
    checks = []

    def stacked(unknowns, found):
        return np.concatenate([row_weights * np.concatenate([case_residuals(found[case]) for case in names]),
                               prior(unknowns, entries)])

    def weighed(unknowns):
        found = exact(unknowns)
        return np.concatenate([row_weights[:, None] * found[:len(row_weights)], found[len(row_weights):]])

    size = len(stacked(start, first))

    def residuals(unknowns):
        found = kept.pop(np.asarray(unknowns, dtype=float).tobytes(), None) or evaluate(unknowns)
        return np.full(size, np.inf) if found is None else stacked(unknowns, found)

    def many(sets):
        return [None if found is None else stacked(moved, found) for moved, found in zip(sets, evaluate_many(sets))]

    def checked(iteration, unknowns):
        if iteration % every == 0:
            checks.append((iteration, check(unknowns)))
    result = solved(residuals, entries, pattern, checkpoint, limit_seconds, every=checked, start=start,
                    many=many if evaluate_many else None, exact=weighed if exact else None, by_differences=by_differences,
                    paused=paused)
    checks.append(("end", check(result.x)))
    return result, checks
