"""`adjoint_rows` with EVERY level 1 column on one real body, timed, run in Newton's own Python (`python
_check_columns.py <this folder> <seeds root> <set folder> <out root> <case>=<job.json> ...`, every case one body's;
each case's block to <out root>/<case>.npz, its work in <out root>/<case>/, the body's in body-<body>/ and level2-<body>/): level 2 solved, built and factored once
for the body from all its given clips (the body's constants as the evaluations solve them, `body_level2`, solved once;
2026-10-31: one process a case re-solved and re-factored them per case, from that case's clip alone), then per case at the base set,
level 3 on `taped_sites(fitting=, constants=)` with placed(theta) = trusted_outer + `picked_columns(ends=ends_of(...))`
@ theta over every entry of `evaluation.level1.laid_out` (links, trusts, the segment ends' shifts through
`_real.end_shifts`, the globals),
level 2 on `_real.problem_at` over every entry; the steps of `adjoint_rows` run one by one so each is timed: factor
(`arrow_hessian` on both levels), solves (`schur_solve`) and taping (R_q, R_c rows; `products` and level 2's
transposed mixed term). Prints one JSON line a step as it ends, then the result: the rows x columns block's shape, its
largest entry and the seconds; the block, R_theta (direct) and the level-3 term alone (level3; block - level3 is level 2's) are saved to its npz."""
import gc
import json
import pathlib
import shutil
import sys
import time

import numpy as np

from motor.level1._adjoint import _real
from motor import landmarks, myo
from motor import level1 as tuning
from motor.level1._adjoint._bodies import Pinned, RootTurns, level3_body, pose_of
from motor.level1._adjoint._measures import TapedMeasures
from motor.level1._adjoint._taped import turned_offsets
from motor.bone_groups import groups
from motor.level1._evaluation import _card_batch, body_of
from motor.level1.__main__ import laid_out
from motor.model import TO_OWN
from motor.fit import sampled_targets
from motor.fit._card import _seeds
from motor.fit._card._measure import kept_skins
from motor.fit._skin import EVERY
from motor.fit._card._level2_wide import Wide
from motor.fit._constants import INSIDE, Problem, told
from motor.level1._adjoint import (Unconverged, arrow_hessian, gradient_norm, scaled_rows, schur_solve,
                            transposed_mixed)
from motor.level1._adjoint._level2 import (goal_weights, level2_arrow, level2_body, sited_problem_at,
                                     turned_frame_sites)
from motor.level1._adjoint._outer import picked_columns

STEPS = (1e-4, 1e-3)  # as `_check_motion.py`
PRODUCTS = 3e-2  # level 3 products' step (float32 noise, #78): mean_backward's turn rows 7 % off at 1e-3, 1 % at 1e-2;
# kneel's L3_L4 column 13 % at 3e-3, 2-3 % at 1e-2 (two runs), 0.2-0.4 % at 3e-2
TOLERANCE = float(__import__("os").environ.get("MOTOR_ADJOINT_TOLERANCE", "1e-5"))  # as `_check_real.py`
seeds_root, folder, root = (pathlib.Path(arg) for arg in sys.argv[1:4])
cases = dict(given.split("=", 1) for given in sys.argv[4:] if not given.startswith("--"))
for job in cases.values():  # a case made for the research body refused (#29)
    myo.named(json.loads(pathlib.Path(job).read_text()).get("body"))
table, weights = (json.loads((folder / name).read_text()) for name in ("table.json", "weights.json"))
entries = laid_out(table)  # level 1's own: its segment ends too
starts = {name: row["link"] for name, row in table.items()}
saved, seconds, began = _card_batch.Saved(), {}, time.time()


def laid(out):
    """`out` made, holding the set's table.json, weights.json and rest.json (what a worker reads)."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("table.json", "weights.json", "rest.json"):
        shutil.copyfile(folder / name, out / name)
    return out


def applied(outer):
    """The set's (table rows, weights) at level 1's point `outer` over every entry."""
    return tuning.applied(np.asarray(outer, dtype=float), entries, starts, table, weights)


def measures_on(clip, sites, out, one, rows):
    """`TapedMeasures` on `sites` with the base set's SOMA parts of the case `one` ({case: job}, laid in `out`; as
    `_check_chained.py`), the floor's held frames off the solved `rows`."""
    scales, segments, worlds, rig = _real.soma_of(str(out / "table.json"), str(out / "weights.json"), out, one, saved)
    return TapedMeasures(sites, _real.joint_parts(clip, scales, segments, worlds), TO_OWN,
                         _real.turn_groups(clip, segments, worlds), _real.skin_parts(clip, rig, segments, worlds),
                         _real.floor_parts(clip, rig, segments, worlds, rows))


def jacobian(problem, unknowns):
    """Level 2's exact Jacobian off `problem`'s own: the card's float64 one on a `Wide` (the sited problem), the
    host's on a `Problem` (equal to 8e-16, `fit/_card/_level2_wide`)."""
    return problem.exact(unknowns)


def level2_at_base(out, names, ends, trusted, columns):
    """Level 2's Body at the base set over every entry from every clip of the body (as `_check_chained.py`'s,
    `_real.problem_at` off the base, laid and moved in `out`), level 3's place site `names`, group `ends`, `trusted`
    outer and `columns` the first case's (the body's: every case's own are checked equal to them)."""
    fitting, recordings = _card_batch.body_unfitted(str(out / "table.json"), str(out / "weights.json"), out, cases,
                                                    saved)
    path, constants, angles = LEVEL2["solved"]  # the body's one solve (`body_level2`), never solved twice
    turns, points, _ = sampled_targets(recordings)
    first = Problem(fitting, path, turns, points, fitting.neutral(), _real.level2_free(fitting))
    low, high = first.bounds()
    begin = np.clip(first.start(), np.where(np.isfinite(low), low + INSIDE, low),
                    np.where(np.isfinite(high), high - INSIDE, high))
    kept = told(first, first.exact(begin))  # the host's, as `staged` reads it
    problem = Wide(Problem(fitting, angles, turns, points, constants, _real.level2_free(fitting)))
    if problem.fitting.marks != names:
        raise ValueError("level 2's marks are not level 3's place sites in order")
    base_costs = goal_weights(trusted[3 * len(names):], ends)
    print(json.dumps({"base costs gap": float(np.abs(base_costs - problem.costs[1]).max())}), flush=True)
    print(json.dumps(moved_site_rows(columns, len(names), problem.free)), flush=True)
    rebuilt = _real.problem_at(applied, out, cases, saved, angles, constants)
    sited = sited_problem_at(problem, columns, trusted, ends)
    return sited, rebuilt, level2_body(sited, jacobian, problem.start(), kept, np.zeros(len(entries))), kept


LEVEL2 = {}  # the body's level 2 solve (path, constants, angles), made once by `body_level2`


def body_level2(out):
    """The body's constants as the evaluations solve them (`fit.constants_on`'s dict) from every clip of the body,
    its person's file under `out`; the solve (start path, constants vector, solved angles) kept in LEVEL2 for
    `level2_at_base` (2026-11-01: it solved level 2 a second time, 21 to 29 s a body)."""
    from motor.fit import END
    fitting, recordings = _card_batch.body_unfitted(str(out / "table.json"), str(out / "weights.json"), out, cases,
                                                    saved)
    LEVEL2["solved"] = _real.level2_solved(fitting, *sampled_targets(recordings))
    marks, joints = fitting.unpack(LEVEL2["solved"][1])
    return {"marks": {name: move.tolist() for name, move in zip(fitting.marks, marks) if not name.startswith(END)},
            "joints": {name: move.tolist() for name, move in zip(fitting.inside_names, joints)},
            "evaluations": None, "followed": list(fitting.groups)}


def moved_site_rows(columns, marks, free):
    """How many of level 3's outer rows level 1 moves (a non-zero row of `columns`): the site coordinates of the free
    marks, of the fixed marks, and the trusts and globals after them (level 2's mixed term's differencing calls)."""
    moved = np.abs(columns).max(axis=1) > 0
    on_free = np.zeros(3 * marks, dtype=bool)
    on_free[(3 * np.asarray(free, dtype=int)[:, None] + np.arange(3)).ravel()] = True
    sited = moved[:3 * marks]
    return {"moved site rows free": int((sited & on_free).sum()), "moved site rows fixed": int((sited & ~on_free).sum()),
            "moved tail rows": int(moved[3 * marks:].sum()), "entries": int(columns.shape[1])}


def sited_gaps(sited, rebuilt, unknowns, picks):
    """The largest gap, over `picks`' entries moved by STEPS[1] alone, between level 2's J^T r change off the Problem
    moved in place (`sited`) and off rebuilt Problems (`rebuilt`), over the rebuilt change's largest entry."""
    def change(problem_at, pick):
        """J^T r at `unknowns` with entry `pick` moved, less at the base point."""
        moved = np.zeros(len(entries))
        moved[pick] = STEPS[1]
        found = [np.asarray(jacobian(problem, unknowns).T @ problem.residuals(unknowns)).ravel()
                 for problem in map(problem_at, (moved, 0 * moved))]  # each read before the next move (one Problem)
        return found[0] - found[1]
    gaps = {}
    for pick in picks:
        again = change(rebuilt, pick)
        gaps[str(entries[pick])] = float(np.abs(change(sited, pick) - again).max() / max(np.abs(again).max(), 1e-30))
    return gaps


def group_turned_gradient(level3, sites, groups_of_rows, outer, moves):
    """Level 3's gradient at its optimum with every turn row of a group in `moves` ({group: body-side rad}) turned."""
    rows = {row: moves[group] for row, group in enumerate(groups_of_rows) if group in moves}
    return turned_offsets(sites, rows, lambda: level3.gradient(level3.inner, outer))


def table_mixed(turned_gradient, weights, dtable, step):
    """weights^T g_z,centre along the recalibrated TABLE (`dtable`, b4/table/dtable_vec's 'body' rad/m, times
    LINK_UNIT): per centre column that turns a calibration site, the level's gradient (`turned_gradient(moves)`, moves
    {group: body-side rad}) central-differenced by `step` units of the site turn; (rows, entries), zero elsewhere."""
    found = np.zeros((weights.shape[1], len(entries)))
    for column, (pool, kind, axis, _) in enumerate(entries):
        moved = dtable["columns"].get(f"{pool} {'xyz'[axis]}", {}) if kind == "centre" else {}
        moves = {group: tuning.LINK_UNIT * step * np.asarray(sides["body"]) for group, sides in moved.items()}
        if moves:
            ahead = turned_gradient(moves)
            behind = turned_gradient({group: -turn for group, turn in moves.items()})
            found[:, column] = weights.T @ ((ahead - behind) / (2 * step))
    return found


def timed(name, work):
    """`work()`'s result, its seconds kept under `name` and printed as one JSON line."""
    start = time.time()
    result = work()
    seconds[name] = seconds.get(name, 0.0) + time.time() - start
    print(json.dumps({"step": name, "seconds": round(time.time() - start, 2)}), flush=True)
    return result


def factored_solve(body, factor, right):
    """(H^-T `right` at `body`'s optimum, H's arrow) off `factor()` (its arrow blocks), the factor and the solve timed
    apart."""
    blocks, couplings, corner = timed(f"factor {body.name}", factor)
    return timed(f"solve {body.name}", lambda: schur_solve(blocks.transpose(0, 2, 1), couplings, corner, right)), (
        blocks, couplings, corner)


def differenced_arrow(body, outer, step):
    """`arrow_hessian` of `body`'s gradient at its optimum."""
    return lambda: arrow_hessian(body.gradient, body.inner, outer, body.frames, body.pose_size, step)


def level2_factor(problem, solved, kept, step):
    """`level2_arrow` of level 2's Problem at its solve, the inside joints' slots differenced."""
    return lambda: level2_arrow(problem, jacobian, solved, kept, np.arange(3 * len(problem.free), len(problem.slots)),
                                step)


class BodyLevel2:
    """Level 2 of the body at the base set, made once on its first case (`level2_at_base`, the sited check, its
    factor; level 3's site names, group ends, trusted outer and columns, which every later case's must equal)."""

    def __init__(self, names, ends, trusted, columns):
        self.names, self.ends, self.trusted, self.columns = names, ends, trusted, columns
        sited, rebuilt, level2, kept = timed("level 2 build", lambda: level2_at_base(
            laid(root / f"level2-{body_name}"), names, ends, trusted, columns))
        self.solved = level2.inner[level2.frames * level2.pose_size:]
        print(json.dumps({"sited vs rebuilt": timed("sited check", lambda: sited_gaps(
            sited, rebuilt, sited(np.zeros(len(entries))).start(), (0, len(entries) // 2, len(entries) - 1)))}),
            flush=True)
        self.size = len(level2.inner)
        base = sited(np.zeros(len(entries)))
        self.arrow = timed(f"factor {level2.name}", level2_factor(base, base.start(), kept, STEPS[0]))
        if "--against-differences" in sys.argv:
            wanted = timed("factor level 2 differenced", differenced_arrow(level2, np.zeros(len(entries)), STEPS[0]))
            print(json.dumps({"arrow gaps": [float(np.abs(got - want).max() / np.abs(want).max())
                                             for got, want in zip(self.arrow, wanted)]}), flush=True)
        self.sited, self.base = sited, base
        self.level2 = level2_body(sited, jacobian, base.start(), kept, np.zeros(len(entries)),
                                  sited=(columns, STEPS[1], self.arrow))

    def same(self, names, ends, trusted, columns):
        """Refuses a case whose level 3 sites, ends, trusted outer or columns are not the body's."""
        if names != self.names or ends != self.ends or not (np.array_equal(trusted, self.trusted)
                                                             and np.array_equal(columns, self.columns)):
            raise ValueError("a case's level 3 sites, ends, trusts or columns are not its body's first case's")

    def lowered(self, right):
        """H2^-T `right` off the body's factor."""
        blocks, couplings, corner = self.arrow
        return timed(f"solve {self.level2.name}",
                     lambda: schur_solve(blocks.transpose(0, 2, 1), couplings, corner, right))


def relaid_ends(outer, names, constants, free, moves):
    """`level3_body`'s `moved` (taped outer `outer` x level 2's `constants` moves): each group end's site offset (the
    last of the `names` sites, `TapedSites(trusted=True, ends=)`'s layout) over the inside joints' slots (after the
    `free` marks' 3 each), `moves` `_real.end_moves`'; the free marks move no end."""
    ends = moves.shape[0]
    if constants != 3 * free + moves.shape[2]:
        raise ValueError(f"{constants} level 2 moves against {free} free marks and {moves.shape[2]} inside slots")
    moved = np.zeros((outer, constants))
    for end in range(ends):
        row = 3 * (names - ends + end)
        moved[row:row + 3, 3 * free:] = moves[end]
    return moved


def case_block(case, found, body):
    """One case's block (rows x every entry) saved to <root>/<case>.npz, its level 3 laid in <root>/<case>/ from the
    body's constants `found`; `body` the body's `BodyLevel2`, made on the first case (returned)."""
    out, one = laid(root / case), {case: cases[case]}
    clip, fitting, targets, path = timed("case set-up", lambda: _real.set_up(
        str(out / "table.json"), str(out / "weights.json"), out, one, saved, found))
    _, segments, worlds, rig = _real.soma_of(str(out / "table.json"), str(out / "weights.json"), out, one, saved)
    if not kept_skins(rig, segments, worlds, np.arange(0, len(worlds), EVERY)).any():
        # no unfolded skin frame: the case has no rows (`tuning.whole`, `evaluation.case_score`), never NaN ones
        np.savez(root / f"{case}.npz", block=np.zeros((0, len(entries))), rows=np.zeros(0),
                 entries=np.array([json.dumps(list(map(str, entry))) for entry in entries]))
        print(json.dumps({"case": case, "shape": [0, len(entries)], "no unfolded frame": True}), flush=True)
        return body
    rows, _ = timed("case level 3", lambda: _real.solved_rows(clip, targets, {case: _seeds.first(seeds_root, case)}))
    model = timed("per-frame model", lambda: _real.per_frame_model(fitting, path, len(rows)))
    sites, trusted = timed("taped sites", lambda: _real.taped_sites(
        clip, model, rows, targets, fitting=fitting, constants=_real.level2_constants(fitting, model, len(rows))))
    scales, segments, _, _ = timed("soma", lambda: _real.soma_of(str(out / "table.json"), str(out / "weights.json"),
                                                                  out, one, saved))
    names = [clip.mjm.site(int(site)).name.removeprefix("mark:") for site in clip.place_sites]
    shifting = _real.end_shifts(path, scales, segments)
    if sorted(name for name, _ in shifting) != sorted(tuning.segment_ends(groups(),
                                                                        landmarks.SOMA_MIDDLES)):
        raise ValueError("the fitting's group ends are not level 1's segment ends")
    columns = picked_columns(names, list(range(len(entries))), entries, table, weights,
                             ends=_real.ends_of(path, scales, segments), shifting=shifting)
    measures = timed("measures set-up", lambda: measures_on(clip, sites, out, one, rows))
    pose = np.asarray(pose_of(_real.frame_couplings(clip, rows), rows), dtype=np.float64)
    inner = np.concatenate([pose, np.zeros(sites.constants.size)])
    turns = RootTurns(pose, len(_real.frame_couplings(clip, rows)[0]) // len(rows))
    pinned = Pinned(turns.reduced(), _real.bound_held(clip, _real.frame_couplings(clip, rows), rows))
    regions = timed("taping R_q and R_c", lambda: measures.region_rows(inner, trusted))
    values, by_pose = scaled_rows({name: (value, pose_row) for name, (value, pose_row, _) in regions.items()})
    by_poses = pinned.rows(turns.pulled_rows(turns.reduced(), by_pose))
    by_constants = scaled_rows({name: (value, row) for name, (value, _, row) in regions.items()})[1]
    if body is None:
        body = BodyLevel2(names, sites.ends or 0, trusted, columns)
    body.same(names, sites.ends or 0, trusted, columns)
    level3 = level3_body("level3", sites, turns, pinned, lambda theta: trusted + columns @ theta, len(entries),
                         len(rows), columns=columns, step=PRODUCTS,
                         moved=relaid_ends(len(trusted), len(names), sites.constants.size,
                                           len(_real.level2_free(fitting)), _real.end_moves(path, scales, segments,
                                                                                             fitting.inside)))
    joined = np.concatenate([np.zeros(len(entries)), np.zeros(body.solved.size)])
    norm = gradient_norm(level3.gradient, level3.inner, joined)
    print(json.dumps({"case": case, "level 3 stationarity": norm}), flush=True)
    if norm > TOLERANCE:  # off its optimum H, g_theta and every column are another function's derivative (#78);
        # with connects held, the gradient they leave free and their gaps (`_bodies.level3_body`)
        raise Unconverged(f"{case}: level 3's gradient {norm:.3g} at its solve over {TOLERANCE:.3g}")
    lifted, _ = factored_solve(level3, differenced_arrow(level3, joined, STEPS[0]), level3.held.rows(by_poses).T)
    direct = np.zeros((len(values), len(entries)))  # R_theta: the skins and turns read no entry of level 1 (no centre
    # moves them; an end's shift moves only its fit marker, and the table it is judged on is read from the centres)
    both = np.hstack([direct, by_constants]) - timed(
        "taping level 3 products", lambda: transposed_mixed(level3, lifted, joined, STEPS[1]))
    dtable = next((json.loads(pathlib.Path(given[9:]).read_text()) for given in sys.argv if given.startswith("--dtable=")),
                  None)
    saved_to = root / f"{case}.npz"
    if dtable is not None:
        groups_of_rows = [clip.mjm.site(int(site)).name.removeprefix("fit:") for site in clip.frame_sites] * len(rows)
        tabled = timed("level 3 table mixed", lambda: table_mixed(
            lambda moves: group_turned_gradient(level3, sites, groups_of_rows, joined, moves), lifted, dtable, 0.1))
        np.save(saved_to.with_suffix(".table.npy"), tabled)
        both[:, :len(entries)] -= tabled
    right = np.zeros((body.size, len(both)))
    right[body.level2.frames * body.level2.pose_size:] = both[:, len(entries):].T
    lowered = body.lowered(right)
    block = both[:, :len(entries)] - timed("taping level 2 mixed", lambda: transposed_mixed(
        body.level2, lowered, np.zeros(len(entries)), STEPS[1]))
    if dtable is not None:
        tabled2 = timed("level 2 table mixed", lambda: table_mixed(lambda moves: turned_frame_sites(
            body.base.fitting, moves, lambda: body.level2.gradient(body.level2.inner, np.zeros(len(entries)))),
            lowered, dtable, 0.1))
        np.save(saved_to.with_suffix(".table2.npy"), tabled2)
        block -= tabled2
    np.savez(saved_to, block=block, rows=values, direct=direct, level3=both[:, :len(entries)],
             entries=np.array([json.dumps(list(map(str, entry))) for entry in entries]))
    print(json.dumps({"case": case, "shape": list(block.shape), "largest": float(np.abs(block).max()),
                      "finite": bool(np.isfinite(block).all()), "seconds": seconds, "total": time.time() - began}),
          flush=True)
    return body


body_name = body_of(next(iter(cases)))
if any(body_of(case) != body_name for case in cases):
    raise ValueError(f"{sorted(cases)}: not one body's cases")
body_out = laid(root / f"body-{body_name}")
found = timed("body constants", lambda: body_level2(body_out))
body = None
for case in cases:
    body = case_block(case, found, body)
    gc.collect()  # the case's per-frame model, tape and measures go before the next case's
