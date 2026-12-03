"""python -m motor.level1._evaluation._case <table.json> <weights.json> <out root> <case>=<job.json> ...: one SOMA body's levels 2 and 3 for level 1's
runner: the landmark set replaced in place by the table's rows and the global weights by the weights file's, each
group end's centre moved by <out root>/rest.json's offsets and each segment end's marker by its shifts (the fit's targets, the sizing's lengths and the measure's
joints all read it) and the calibration table read again at rest from them (on SOMA's template rig), the
person constants solved once from every clip of the body together (held for its later clips), then each clip's pose
per frame, then per clip the honest measures (_measure.measures) and per landmark its leftover and its fitted move
off its link. Writes <out root>/<case>/measures.json (unrounded, the solver's), m.json (its rounded copy, people's) and angles.npz
(mink's angles per frame, the card's seeds).
Newton's Python (mujoco); run by the runner, one process per body."""
import json
import pathlib
import sys
import time

import mujoco
import numpy as np

from motor import calibration, fit, myo
from motor import following as _measure
from motor import run
from motor.calibration import _measure as rest_measure
from motor.fit import _frames
from motor.landmarks import CENTRES, LANDMARKS, marker
from motor.level1 import _evaluation as evaluation

FIELDS = ("face", "barycentric", "segment", "body", "bone point", "link", "trust", "solver")


def load_table(path):
    """Replace the landmark set in place (every module reads the same dict) by the table file's rows."""
    rows = json.loads(pathlib.Path(path).read_text())
    LANDMARKS.clear()
    LANDMARKS.update({name: tuple(tuple(row[key]) if isinstance(row[key], list) else row[key] for key in FIELDS)
                      for name, row in rows.items()})


def load_centres(offsets):
    """Move each group end's centre in place by its offset ({centre: [3]} m, its body's frame, source model): the
    landmark table's (`CENTRES`, every reader's) and the measure's frozen copy alike."""
    for table in (CENTRES, _measure.CENTRES):
        for name, offset in offsets.items():
            body, local = table[name]
            table[name] = (body, tuple(float(value) for value in np.asarray(local, dtype=float) + offset))


def load_shifts(shifts):
    """Lay each segment end's shift ({end: [3]} m, the person's frame, level 1's `level1.shifts`) into
    `calibration.END_SHIFTS` in place, the table `fit.end_marker` and every reader moves the end markers by: a marker
    shifted on its holder body, never the joint centre moved (owner, 2026-11-03)."""
    calibration.END_SHIFTS.update({end: tuple(float(value) for value in shift) for end, shift in shifts.items()})


def recalibrated(folder, rig, body=myo.RESEARCH):
    """The calibration table read again at rest from the current centres (`body`'s default pose in `folder` against
    SOMA's template `rig`), in place: a rest-pose table, never fitted to motion; the rows read in the skin
    (`calibration.INSIDE_GROUPS`) kept."""
    calibration.TABLE.update(calibration.remeasured(rest_measure.measured(folder, rig, body)))


def leftovers(model, angles, scales, points):
    """Per solver landmark: median and p95 over frames of |target - marker| (mm) and its move off its link (mm)."""
    data = mujoco.MjData(model)
    order = fit.solver_marks()
    sites = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"mark:{name}") for name in order}
    sites = {name: site for name, site in sites.items() if site >= 0}
    gaps = {name: [] for name in sites}
    locals_ = {name: [] for name in sites}
    for frame, qpos in enumerate(angles):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        for name, site in sites.items():
            gap = points[frame, order.index(name)] - data.site_xpos[site]
            gaps[name].append(1000 * float(np.linalg.norm(gap)))
            turn = data.xmat[model.site_bodyid[site]].reshape(3, 3)
            locals_[name].append(1000 * turn.T @ gap)
    moves = {name: 1000 * float(np.linalg.norm(model.site_pos[site] - marker(name, scales[LANDMARKS[name][3]])))
             for name, site in sites.items()}
    return {name: {"median mm": round(float(np.median(gap)), 2), "p95 mm": round(float(np.percentile(gap, 95)), 2),
                   "move mm": round(moves[name], 2),
                   "mean body mm": [round(float(value), 3) for value in np.mean(locals_[name], axis=0)],
                   "body move mm": [round(1000 * float(value), 3) for value in
                                    model.site_pos[sites[name]] - marker(name, scales[LANDMARKS[name][3]])],
                   "mad mm": round(float(np.median(np.linalg.norm(np.asarray(locals_[name])
                                                                    - np.median(locals_[name], axis=0), axis=1))), 3)}
            for name, gap in gaps.items()}


def held_constants():
    """fit.constants solved on the body's first case, then given back unchanged (level 2 once per body)."""
    solve, kept = fit.constants, []

    def once(fitting, recordings):
        if not kept:
            kept.append(solve(fitting, recordings))
        return kept[0]
    fit.constants = once


def case_of(job_path, recordings):
    """One clip's job, its person (given the body's `recordings`), the person's rig with its SOMA mesh and skin weights,
    and the clip's segment frames."""
    job = json.loads(job_path.read_text())
    person = job["people"][0]
    person["recordings"] = recordings
    targets = np.load(person["targets"])
    rig = {**person["rig"], "points": targets["points"], "faces": targets["faces"], "weights": targets["weights"]}
    return job, person, rig, targets["world"]


def written(out, person, rig, worlds, fitted, measures, points=None):
    """One clip's fitted result (`fitted`: its record, scales, model, angles and fit seconds) with its follow measures
    (`measures`: the CPU's, or the card's same keys) and landmark leftovers into out/measures.json (unrounded, the
    solver's), out/m.json (rounded, the copy people read) and its angles into out/angles.npz. `points`: the clip's
    `fit.targets` points when its caller made them already."""
    record, scales, model, angles, seconds = fitted
    np.savez(out / evaluation.SEEDS, qpos=angles)
    found = measures(model, angles, rig, person["segments"], worlds, scales)
    if points is None:
        _, points, _ = fit.targets(rig, person["segments"], worlds, fit.followed(person["segments"]))
    found["landmarks"] = leftovers(model, angles, scales, points)
    found["fit seconds"] = round(seconds, 1)
    found["recordings"] = person["recordings"]
    found["constants"] = record["fit"]["constants"]
    (out / evaluation.SOLVED).write_text(json.dumps(found, indent=1))
    (out / "m.json").write_text(json.dumps(evaluation.rounded(found), indent=1))
    print("done", out, found["joints mm"], found["turns deg"], found["bones outside all %"], seconds, flush=True)


RECORDED = {}  # {recording's path: its `fit.targets`, no posed skin}: level 2's targets, made once per process


def recorded(person, rig):
    """Level 2's targets of the body's recordings in order (`fit.targets` with no posed skin: level 2 reads none),
    each made once (`RECORDED`), never again for the body's later clips (2026-11-03: every clip made all 15 anew, 88 %
    of a seed build; level 2 is held after the first clip, `held_constants`, so only the first's are read)."""
    segments = person["segments"]
    for found in person["recordings"]:
        if found not in RECORDED:
            RECORDED[found] = fit.targets(rig, segments, np.load(found)["world"], fit.followed(segments), skins=False)
    return [RECORDED[found] for found in person["recordings"]]


def fitted_case(job_path, out, recordings, measures=_measure.measures):
    """One clip of the body: levels 2 (held) and 3 (skin rows as `evaluation.SKIN_ROWS`, the skin posed only for
    them), then `written` with `measures` and the clip's targets made once; `fit.following` not run (nothing an
    evaluation writes reads it)."""
    out.mkdir(parents=True, exist_ok=True)
    job, person, rig, worlds = case_of(job_path, recordings)
    began = time.time()
    segments = person["segments"]
    turns, points, skins = fit.targets(rig, segments, worlds, fit.followed(segments), skins=evaluation.SKIN_ROWS)
    record, scales, fitting = run.person_set_up(job, person, rig, worlds, out / f"{person['name']}.xml",
                                                     run.Size(rig), recorded(person, rig))
    angles = fit.angles(fitting, turns, points, skins)
    written(out, person, rig, worlds, (record, scales, fitting.model, angles, time.time() - began), measures, points)


def load_weights(path):
    """Level 1's global weights ({"marker goal", "end weight"}) set where levels 2 and 3 read them at call time."""
    weights = json.loads(pathlib.Path(path).read_text())
    _frames.MARKER_GOAL = float(weights["marker goal"])
    fit.END_WEIGHT = float(weights["end weight"])


def prepared(table, weights, root, cases):
    """The evaluation's point laid in place (the table's rows, the weights, root/rest.json's centres, the calibration
    read again, level 2 held once per body), on the cases' body's tables (`myo.laid`, the job's "body"); gives back the
    body's recordings (every case's targets)."""
    job = json.loads(pathlib.Path(next(iter(cases.values()))).read_text())
    myo.laid(job.get("body", myo.RESEARCH))
    load_table(table)
    load_weights(weights)
    rest = json.loads((root / "rest.json").read_text())
    load_centres(rest["centres"])
    load_shifts(rest.get("shifts", {}))
    recalibrated(job["model"], rest["rig"], job.get("body", myo.RESEARCH))
    held_constants()
    return [json.loads(pathlib.Path(job).read_text())["people"][0]["targets"] for job in cases.values()]


def main():
    table, weights, root = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
    cases = dict(given.split("=", 1) for given in sys.argv[4:])
    recordings = prepared(table, weights, root, cases)
    for case, job in cases.items():
        fitted_case(pathlib.Path(job), root / case, recordings)


if __name__ == "__main__":
    main()
