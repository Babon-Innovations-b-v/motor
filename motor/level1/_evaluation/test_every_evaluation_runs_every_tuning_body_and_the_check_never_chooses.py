"""level1._evaluation: an evaluation runs levels 2 and 3 on every tuning body, side by side and no more than `most` at
once, every clip of a body in one process, each card process only while it holds its own card share; a Jacobian's
sets run one card process a body, chunk after chunk, each set keeping its own measures, a set a body did not stop on
None for a Jacobian and an error for an evaluation; the solver reads the measures unrounded, m.json is the rounded copy
people read; the held-out rule is within 10 %; a clip's targets are made once per landmark set and level 1's level 3
holds no skin rows. Toy workers and stubs, in about 15 seconds.

Breaks (each applied once, seen red, reverted), in SCORE's `evaluation` before the move (#23):
- run_all's `len(running) < most` made `<= most`: more bodies at once than allowed.
- (2026-11-01) read_marks' `if unconverged: return None` made to fall through: a Jacobian set one body's level 3
  did not stop on raises (l1e's s00014 killed level 1); its `raise` for an evaluation dropped: an evaluation reads a
  body missing as nothing wrong.
- by_body's `.setdefault(body_of(case), {})[case]` keyed by case: a body's clips split over processes.
- body_of's TWO_WORD_MOTIONS made `()`: mean_sit_stand reads as body mean_sit, its clips split from mean's and off
  the split.
- accepted's `1 + HELD_OUT_SHARE` made `1`: a check 5 % worse fails.
- (2026-11-01) case_score given back its joints and turns terms: the score is no longer the bones outside alone.
- (2026-11-01) side_score's `if score is not None` filter dropped: a clip with no unfolded skin frame (every frame
  folded, l1h's tuning score nan) fails the sum; case_score's `None if share is None` dropped: None / 10 raises;
  side_score's `if not scores: raise` dropped: a side with no scored clip divides by zero.
- measured's rest.json write dropped: the worker never sees the group ends' centres (2026-10-29).
- measured reading `m.json` for `SOLVED`: the solver is handed the rounded copy (2026-10-29).
- rounded's list branch dropped: a summary's floats reach m.json unrounded (2026-10-29).
- measured_many's folders zipped reversed: a set is handed another set's measures (2026-10-29).
- measured_many's every chunk written from the first sets: a later chunk's sets get the first chunk's measures
  (2026-10-30).
- measured_many launching one process a chunk again: each body's start-up is repeated every chunk (2026-10-30).
- measured_many launching every body in one process again (by_body dropped), or its second `run_all` over `again`
  dropped: one process holds every body at ~1.3 cores, or a body the card refused once fails the step (2026-10-31).
- sets_command's SAME_SEEDS dropped: the nudged sets start from the base set's angles, not the seeds root's.
- _card_batch.targets_key's landmark rows dropped: a set that moves a landmark's face weights reuses the targets
  of the set before it (2026-10-30).
- (2026-11-01) batched_angles' `if evaluation.SKIN_ROWS` dropped, or fitted_case not passing `evaluation.SKIN_ROWS`
  to fit.targets: level 1's level 3 holds the skin rows, whose jumps between minima its gradient cannot follow (and
  poses SOMA's skin and its fold test for nothing, 2026-11-03); the stage's clip_angles passing `None` for its skins:
  the stage's people lose their skin rows; the stage's fitted_person not handing its clip's targets to level 2 and
  level 3: the stage poses SOMA's skin on every frame twice (#70, about 11 s a clip).
- (2026-11-03) _case.recorded's `if found not in RECORDED` dropped: every clip of a body makes level 2's targets of
  all its recordings again (88 % of a seed build); fitted_case not handing `written` its clip's points: written
  makes the clip's targets a second time.
- (2026-12-03, #16) model_body's `len(named) != 1` made `len(named) > 2`: a run whose cases name two bodies starts,
  tuning one body's tables on the other's cases (model_body and its case gone at #29: one body; a job naming another
  is refused by `myo.named`, checked in myo's test).
- (2026-11-01) run_all's `refused` made `False` (a body started without its card share), or its give_back on a
  process's end dropped (the share held past it), or `shares.waited +=` dropped (a card wait counted as level 1's
  time); measured_many not passing `shares` to run_all: its toy shares' takes never asked.
Breaks (each applied once, seen red, reverted), in MOTOR, 2026-12-03:
- run_all's `len(running) < most` made `<= most`: an_evaluation_runs_every_tuning_body red.
- Unkept.found's gone-folder test dropped: a_set_a_body_did_not_converge_on red (the second call reads the first
  call's mark).
Breaks (each applied once, seen red, reverted), 2026-12-09:
- blocked's or measured_many's `started` using `here` whatever `start` is given: a caller's runner elsewhere is never
  asked, the body's process runs on this machine (a_given_start red).
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import pytest

from motor import run
from motor.fit._skin import PosedSkins
from motor.landmarks import LANDMARKS, solver_marks
from motor.level1 import _evaluation as evaluation
from motor.level1._evaluation import _card_batch, _case

JOBS = {f"{body}_{clip}": f"/jobs/{body}/{clip}.json" for body in ("tall", "short", "slim", "heavy")
         for clip in ("kimodo", "rigwalk")}
SPLIT = {"tuning": ["tall", "short", "slim"], "check": ["heavy"]}
TOY = """import json, pathlib, sys, time
time.sleep(1.0)
out = pathlib.Path(sys.argv[3])
for given in sys.argv[4:]:
    case = given.split("=")[0]
    (out / case).mkdir()
    found = {"per joint mm": {"knee_l": [10, 0]}, "per group deg": {"LeftLeg": [5, 0]}, "bones outside all %": 10,
            "per group rms deg": {"LeftLeg": 5.0}, "turns deg": [5.0, 6.0, 7.0],
            "bones outside skin %": {"thigh": 10}, "joints mm": [1.0000004, 2.0, 3.0], "args": sys.argv[1:]}
    (out / case / "measures.json").write_text(json.dumps(found))
    (out / case / "m.json").write_text(json.dumps({**found, "joints mm": [1.0, 2.0, 3.0]}))
"""


def worker_arguments(command):
    """A capped worker command's own arguments, after `-m <module>`."""
    return command[command.index("-m") + 2:]


def toy_launch(folder, seen, peaks):
    worker = folder / "toy.py"
    worker.write_text(TOY)
    live = []

    def launch(body, cases):
        live[:] = [process for process in live if process.poll() is None]
        arguments = worker_arguments(evaluation.command(sys.executable, evaluation.WORKER, cases, seen["out"]))
        process = subprocess.Popen([sys.executable, str(worker), *arguments])
        live.append(process)
        peaks.append(len(live))
        seen.setdefault("bodies", []).append((body, sorted(cases)))
        return process
    return launch


class FreeShares:
    """A toy `shares` whose card always has room."""
    def __init__(self):
        self.waited, self.taken, self.given = 0.0, [], []

    def take(self, body):
        self.taken.append(body)
        return body

    def give_back(self, handle):
        self.given.append(handle)


class HeldShares:
    """A toy `shares` whose card another job holds until `freed`: every take refused till then, then each body its
    own share; `held` what is held now."""
    def __init__(self):
        self.waited, self.other, self.held, self.given = 0.0, True, set(), []

    def freed(self):
        self.other = False

    def take(self, body):
        if self.other:
           return None
        self.held.add(body)
        return body

    def give_back(self, handle):
        self.held.discard(handle)
        self.given.append(handle)


def an_evaluation_runs_every_tuning_body_once_two_at_most_at_once():
    with tempfile.TemporaryDirectory() as folder:
        out, seen, peaks = pathlib.Path(folder) / "e1", {}, []
        seen["out"] = out
        tuning_cases = evaluation.picked(JOBS, SPLIT, "tuning")
        rest = {"centres": {"knee_l": [0.001, 0.0, 0.0]}, "rig": "/rigs/template.npz"}
        found = evaluation.measured({"row": {}}, {"marker goal": 1.0}, rest, tuning_cases, out, sys.executable,
                                   most=2, free_gb=0, launch=toy_launch(pathlib.Path(folder), seen, peaks))
        assert sorted(found) == sorted(tuning_cases)
        assert sorted(body for body, _ in seen["bodies"]) == ["short", "slim", "tall"]
        assert all(cases == [f"{body}_kimodo", f"{body}_rigwalk"] for body, cases in seen["bodies"])
        assert max(peaks) <= 2
        assert json.loads((out / "weights.json").read_text()) == {"marker goal": 1.0}
        assert json.loads((out / "rest.json").read_text()) == rest
        assert evaluation.side_score(found) == 10 / 10  # the bones outside alone (2026-11-01): turns, joints reported
        assert evaluation.reported(found) == {"turns median deg": 5.0, "turns worst group": "LeftLeg 5.00",
                                             "joints median mm": 1.0, "clips with no unfolded frame": []}
        assert all(value["joints mm"][0] == 1.0000004 for value in found.values())  # the solver's, unrounded

    # a clip with no unfolded skin frame is left out of the score and counted
    def clip(share):
        return {"bones outside all %": share, "per group rms deg": {"LeftLeg": 5.0}, "turns deg": [5.0],
               "joints mm": [1.0]}
    found = {"heavy_sidestep": clip(None), "heavy_kimodo": clip(20.0), "slim_kimodo": clip(10.0)}
    assert evaluation.case_score(found["heavy_sidestep"]) is None
    assert evaluation.side_score(found) == 1.5  # the two scored clips' mean, never NaN, never a 0 for the third
    assert evaluation.reported(found)["clips with no unfolded frame"] == ["heavy_sidestep"]
    with pytest.raises(ValueError):
        evaluation.side_score({"heavy_sidestep": clip(None)})

    # a card process runs only while it holds its own card share, and its wait is not level 1's time
    shares, held_at_launch = HeldShares(), []
    freed = threading.Timer(3.0, shares.freed)
    freed.start()

    def launch(body, cases):
        held_at_launch.append((body, sorted(shares.held)))
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    began = time.time()
    with tempfile.TemporaryDirectory() as folder:
        codes = evaluation.run_all({"tall": {}, "slim": {}}, pathlib.Path(folder), sys.executable, most=1, free_gb=0,
                                  launch=launch, shares=shares)
    freed.join()
    assert codes == {"tall": 0, "slim": 0}
    assert time.time() - began >= 3.0  # neither started before the card was free
    assert held_at_launch == [("tall", ["tall"]), ("slim", ["slim"])], held_at_launch  # tall's given back at its end
    assert shares.held == set() and shares.given == ["tall", "slim"]  # each share given back at its process's end
    assert 2.0 <= shares.waited <= time.time() - began, shares.waited  # the wait counted, the run itself not


def toy_sets_launch(calls, root, fail_once=()):
    """A toy `measured_many` launch: writes every set's measures (its table) for the body's cases, as the card
    process would; a body in `fail_once` fails its first try."""
    def launch(body, cases):
        command = evaluation.sets_command(sys.executable, "/seeds", root, cases)
        calls.append((body, command))
        if body in fail_once and [called for called, _ in calls].count(body) == 1:
           return subprocess.Popen(["false"])  # the card refused its context once
        for folder in sorted(root.glob("p*/s*")):
           for case in cases:
               (folder / case).mkdir(exist_ok=True)
               (folder / case / "measures.json").write_text((folder / "table.json").read_text())
        return subprocess.Popen(["true"])
    return launch


def every_set_of_a_jacobian_runs_in_one_card_process_a_body_and_gets_its_own_measures():
    with tempfile.TemporaryDirectory() as folder:
        root, calls, cases = pathlib.Path(folder) / "jacobian", [], evaluation.picked(JOBS, SPLIT, "tuning")
        sets = [({"set": index}, {"marker goal": 1.0}, {"centres": {}}) for index in range(3)]
        shares = FreeShares()
        found = evaluation.measured_many(sets, cases, root, sys.executable, "/seeds",
                                        launch=toy_sets_launch(calls, root, fail_once=("short",)), free_gb=0,
                                        shares=shares)
        assert sorted(shares.taken) == sorted(shares.given) == ["short", "short", "slim", "tall"]  # one a process
        assert sorted(body for body, _ in calls) == ["short", "short", "slim", "tall"]  # a failed body once more
        assert all(evaluation.SAME_SEEDS in command and "/seeds" in command for _, command in calls)
        assert all(sorted(given.split("=")[0] for given in command[-2:]) == [f"{body}_kimodo", f"{body}_rigwalk"]
                  for body, command in calls)
        assert [found_set["slim_kimodo"] for found_set in found] == [{"set": index} for index in range(3)]


def a_jacobian_over_the_chunk_runs_its_chunks_in_one_process_a_body_each_set_keeping_its_own_measures():
    with tempfile.TemporaryDirectory() as folder:
        root, calls = pathlib.Path(folder) / "jacobian", []
        cases = evaluation.picked(JOBS, {"tuning": ["tall"]}, "tuning")
        sets = [({"set": index}, {"marker goal": 1.0}, {"centres": {}}) for index in range(5)]
        found = evaluation.measured_many(sets, cases, root, sys.executable, "/seeds",
                                        launch=toy_sets_launch(calls, root), chunk=2, free_gb=0,
                                        shares=FreeShares())
        assert len(calls) == 1
        assert sorted(path.parent.name for path in root.glob("p*/s*")) == ["p000", "p000", "p001", "p001", "p002"]
        assert [found_set["tall_kimodo"] for found_set in found] == [{"set": index} for index in range(5)]


def a_set_a_body_did_not_converge_on_is_none_for_a_jacobian_and_fails_an_evaluation():
    def launch(body, given):
        for case in given:
           folder = next(root.glob("p*/s*"))
           if body == "heavy":
               (folder / evaluation.UNCONVERGED.format(body="heavy")).write_text(
                   "heavy: 1 rows did not stop in 300 steps")
           else:
               (folder / case).mkdir(exist_ok=True)
               (folder / case / evaluation.SOLVED).write_text(json.dumps({"joints mm": [1, 2, 3]}))
        return subprocess.Popen(["true"])
    cases = {"tall_kimodo": "/t.json", "heavy_kimodo": "/h.json"}
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder) / "s00014"
        sets = [({"set": 14}, {}, {"centres": {}})]
        store = evaluation.Unkept()
        found = evaluation.measured_many(sets, cases, root, sys.executable, "/seeds", launch=launch, free_gb=0,
                                        unconverged=True, shares=FreeShares(), store=store)
        assert found == [None]
        with pytest.raises(RuntimeError, match="did not stop"):  # an evaluation never reads it as nothing wrong
           evaluation.measured_many(sets, cases, root, sys.executable, "/seeds", launch=launch, free_gb=0,
                                    shares=FreeShares(), store=store)
        shutil.rmtree(root / "p000" / "s00000" / "tall_kimodo")
        tall = evaluation.picked(cases, {"tuning": ["tall"]}, "tuning")
        made = evaluation.measured_many(sets, tall, root, sys.executable, "/seeds", launch=launch, free_gb=0,
                                       shares=FreeShares(), store=store)
        assert made == [{"tall_kimodo": {"joints mm": [1, 2, 3]}}]  # a kept piece whose folder went is made again


def a_given_start_starts_every_bodys_block_and_set_process_in_place_of_this_machine():
    started = []

    def start(command, log):  # a caller's runner elsewhere: here it writes each case's block and measures itself
        arguments = worker_arguments(command)
        for given in arguments:
            if "=" not in given:
                continue
            case = given.split("=")[0]
            if command[command.index("-m") + 1].endswith("_check_columns"):
                np.savez(pathlib.Path(arguments[2]) / f"{case}.npz", block=np.zeros((1, 1)))
            else:
                folder = next(pathlib.Path(arguments[1]).glob("p*/s*")) / case
                folder.mkdir(exist_ok=True)
                (folder / evaluation.SOLVED).write_text(json.dumps({"joints mm": [1, 2, 3]}))
        started.append((command[command.index("-m") + 1], pathlib.Path(log).name))
        return subprocess.Popen(["true"])
    cases = {"tall_kimodo": "/t.json", "tall_rigwalk": "/r.json", "short_kimodo": "/s.json"}
    with tempfile.TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        blocks = evaluation.blocked({"set": 1}, {}, {"centres": {}}, cases, root / "exact", sys.executable, "/seeds",
                                    free_gb=0, start=start)
        found = evaluation.measured_many([({"set": 1}, {}, {"centres": {}})], cases, root / "sets", sys.executable,
                                         "/seeds", free_gb=0, start=start)
    assert sorted(blocks) == sorted(cases) and found[0]["short_kimodo"] == {"joints mm": [1, 2, 3]}
    assert sorted(started) == [("motor.level1._adjoint._check_columns", "short.log"),
                               ("motor.level1._adjoint._check_columns", "tall.log"),
                               ("motor.level1._evaluation._card_sets", "sets-short.log"),
                               ("motor.level1._evaluation._card_sets", "sets-tall.log")], started


def the_copy_people_read_is_rounded_and_the_solvers_is_not():
    measures = {"joints mm": [1.234567, 2.0, 3.98765], "per joint mm": {"knee_l": [10.4444, 0.0]},
               "bones outside all %": 4.5771234, "fit seconds": 12, "recordings": ["/a.npz"]}
    assert evaluation.rounded(measures) == {"joints mm": [1.23, 2.0, 3.99], "per joint mm": {"knee_l": [10.44, 0.0]},
                                           "bones outside all %": 4.58, "fit seconds": 12, "recordings": ["/a.npz"]}
    assert measures["joints mm"][0] == 1.234567


def the_held_out_bodies_pass_within_ten_percent():
    assert evaluation.accepted(1.05, 1.0)
    assert not evaluation.accepted(1.11, 1.0)
    assert evaluation.body_of("short_heavy_kimodo") == "short_heavy"
    assert evaluation.body_of("short_heavy_sit_stand") == "short_heavy"
    assert evaluation.body_of("mean_arms_raise") == "mean"


def a_clips_targets_are_made_once_per_landmark_set_and_never_written_in_place():
    calls, kept = [], _card_batch.fit.targets
    _card_batch.fit.targets = lambda *given: calls.append(given) or (np.zeros((2, 1, 3, 3)), np.zeros((2, 4, 3)),
                                                                    PosedSkins(np.zeros((2, 3, 3)), [[0, 1, 2]]))
    rig = {"names": np.array(["root"]), "bind": np.eye(4)[None]}
    clips = {"tall_kimodo": (None, {"segments": ["pelvis"]}, rig, np.zeros((2, 1, 4, 4)))}
    name, row = solver_marks()[0], LANDMARKS[solver_marks()[0]]
    try:
        _card_batch.TARGETS.clear()
        first = _card_batch.clip_targets(clips)
        again = _card_batch.clip_targets(clips)
        LANDMARKS[name] = (row[0], tuple(np.asarray(row[1]) + 1e-3), *row[2:])
        moved = _card_batch.clip_targets(clips)
    finally:
        LANDMARKS[name], _card_batch.fit.targets = row, kept
        _card_batch.TARGETS.clear()
    assert len(calls) == 2 and again["tall_kimodo"] is first["tall_kimodo"]
    assert moved["tall_kimodo"] is not first["tall_kimodo"]
    assert not first["tall_kimodo"][1].flags.writeable and not first["tall_kimodo"][2].verts.flags.writeable

    # level 1's evaluation solves level 3 without the skin rows (`evaluation.SKIN_ROWS`) and poses no skin for them;
    # its level 2 targets are made once a recording, not once a clip; the stage holds the skin rows and makes its
    # clip's targets once
    skins = PosedSkins(np.zeros((2, 3, 3)), [[0, 1, 2]])
    targets = (np.zeros((2, 1, 3, 3)), np.zeros((2, 4, 3)), skins)
    seen, posed, levels_2, given = [], [], [], []

    class Clip:
        def angles(self, turns, points, seeds, given=None):
           seen.append(given)
           return np.zeros((len(seeds), 2)), None

    class Fitting:
        model = None

    _card_batch.batched_angles(Clip(), ["a"], {"a": np.zeros((2, 2))}, {"a": targets})
    with tempfile.TemporaryDirectory() as named:
        folder = pathlib.Path(named)
        recordings = [str(folder / f"{clip}.npz") for clip in ("a", "b")]
        for found in recordings:
           np.savez(found, world=np.zeros((2, 1, 4, 4)))
        kept = (run.fit.targets, run.fit.angles, run.person_set_up, run.Size, _case.case_of, _case.written)
        try:
           _case.RECORDED.clear()
           run.fit.targets = lambda *args, skins=True: posed.append(skins) or (
               targets if skins else (*targets[:2], None))
           run.fit.angles = lambda fitting, turns, points, given=None: seen.append(given)
           run.clip_angles(None, None, ["pelvis"], None)
           run.Size = lambda rig: None
           run.person_set_up = lambda *args: levels_2.append(args[6]) or (None, None, Fitting())
           _case.case_of = lambda *args: ({}, {"name": "a", "segments": ["pelvis"], "recordings": recordings}, None,
                                          None)
           _case.written = lambda *args: given.append(args[6])
           for _ in range(2):  # two clips of one body
               _case.fitted_case(pathlib.Path("job.json"), folder / "out", recordings)
        finally:
           run.fit.targets, run.fit.angles, run.person_set_up, run.Size, _case.case_of, _case.written = kept
           _case.RECORDED.clear()
    assert evaluation.SKIN_ROWS is False
    assert seen[0] is None and seen[1] is skins and seen[2] is None and seen[3] is None, seen
    assert posed == [True, False, False, False, False], posed  # the stage's clip; clip, two recordings; clip
    assert len(levels_2) == 2 and levels_2[0] is not levels_2[1] and len(levels_2[1]) == 2
    assert all(mine is theirs for mine, theirs in zip(*levels_2)), "level 2's targets made again for a later clip"
    assert all(points is targets[1] for points in given), "a clip's targets made again for its measures"

    # the stage's person: its clip's targets made once, level 2's one recording and level 3's skin rows alike
    made, set_up = [], []
    kept = (run.fit.targets, run.fit.angles, run.person_set_up, run.Size, run.followed_record)
    try:
        run.fit.targets = lambda *args, skins=True: made.append(skins) or targets
        run.fit.angles = lambda fitting, turns, points, given=None: given
        run.Size = lambda rig: None
        run.person_set_up = lambda *args: set_up.append(args[6]) or ({}, None, Fitting())
        run.followed_record = lambda record, *args: record
        _, _, _, angles, _ = run.fitted_person({}, {"segments": ["pelvis"]}, None, None, None)
    finally:
        run.fit.targets, run.fit.angles, run.person_set_up, run.Size, run.followed_record = kept
    assert made == [True] and set_up[0][0] is targets and angles is skins, (made, set_up)


CASES = (an_evaluation_runs_every_tuning_body_once_two_at_most_at_once,
         every_set_of_a_jacobian_runs_in_one_card_process_a_body_and_gets_its_own_measures,
         a_jacobian_over_the_chunk_runs_its_chunks_in_one_process_a_body_each_set_keeping_its_own_measures,
         a_set_a_body_did_not_converge_on_is_none_for_a_jacobian_and_fails_an_evaluation,
         a_given_start_starts_every_bodys_block_and_set_process_in_place_of_this_machine,
         the_copy_people_read_is_rounded_and_the_solvers_is_not, the_held_out_bodies_pass_within_ten_percent,
         a_clips_targets_are_made_once_per_landmark_set_and_never_written_in_place)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_every_evaluation_runs_every_tuning_body_and_the_check_never_chooses(case):
    case()
