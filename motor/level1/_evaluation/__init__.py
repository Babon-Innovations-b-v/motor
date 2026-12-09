"""Level 1's runner (#70): each evaluation runs levels 2 and 3 on every body of a side (the tuning bodies, or the
held-out check bodies) side by side, one process per SOMA body (`_case`, at most MOST at once, each under systemd-run
MemoryMax=6G with two threads, a new one started only while FREE_GB of memory is available), and reads back each
clip's honest measures (`motor.following`: joint error, rotation error on the frozen calibration copy `fit._frozen`,
bones outside SOMA's skin by region), unrounded (`SOLVED`, the solver's; `rounded` makes m.json, the copy people
read). `case_score` and `side_score` sum them into one number for the log; `accepted` is the held-out rule: the
check bodies' score within 10 % of the tuning bodies'. The check bodies are scored, never used to choose. What a
caller keeps and shares comes in as arguments (MOTOR imports nothing of its callers): `store` keeps every piece
(`Unkept` when none is given: pieces found again only within the run), `shares` gives each card process its share of
the card while it runs (none given: a process starts once a slot and memory are free); the seconds a body waited for
its share are `shares.waited`, which level 1's clock leaves out. Standard library only here; the workers need
Newton's Python."""
import json
import pathlib
import shutil
import subprocess
import time

MOST = 6
FREE_GB = 12
HELD_OUT_SHARE = 0.10  # the check bodies' score may be at most this much worse than the tuning bodies'
HERE = pathlib.Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[2]  # the folder holding `motor`: the workers' PYTHONPATH, so they import this tree
WORKER = HERE / "_case.py"
SETS_WORKER = HERE / "_card_sets.py"  # every set of a Jacobian, one card process
SET_PROCESSES = 10  # bodies' set processes side by side (`measured_many`): every tuning body at once (2026-10-31, l1d's sets
# phase with 4: the card at 14 %, 3.3 GB, load 6 on 24 cores; a process holds ~2 GB of memory, `FREE_GB` still guards)
CHUNK = 12  # sets per chunk of the one card process: 32 tall sets peaked ~5.2-5.5 GB own (phase A ~2.6, +~2.7 per 32 in the constants phase), 12 keeps ~3.7 under 4
BLOCKS_WORKER = HERE.parent / "_adjoint" / "_check_columns.py"  # one body's exact blocks
SAME_SEEDS = "--same-seeds"  # _card_sets: every set seeded from the seeds root, the base point's way
UNCONVERGED = "unconverged-{body}.txt"  # _card_sets: a set whose level 3 frame of `body` did not stop (its message)
SOLVED = "measures.json"  # a clip's unrounded measures, the solver's; m.json beside it is the rounded copy people read
SEEDS = "angles.npz"  # a clip's mink angles per frame (qpos, frames x nq): the card's seeds (fit._card._seeds)
LOOK_SECONDS = 2  # between asks of a body refused its card share
PLACES = 2  # decimals of the rounded copy
# Each card process's own card peak, GB (2026-11-01, tall_heavy's 15 clips, l1h's table, Newton's Python under a 1.4 GB
# card share beside l1h): warp's mempool high (wp.get_mempool_used_mem_high; its release threshold 0, so the card
# holds what is in use) plus a warp context's own 0.34 GB (the card's used memory before and after a bare context came
# up, the median of six; the card's total could not be read alone: l1h's ten processes beside it).
# What a caller's `shares` asks for each kind: that peak rounded up to 0.1 GB, no margin.
SETS_CARD_GB = 1.4  # a `_card_sets` of one set: mempool 0.984 + 0.34 (189 s)
BLOCKS_CARD_GB = 1.4  # a `_check_columns` body, its whole process on the card (2026-12-08, the commercial body: level 3
# holding the AC connects by KKT blocks, 76c22bc): tall_heavy 1.36 GB, g10 1.33 GB over the card's idle use, each alone;
# 0.9 (mempool 0.503 + 0.34, the research body) let 19 bodies at once overrun an L4's 24 GB and failed bodies at random
CHUNK_CARD_GB = 4.0  # a `_card_sets` of a full CHUNK of nudged sets: CHUNK's note (~3.7 own)
TWO_WORD_MOTIONS = ("arms_raise", "sit_stand")  # motions whose name holds an underscore
SKIN_ROWS = False  # level 1 tunes on level 3 without its skin rows; the stage (`motor.run`) holds them (#70 2026-11-01:
# with them level 3 jumps between minima under small moves of level 1's unknowns, so its gradient cannot be checked)


def rounded(value, places=PLACES):
    """`value` (measures: dicts, lists, numbers) with every float rounded to `places`, the copy people read."""
    if isinstance(value, dict):
        return {key: rounded(item, places) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, places) for item in value]
    return round(value, places) if isinstance(value, float) else value


def body_of(case):
    """A case's SOMA body: its name less its motion (tall_heavy_kimodo -> tall_heavy, mean_sit_stand -> mean)."""
    for motion in TWO_WORD_MOTIONS:
        if case.endswith("_" + motion):
            return case[:-len(motion) - 1]
    return case.rsplit("_", 1)[0]


def picked(cases, split, side):
    """The cases ({case: job path}) whose body is on `side` of the split ({"tuning": [...], "check": [...]})."""
    return {case: job for case, job in cases.items() if body_of(case) in split[side]}


def by_body(cases):
    """{body: {case: job}}, every clip of a body together (level 2 solves a body once from all its clips)."""
    bodies = {}
    for case, job in cases.items():
        bodies.setdefault(body_of(case), {})[case] = job
    return bodies


def available_gb():
    """MemAvailable from /proc/meminfo, in GB."""
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2 ** 20
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def module_of(worker):
    """A worker file's module name under PACKAGE_ROOT (motor/level1/_evaluation/_case.py: motor.level1._evaluation._case)."""
    return ".".join(worker.relative_to(PACKAGE_ROOT).with_suffix("").parts)


def capped(python, worker, *arguments):
    """`worker` run as its module in `python` with `arguments`, capped like every Python process on this PC (6 GB,
    two threads), this tree first on its path."""
    return ["systemd-run", "--user", "--scope", "-p", "MemoryMax=6G", "-q", "env", "OMP_NUM_THREADS=2",
            "OPENBLAS_NUM_THREADS=2", "MKL_NUM_THREADS=2", f"PYTHONPATH={PACKAGE_ROOT}", str(python), "-B", "-m",
            module_of(worker), *map(str, arguments)]


def command(python, worker, cases, out):
    """One body's worker command (`capped`)."""
    return capped(python, worker, out / "table.json", out / "weights.json", out,
                  *[f"{case}={job}" for case, job in cases.items()])


class Unkept:
    """The store when a caller gives none: each piece made where its run writes it and found again only within this
    run, at the same point and while its folder stands; whatever stands where a piece is written is removed first.
    A caller that keeps pieces across runs and machines passes its own store with these calls."""

    def __init__(self):
        self.marks = {}

    def keys(self, kind, worker, bodies, at, seeds_root=None):
        """{case: key} of one set `at` ((rows, weights, rest)): what made it, within this run."""
        point = json.dumps(at, sort_keys=True, default=str)
        return {case: (kind, worker.name, point, str(seeds_root), case)
                for body_cases in bodies.values() for case in body_cases}

    def found(self, kind, key):
        """A kept case's mark; None when not kept or its folder is gone."""
        mark = self.marks.get(key)
        if mark is not None and "output" in mark and not pathlib.Path(mark["output"]).exists():
            return None
        return mark

    def made(self):
        """What made a piece: nothing recorded here."""
        return {}

    def kept(self, kind, key, path, made_by, unconverged=None, **record):
        """A case's piece at `path`, or the message of a body that did not stop, kept under `key`."""
        self.marks[key] = {"unconverged": unconverged, **record} if unconverged else {"output": str(path), **record}

    def aside(self, path, why):
        """Whatever stands at `path` removed: there is no store to set it aside into."""
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()

    def placed(self, mark, path, kind):
        """A kept piece copied to `path` when it was made elsewhere."""
        output = pathlib.Path(mark["output"])
        if output != path:
            self.aside(path, "a kept piece placed")
            (shutil.copytree if output.is_dir() else shutil.copyfile)(output, path)

    def measures(self, mark):
        """A kept case's unrounded measures."""
        return json.loads((pathlib.Path(mark["output"]) / SOLVED).read_text())

    def run_key(self, *made_of):
        """A level 1 run's key: none, nothing is kept across runs."""
        return None

    def lines_kept(self, run, path):
        """A run's checkpoint lines kept: they stand only at `path`."""


def run_all(bodies, out, python, worker=WORKER, most=MOST, free_gb=FREE_GB, launch=None, shares=None, ended=None):
    """Every body's worker, at most `most` at once and only while `free_gb` is available; {body: exit code}.
    `launch(body, cases)` starts one (default: `command` under its log out/<body>.log). With `shares` (`take(body)`: a
    handle, None while refused; `give_back(handle)`; `waited`) each starts only once it holds its card share, given
    back when it ends; the seconds a ready body waited for it go to `shares.waited`. `ended(body, code)` is called the
    moment a body's process ends (its cases kept then)."""
    def started(body, cases):
        log = open(out / f"{body}.log", "w")
        return subprocess.Popen(command(python, worker, cases, out), stdout=log, stderr=subprocess.STDOUT)
    launch = launch or started
    waiting, running, held, codes = list(bodies), {}, {}, {}
    try:
        while waiting or running:
            began = time.time()
            for body, process in list(running.items()):
                if process.poll() is not None:
                    codes[body] = process.returncode
                    del running[body]
                    if body in held:
                        shares.give_back(held.pop(body))
                    if ended:
                        ended(body, process.returncode)
            refused = False
            if waiting and len(running) < most and available_gb() >= free_gb:
                share = shares.take(waiting[0]) if shares else None
                refused = shares is not None and share is None
                if not refused:
                    body = waiting.pop(0)
                    if share is not None:
                        held[body] = share
                    running[body] = launch(body, bodies[body])
            time.sleep(LOOK_SECONDS if refused else 0.2 if running or waiting else 0)
            if refused:
                shares.waited += time.time() - began
    finally:
        for share in held.values():
            shares.give_back(share)
    return codes


def kept_run(kind, worker, sets, cases, folders, run, store=None, seeds_root=None):
    """Each set's ([(rows, weights, rest)], its working folder in `folders`) marks {case: mark} of `kind`, found in
    the store or made (#70, owner 2026-11-03: never cleared, made once, found by any machine): a body whose every case
    of every set is kept is not started; for the others whatever stands at their cases' paths is set aside into the
    store, `run(bodies, ended)` starts them (`run_all`), and each body's finished cases are kept the moment its
    process ends, a failed body's too (its level 2 was solved from all its clips). Raises when a case is still
    missing. `store`: `Unkept`'s calls, a new `Unkept` when None."""
    store = store or Unkept()
    bodies = by_body(cases)
    keyed = [store.keys(kind, worker, bodies, one, seeds_root) for one in sets]
    for folder, (rows, weights, rest) in zip(folders, sets, strict=True):
        set_written(folder, rows, weights, rest, store)
    missing = {body: body_cases for body, body_cases in bodies.items()
               if any(store.found(kind, keys[case]) is None for keys in keyed for case in body_cases)}
    codes = {}
    if missing:
        for folder in folders:
            for body, body_cases in missing.items():
                store.aside(folder / UNCONVERGED.format(body=body), "a body made again")
                for case in body_cases:
                    store.aside(case_path(kind, folder, case), "a case made again")

        def ended(body, code):
            for folder, keys in zip(folders, keyed):
                stuck = folder / UNCONVERGED.format(body=body)
                for case in bodies[body]:
                    path = case_path(kind, folder, case)
                    record = {"case": case, "body": body, "worker": worker.name, "exit": code}
                    if path.exists() and (kind == "block" or (path / SOLVED).exists()):
                        store.kept(kind, keys[case], path, store.made(), **record)
                    elif code == 0 and stuck.exists():
                        store.kept(kind, keys[case], None, store.made(), unconverged=stuck.read_text(), **record)
        codes = run(missing, ended)
    marks = []
    for folder, keys in zip(folders, keyed):
        found = {case: store.found(kind, keys[case]) for case in cases}
        lacking = sorted(case for case, mark in found.items() if mark is None)
        if lacking:
            raise RuntimeError(f"{folder.name}: failed {codes}, missing {lacking}; logs in {folder}")
        for case, mark in found.items():
            if "output" in mark:
                store.placed(mark, case_path(kind, folder, case), kind)
        marks.append(found)
    return marks


def case_path(kind, folder, case):
    """Where a worker writes a case: a block's npz, else the case's folder."""
    return folder / f"{case}.npz" if kind == "block" else folder / case


def read_marks(store, marks, folder, unconverged=False):
    """{case: unrounded measures} of one set's kept marks; a set some body's level 3 did not stop on (an
    {unconverged} mark) is None when `unconverged`, else raises with its message."""
    stuck = sorted({mark["unconverged"] for mark in marks.values() if "unconverged" in mark})
    if stuck:
        if unconverged:
            return None
        raise RuntimeError(f"{folder.name}: " + "; ".join(stuck))
    return {case: store.measures(mark) for case, mark in marks.items()}


def measured(rows, weights, rest, cases, out, python, store=None, **options):
    """{case: honest measures} of levels 2 and 3 on `cases` with the landmark table `rows`, global `weights` and
    `rest` ({"centres": the group ends' offsets, "rig": SOMA's template rig the calibration is read at rest from},
    out/rest.json, the worker's), each case found in the store or made and kept (`kept_run`, kind `cpu`: at level
    1's start these are the card's seeds, out/<case>/angles.npz); raises when any clip has no measures."""
    store = store or Unkept()
    marks = kept_run("cpu", WORKER, [(rows, weights, rest)], cases, [out],
                     lambda bodies, ended: run_all(bodies, out, python, ended=ended, **options), store)[0]
    return read_marks(store, marks, out)


def set_written(folder, rows, weights, rest, store=None):
    """folder/table.json, weights.json and rest.json: what a worker reads for one set of unknowns; a differing file
    standing there is set aside into the store first."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in (("table.json", json.dumps(rows, indent=1)), ("weights.json", json.dumps(weights)),
                       ("rest.json", json.dumps(rest, indent=1))):
        path = folder / name
        if path.is_file() and path.read_text() == text:
            continue
        (store or Unkept()).aside(path, "a set's unknowns written over it")
        path.write_text(text)


def block_command(python, seeds_root, folder, cases):
    """One body's exact level 1 blocks (`motor.level1._adjoint._check_columns` at the set `folder`: level 2 once for
    the body, then each case's block saved to folder/<case>.npz), `capped`."""
    return capped(python, BLOCKS_WORKER, seeds_root, folder, folder, *[f"{case}={job}" for case, job in cases.items()])


def here(command, log):
    """A worker's `command` started on this machine, its output into the file `log` (the default `start`)."""
    return subprocess.Popen(command, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def blocked(rows, weights, rest, cases, out, python, seeds_root, launch=None, most=SET_PROCESSES, shares=None,
            store=None, start=None, **options):
    """{case: out/<case>.npz}, each case's exact block (rows x every unknown of `level1.layout(ends=)`) at one set,
    found in the store or made and kept (`kept_run`, kind `block`, keyed by the body's seeds too), one process a body
    side by side as `run_all` runs bodies (level 2 solved and factored once a body from all its clips, as the
    evaluations solve it; 2026-10-31: one process a case solved it from that case's clip alone, seven times a body),
    at most `most` side by side (SET_PROCESSES: every tuning body at once since 2026-11-01, MOST before); a failed
    body runs once more; raises when a case still misses its block. `launch(body, cases)` starts one (default:
    `block_command` under out/<body>.log, started by `start(command, log)`: `here` unless given, a caller's runs it
    elsewhere and gives back a process's poll and returncode); each holds its card share (`shares`, a caller's of
    BLOCKS_CARD_GB) while it runs."""
    def started(body, body_cases):
        return (start or here)(block_command(python, seeds_root, out, body_cases), out / f"{body}.log")

    def ran(bodies, ended):
        codes = run_all(bodies, out, python, launch=launch or started, most=most, shares=shares, ended=ended,
                        **options)
        # a failed body runs once more: the card may refuse a context while the run beside it holds it (2026-10-31,
        # l1d: 3 of 70 blocks "Failed to acquire primary context for device cuda:0", and the whole step was lost)
        again = {body: bodies[body] for body, code in codes.items() if code}
        codes.update(run_all(again, out, python, launch=launch or started, most=most, shares=shares, ended=ended,
                             **options) if again else {})
        return codes
    kept_run("block", BLOCKS_WORKER, [(rows, weights, rest)], cases, [out], ran, store, seeds_root)
    return {case: out / f"{case}.npz" for case in cases}


def sets_command(python, seeds_root, out, cases):
    """One body's card process of `measured_many` (`capped`)."""
    return capped(python, SETS_WORKER, seeds_root, out, SAME_SEEDS, *[f"{case}={job}" for case, job in cases.items()])


def measured_many(sets, cases, out, python, seeds_root, launch=None, chunk=None, most=SET_PROCESSES,
                  free_gb=FREE_GB, unconverged=False, shares=None, store=None, start=None):
    """[{case: honest measures}] for every set ([(rows, weights, rest)], as `measured` takes one), each case found in
    the store or made and kept (`kept_run`, kind `card`, keyed by the body's seeds too): one card process a body
    (`_card_sets`, card build step 6a: every set of that body in it, its start-up kept), at most `most` side by side
    as `run_all` runs bodies (2026-10-31: one process for every body sat at ~1.3 cores, the card mostly idle, 37 min a
    Jacobian on l1d), a failed one run once more (the card may refuse a context, as `blocked`'s). Each process runs
    the sets in chunks of at most `chunk` (default CHUNK, so its card memory stays bounded), one chunk after another,
    every set seeded from `seeds_root`'s angles. out/p000/s00000.. hold the sets; raises when a set still misses a
    case; a set some body's level 3 did not stop on is None when `unconverged` (a Jacobian's nudged set:
    `level1._differences.jacobian` steps its columns the other way), else raises. `launch(body, cases)` starts one
    (default: `sets_command` under out/sets-<body>.log, started by `start` as `blocked`'s); each holds its card share
    (`shares`, a caller's of SETS_CARD_GB) while it runs."""
    chunk = chunk or CHUNK
    folders = [out / f"p{index // chunk:03d}" / f"s{index:05d}" for index in range(len(sets))]

    def started(body, body_cases):
        return (start or here)(sets_command(python, seeds_root, out, body_cases), out / f"sets-{body}.log")

    def ran(bodies, ended):
        codes = run_all(bodies, out, python, launch=launch or started, most=most, free_gb=free_gb, shares=shares,
                        ended=ended)
        again = {body: bodies[body] for body, code in codes.items() if code}
        codes.update(run_all(again, out, python, launch=launch or started, most=most, free_gb=free_gb,
                             shares=shares, ended=ended) if again else {})
        return codes
    store = store or Unkept()
    marks = kept_run("card", SETS_WORKER, sets, cases, folders, ran, store, seeds_root)
    return [read_marks(store, found, folder, unconverged) for found, folder in zip(marks, folders)]


def case_score(found):
    """One clip's score (lower is better): the share of its bones outside the skin over 10 %, level 1's aim since
    2026-11-01 (the bones inside the person's skin; its least squares reads their depth, `level1.case_residuals`).
    Turns and joints are not in it: `reported`. None for a clip with no unfolded skin frame (`fit._skin.unfolded`):
    its share is no measure, left out of `side_score` and counted in `reported`."""
    share = found["bones outside all %"]
    return None if share is None else share / 10


def reported(found):
    """What a side's evaluation reports beside its score, never tuned ({name: value}, means over its clips): the turns
    check (each SOMA segment drives one bone group, so about 0 by construction: the median and the worst group's root
    mean square, deg), the joint centres' error (median, mm) and the clips with no unfolded frame (`case_score`)."""
    cases = list(found.values())
    groups = sorted(cases[0]["per group rms deg"])
    by_group = {group: sum(case["per group rms deg"][group] for case in cases) / len(cases) for group in groups}
    worst = max(by_group, key=by_group.get)
    return {"turns median deg": round(sum(case["turns deg"][0] for case in cases) / len(cases), 3),
            "turns worst group": f"{worst} {by_group[worst]:.2f}",
            "joints median mm": round(sum(case["joints mm"][0] for case in cases) / len(cases), 3),
            "clips with no unfolded frame": sorted(case for case, value in found.items() if case_score(value) is None)}


def side_score(found):
    """The mean case score over a side's clips that have one (`case_score`); refused when none has."""
    scores = [score for score in map(case_score, found.values()) if score is not None]
    if not scores:
        raise ValueError(f"no clip of {sorted(found)} has an unfolded skin frame: no score")
    return sum(scores) / len(scores)


def accepted(check, tuning):
    """The held-out rule: the check bodies' score within HELD_OUT_SHARE of the tuning bodies'."""
    return check <= (1 + HELD_OUT_SHARE) * tuning
