# motor/level1/_evaluation/

Moved from SCORE's `score/stages/sim_body/inside/evaluation` (#23; its `#N` below are SCORE's issues; `_measure` is `motor.following`, SCORE's `python -m motor.level1` is `python -m motor.level1`, `../__main__.py`). The workers run as modules (`capped`: `-m`, this tree on PYTHONPATH).

Level 1's runner (#70): `__init__.py` runs levels 2 and 3 on every body of a side (tuning, or the held-out check)
side by side, one `_case.py` process per SOMA body in Newton's Python (at most `MOST`, systemd-run MemoryMax=6G, two
threads, only while `FREE_GB` is available), and reads back each clip's honest measures (`_measure`: joint error,
rotation error on the calibration table as it stands (`judged_turn`, read again from the evaluation's centres: the
stage's follows targets ride it; since 2026-11-01) and beside it on `fit._frozen`, the frozen copy of main's
calibration (the `... main's frozen table` keys, never tuned on), bones outside SOMA's skin by region through
`fit._skin` and, for level 1's least squares only, their depth outside (`bones outside depth mm`, smooth where the
share is a step; #70, 2026-10-30): the stage's record and level 1's score share that one code), each clip's written twice: `measures.json`
unrounded, the one the solver reads (rounded measures read as flat to its differences), and `m.json`, the copy people
read (`rounded`), and `angles.npz` beside them, mink's angles per frame, the card's seeds (`fit/_card`, plan step 2). A case's body is its name less its motion (`body_of`; `arms_raise` and `sit_stand` hold an underscore, `TWO_WORD_MOTIONS`). Each evaluation's group-end centres go to the
worker in `rest.json` with SOMA's template rig: `_case` moves `landmarks.CENTRES` and the measure's copy by them (the
fit's end targets, the sizing's lengths and the joint measure read them) and reads the calibration table again at rest
from them (`calibration._measure`), never from motion; the run dir holds that rig as `rig.npz`. `level1.whole` calls it each evaluation; `python -m motor.level1 <run dir> --python <Newton's Python>` (`--processes N`: bodies side by side on the card, SET_PROCESSES unless given; on a machine with the cores every tuning body) is the thin
command. The check bodies are scored every `--every` iterations (3 unless given) and at the end, never used to choose; `accepted` is the
held-out rule (within 10 % of the tuning bodies). Each check after the first also goes to steps.jsonl as `level1._paired.stepped` against the check before (per-case
paired changes, tuning and check bodies apart, verdicts once the run dir has floor.json).

- **Every piece goes through the caller's store** (#70, owner 2026-11-03: `measured`'s `rmtree(out)` wiped 501
  seeds built on a card): `measured` (kind `cpu`, the seeds at level 1's start), `measured_many` (`card`) and
  `blocked` (`block`) go through `kept_run`: each case's key (`store.keys`), a body whose every case is kept not
  started, each body's cases kept the moment its process ends (a failed body's finished ones too), results read from
  the store, whatever stands where a case is written set aside into it first. The store is an argument (MOTOR imports
  nothing of its callers; SCORE's keeps every piece in its own store, never cleared, found by any machine): its
  calls are `Unkept`'s, which is the store when none is given (pieces found again only within the run, a stale piece
  removed). The command's `--store module:callable` names one; it keeps the checkpoint lines too (`run_key`,
  `lines_kept`).
- **`_case.py` makes each target once** (2026-11-03, #70 comment 6607775555: 88 % of a seed build was `fit.targets`
  made for all 15 recordings on every clip, posing SOMA's skin and its fold test that nothing read): level 2's
  targets of the body's recordings once a process (`recorded`, no posed skin), the clip's own once for level 3 and
  `written`, its skin posed only when `_evaluation.SKIN_ROWS`, `fit.following` not run. The measure's bones outside
  (`_measure`, the folded-frame rule) is untouched. Gate 2026-11-03 (g20, its 15 cases, one `_case.py` process
  under a 1.4 GB card share, PYTHONHASHSEED=0, beside l1j): every angles.npz and
  measures.json (less `fit seconds`) bit for bit equal; 2512 s wall to 274 s, a case's fit 146-164 s to 6-19 s.
- `_card_case.py <seeds root> ...` is `_case.py` with level 3 on the card (`fit._card._clip`, each frame seeded from the
  seeds root's angles.npz) and the card's measures (`fit._card._measure`); `_case.py` stays the reference and the runner's
  worker until the card's measures equal the CPU's to their rounding on the tuning cases (card build step 5).
- `_card_batch.py` (card build step 5b) is `_card_case.py` for every body of an evaluation in one process: per body
  the state `_case.prepared` lays put back from a copy saved before the first body (`Saved`), never added on top; the
  sizing and the file without constants once per body and calibration table, across sets too (`cached_set_up`:
  links, trusts and weights leave them alone, a centre set reads the table anew), then level 2 and `Fitting` once
  per (set, body) (`motor.run.constants_set_up`; a body's clips share one rig,
  refused otherwise) and every clip's frames in one card batch; `fit.following` not run (nothing here reads it);
  each clip written by `_case.written`, its targets the ones its batch was solved on (`clip_targets`, once per body
  run: `fit.targets` skinning the landmarks was made three times per clip, 2026-10-30; level 2's recordings, the
  body's clips in order, take them too, `recorded_targets`, checked array by array; two heavy sets' 14 cases bit
  for bit, angles too). Across sets too since 2026-10-30 (`TARGETS`, keyed by `targets_key`: the clip's rig, segments, worlds,
  held groups and the solver landmarks' faces and weights, so a landmark set makes them anew; read-only arrays,
  a write in place raises; profile: targets 4.3 s of 4 heavy sets' 68 s). Gate 2026-10-29 (tall and slim, 14 cases, the per-case card run's constants):
  equal to the per-case card path, skins exact, joints within 5.5e-4 mm; one process 29 s wall, imports included.
  All 70 tuning cases (same constants): equal to the per-case card path on all 70 (skins exact, joints within
  1.1e-3 mm), against the CPU the same 3 cases one to three hand vertex-frames off as the per-case card's (joints
  within 3.3e-3 mm); one process 102 s wall against the per-case card's 237 s and the CPU's 447 s (4 processes each).
- `_card_sets.py <seeds root> <sets root> ...` (card build step 6a) runs every set of one level 1 Jacobian
  (`level1._differences.nudged`'s, the base point first: <sets root>/<set>/ holds its table, weights and rest) in one card
  process, `_card_batch.body_run` per set and body, each nudged set seeded from the base point's own angles. Level 2
  and the set-up still run per (set, body): G = 137 groups, so 138 sets a Jacobian; not yet batched across sets.
  With `--same-seeds` every set starts from the seeds root: `measured_many(sets, cases, out, python, seeds_root)`
  writes out/s00000.. and runs it once; `python -m motor.level1 --card <seeds root>` evaluates on the card that way and hands
  `level1.whole` its `evaluate_many`. The batched columns' gate against the serial CPU columns (2026-10-30, heavy and tall_kimodo, 6 columns: a link, a
  trust, both hips' centres, both globals): with the skin rows as the share outside the columns were 1.4 to 21 % apart
  (noise: the share is a step), with them as the depth outside 0.04 to 0.61 %; the Gauss-Newton steps' cosine 0.99995
  (pass 0.99). The old 1e-4 bar cannot hold: the card's level 3 stops at its float32 floor.
  Never warm-start a nudged set from the base point's answer (tried 2026-10-30, level 2's least_squares x0: the
  columns 1.3 to 9.7 % apart, step cosine -0.91): a solve stops anywhere inside its tolerance, and a 0.4 step's
  difference is that small, so every set starts where the base point started.
  Warm level 2 (a `--warm <tolerance>` option, deleted 2026-10-30) was measured on the 6a gate's 7 sets against the
  serial CPU columns (cold: 0.04 to 0.61 %, cosine 0.99998): at 1e-8 the columns 1.5 to 29 % apart, at 1e-10 still
  1.4 to 15 % apart with about 7 times the cold evaluations. Stay cold: warm-starting level 2 is no speed lever.
- Where a set's time goes (2026-10-31, scratch gpu1/phases.txt: 4 of l1d's first Jacobian sets x tall's 7 clips, one
  `_card_sets` process beside l1d): level 2's least_squares 11.3 s and polish 9.1 s, level 3's sampled frames
  7.3 s, measures and writing 4.7 s, the Newton clip builds 3.8 s, set-up 7.0 s, the clips' card batch 2.6 s; 48.9 s
  wall at ~1.3 cores, the card at 5 to 11 % but in the clips' batch. With level 2's residuals and Jacobian on the card
  (`fit/_card/_level2_wide`) and level 3's step a CUDA graph (`fit/_card/_solve`): 37.8 s (least_squares 8.5,
  polish 5.4, sampled frames 3.5); level 1's rows equal to 1e-5 (largest row 5.06; the same set in two card processes
  differs up to 1.5e-5 on tall), the three nudged columns 0.2 to 0.9 % apart, cosine 0.99996 or more. What is left on
  the host: scipy's lsmr inside least_squares and the polish's sparse solve (SuperLU), the person's file written and
  compiled per set (`motor.run.constants_set_up`), the Newton build per set (`_clip.for_fitting`), the measures.
- `_card_sets` writes and compiles a set's person's file once (since 2026-10-31; twice before, the second with the
  constants): `body_run` takes level 2's own `Fitting`, the constants laid on in place, with its group ends laid again
  (`fit.ends_relaid`), and Newton's model is built from the file without constants with the inside joints moved; the
  clips' folders hold no copy of the file. 4 centre sets x tall's 7 clips beside l1d (scratch gpu2/prof c, d): set-up B
  4.3 s to 0, rows within 2.7e-5 of the two-file run (largest 5.0), the nudged columns 0.02 to 0.03 % apart.
- A set one of a body's level 3 frames does not stop on (`fit._card._solve.NotConverged`) no longer kills its
  process: `_card_sets` writes <set>/`UNCONVERGED` and goes on, `read_back` gives None for it when asked
  (`measured_many(unconverged=True)`, `python -m motor.level1`'s Jacobian sets; `level1._differences.jacobian` steps those columns
  the other way) and raises for an evaluation. Why (2026-11-01, l1e/evals/jacobian s00014, reproduced in
  l1e_work/nc with 3000 steps): heavy_short_legged_squat's frame 112 sat on its knees', an ankle's and the neck's
  range ends, its step 4.04e-4 every step (over `CYCLE_STEP`) taken back by the projection, its cost flat at
  0.0373157 within 7e-9 (2e-7 of itself) from step 280 to 724, where a 1e-10 settle fell out by chance: a bound,
  not slow progress, so the step cap stays 300 and no stop tolerance moved.
- `measured_many` runs one `_card_sets` process a body (since 2026-10-31; one process held every body before, ~1.3
  cores, the card mostly idle, a Jacobian 37 min on l1d), at most `SET_PROCESSES` (10, every tuning body) side by side by `run_all`, a
  failed body once more; each writes its own cases into the shared out/pNNN/sNNNNN folders. Measured (scratch gpu2/many,
  4 centre sets x tall, mean, slim and mid_tall's 28 cases): 168.4 s in one process (3.4 cores, card
  19 % mean) against 56.1 s in four (5.3 cores, card 29 %, 5.7 GB on the card at most), every row bit for bit equal.
- `blocked(rows, weights, rest, cases, out, python, seeds_root)` (2026-10-30) runs `tuning/_adjoint/_check_columns.py`
  once per BODY side by side (since 2026-10-31; once per case before), each case's exact block (rows x every unknown)
  to out/<case>.npz: level 2 solved, built and factored once a body from all its clips, as `measured_many` solves it.
  Before, a case's block solved level 2 from that case's clip alone (`_case.prepared` lays the recordings of the
  cases it is given), so the hybrid's exact columns were not the derivative of the function the evaluations measure;
  given one case the per-body script equals the old block (tall_kimodo, 8.7e-5 of 0.106, two old runs 6.7e-5 apart);
  `python -m motor.level1 --card <seeds root> --exact` hands `level1.whole` the hybrid (`exact_stacked`: the blocks in sorted case
  order, then the prior's columns; `centre_columns` differenced). About 3 min a case serially; the 70-case timing is
  not measured yet.
- **Level 1 aims at the bones inside the skin (owner, 2026-11-01)**: `case_score` is a clip's share of bones outside
  over 10 % (`side_score` their mean: the log's score and the held-out rule's), `reported` the turns check (median and
  worst group, deg) and the joints (median mm) beside it on every evaluation line and check.jsonl, never tuned.
  A clip whose every skin frame folds (`fit._skin.unfolded`) has no share: `case_score` None, left out of
  `side_score` (refused when no clip has one) and named in `reported`'s "clips with no unfolded frame" and in
  held_out.json; never a 0 or NaN in the mean (l1h, 2026-11-01: "tuning score nan").
  `python -m motor.level1` lays out no centres (`rest.json`'s centres {}), its Jacobian exact (`--exact`, no differenced columns),
  and `blocked` runs every tuning body side by side (`most=SET_PROCESSES`; 6 before). Timing (scratch l1g_work/t1,
  2026-11-01, l1f's 70 cases, before the region rows): an iteration 5.4 min (an evaluation about 1 min, the blocks
  4.6 min, every body 268 to 277 s, the taping 59 to 103 s of it), 19 to 33 GB left of 43, the card at 8.5 GB most.
- **Each card process holds its own card share, never the run** (2026-11-01; a run that held 12 GB for its whole
  length left the card at 1.5 GB and 1 % busy between its bursts while other jobs waited): with `shares` (the
  caller's: `take(body)` a handle or None while refused, `give_back(handle)`, `waited`) `run_all` starts a
  `_card_sets` (`measured_many`) or `_check_columns` (`blocked`) process only once it holds its own share, and gives
  it back the moment that process ends; `_case` (the CPU worker) and level 1's own host work (scipy) hold none. Its
  size is the process's measured peak (`SETS_CARD_GB`, `BLOCKS_CARD_GB`, `CHUNK_CARD_GB`). The seconds a ready body
  waited for its share are `shares.waited`, which `level1.solved` leaves off `--hours` (`paused`). The command's
  `--shares module:callable` names the caller's (called with the kind and its card GB); none given, a process starts
  once a slot and memory are free.
- Judged on following SOMA, never on landmark distances; `fit._frozen` is never edited to follow the tree's calibration.
- Test: `test_every_evaluation_runs_every_tuning_body_and_the_check_never_chooses.py` (toy workers and stubs, about 11 s).
