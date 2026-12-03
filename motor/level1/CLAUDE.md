# motor/level1/

Moved from SCORE's `score/stages/sim_body/inside/tuning` (#23; its `#N` below are SCORE's issues). One module a
folder, each with its one test: `_unknowns` (layout, applied, offsets, bounds, prior, sparsity), `_objective`
(labels, case_residuals, weights), `_differences`, `_rewriting`, `_paired`; the solver (`solved`, `whole`,
`settled`, `checkpointed`, `resumed`) here, every name re-exported as `level1.<name>`. The segment ends are
`motor/calibration/_ends.py`. `_evaluation` is the runner over every body (SCORE's `evaluation`), `_adjoint` the
gradient through levels 2 and 3, `__main__.py` the command (`python -m motor.level1`, SCORE's `level1.py`; its checks
are cases of this folder's test).

Level 1 of the fit (#70; CONTEXT.md "landmark set"; numpy and scipy, its test runs in any Python with both): ONE joint
optimisation, never rounds of pieces judged alone (owner, 2026-10-29: "its ONE SOLVER with multiple layers, they all
need eachother"). `layout` names the unknowns (each landmark's link, a joint-defining one only across its bone; its
log trust; each group end's centre on MyoFullBody, `ended`: its offset in its body's frame within `END_REACH`, a left
and right pair one mirrored unknown under the left's name and a middle end's on the mid-plane (`centre_members`,
`LATERAL`; 2026-11-01: each end its own, as the owner had it on 2026-10-29, "bodies aren't perfectly symmetric", told
the sides apart poorly: l1d's best put one knee on its 40 mm bound and moved the sides very differently, and the
stage's own tests ask mirror symmetry within 2 mm and no sideways turn of a middle group); the two global weights, the markers' goal and a group end's weight; a left and right landmark share
theirs, mirrored, `paired`), `offsets` the centres' moves, `applied` turns them into a landmark table and weights, `case_residuals` is one tuning case's
rows: the bones inside the person's skin, each region's bones' depth outside SOMA's skin (root mean square in mm over
`SKIN_SCALE`; its true value 0). Owner, 2026-11-01: "why should joint centres be a target at all? we know at ultra
accuracy they will be wrong, and the segments to bonegroups actually CAN be one to one, then lastly we just know bones
need to be inside the skin, so we also know it must be able to get down to about 0". So turns are its check (each
SOMA segment drives one bone group, `fit.followed`: about 0 by construction, what is not is a fault to find, never
tuned) and the joint centres' error is reported only (`_evaluation.reported`, beside every evaluation's score). Before
(2026-10-30 to 11-01) the rows were the skin depth, each group's turn on the table read again from the centres and
the joints at a 0.5 share; the share outside stays the judged measure (`_evaluation.case_score`), its depth the smooth
one level 1 solves on (the share is a step that a sub-micron pose change flips, 2026-10-30). Level 1 (`python -m motor.level1`)
lays out no group-end centres since 2026-11-01 (`layout` without `ends`): they were tuned mostly for the joint error,
and their differenced columns were about 13 min of a 16 min step; they stay at MyoFullBody's own. The turn check at
level 1's start (mean and tall, 14 clips, 2026-11-01): 4.6 degrees median, per group root mean square Spine1 10.7,
the feet and toes 7.8 to 8.4, the arms and forearms 5.8 to 6.0, Chest 5.7, Neck1 4.7, Hips 3.9, the legs and shins
3.6 to 4.6, the hands 0.1; markers or group ends 100 times weaker moved none of them by over 0.3 (so they come from
what MyoFullBody's joints can reach, not from the markers' pull), while the bones outside rose from 17.7 % to 19.0 %
and 23.6 %. `prior` pulls links to their anatomical starts and centres to the model's own, `sparsity` the Jacobian's pattern (own, parent and child groups; a
global everything), `solved` runs scipy's least_squares (trf, bounded), its Jacobian by `_differences`: ABSOLUTE
steps of `STEP` (2 mm of a link or centre, 0.1 of a log weight) over the pattern's column groups, never scipy's
`diff_step`, which is relative to |x| and at the start (every unknown 0) stepped 1.5e-8 so nothing moved (2026-10-29), every group's nudged set handed over in ONE call (`_differences.nudged`, `jacobian(many, ...)`; `solved(many=)`, `whole(evaluate_many=)`, card build step 6a: one card batch for them all; 1 + G = 138 sets, G = 137 column groups on the real table's 263 unknowns and 54 rows a case, measured 2026-10-29), with every evaluation checkpointed
(`checkpointed`, `resumed` from the best) and stops when `settled` (under 0.5 % over 3 iterations) or at its limit. `solved(exact=)` takes a Jacobian in place of the differences (`_adjoint.stacked_jacobian`, card build step 6b; test: given one, the differences never run, 2026-10-30); `solved(exact=, by_differences=)` is the hybrid: those columns (level 1's centres, as decided) by differences grouped among themselves only (`_differences.chosen_groups`), the rest exact (`_differences.hybrid`; test: the chosen column differenced, the others exact, 2026-10-30); the differences stay the default and its check; the adjoint gate on heavy_kimodo, tall_kimodo and mean_kimodo passed on 2026-10-31 with a 4 STEP reference pair (`_adjoint/CLAUDE.md`), and level 1 runs the hybrid (`level1.py --card ... --exact`, the owner's go of 2026-10-31 16:2x).
A nudged set the card's level 3 did not stop on comes back None (`_evaluation.UNCONVERGED`) and `_differences.jacobian` steps its group once the other way within the bounds, its columns that side's one-sided difference (raises when that side fails too or passes a bound; 2026-11-01, l1e's s00014 on a squat frame's bounds).
A trial point a body's level 3 does not stop on (an evaluation's None) is refused: `whole` gives scipy infinite residuals, so trf shrinks its trust region and steps again, never accepting it, and no checkpoint line is written (2026-11-01, l1e's tall_heavy at its fourth trial); a check side that does not stop writes a None score to check.jsonl (never used to choose); the start itself must evaluate.
`_paired` reports each step as per-case paired changes on the fixed case set against the noise floor (same point scored twice).
`relative` writes the trusts over the largest (the fit reads them only relative to one another, so the scale level 1 leaves them at changes nothing; the command's result_table.json); `rewritten` (in `_rewriting.py`, re-exported; moved out 2026-10-30 to keep `__init__.py` under 300 lines) writes a result into `landmarks/_table.py` (within the named body's table, #16: `RESEARCH_LANDMARKS` unless told; `centres_rewritten` the same, `RESEARCH_CENTRES`), `weight_rewritten` its global weights into their modules (MARKER_GOAL in `fit/_frames.py`, END_WEIGHT in `fit/__init__.py`).

- **A run tunes one model body** (#16, 2026-12-03): its cases' job.json name it (`"body"`, the research body when
  none; `_evaluation.model_body`, two refused), and `python -m motor.level1` lays it (`myo.laid`) before its unknowns
  are laid out, as each worker does: the bone groups, the landmark set and the end reads level 1 starts from are that
  body's. The run's table.json is that body's landmark table. So the command runs in MOTOR's own Python (MuJoCo too).
- Judged only as the whole solver after level 1, against main, on the check bodies; never by the landmark distances
  the solver pulls on.
- The bone's long axis is the body's own y (`LONG_AXIS`, OpenSim's convention for MyoFullBody's long bones).
- `whole` is level 1 entire: `solved` with each evaluation's residuals from the runner (`_evaluation`: levels 2 and
  3 on every tuning body, side by side) and the held-out check scored every few iterations and at the end.
- **Segment ends and two terms (owner, 2026-11-03)**: "what i didnt want anymore was joint centre to joint centre
  fitting, but segment ends ... is better", and "shouldnt it mean aim at bones in skin, and segment orientation to bone
  group orientation error, aswell". Level 1 tunes every segment end's marker shift (`_ends`: each group start that is
  a SOMA rig joint, `segment_ends` in `fit.group_ends`' rule; `layout(shifted=)` kind "end", a pair one mirrored
  unknown, x sideways flipped, a middle end never sideways; within END_REACH 40 mm of its start, the prior over PRIOR
  pulling it there; starts the at-rest reads `calibration.END_READS`, `mirrored_starts`; `shifts` gives the worker its
  `rest.json` "shifts", laid into `calibration.END_SHIFTS`). No joint centre moves. `case_residuals` gives raw rows
  (each skin region's depth mm, then each segment's turn deg) and `weights` weighs each term over its own mean square
  at level 1's start (every unknown 0), so each is 1 there and the two weigh alike: a stated design choice, never tuned
  to pass a check. `whole` weighs the exact Jacobian's raw rows the same way. The paragraph above (turns a check only,
  no centres) is the 2026-11-01 state this replaces.
