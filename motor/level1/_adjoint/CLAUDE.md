# motor/level1/_adjoint/

Moved from SCORE's `score/stages/sim_body/inside/tuning/_adjoint` (#23; its `#N` below are SCORE's issues). The Newton checks run as modules (`_runs.newton_ran`); the six real-body checks are `python -m motor.level1._adjoint._runs` on `MOTOR_ADJOINT_REAL`'s inputs, never a suite test; `MOTOR_ADJOINT_TOLERANCE` and `MOTOR_NEWTON_PYTHON` are their environment.

Level 1's Jacobian by implicit differentiation at the inner optimum (#70, card plan step 6b). Numpy only in `__init__.py`, callables in:
the inner gradient g(z, theta) over z = (every frame's pose, then the body's constants) and the residual rows R(z, theta).

- dR/dtheta = R_theta - R_z H^-1 dg/dtheta. H is the FULL Hessian by central differences of g, never Gauss-Newton
  (the card study measured Gauss-Newton alone 22.4 % off, the full one 0.19 % from a re-solve).
- H is read block-arrow: one pose coordinate of every frame stepped together, then each constant alone
  (2 x (pose size + constants) gradients, not 2 x inner size); solved by the Schur step over the constants.
- **Level 3 holding a connect is differentiated by its KKT system (2026-12-08)**: on the commercial body (Seth's
  acromioclavicular joint, a MuJoCo connect level 3 holds exactly) every exact block stopped at its first check,
  short_kimodo "level 3's gradient 2.95e-05 at its solve over 1e-05", 19 of 19 tuning bodies on the cluster: the
  plain gradient holds the connect's force, and its unconstrained derivative is wrong besides (0.40 off re-solves on
  the toy with the tolerance waived). `TapedSites(connects=)` (`_real.frame_connects`, the card's own connects
  copy by copy) adds multiplier . gap to the taped cost (the Lagrangian) and reads the gaps; `_bodies.level3_body`
  lays each frame's multipliers after its chart pose (`Held`), its gradient the Lagrangian's then the gaps, its
  inner point the solve with the least-squares multipliers (`held_multipliers`), so `arrow_hessian` reads each
  frame's KKT block, the stationarity check judges the gradient the connects leave free (and the gaps), never a
  looser TOLERANCE, and dz/dtheta meets the linearised connects; R_q's rows get zero multiplier columns
  (`held.rows`). Without connects every map is the identity (the research body bit for bit). Level 2 has no such
  gap: `fit/_constants.Problem.residuals` already reads the frames put on the connects (`closure`) plus their gap
  rows, so its J^T r is the free gradient (the polish's) and the adjoint differences that same function; on the fit
  test's girdle (AC connect) level 2's body gradient is 9.6e-13 at its solve and `constant_motion` 6.5e-5 off
  re-solves. Test: the KKT columns of a toy holding two gaps a frame equal re-solved differences to 1.05e-5.
- **Level 3's inner point is settled onto the tape's own optimum (2026-12-08)**: with the KKT fix the short body's
  block still stopped at short_kneel, "level 3's gradient 2.93e-05 at its solve over 1e-05" (and g03_pickup at
  1.09e-05; g03's other clips 6.9e-6 to 8.8e-6). Measured on short_kneel (210 frames): two frames over, 188 and 191
  (2.5e-5, 2.9e-5 on L3_L4_FE and L3_L4_LB, 0.09 rad inside their ranges, not held; root turn next), every other
  frame about 4e-6 on L3_L4_FE; the connect's gaps 2.4e-7 m (float32), its multipliers 5e-3; no skin rows (level 1
  runs without); the tape's float32 floor (the free gradient moved by one float32 rounding of the pose) 6e-7. One
  Newton step on each frame's KKT block (2e-5 to 4e-5 rad on 188 and 191, over 1e-6 on all 210) left every frame
  under 8.4e-7 and the cost 4e-8 of itself lower: the card's float32 solve (with connects every step judged) stops
  short of the tape's stationary point, not the connect, not a bound. `_bodies.level3_body` now `settled`s its inner
  point by that one step (`arrow_hessian`'s blocks at theta and c zero) before any use, TOLERANCE unchanged and
  judged at the point differentiated; one step does not reach a fit that stopped far off, so `refused` still
  stops it. Short body's block after (`_check_columns`, 11 clips in 560 s): kneel 8.8e-7, the others 8.3e-7 to
  1.26e-6; short_kimodo's block's largest 0.62818 against 0.62815 before. Test: a toy's poses 1e-5 off its re-solve
  settled to 2.1e-9 of it. The step is kept per frame only where it lowers that frame's largest gradient entry
  (2026-12-08): on the cluster 18 of 19 bodies passed with it, g19 stopped at "g19_kneel: level 3's gradient
  0.000467": at the card's own point its frame 127 was at 7.0e-7 (gaps 7e-8 m), its right girdle in a far pose
  (clav_prot_r 1.88, clav_elev_r -1.36, scapula_abduction_r -1.73, at its -pi end from frame 128 on) whose KKT block
  is near singular, so the step read the float32 noise into 0.02 rad of scapula_abduction_r and left 4.8e-4 with the
  connect 8.4e-5 m open. Kept per frame: g19_kneel 1.06e-6, short_kneel 7.6e-7 (the body's level 2 from all 15
  clips). Test: a frame at 1e-7 on a 1e-5 slope bending cubically keeps its point (the unkept step moves it 1e-2).
- **Level 1's rows are the bones inside the skin and the turns (2026-11-03, the owner: "aim at bones in skin, and
  segment orientation to bone group orientation error, aswell")**: `case_rows(skins, turns, frames=)` gives raw rows
  (skin regions, then turn groups; `level1.weights` scales them), `TapedMeasures.region_rows` one backward pass a
  region and one a turn group (seeded with its root mean square's gradient over its frames' degrees; the toy test
  holds the turn rows to differences of `case_residuals`, red without the 1 / frames). The segment ends' shifts are
  exact columns: `_real.end_shifts` gives each end site's d(local)/d(shift) (-R_holder^T TO_OWN^T at rest, as
  `shifted_end`), `_outer.site_derivative(shifting=)` lays them; no R_theta (a shift moves only the fit marker). The
  2026-11-01 text follows: (2026-11-01, the owner's aim) `case_rows(skins, frames=)` is each
  region's depth outside over `SKIN_SCALE` (`scaled_rows`, `level1.case_residuals`' scale), no turn or joint rows;
  `TapedMeasures` tapes only the skins (joints and turns keep their values, rows None). `_check_columns.py` reads a
  case's rows off `TapedMeasures.region_rows`: ONE backward pass a region, seeded with its root mean square's own
  gradient over the depths (`_Skins.seed`: each point's `point_weights` row summed onto its link frame), a
  vector-Jacobian product in place of a pass a link frame entry (a frame's ~600 passes, each the whole tape run back).
  The toy test holds them equal to the per-entry `case_rows` to 1e-4 (red with the seed's 1000 dropped); on mean's 7
  clips at the l1g timing point the blocks within 0.13 % of the per-entry ones (float32; scratch l1g_work/vjp), its
  taping 2.8 to 0.07 s a case alone (59 to 103 s a body of 7 clips beside nine others before). R_theta is zero: no level 1
  entry moves a skin (level 1 lays out no centres). Level 2 is solved once a body (`body_level2`, kept for
  `level2_at_base`; it was solved twice, 21 to 29 s a body).
- **The floor row (owner, 2026-12-06)**: `TapedMeasures(floor=_real.floor_parts(...))` tapes the feet's colliders'
  surface points (`contact.geom_surface` on each geom's body, every frame's copy), each frame's floor
  (min(0, SOMA's lowest skin point), `fit/_card/_measure.skin_lowest`) and each frame the solved rows hold at a leg
  joint's range end (`following.limit_held`, read once off the solve: the inner optimum's active set, as `bound_held`),
  and `region_rows` gives ("floor", "foot"): the root mean square over the frames not held of each frame's lowest
  point's depth under its floor in mm (`following.under_floor`; 0 when no such frame is under, zero rows) and its rows
  by one pass seeded -1000 depth_f / (kept frames root) on each kept frame's lowest point's height (found off the
  tape, its envelope rule), sorted first as `level1.labels` lays it. R_theta zero: a pad's link moves its fit marker
  only. The toy test holds its pose and level 2 rows to central differences of its value and its value to
  `following.under_floor` of the taped heights (`_check_measures.py`'s `floored`: one floor at -50 mm, the third frame
  under its floor and held); breaks seen red, reverted (2026-12-06): the seed's `len(depths)` dropped, the seed on the
  deepest frame alone (the old one-row-a-clip rule), the held frame counted, and the seed over every frame rather than
  the kept ones. Not yet checked against re-solved differences on a real body: the real-body checks (`_runs`) need
  `MOTOR_ADJOINT_REAL`'s inputs (none for the commercial body on this PC) and `_check_chained`, the one against
  re-solves (366 s on heavy_kimodo), tapes no floor row.
- `rowed_jacobian` (2026-10-30) is `implicit_jacobian` with R_z and R_theta given (taped rows) in place of central
  differences of the residuals, the shared H^-1 dg/dtheta in `inner_motion`; on the toy, hand-written rows equal
  differences of the re-solved fit. `chained_jacobian` still differences its residuals (not yet switched to rows).
- `adjoint_rows` (2026-10-30, speed): `chained_rows` in reverse mode, one solve per outer ROW not per column:
  lambda = H3^-T R_q^T, D = (R_theta | R_c) - lambda^T g3_(q,theta c), mu = H2^-T [0; D_c^T], rows D_theta - mu^T
  g2_(z,theta); each H read once (`adjoint_solve`) for every right-hand side. `transposed_mixed` takes w^T dg/dtheta
  from a Body's optional `products(inner, outer, weights)` (meant: two taped outer gradients a row, d/dtheta of g . w
  by symmetry), else `mixed` once. On the toy it equals `chained_rows` and the re-solves; level 3's `products` is built (toy only), level 2's is `sited_products` (below). `_level2.sited_products` (`level2_body(..., sited=(columns, step))`, 2026-10-30) is level 2's: the costs' part 2 J^T dr/dc (each row linear in its cost) through `goal_weights`, the sites' part differenced over every moved site row; on `_toys.CostedSites` equal to w^T `mixed` to 1.6e-6 (red 0.24 without the 2). Alone it does not pay: heavy_kimodo moves 306 site rows (240 free, 66 fixed), so it would take 612 gradient calls against `mixed`'s 526; it pays only with the free marks' rows off H. `sited=(columns, step, arrow)` (2026-10-30) takes each free mark's site row whose constant is not held off `level2_arrow`'s H (its constant's column less the prior's cost squared on its diagonal), no gradient call; on `_toys.FreeSites` equal to w^T `mixed` under 1e-4 of its largest (red 0.11 without the diagonal). `_check_columns` wires it (B3i, 2026-10-30): level 2's Body rebuilt after its factor with `sited=(columns, 1e-3, arrow)`, the arrow the one it solved with (a free mark's corner column J_c^T J_c is exact, its rows linear in its moves; the inside joints' entries differenced). The three (54, 263) blocks equal b3h/full's (`transposed_mixed` by `mixed`) to 0.037 % (mean), 0.23 % (heavy, row 14 PSIS_l link, the joined-call gap) and 0.11 % (tall) of their largest, median column 1.1e-5 to 2.0e-5; a body 103 s (heavy), 114 s (mean), 136 s (tall) on a loaded PC (load 20): level 2 mixed 20-25 s (was 48-54), factor level 2 22-40, R_q and R_c 18-21, level 2 build 13-17.
- R_theta's direct partial (B4, 2026-10-30): a centre entry moves the measure's joint centre (`motor.following.CENTRES`, read by that joint's rows only), so `_check_columns.direct_rows` takes it analytically, `TapedMeasures.part_turns` (share * TO_OWN @ the link's rotation) times `_real.centre_columns` (LINK_UNIT times the bone's scale along the axis), through `case_rows`; saved as the npz's `direct`; heavy_kimodo c198 (hip_l centre) LeftLeg joint row -0.0281 against the TABLE-and-scales-frozen difference's -0.0298 (was +0.0006), 0.1 s, the body 144 s. The recalibrated calibration.TABLE's level 3 path (B4c, 2026-10-30): the measure reads the FROZEN table, so the table enters only the fit's calibration sites (`fit/_model.py` lays each with quat R_cal^T); `_check_columns.table_mixed` (`--dtable=`, b4/table's dtable_vec) central-differences level 3's gradient along each moving group's site turn (`_taped.turned_offsets`: R_cal exp([w]x) makes the site exp(-[w]x) R_cal^T; on the toy chain equal to a rebuilt TapedSites, red 1.4e-3 on the link's side) and takes lifted^T of it off the block: heavy_kimodo c198 turn Hips -0.03132 against the frozen-table difference's -0.03189, c198's relative error 0.95 to 0.51. Level 2's TABLE path (2026-10-30): its turn rows read the same calibration sites off the Fitting's MuJoCo model, so `_level2.turned_frame_sites` turns `model.site_quat` the same way (on a toy equal exactly, red 0.016 on the link side) and `table_mixed` (one routine for both levels, the level's turned gradient given) takes lowered^T of level 2's differenced gradient off the block (saved <npz>.table2.npy): heavy_kimodo c198 LeftShin joint row -0.0152 against fd -0.0129 (was -0.0048), RightLeg 0.0146 against 0.0140 (was 0.0211), LeftFoot -0.0139 against -0.0113 (was -0.0013); c198's relative error 0.51 to 0.18, c201's 0.50 to 0.25; level 2's part 9.7 s. Not yet carried: the sizing scales.
- `_check_columns.py` lays `level1.layout(..., ends=tuning.ended(groups(), MIDDLE_CENTRES))` as `python -m motor.level1` does (B3h, 2026-10-30): 263 entries on depth1 (147 link, 51 trust, 63 centre, 2 global; 200 without the centres); the (54, 263) blocks of mean_kimodo, heavy_kimodo and tall_kimodo finite (largest 0.051, 0.049, 0.059; mean's every column non-zero, centres' largest 0.029), 207, 206 and 203 s a body (R_q 19-21, R_c 23-24, level 2 build 20-23, level 2 factor 35-46, level 2 mixed 48-54: 2 x 263 gradient calls); the 200 shared columns equal the earlier 200-entry blocks to 0.073 % (heavy) and 0.10 % (tall) of their largest. `_check_columns` tapes R_q and R_c off one `joined_measured` call (B3i, 2026-10-30): heavy_kimodo 168.6 s (R_q and R_c 17.6, level 2 build 11.9, factor 32.8, mixed 47.6; load-dependent), its block equal to the two-call run's to 0.23 % of its largest (row 14, column 4, PSIS_l link, the entry earlier route comparisons also put largest), median column 2.1e-5. Earlier: `_check_columns.py` (2026-10-30, not yet run by the test): `adjoint_rows`' steps one by one over EVERY entry of `level1.layout(joints=set())` (200 on heavy_kimodo's depth1 set) on `taped_sites(fitting=, constants=)` and `picked_columns(ends=ends_of(...))`, timed, the block saved to an npz. heavy_kimodo: (54, 200) finite, 527 s: taping R_q 55, R_c 111, level 2 build 20, level 3 factor 0.25, products 0.57, level 2 factor 64, level 2 mixed 221 (526 `problem_at` rebuilds, 0.4 s each), solves under 0.1 s. Not yet checked against `_check_chained`'s link column. `_level2.sited_problem_at` (B3g, 2026-10-30): level 2's `problem_at` moving one built Problem in place (the Fitting's base marker sites and the place costs, `goal_weights`, off `picked_columns` about `trusted`), no rebuild: level 1's table moves no calibration (0 of 200 entries, measured), so the turns and points are theta-free; `_check_columns` uses it: its J^T r change equals rebuilt Problems' to 2e-13 (two links) and 1.2e-4 (end weight, the trust's exponential at a 1e-3 step); heavy_kimodo's block equals the rebuilt run's to 0.22 % of its largest entry, level 2's mixed term 31 s (was 221), the body 192 s (was 527; R_q 16, R_c 19, level 2 factor 64; load-dependent). `_level2.level2_arrow` (B3g, 2026-10-30): level 2's arrow Hessian off J and r, no gradient call per constant: a frame's couplings its own rows' J_c^T r differenced over the pose steps (all frames together), the corner J_c^T J_c (the marker offsets enter linearly, second-order term zero), only the inside joints' slots differenced; held entries masked to a unit row and column as `Pinned`; on the toy it equals `arrow_hessian` to 1e-6 (red 0.41 with J_q^T J_c couplings). `_check_columns` factors level 2 with it (`--against-differences` also runs `arrow_hessian` and prints each block's gap).
- `TapedMeasures`' rows all on the card (2026-10-31): each backward pass seeds, runs the tape back, gathers its rows
  into a card array and zeroes the grads by launches alone, the first pass eagerly and the rest one CUDA graph
  replayed (`_rows`); the skins' rows come off their links' frames (`_link_frames`: place and turn columns, 12
  entries a link, so a frame's passes are 12 x its used links, not its bone points), each bone point's row the
  depth's gradient (outside x the unit off its closest skin point) through place + turn @ local (`_Skins.rows_of`).
  tall_kimodo's block at the base set (scratch gpu2/block, env1 beside it at 99 % card): R_q and R_c 39.3 s to 2.1 s
  (8,233 whole-tape passes before), the block within 3.9e-5 of the old one's (two old runs differ by 5.6e-5 to
  6.7e-5, largest 0.106); the toy test's rows equal differences as before (passes 2 x 3 + 2 + 12 x 3; red with the
  slot not moved on, or the turn columns' term dropped).
- `_check_columns.py` runs one BODY's cases (2026-10-31): the body's constants (`_real.body_constants`) and level 2
  (built, sited check, factored) once from all the given clips, then each case's level 3, taping and solves. Before,
  `_evaluation.blocked` ran it once per case, and `_case.prepared` lays the recordings of the cases it is given, so
  each block solved level 2 from that ONE clip while the evaluations (`measured_many`, one body's every clip) solve it
  from seven: the hybrid's exact columns were the derivative of another function. Measured on tall's seven cases at
  the gate's base set against central differences of the seven-clip evaluation (scratch gpu2/fd7, mv/big's 25 sets:
  STEP 0.4 and 0.2 on columns 0, 3, 261, 262): the one-clip tall_kimodo block 48 to 93 % off on every column, its base
  rows 0.476 off the evaluation's (largest 1.74); the seven-clip blocks' base rows within 8e-4, columns 0, 261 and
  262 within the differences' own STEP-to-STEP/2 spread (c0 0.3 to 2.5 %, c261 0.16 to 0.69 %, c262 3.3 to 6.9 %
  against 4.4 to 10.2 %), c3 (a trust, the differences 3 to 43 % apart between their two steps) 10 to 55 %. Given one
  case it equals the old per-case block (8.7e-5 of 0.106; two old runs 6.7e-5 apart). Tall's seven blocks in one
  process 210 s on the loaded PC (env1 beside it), the first case 58 s, later ones 15 to 44 s. `per_frame_model` adds
  each copy as its own world: in one world Newton's finalize tested every shape pair across all copies (~9 s of a
  block under cProfile), the block within run noise.
- Gate on seven clips a body (2026-10-31, scratch gpu2/gate7/gate7f.py, fit-l1 d63466b5 + bf9b7f89's sets): the
  earlier passes used one-clip references, the function no evaluation measures. References now as `measured_many`
  builds them (mv's small and big step sets on heavy, tall and mean's seven clips; rows every clip's, blocks
  `_check_columns` per body), the rule the same with one addition: a central difference whose two sets hold level 2
  on another active set than the base (an unknown reaching or leaving its bound, level 2 re-solved at base and
  +-0.05 .. +-0.4, scratch gpu2/c3) differences across a kink and is not judged against; where every central does
  (mean c261: a frame coordinate held at its bound at the base leaves it by +0.05), the second-order one-sided
  difference on the side that keeps the base's set. GATE PASS: every non-centre column within 0.28 to 2.3 % of its
  lowest-error reference (c0 1.1 to 2.3 % under floors 1.3 to 2.6 %; c3 0.44 to 0.69 %; c261 0.30 to 0.41 %; c262 0.44
  to 0.89 %), every step cosine 1.00000. Two causes were found and fixed on the way: level 2's told axes picked by
  the pivoted QR (bd27af2e) and the skin meshes built without `support_winding_number` (d63466b5); the kinks left
  are level 2's bounds (MARK_MOST, the sampled frames' joint ranges), real and one-sided-differentiable, so the
  implicit columns are the base's active-set derivative.
- An inner fit whose gradient exceeds the tolerance raises `Unconverged`: the caller reports that body, never uses it.
- `Body` is one tuning body's inner problem at its optimum; `stacked_jacobian` is level 1's whole Jacobian in
  `level1`'s row order (every body's rows, then the prior's), every body checked first (`refused`) and each one stopped
  unconverged named in one `Unconverged`, never used.
- `_taped.py` (`TapedSites`, Newton's Python only, never imported by `__init__.py`): one frame's level 3 sites cost on
  the card, its pose gradient by Warp's tape through Newton's eval_fk, in `Body`'s callable shape (`gradient`,
  `residuals`, site offsets the outer unknowns). Toy chain (4 hinges, 3 weighted sites): equals central differences of
  its cost to 9.2e-5 of the largest entry (2026-10-30, float32). Turn rows (level 3's link-frame turns, the card's own
  `_turn_error` loaded by path) are in its cost and checked the same way (2026-10-30). MyoFullBody's couplings (`couplings=`:
  the pose is the free coordinates, each follower its rest plus polyval of its leader's move, as `fit/_card/_project.py`)
  are on the tape, checked the same way and against the uncoupled cost at the hand-expanded pose (2026-10-30). Level 2's
  constants (`constants=`: free sites' moves off their landmarks, inside joints' place moves in joint_X_p) are inner
  unknowns after the pose, their gradient off the offsets' and joint_X_p's tape grads, checked the same way on the toy
  (2026-10-30). A body batched per frame is one model holding a copy of the body per frame (one eval_fk and one
  launch for every frame): the pose is every copy's in turn, the sites every copy's, and level 2's constants given as
  rows (frames, count) of each copy's free sites and inside joints, every copy taking the same moves, their gradients
  summed; checked on two copies of the toy chain the same way (2026-10-30). `trusted=True`: each site's trust (level 1's landmark
  weight) is an outer unknown after the offsets, replacing `weights` at every evaluation; checked on the toy (same rows
  as fixed weights, doubled trust doubles its rows, pose gradient equals central differences) (2026-10-30). `ends=k`
  (with `trusted`): the last k sites are the group ends, their offsets the group-end centres' moves (left and right each
  its own site), and the outer unknowns after the offsets are the landmarks' trusts, "end weight", "marker goal": each
  site weighs sqrt(goal * trust / sum), an end's trust end weight times the landmarks' mean (`fit.fitting`); checked on
  the toy against hand-computed weights and a doubled goal (2026-10-30). The outer rows are still the sites', not
  `level1.case_residuals` (gap 2); its reducers are in `__init__` (2026-10-30): `distance_rows` (per-frame |d| and
  d|d|), `rms_row`
  (mean(v dv) / rms, the skin's `depth_mm`), checked against differences on a toy. `case_rows` (2026-10-30) assembles one case's rows (every row a root mean square since B4g, 2026-10-30: joints and turns over their frames, as `case_residuals` reads m.json's "per joint rms mm" / "per group rms deg"; the median's middle frames swapped under a step in 23 of 36 measured cases, so level 1 tunes the RMS and m.json still reports the median; `median_row` is now used by no row)
  and derivative rows in `level1.case_residuals`' order and scale (JOINT_SHARE, SCALES, sqrt(share / count), mm) from
  per-frame joint differences, turn errors and skin depths with their rows; equals central differences of
  `case_residuals` on a toy case. `_measures.py` (`TapedMeasures`, Newton's Python only, 2026-10-30) tapes the
  per-frame joint differences (TO_OWN @ the joint centre, a MIDDLE one the mean of its parts, minus SOMA's joint) and
  each group's turn degrees (`_turn_error`'s length, the frozen offset in the link frame) off a `TapedSites`' eval_fk,
  as rows of the pose, off one recorded tape: a frame's entries move only its own copy's pose block, so one backward pass seeds the k-th entry of every frame at once and each row keeps its own frame's block (passes = a frame's most entries per output, not one per entry; 2026-10-30, the toy's 11 asserted); on three copies of the toy chain, fed through `case_rows`, they
  equal central differences of `case_residuals` to 1 % of the largest entry. Skin depths (`skins=`, 2026-10-30): each
  region's bone points (link, local point) per frame against that frame's posed SOMA skin, `fit/_skin.marks_kernel`'s
  measure; the closest point and side found off the tape (`record_tape=False`: SOMA does not move with the pose), the
  distance to it taped, so a row is the unit normal's; checked the same way on a box skin per frame. The Newton runs are
  `_check_taped.py` and `_check_measures.py` (run by path from the test). Still to tape: rows over level 2's constants
  (only the pose's today). `_outer.py` (numpy, 2026-10-30): `site_unknowns` maps level 1's
  unknowns onto one frame's `TapedSites(trusted=True, ends=...)` outer unknowns (`level1.applied`'s links and
  e^(LOG_UNIT*u) trusts and globals, each group end's centre move turned into its end site's link frame) and
  `site_derivative` is its derivative, the chain rule from taped rows to level 1's; checked against `applied`,
  `offsets` and central differences on a toy table. `picked_columns(names, picked, ...)` (2026-10-30) is `site_derivative`'s picked columns over one frame's level 3 site offsets laid in `names`' order (a name not in the table zero; with no `ends` trust, centre and global picks refused; with `ends=[(own, {part: turn})]`, the last names the group ends, the layout `TapedSites(trusted=True, ends=)`'s: every offset, the non-end sites' trusts, TAPED_GLOBALS, 2026-10-30; an end is moved by every centre part that moves it, a middle end (mid_cervical: C7_T1 and C0_C1) by two and a part by every end it moves, each part's turn its rotation into the end's link frame times its share, checked on the toy with a middle end sharing a part, red with only the first part laid, 2026-10-30), checked on the toy against `site_derivative`'s rows at level 1's start; `_check_chained.py` takes its link column from it. A batched body's copies are `TapedSites(copies=)` (2026-10-30): the sites
  copy by copy, `outer` one frame's (its offsets, then its trusts) laid on every copy, each copy's last `ends` sites its
  ends and its weights its own frame's (`np.tile`); on two copies of the toy chain its rows equal each copy's single-frame
  rows and its gradient central differences (all gaps under 7.5e-5 of the largest entry). `outer_gradient(inner, outer)` (2026-10-30) is d cost / d outer off the same tape: offsets.grad summed over the copies, then (`trusted`) weights.grad summed over the copies through `_weighed`'s Jacobian transposed (`_weighed_back`, closed form); on the toy's group-end and two-copy sites it equals central differences of the cost over every outer unknown to 2.0e-5 and 1.7e-5 of the largest entry (red 0.14 with the trusts' sum term dropped). It is what level 3's `products` hook differences: `level3_body(..., columns=)` (2026-10-30, `placed`'s linear columns) gives the Body `products(inner, outer, weights)`, each weight column's row the derivative of (columns^T outer_gradient, then the constants' gradient) along w (`directional_rows`, +-step/|w| scaled back by |w|), two outer gradients a column whatever theta's size; on the group-end toy chain it equals w^T `mixed` to 4.4e-4 of the largest entry (red 0.61 without the |w| scale back). Not yet run on a real body. Its step on a real body (B4i, 2026-10-31, heavy_kimodo, against level 3 re-solved alone by the card): the float32 outer gradient's noise grows as 1/step, so products at 3e-5 / 1e-4 / 3e-4 / 1e-3 put level3[:, 0] 7.8 / 2.0 / 0.95 / 0.63 % and D_c[:, 241] 13.1 / 2.9 / 1.08 / 0.41 % off (the arrow's step, 3e-5 to 1e-3, moved them under 0.4 %); `_check_columns` passes STEPS[1] = 1e-3, the heavy gate's 2.7-2.9 % c0/c3 gap.
- **Level 1 tunes on level 3 without skin rows** (#70, 2026-11-01, the coordinator's decision; `fit/CLAUDE.md`):
  with them level 3 jumps between minima on a few frames under small moves of level 1's unknowns, so its gradient
  could not be checked. `_evaluation.SKIN_ROWS` (False) keeps them out of `_real.solved_rows` and `taped_sites` (no
  `skin=`, `hold_skin` a no-op) as out of the evaluation's sets and blocks; the gate runs on what it ran on before.
  The stage (`motor.run.clip_angles`) holds them as the final per-frame fit. The two bullets below (the taped skin
  rows and their held features) are kept for later and checked by `_check_taped` on toys only.
- **Level 3's cost holds the skin** (2026-11-01): `TapedSites(skin=)` (`_real.skin_rows`: the clip's bone points copy
  by copy, each frame's posed skin, `fit._skin.skin_cost`) adds 0.5 sum (c d)^2, the closest point and side found off
  the tape (`_SkinRows.find`), so its taped gradient is the unit's and `arrow_hessian`'s differences of it carry the
  skin's bend; level 2 holds no skin rows (`fit/CLAUDE.md`), so its Body is as before. R_theta stays zero and no
  level 1 unknown moves the skin's weight. `_check_taped.py`'s skin case: the gradient equals central
  differences of the cost on a box skin (some points out, some in).
- **The skin's closest features are held at level 3's solve** (2026-11-01; `TapedSites.hold_skin`, called by
  `_real.taped_sites` at the solved rows): each bone point's closest feature is the solver's own (`fit._skin.apart_of`
  through `SkinMeshes.apart`: the float64 nearest of the query's face and its corners' rings), and once held its
  depth is the one to that feature's plane, line or corner (its projector times the offset from the held closest
  point), so the tape's cost is the solve's smooth piece. Found again at every evaluation, a point 1 to 9 mm out in a
  crease switched its nearest skin sheet (up to 32 mm across) between pose steps 5e-5 apart: genuine kinks of the
  distance, found by brute force in float64 too, not a float32 miss. `arrow_hessian`'s central differences then
  read those jumps: along a random pose line the gradient's slope sat at 6.8 but fell to -2 to -4 at 20 of 80 steps,
  and the implicit pose motion on heavy_kimodo frames 40-45 (level 3 alone, the ASIS_l site's y moved, against the
  card re-solved; scratch `/tmp/skinl23/l1g`) was 0.20 / 1.44 / 0.13 at inner steps 1e-5 / 1e-4 / 1e-3 against the
  re-solve's 0.090 (gap 1.2 to 16). Held: the slope 6.8 to 7.1 at every step, the motion 0.0900 to 0.0902 at every
  inner step, 2.5 % off the re-solve at site step 3e-3 (scale 1.002; frames 0.5 to 5.5 %), 12.7 % at 1e-3 (the
  re-solves' own noise: 1e-3 and 3e-3 differ by 12 %) and the 1e-2 re-solve jumps to another minimum on two frames;
  without the skin rows the same case is 0.1 to 0.6 % off. Level 3's gradient at its solve is 2.5e-5 with the skin
  (1.1e-6 without): its judged steps stop there, about 3e-6 rad off a stationary point at the skin's curvature, too
  little to move the derivative. The fold mask is the solver's (`skin_rows`' kept copies), and the card's level 3
  has no skinless first-frame pre-solve (mink's `Frames.fitted` only), so there is none to mirror. `_check_taped.py`'s
  crease case: a point 1 cm out of an L prism's inner crease, just off its bisector: held, H's columns at steps 1e-3
  and 2.5e-4 equal to 1.0e-4 of the largest; found each time 0.81 apart (red with `hold_skin` not holding).
  Frames 0-5 and 100-105 the same way: 2.4 % and 2.2 % off at their best re-solve step (scale 1.000 and 1.001), the
  re-solve jumping on single frames at 1e-3 (0.98 on one). The hybrid gate on the same sets (scratch
  `/tmp/skinl23/gate/held`) moved from 7.6 to 25 times off to 0.15 to 0.93 off, tall's and mean's step cosines pass
  (tall -0.245 to 0.996), heavy's does not (-0.962 against 0.989), and every column but mean c0 still fails: the
  references are 7 to 91 % apart among their own steps, and the globals (c198, c199) stay 15 to 20 % off where the
  references agree to 7 to 13 %. Still open: level 3 with the skin is not a smooth function of its inputs on a few
  frames: heavy_kimodo's solve by `_real.solved_rows` against the evaluation's own (`measured_many`, the same set and
  one clip; Sets and one Clip give the same rows bit for bit) differs on 10 of 136 frames, 0.052 rad on frame 28,
  where without the skin the two were within 1.46e-5.
- `_bodies.py` (numpy, 2026-10-30): the real body's pieces for `TapedSites`. `copied_couplings` turns the card's
  projection fields (followers, leaders, rests, polys, frozen, MuJoCo coordinates) into `couplings=` for a model
  holding one copy per frame (joint_q copy by copy, the pose every copy's free coordinates: not followers, not
  frozen); a follower of a frozen leader stays at its solved value, a follower led by a follower and a coupled or
  frozen root coordinate are refused; `pose_of` the solved rows' pose. Checked on a toy of two copies: the map
  gives back the solved rows and keeps a coupling under a moved pose. The free root's turn (2026-10-30): `RootTurns(pose,
  per_copy)` charts each copy's 4 turn coordinates as 3 tangent dofs ((q0 + E w) / |q0 + E w|, E `tangent_basis`,
  w = 0 at the solved pose), so H has no direction along the quaternion's norm; `full` gives `TapedSites`' pose,
  `pulled` the chart's gradient from the full one; checked on two toy copies against central differences.
- `_real.py` (Newton's Python only, 2026-10-30): one real tuning body's `Clip` set up as `evaluation/_card_batch`
  does (`set_up`: `_case.prepared`, the sizing, level 2, `_clip.for_fitting`) and its clips' rows solved in one
  `Sets([clip]).angles` batch, Newton's order (`solved_rows`). heavy_kimodo at depth1's base set (`_check_real.py`, its
  test run only when `MOTOR_ADJOINT_REAL` names the inputs): 136 frames x 129 coordinates, the largest gap to the card
  solve's own angles 1.46e-5, 19.4 s. The per-frame model (2026-10-30): `per_frame_model(fitting, path, frames)` the
  person's file built as `for_fitting` builds it, copied once per frame (`add_builder`, requires_grad);
  `frame_couplings(clip, rows)` its `couplings=` off `clip.projection`. Checked in `_check_real.py`: eval_fk at the
  rows' pose (`pose_of`, `RootTurns` full(reduced()), followers written by `_taped._Couplings`) against the clip's
  own model at each row, heavy_kimodo 136 copies x 155 bodies, largest body_q gap 1.43e-6, 9.5 s (zeroed
  polynomials: 0.32). `taped_sites(clip, model, rows, targets)` (2026-10-30): level 3's whole card cost on the per-frame model as `Clip.optimizer_for` lays it (marker sites at site_pos with place costs, turn rows at site_quat with the turn cost, copy by copy, `frame_couplings`), wrapped in `Body` over `RootTurns`' chart in `_check_real.py`: at heavy_kimodo's solved rows its largest gradient entry was 4.12e-3, all of it on coordinates the card's active set holds at their bounds (49 frame coordinates; the interior's largest 1.35e-6, median 2.3e-8; a 1e-4 random move of the pose gives 4.2e-3). `taped_sites(..., fitting=)` (2026-10-30) tapes the weights too (`TapedSites(trusted=True, ends=)`, `trusted_outer`: the fitting's `fit.END` marks the ends, the outer the offsets, the landmarks' trusts, end weight (the ends' trust over the landmarks' mean) and the markers' goal); asserted by the real body test: its rows equal the fixed weights' at the solve. `ends_of(path, scales, segments)` (2026-10-30) gives `_outer`'s `ends` for the real body: [(own, {part: turn})] in `fit.fitting`'s end order, own `end_site`'s local point, each centre part's turn its weight times R_holder^T R_body times its body's scale at the model's rest; asserted by the real body test against `end_site` re-run with each part's local moved by 1e-4 on each axis. `bound_held(clip, couplings, rows)` (2026-10-30) masks those entries (within HELD = 1e-5 of a `clip.reduction` bound) out of `RootTurns`' reduced pose, so the inner optimum fixes them there; with them dropped `refused` is empty at tolerance 1e-5 (asserted by the real body test). `_bodies.Pinned` (2026-10-30) keeps the held entries in the pose instead, read at their solved values with the unit spring inner - solved as their gradient (zero at the optimum, a unit row in H, no outer mix), so every frame's block keeps one size and the Body is frames=136 x (per copy - 1); on the toy its implicit Jacobian equals the one with the held entries dropped. `TapedMeasures`' rows are over the FULL pose (`measured` takes `RootTurns.full`; heavy_kimodo 5168 = 136 x 38 free coordinates, the chart 136 x 37): `RootTurns.pulled_rows` takes them into the chart and `Pinned.rows` zeroes the held columns before they meet the Body's H (toy: rows equal differences through the chart). `soma_of` (scales, SOMA's segments, every clip's worlds) and `joint_parts` (2026-10-30) give `TapedMeasures`' joints on the per-frame model (CENTRES' bone and local point times its scale, a MIDDLE one the mean of its parts, links shifted copy by copy); at heavy_kimodo's solved rows its 22 joints' |difference| equal `motor.following.centre`'s in MuJoCo to 6.5e-6 m (largest miss 51.9 mm), asserted by the real body test. `turn_groups` (2026-10-30) gives its turns (FRAME_BODY's link per copy, the frozen table folded into SOMA's side, TO_OWN.T @ the world's turn @ frozen_turn): at heavy_kimodo's solved rows its 23 groups' degrees equal `fit/_card/_measure.turn_errors`' to 2.75e-3 deg (largest 29.2 deg), asserted by the real body test (under 1e-2). `skin_parts` (2026-10-30) gives its skins (`fit/_skin.bone_meshes`' kept vertices moved off their geom into the body frame, scored regions with the hand as one, `posed_skins` on every EVERY-th frame, the worlds taken as one clip): at heavy_kimodo's solved rows its 9 regions' 114016 depths equal `fit/_card/_measure.outside_marks`' to 1.05e-5 m (largest 56.2 mm), asserted by the real body test (under 1e-4). Level 2 is not a stationary point of level 3's cost (2026-10-30, code read): `fit/_constants.staged` solves the constants with their own poses on the SAMPLED frames only (`sampled_targets`), MuJoCo's weights, a prior row per constant, MARK_MOST bounds and a told mask; so the constants are outer to this Body and their derivative is chained (case (a)): dc/dtheta from level 2's own stationarity, then dq/dtheta = -H_qq^-1 (g_q,theta + g_q,c dc/dtheta). `chained_jacobian(level2, level3, outer, ...)` (numpy, 2026-10-30) is that chain: dc/dtheta by `implicit_jacobian` on level 2's Body (its sampled poses then c, the untold and bound-held entries pinned by `Pinned`), level 3's Body over the poses with (theta, c) its outer point, R_theta + R_c dc/dtheta + R_q dq/dtheta; on a toy (4 sampled frames, 3 level-3 frames, one untold constant) it equals central differences of both levels re-solved to 1e-4 of the largest entry. `constant_motion` (2026-10-30) is dc/dtheta alone, minus the constants' share of H^-1 dg/dtheta (level 2's rows [0 | I] exactly, no residual call); `chained_rows` is `chained_jacobian` with level 3's rows (R_q, R_theta, R_c) given, on the toy with hand-written rows equal to the same re-solved differences. `_level2.py` (numpy, 2026-10-30): `level2_body(problem_at, jacobian, solved, kept, outer)` is level 2 as a `Body` off a `fit/_constants.Problem` (constants first, then each frame's leading coordinates; permuted to poses then constants, `to_body`/`to_problem`), its gradient J^T r of `jacobian` (`_card._level2.jacobian` in use), the untold (not in `kept`, `told`'s indices) and the within-HELD-of-a-bound entries pinned by `Pinned`; on a toy constants-first problem (an untold constant, a pose coordinate held at its bound) `constant_motion` on it equals differences of the bounded re-solve to 1e-4. `_real.problem_at(applied, folder, cases, saved, path, given)` (2026-10-30) is that Body's `problem_at` on a real body: `applied(outer)` the set's (table, weights) at level 1's point written into `folder`, the `Fitting` and sampled targets read again (`body_unfitted`, `sampled_targets`), the Problem about level 2's solved sampled angles `path` and constants `given` (both fixed); `level2_free` is `constants_on`'s free markers. `level2_body` keeps the last Problem it built and rebuilds it only when level 1's point moves (2026-10-30), so H's columns (inner steps at one point) cost no `problem_at` call: on the toy with two outer unknowns `constant_motion` builds 5 Problems, not 14; on heavy_kimodo that is 1 + 2 x theta columns in place of ~746. `_real.level2_solved` (2026-10-30) runs `staged` as `constants_on` does and keeps its solved angles; `_check_level2.py` (run by the real level 2 test) builds `level2_body` on `problem_at` at that solve, `kept` from the exact host Jacobian at the solve's start: heavy_kimodo, 30 sampled frames, width 37, 336 constant slots, 76 entries pinned, its largest pinned gradient entry 1.71e-4 at the solve against 0.104 at the start (1.6e-3 of it; asserted under 1e-2), 23.5 s. `_check_motion.py` (run by the real constant motion test) puts `constant_motion` on level 2 at its float64-settled solve (staged's polish) against central differences of level 2 re-solved at marker goal +-0.1, on the told, unpinned slots off their MARK_MOST bounds: under 2 % of the column's largest entry (heavy_kimodo, 2026-10-30, the link, trust and marker goal columns: 0 of 265 slots over 2 %, the largest gap 0.28 %); the base Problem off the base solve's own fitting, constant_motion's first build that one: 99 s, under the 2 minutes). `--entry=<index>` (2026-10-31) binds another `level1.layout(joints=set())` entry instead and the JSON also gives the told slots at a bound or pinned (largest re-solved and implicit move) and the first mark's three slots: heavy_kimodo ASIS_l link (entry 0) at step 1e-3, ASIS_l's x and z held on MARK_MOST move 1.9e-14 and 1.6e-13 re-solved against 0 implicit (the bound is the link's, held right), 265 off slots, the largest gap 6.8e-5 against a top of 4.0e-4 (7 slots over 2 %), the bound slots' largest re-solved move 8.5e-5, 177 s. At step 0.1 and 0.05 (2026-10-31, b4q) the same column's largest gap is 1.1e-6 and 3.2e-6 against a top of 4.05e-4 (0.28 % and 0.80 %, 0 slots over 2 %), the bound slots' re-solved move 1.5e-5 and 1.9e-5, ASIS_l y -2.70e-6 and -2.71e-6 re-solved against -2.68e-6 implicit: level 2's constant motion on the link column is right, the 1e-3 gaps were the re-solve's own noise. Level 3 alone on the same column (2026-10-31, b4r: level 3 re-solved by the card with level 2's constants frozen, the ASIS_l site moved by its column, R_full @ dpose against `_check_columns`' saved level3[:, 0]) is 1.55 % off at step 0.1 and 1.98 % at 0.05, scale 1.0004 and 0.996: level 3's theta path (H3^-1 g3_(q,theta), its held set) is right too, so heavy c0's 2.7-2.9 % gate gap lies in level 3's constants part times dc/dtheta, or in the told slots level 2 holds at a bound that a re-solve moves (1.5e-5 against 0, 4 % of the column's top). Measured next (b4s): the block is level3 + D_c dc/dtheta to 0.036 % (|level3| 0.0043, |D_c dc| 0.0112, the inside joints' share 0.0093), and putting the re-solved dc in place of the implicit one moves it by 2.7e-5 against a 3.8e-4 gap (bound slots 1.9e-5): the held slots are not the cause; what is left is D_c on the inside joints (R_c, checked on real rows only before they became root mean squares, or level 3's c path) or the gate's own finite difference. R_c on the RMS rows (2026-10-31, b4t: `_check_rows` on the four inside-joint slots D_c dc/dtheta weighs most, 241, 333, 330, 281; slot 241 alone 0.0079 of the inside joints' 0.0093) equals `case_rows` of central differences at step 1e-4 to 0.20 % of the largest entry (per column 0.20, 0.09, 0.26, 0.01 %), 59 s: R_c is right, so what is left is level 3's c path (lambda^T g3_(q,c)) or the gate's finite difference. Level 3 alone on slot 241 (2026-10-31, b4u: inside joint 0's Newton joint_X_p, axis 1, moved +-1e-3 and +-5e-4 on `clip.model` before `Sets`, re-solved by the card, R_full @ dpose + R_c[:, 241] against `_check_columns`' D_c[:, 241]) is 2.92 % and 2.91 % off (|D_c| 19.46, |R_c| 43.5, the pose part 31.8 cancelling most of it; the pose part itself 1.79 % and 1.78 % off, scale 0.999), the same at both steps, so not the re-solve's noise: level 3's implicit pose response (H3^-1 times g3_(q,c), here as on the theta path's 1.6-2.0 %) is about 1.8 % off and the constants' cancellation lifts it to the gate's 2.9 %. Prime suspect: H3 and g3_(q,c) are `arrow_hessian`'s central differences of the float32 taped gradient (the H3 check read 2.95 % at its own eps), not the c columns' joint_X_p gradients alone. `_real.level2_constants(fitting, model, frames)` (2026-10-30) is `TapedSites`' `constants=` on the per-frame model: level 2's free marks (`level2_free`, copy k's at k x len(place_sites) + mark) and inside joints (the Newton joint into each `fitting.inside` body, found on the first copy), in `fit/_constants.Problem`'s slots' order, moves relative to the model as built (0 at level 2's solve). `_check_constants.py` (run by the real constants test): on heavy_kimodo's solved rows, 80 free marks and 32 inside joints (336 slots), its pose part equals the constant-free gradient to 5.6e-9 (largest 4.1e-3) and its constants' gradient on its 8 largest entries equals central differences of the cost to 4.2e-5 of its largest entry (step 1e-4 m; 5.5e-6 at 1e-3), 51 s. `_bodies.level3_body` (2026-10-30) is level 3 as a `Body` over the poses (`RootTurns`' chart, `Pinned`'s held entries) with its outer point (theta, c): theta level 1's unknowns, `placed(theta)` the taped site outer, c level 2's moves, so `mixed` over it is g_q,theta then g_q,c (theta added 2026-10-30, on heavy_kimodo with theta the site offsets' moves, g_q,theta over the 7 picked free marks' own site offsets equals their g_q,c columns to 1.85e-3 of the largest entry, a free mark's move being its site offset's): on heavy_kimodo, its 8 largest constants' columns (5032 x 8, step 1e-4) equal the constants' gradient differenced over the 8 largest free pose entries (H's symmetry) to 3.0e-4 of the largest entry (0.073), held rows exactly 0, in the real constants test (40 s). `TapedMeasures.joined_measured` (B3h, 2026-10-30) gives `measured`'s and `constant_measured`'s rows off one tape and one set of backward passes (each pass reads both gradients; on the toy equal to the two calls exactly, the same 11 passes as one of them; red with its split's columns swapped); `_check_columns` does not use it yet. `TapedMeasures.constant_measured` (2026-10-30) gives R_c's rows: every measure's rows over level 2's moves (the `TapedSites`' constants, per frame), off the same one-pass-per-k-th-entry tape, each frame's row its own copy's inside joints' joint_X_p grads, a free mark's columns zero; through `case_rows` (no `frames=`) on three toy copies (one free mark, one inside joint) they equal central differences of `case_residuals` to 1 % of the largest entry. `_check_rows.py` (run by the real constants rows test) puts R_c on heavy_kimodo: `constant_measured` on `taped_sites(constants=level2_constants(...))` through `case_rows`, its largest columns against `case_rows` of the per-frame measures' central differences at the taped medians' frames: on heavy_kimodo (3 inside-joint columns, step 1e-4 m, largest 35.4) 1.8e-3 of the largest, 49 s (2026-10-30); with the medians free to swap frames the gap is 0.20 (joint rows: a move of every frame swaps the median's frame, so level 1's median rows are only piecewise smooth in the constants). Red before: a skin point's rows read off its skin frame's index (skins are on every EVERY-th frame) in place of its link's copy, 1.57; `_Skins.frame_of` is now the link's copy. `_check_chained.py` (run by the real chained rows test, 2026-10-30) puts `chained_rows` on heavy_kimodo: one link entry (the first moving a placed solver landmark, ASIS_l), level 3's `placed(theta)` its site offsets plus `_outer.site_derivative`'s column, against `case_rows` of both levels re-solved (`set_up` plus `solved_rows`) at +-0.1, the base medians' frames fixed (the median's derivative where it is smooth; its kinks are an objective matter, level 1 to tune a smooth summary): 0.48 % of the largest entry (0.012), 366 s (implicit side 261 s), so the test is real-only (`MOTOR_ADJOINT_REAL`, timeout 600). Not yet: the full 336-column g_q,c with every theta column. The real body test pulls `case_rows`' derivative (54, 5168) through `RootTurns.pulled_rows` and `Pinned.rows` to R_z over the Body's inner unknowns (54, 5032), held columns zero. `measured()` (2026-10-30) returns each row as its own frame's pose block only (joints (frames, 3, block), turns (frames, block), skins (depths, rows (points, block), each point's frame)); `case_rows(..., frames=)` lays them into the whole pose (`spread` for joints and turns, `rms_row`'s `point_frames` summing a skin's rows per frame), so heavy_kimodo's skin rows are 114016 x 129, not x 136 x 129 (checked on the toy; not yet run on the real body).
- The test's toys (the two-level and chain problems, the constants-first Problem, a toy case and its nudged
  differences, a landmark table) are `_toys.py`, the run of a Newton check script by path (`newton_ran`, `real_inputs`,
  `last_json`) `_runs.py` (test support only, never imported by the modules; 2026-10-30: test 300 lines, `_toys.py` 300, the pinned test's dropped-pose Jacobian `held_dropped_jacobian`, the outer map's expected values `site_outer` and differences `site_outer_differences`).
- Built and checked on a toy only (2026-10-30, five tests, 1.2 s); `../__init__.solved(exact=)` takes `stacked_jacobian` (its test, 2026-10-30). Not yet wired: the card gradient (Newton eval_fk on
  a wp.Tape for level 3, level 2's constants) as each `Body`'s callables, `solved`'s Jacobian switch to it, the gate on heavy_kimodo, tall_kimodo and
  a third tuning body against `_differences`, and the 70-case timing.
- Gate floor rule (B4j, 2026-10-31, scratch b4m/gate.py): a column passes within max(2 %, the quarter~eighth step
  gap), judged against the reference with the lower estimated step error (noise sigma from each row's fourth
  difference of the five points, var 70 sigma^2, central noise sigma/(sqrt2 d); truncation the rest of the gap, the
  quarter's 4x the eighth's); the step cosine's bar is min(0.99, the references' own cosine, fd eighth vs fd quarter,
  centres included). After 11e0ef1c: heavy and mean pass; tall FAILS: own cosine 0.996 (so the bar stays 0.99),
  hybrid vs fd eighth 0.9886 (vs fd quarter 0.9981); c0 judged vs the eighth (step error 3.3e-5 vs quarter 4.1e-5,
  |c0| 5.9e-4) 9.3 % against a 7.7 % floor. Two steps cannot settle a column this small: it needs a third step.
- Gate with a larger step pair (B4j, 2026-10-31, scratch b4w/gate.py): tall re-fit at +-STEP and +-STEP/2 (25 card
  sets, 7 min); each column judged against the lowest-error of the four centrals (d = STEP/8 .. STEP; noise
  sigma/(sqrt2 d), truncation a d^2 from the two largest), floor the gap to the next-best; step cosine hybrid vs the
  best-reference fd step, bar min(0.99, best vs next-best). GATE PASS on all three: tall c0 3.0 % vs c.2 under its
  5.4 % floor, c3 1.7 % vs c.2, cosine 0.99991 (own 0.99922); heavy 0.99597, mean 0.99667. `_check_columns` saves
  the base rows (`rows`, case_rows' values) beside the block, for the rows-vs-`level1.case_residuals` check.
- Gate on the movable MyoFullBody (739961a2, 2026-10-31, scratch scratch adjoint/mv: the same gate.py, its sets on the
  remade seeds card/build/movable/seeds, every body at STEP/8 .. STEP and a third pair 2 STEP, STEP): GATE FAIL on
  one column. Tall c3 (the first trust, |c| 2.3e-3) 2.69 % off its lowest-error reference c.4 over that one's 2.24 %
  floor to c.8, though 0.98 % off c.8; heavy c3 passes only with the 2 STEP pair (2.03 % vs c.4 over a 1.94 %
  floor before; 0.65 % vs c.8 after). Every other column passes, and every body's step cosine is 0.99984 or
  above. Not settled: the references themselves are 2.2 % apart on that column. `whole` keeps the differences.
- Tall c3 settled (scratch gpu1, 2026-10-31: mv/steps_giant.py at 4 STEP and 2 STEP, gate_giant.py: gate.py with the
  4 STEP central added, the rule unchanged): GATE PASS on all three bodies. The 0.4~0.8 gap was the references' own
  noise, not the adjoint: the hybrid's gap to each central falls as its step grows (c0.1 9.0 %, c0.2 4.6 %, c0.4
  2.7 %, c0.8 0.98 %) and rises again at 1.6 (2.3 %, truncation), so with the 1.6 pair the curvature comes from
  1.6~0.8 and c0.8 is the lowest-error reference (err 2.1e-5 of |c| 2.3e-3): c3 0.98 % against it, floor 2.25 %;
  heavy c3 1.5 % against c1.6, mean c3 1.2 % against c0.8; step cosines 0.99995 / 0.99999 / 0.99978. The same set
  run twice in two card processes is not bit for bit (huge's and giant's 2 STEP sets: tall rows up to 1e-5 apart,
  heavy 9e-5, mean 4e-5; huge's c0.4 equalled big's on tall only by chance), which is the 1/d noise the small
  steps show; `gate.py`'s sigma (one set's fourth difference) reads under it.
- MuJoCo pins a site at its body's origin to the body (`site_sameframe` 1, mjSAMEFRAME_BODY, fixed at compile): 18
  of tall's 22 group-end sites sit there, so on the host's kinematics (`Problem.residuals`, `_level2.jacobian`) a
  move `sited_problem_at` lays on their base never reaches level 2: the block's centre columns lacked level 2's
  part through those sites (found 2026-10-31 when `_check_columns` moved to `fit/_card/_level2_wide`, which always lays site_pos:
  the centre columns 2 to 4 x apart, every other column within 6.7e-5 of the host's, the float noise of level 2's
  solve). The hybrid differences the centres, so no hybrid Jacobian used them; the FD path compiles each set's model
  anew, so it never met it. `_check_columns` now runs level 2 on `_level2_wide` (its `jacobian` is the problem's
  own `exact`, the told rule's on the host's) and `_level2`'s products stay sparse (`_sparse`, `_frame_sums`; dense
  copies of 12k x 1.9k a call before): tall_kimodo's block 98.5 s to 71.1 s (level 2 build 12.1 to 8.8, its factor
  23.6 to 11.4, its mixed tape 15.5 to 7.8 s) with level 2 on the card; with the products sparse too, factor 8.7 s
  and mixed tape 4.1 s (the block within 6.1e-5 of the dense one; its other steps slower that run, env1 holding the
  card at 99 %, 82.5 s whole).
- Blocks on real cases (B4j, 2026-10-31, scratch b4x/blocked3.py, rowscheck.py): `_evaluation.blocked(most=1)` on
  heavy_kimodo, tall_kimodo and mean_kimodo at the card base s00000, one case process at a time: 471.7 s for the three
  (heavy 2 min 16 s wall, 101.8 s of it in its steps: level 2's factor 32.8 s, level 2's mixed tape 25.3 s, R_q and
  R_c 24.2 s), each block 54 x 263. Each npz's `rows` against `level1.case_residuals` of the same base remeasured
  (b4m/<body>_rows.npy s0; s00000's own measures.json predates the RMS keys, so case_residuals cannot read it): same
  54 rows in order and scale, largest gap 1.2e-4 / 1.7e-4 / 1.3e-4 of largest rows 1.40 / 1.75 / 1.44 (under 1e-4
  relative, correlation 0.9999999973 or above), the card's float32 noise.
- 70-case timing (started 2026-10-31 01:08, scratch b4x/hybrid70.py, log b4x/hybrid70.log): one hybrid Jacobian at
  level 1's start, the 70 tuning cases' blocks (most=1) then the centres' differences; not yet measured (at about
  2.3 min a case serial, the blocks alone about 2.7 h). That run failed on the movable model: its seeds (seeds147,
  129 coordinates) were made for the old joint layout (the model has 134 since 739961a2); the card's solve now
  refuses such seeds. Ready again on the remade seeds: scratch scratch adjoint/mv70/hybrid70c.sh.
- **Gate of the segment ends' exact columns: FAIL (2026-11-03, tall and mean, 15 clips each, level 1's start with the
  ends' starts; scratch `ends-gate/gate.py`, 36 end columns and three controls against central differences of
  `measured_many` at STEP and STEP/2)**. The turn rows' base values equal the evaluation's to 2.5e-5 deg, but every
  column, the controls too (ASIS_l link 34 %, its trust 4 %, end weight 25 %), is 4 to 97 % off its references (whose
  STEP to STEP/2 floors are 0.04 to 23 %), step cosine 0.95. The skin rows are off at the base already: foot,
  forearm, hand, head, shoulder and spine regions 1.2 to 3.0 mm against the evaluation's 0.03 to 2.0 (shin, thigh,
  pelvis equal), and main's own l1k blocks show the same against its first evaluation (g03_backward), so main's exact
  skin rows are not the evaluation's measure either. Until both are found, level 1 runs its differences (no `--exact`).
- **#78's three causes, found and fixed (2026-11-04)**: (1) `_real.soma_of` called `_card_batch.cached_sized`, which
  writes the person's file back WITHOUT the constants, between `set_up` and `per_frame_model` (`_check_columns`'
  kept_skins check, 8c3884d5): the per-frame Newton model lost level 2's inside moves (sacrum 8.7, lumbar2 31, calcn
  22 mm), so every skin row but shin, thigh and pelvis was off at the base and level 3 was off its optimum (gradient
  7.8e-3). `soma_of` now reads `_card_batch.sized` (no write); `per_frame_model` refuses a model whose first copy's
  bodies at qpos0 miss the fitting's MuJoCo bodies by over `SAME_FILE` (`body_miss`; 0.1 mm since 2026-12-04, when
  float32 put tall_heavy's bodies 0.0101 mm off and MAPPED's 0.01 mm failed a cluster run); `_check_columns` raises `Unconverged`
  on level 3's gradient over TOLERANCE before it factors. (2) The evaluation's level 3 lays its group ends again on the
  bodies level 2 moved (`fit.ends_relaid`: `end_site` reads the rest places), so its end sites move with the inside
  joints; level 3's g_q,c lacked that (`_real.end_moves`, `level3_body(moved=)`, `_check_columns.relaid_ends`). Level
  2 itself holds its ends at the base (`Fitting.apply` resets site_pos). Mean_backward with (1) alone: skin columns 29
  of 39 within the rule, turn 21 of 39; with (2): 36 and 36 (the spine ends' 23-28 % gone). (3) Level 3's products
  step: float32 directional differences at 1e-3 left the turn rows 7 % off (median), 1e-2 1 %; kneel's L3_L4
  column read 13 % at 3e-3, 2 to 3 % at 1e-2 (two runs differ) and 0.2 to 0.4 % at 3e-2, now `PRODUCTS`; H3's step
  (1e-4 to 1e-3) changes nothing measurable.
- **sternoclavicular_l's end columns sit on a told jump at level 1's start (2026-11-04)**: at shift 0 level 2 leaves
  clavphant_r and clavphant_l's z axes untold (`fit/_constants.told`), and every nudged set (+-STEP, +STEP/2) tells
  them (tall and mean alike, scratch /tmp/exp78/told), so the evaluation jumps by up to 0.08 in the shoulder skin rows
  at any move of that end, either way (p - base = m - base = half - base): its central differences straddle the jump,
  so under the 2026-10-31 kink rule they are not judged against, and no side keeps the base's set.
- **Gate of the segment ends after #78's fixes: FAIL, 33 of 39 (2026-11-04, tall and mean, 15 clips each, the gate's
  own references, scratch /tmp/gate78)**: base rows within 2.5e-3 of the evaluation's (largest 17.7), step cosine
  0.99879 (was 0.094). Failing: C0_C1 y 2.34 %, mtp_l x 2.03 %, wrist_l x 16.7 % (floor 7.8 %) and sternoclavicular_l
  x, y, z (22.6, 12.6, 3.3 %). Central differences at STEP/4 and STEP/8 (fine.npy, the same base exactly) bring the
  first three to 1.42 %, 1.07 % and 0.55 %: the exact columns are right, STEP is too coarse on those three (wrist_l
  x's floor STEP/4 to STEP/8 is 10 %). sternoclavicular_l's stay 3.7 to 24 % at every step: the told jump above.
- **The gate's rule in code (#78, 2026-11-04)**: `judged_columns(exact, sides, steps, held)` judges each exact column
  against central differences at `gate_steps(tuning.STEP)`, STEP/4 and STEP/8 (`GATE_SHARES`; STEP and STEP/2 were too
  coarse on C0_C1 y, mtp_l x and wrist_l x), within max(`GATE_BAR` 2 %, the two references' gap) of the nearer, step
  cosine at least `GATE_COSINE`; a column in `held` is reported held, never passed. sternoclavicular_l's three are
  held by #79. On /tmp/gate78's sets: GATE PASS, 36 judged, 36 under 2 % (C0_C1 y 1.42, wrist_l x 0.55, mtp_l x 1.07 %
  at STEP/8; the other 33 on their STEP and STEP/2 sets, worst 1.66 %, no finer sets made for them yet), 3 held.
