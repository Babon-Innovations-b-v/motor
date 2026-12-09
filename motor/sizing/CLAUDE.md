# motor/sizing/

MyoFullBody sized to one person's SOMA body (#70: SOMA is the truth, its size included): `Size(rig)` from the person's
rig and mesh at its bind; `Size.scales` gives each body's scale, every bone group (trunk and pelvis included) scaled
along its length (a limb's width by its girth, below) so its stretch (`SIZE_ENDS`: two landmarks or joint centres the landmarks define, the same rule on both
models) at the default pose is SOMA's on its skin at the bind, all groups solved together by scipy's bounded
`least_squares` on the model posed as `sized` places it (`posed_lengths`); `Size.weigh` gives each group's bodies its
mass, centre of mass and inertia's trace from SOMA's segment volumes (`volumes`); `assumed` marks what SOMA does not
give (muscle strength, joint ranges, segment density, bone shape) with a plausible range; `sized` scales the spec
body by body; `path_lengths` reads each muscle's path for OpenSim's muscle scaling.

- Measured 2026-10-28 on the template rig (both test walkers' person): every group's stretch within 0.1 mm of SOMA's
  after sizing, against 15 of 22 within 1 cm with the old sizing (limbs by joint distance, the rest by standing
  height). The shoulders' width is not sized: they stand 35 mm wider than SOMA's (recorded in `assumed`'s bone
  shape); the hips' is (below, since 2026-12-06).
- **The hip joints stand in the pelvis by its scale** (#98, 2026-11-10), as the pelvis' muscle attachments do: from
  2026-10-29 (9cca1f06, `hip_width`) the femurs were moved to SOMA's hip joints apart (about 220 mm on video bodies,
  136 at the pelvis' scale) while the pelvis' muscle points stayed at its scale; the hip muscles' arms fell
  25 to 38% and the gluteus medius, minimus and TFL saturated on 47 to 57% of a walk's frames. Never place the hips
  apart from the pelvis' own attachments; the test's `hips_off` judges it (along the pelvis' axis across its hips).
- **The pelvis is as wide across its hips as SOMA's skin ASIS ask** (`HIPS_WIDTH`, `Size.hips_across`; the owner,
  2026-12-06: by the landmarks): every Hips body (the pelvis, the sacrum, so the sacroiliac joint does not gap, and
  the `Full Body` frame) is scaled along its axis nearest the ASIS' line (MyoFullBody's pelvis z, its ASIS bone points
  241.7 mm apart) so the ASIS bone points stand SOMA's skin ASIS apart less each side's link along that line (the
  landmark table's soft tissue: 0.0001 mm across on both bodies' tables, the ASIS' 3.0 mm link runs front to back);
  the other two axes keep the length scale; the hips and the pelvis' muscle points move out together. By the length
  scale alone the mean body's hips stood 134.2 mm apart (the short body's 119.1), its ASIS bone points 209.9 inside
  SOMA's skin ASIS 255.6, and every leg hung inside SOMA's. Now the mean body's pelvis is (0.869, 0.869, 1.058), its
  hips 163.4 mm apart; the short's (0.771, 0.771, 1.047), 161.8 (SOMA's rig hip joints 225.3 and 222.3: about 31 mm
  wide of them a side, as Harrington's rule on SOMA's skin ASIS, 183 mm, also stands inside them). From 2026-12-06 a
  first build took SOMA's rig hip joints apart (pelvis 1.458 across): hips 2 to 4 mm off SOMA's, but the pelvis 5.2
  to 5.4 % outside its skin (the ASIS bone points 48 mm out a side) and the mean bodies' region average worse.
  Measured 2026-12-06 against 90e70ef (level 1's worker at each body's tuned point, the mean and short bodies'
  arms_raise, rigwalk and squat; thighs read again, calibration's overlay), research mean / short, commercial mean /
  short: thighs 4.95 / 7.89 / 4.73 / 7.53 -> 0.11 / 0.22 / 0.13 / 0.21 % outside, shins 8.82 / 13.31 / 8.37 / 12.84
  -> 7.47 / 5.96 / 7.24 / 5.82, the pelvis 0 -> 0.41 / 0.02 / 0.37 / 0.02, the region average 6.72 / 9.62 / 5.91 /
  8.27 -> 6.04 / 7.21 / 5.22 / 5.93; the hip joints 46 to 53 -> 31 to 32 mm off SOMA's rig hips, the knees 22 to 30
  -> 12 to 14. The mean body's hip arms about hip_adduction_l at rest (cm): gluteus medius 5.00 / 4.24 / 3.09 ->
  5.14 / 4.19 / 2.97, minimus 4.47 / 4.32 / 3.69 -> 4.67 / 4.47 / 3.71, TFL 4.94 -> 5.43, adductor longus -5.07 ->
  -6.09 (the adductors 9 to 26 % longer; the rig-hip build's 40 to 80).
- **A limb's bones are as wide as its girth asks** (#70, 2026-11-01, the coordinator's decision): a body's scale is
  three, one per axis of its frame; in `GIRTH_GROUPS` (upper arm, forearm, hand, thigh, shin, foot) the axis nearest
  the group's stretch (`long_axes`) takes the length's scale and the two across it that times the person's girth for
  its length over SOMA's mean shape's (`volumes.slenderness`, `MEAN_SLENDERNESS`: the mean shape's limbs are where
  MyoFullBody sized evenly fits). Measure `MEAN_SLENDERNESS` again with `Size(rig).slender` on the mean shape's rig
  (level 1's `mean` body, both sides averaged) after a change to the measure. The limb meshes stand in their bodies'
  frames, so a mesh's scale per axis is exact; the forearm's bones lie 11 degrees off the ulna's y, the feet 19 off
  the calcaneus's x, the fingers up to 30 off their hand's line. The toes are left out: their short stretch's girth
  reads 0.79 to 1.43 times the mean shape's over level 1's 41 bodies. env1 (the template person, a slim one): upper
  arm 0.82, forearm 0.89, hand 0.98, thigh 0.84, shin 0.87, foot 1.00 of its length's scale.
- **A foot is as wide across its forefoot as SOMA's** (#70, 2026-11-02): the forefoot body's axis across the foot
  (calcn's z) takes SOMA's metatarsal heads apart on its skin over MyoFullBody's heads' bone points apart, each across
  the heel to the heads' middle (`FOOT_WIDTH`, `forefoot_width`, `Size.fixed`), not the length's or girth's scale.
  MyoFullBody's heads stand 85.8 mm apart, SOMA's skin's 74.1 (env1), 73.4 (the mean shape), 79.0 (g01): env1's
  calcanei 0.864 across, not 1.0275. Measured on main 67ce22be's env1 path, the calcanei 9.8 and 11.3 % outside
  standing, 20.0 and 16.7 % seated; across alone at 0.85 standing 3.7 and 6.3 %, their height (y) changing nothing,
  the length a little (the heel's back stands 3 mm behind the skin's on the template); seated the share stays 13 % at
  0.85: the seated foot is placement, not shape. The talus (no bone outside) and the toes keep their rule.
- **A kneecap keeps MyoFullBody's own couplings to its knee**, sized with its femur (#98, 2026-11-07). From
  2026-11-04 (#70) each kneecap's slides were refitted so its bone lay inside SOMA's skin at every bend; SOMA's
  linear-blend skin caves up to 17 mm in at the front of a bent knee, the kneecap followed it back (about 3 cm on
  a video body) and took the quadriceps' lever with it: their knee extension arm, read through the
  couplings, 1.1 to 1.4 cm at 60 to 75 degrees where MyoFullBody's own is 2.7 to 3.5, and 13 cm at 120 (the refitted
  polynomial's slope); static optimisation saturated the vasti in a deep squat. The kneecap may stand proud of SOMA's
  skin at a bent knee (env1 seated: up to 27 mm); the skin is drawn, the lever is physics.
- The torso is placed in lumbar1 by its own scale (`OWN_PLACED`): its origin sits 8.9 cm below lumbar1's, so by its
  parent's scale a longer lumbar stretch moved T12/L1 down and no scale fit Spine2 (measured 2026-10-28).
- **The neck hangs on C7/T1** (`JOINT_PLACED`, `joint_placed`; #70, 2026-11-05, the owner: "the neck is
  dettached"): MyoHead's neck body has its origin at the torso's, 40 cm under its own bones, so placed by its parent's
  scale the torso's 0.917 (the mean body) dropped C7/T1 33 mm under where the neck's 0.998 kept its cervical bones:
  they stood 34 mm over T1 at rest and the neck's length scale was never asked to reach SOMA's. Placed so its C7/T1
  stays where the torso's scale puts it, the neck's own scale stretches its bones from C7/T1 to C0/C1 (the mean body's
  neck 1.33; at rest its nearest bone 3.2 mm from T1's, a disc).
- A body under `FRAME_KG` is a frame, not a bone (MyoFullBody's phantoms carry 1 g and inertias of several kg m2):
  `weigh` leaves it as sized: counted in, the shoulder's and upper arm's own inertias summed 3.7 and 7.7 kg m2
  against SOMA's 0.03 and 0.05 (measured 2026-10-28).
- Size by the landmarks, never by SOMA's skeleton joints (#70, 2026-10-29): SOMA's joints stand off the anatomical
  centres (the ankle 16 mm below the malleoli's middle on both models, the elbow 11), so a joint-to-landmark ratio
  pulled the shins short. The hips are Harrington's from the ASIS and PSIS on both models (owner, 2026-10-29:
  "Anatomical hip"); SOMA's hip joints, 19.4 mm wider a side, are only the measure. The hips' width is the ASIS'
  too (`HIPS_WIDTH`, above; the owner, 2026-12-06), never SOMA's rig hip joints. The masses' centres still stand at
  SOMA's joints (`soma_point`): where a group's mass sits is not its length.
- **A tied group takes its host's scale** (`bone_groups.TIED`, #16): the commercial shoulder the chest's (the
  bone groups' overlay says why); its stretch is recorded, not solved.
- Its test runs in MOTOR's own Python (Newton and MuJoCo, pinned in pyproject.toml).
- A person's mesh is filled with cells once (`filled`, keyed by the mesh's bytes; 2026-10-31): level 1's centre sets
  size the person anew, its mesh the same (0.47 s a set).
- **No body's inertia sits on its triangle's edge** (`balanced`, 2026-11-04): MyoFullBody's lumbar vertebrae have
  their largest principal inertia exactly the other two's sum; sizing and weigh keep it, the written 6 digits tipped it
  past by about 1e-8, and SolverMuJoCo's compile failed the clip ('inertia must satisfy A + B >= C') by how its
  scales rounded. Each body's largest is kept 1e-5 under the sum before writing; more than 1e-4 over raises.
- **Sites scale with their body while sizing** (`posed_lengths`, 2026-12-09, #1289): before, only `sized` scaled
  them, so Seth's AC connect's two sites stood at the source's size during the scale solve, closed by the girdle's
  hinges near 1 and refused below about 0.5 (an even 0.42 body 9.5 mm apart). `SCALE_RANGE`'s floor is 0.1 (0.5
  before): a 62 cm fetus sizes to a torso of 0.42, femur 0.45, its toes at the floor.
- **A frame is light in the source, not once sized** (`frames`, 2026-12-09, #1289): `weigh` and `ungrouped_kg` take
  the source's bodies under `FRAME_KG`. Judged on the sized body, a 6.6 kg fetus's every hand bone and toe stood under
  it: those groups kept no SOMA mass and their logged factor was SOMA's trace over 1e-12 (up to 8e7). A group SOMA
  gives no volume (the fetus's left toes) is left as sized. The fetus now: every factor 0.1 to 1.14, many at
  `INERTIA_FLOOR` (its bones' spread alone passes SOMA's small segments' inertia).
