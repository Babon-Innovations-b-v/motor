# motor/bone_groups/

The bone groups (`GROUPS`: each SOMA segment's frame body is the body it rides), the feet (`FEET`), the lumbar leaders
RRA moves (`TRUNK`) and what MyoFullBody lacks (`LACKS`, recorded with each body); `sided` and `sided_map` write a
`{Side}` name out for both sides. Pure Python: no MuJoCo, no Newton, so its test runs in the score venv.

- `GROUPS` is the bone-group table (#70; CONTEXT.md "bone group"): each SOMA segment's stretch, start and end joint,
  on SOMA and on MyoFullBody (the centres are `landmarks.CENTRES`), its frame body and its bodies; `groups()` writes
  it out for both sides. `NO_COUNTERPART` and `NO_TARGET` list the bodies with no segment or no target of their own.
  `RIDES`, `TARGETS` and `HIPS` (the old fit's) went with it on 2026-10-28. The spine is paired by height share,
  measured 2026-10-28 (the table's comment). The test checks each group spans its segment's joints, joint to joint.
- **One table, the commercial body's** (#16 2026-12-03, one body since #29): `GROUPS` names Seth's and Lee's arm on
  MyoFullBody, their names kept: the chest holds Seth's thorax frames and his two scapulothoracic bodies, whose
  offsets are his ribcage ellipsoid's; the shoulder the clavicle and scapula, no MoBL phantom; the arm the humerus
  alone; the hand Lee's bones, its frame body the third metacarpal. The shoulder takes the chest's scale (`TIED`).
  From #16 to #29 the research body (MoBL-ARMS's arms) had a table of its own, laid per run.
- **The commercial hand's frame is its third metacarpal** (#16, 2026-12-05): Lee's capitate turns again by the
  wrist's flexion (proximal_distal_r3, 1:1), so the fit turning the lunate to SOMA's hand left the palm turned by
  twice the wrist's flexion (the mean body, squat, kimodo and arms raise: hand 66, 63, 59 % outside, fingertips 33 to
  81 mm off SOMA's). On the metacarpal, with Lee's knuckles bending back (`myo`) and the fingers read again
  (`calibration`): 3.5, 10.1, 22.4 % (the former research body's 3.5, 9.0, 12.9), fingertips 14 to 27 mm. The
  metacarpal's rest turn equals the lunate's, so the table's row stands. The fit holds the hand's bodies off the frame's way
  (`fit.held_fingers`). The turn measure's bodies (`following.FRAME_BODY`) are each body's groups' frame bodies,
  built from these tables: written out by hand, they still judged the commercial hand on the lunate.
- **Tied groups** (`TIED`, per body, #16, 2026-12-03): a group sized by another's scale, its stretch not solved. The
  commercial shoulder takes the chest's: Seth's shoulder is a closed chain (the scapula on the chest's ellipsoid, his
  AC joint to the clavicle), so its sternoclavicular to shoulder stretch is the girdle's pose. Sized by it with the AC
  joint held, the template's shoulder took 2.0 (the bound) and dropped the shoulder 20 cm; tied, the template's stands
  129 mm sternoclavicular to shoulder at rest against SOMA's 157 (the fit's girdle pose reaches it, the record shows
  it).
- These are SCORE's own tables (#70: the bone-group and static calibration tables land here as code with their test).
  Never a per-joint table of axes, weights and offsets, nor anything fitted to reference data (the parent overlay:
  the owner's own method is never used).
