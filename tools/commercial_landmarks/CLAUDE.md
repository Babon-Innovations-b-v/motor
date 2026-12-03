# tools/commercial_landmarks/

The commercial body's landmark set and centres, started (#16 step 3; owner, 2026-12-03: "each MyoFullBody landmark
carried to the same bone on the commercial body by that bone's two joint centres and its long axis, then put on the
new bone's surface; no MoBL mesh used"). `__main__.py` says how to run it; it writes `COMMERCIAL_LANDMARKS` and
`COMMERCIAL_CENTRES` in `motor/landmarks/_table.py` and the measure's `COMMERCIAL_CENTRES` in `motor/following`.

- **Run once.** Level 1 then tunes each body's links, trusts and centres in its own table; a second run writes over
  them. The test holds what level 1 never moves: the arm bone points the carry's, on their bones' surfaces, every
  other bone point the research body's, every body name the commercial body's.
- **The carry** (`_carry.carried`): along the bone's two joint centres scaled by their lengths, across them kept, both
  turned by the least turn from one axis to the other. A tip bone's centres are its parent's joint and its own. The
  clavicle's distal centre is each body's AC joint: MoBL-ARMS's scapula origin, Seth's `AC_clavicle` site (his
  scapula hangs on the thorax, not the clavicle). The scapula's are its origin and the shoulder on both: Seth's
  scapula frame is MoBL-ARMS's (the shoulder within 0.1 mm), and his AC to shoulder span (42 mm, the AC 20 mm off
  the origin) is no long axis: carried by it, the inferior angle stood 88 mm off his bone.
- **The surface** is Warp's `mesh_query_point` on the commercial bone's drawn meshes; a link is turned with the bone
  and lengthened by the surface's step, so its skin point stays where the study put it.
