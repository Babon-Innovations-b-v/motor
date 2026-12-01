# tools/seth_arm/

Seth 2019's shoulder (`vendor/seth2019/Model`, as released, CC BY 4.0) converted to MuJoCo (`vendor/seth2019/mujoco`)
for the commercial body (#13). `__main__.py` is the way in and says how to run it; it runs once a change, not in MOTOR.

- **The ScapulothoracicJoint is plain joints** (`_chain.py`): OpenSim's ellipsoid joint puts the scapula's origin at
  the radii times the joint's z axis, so with the ellipsoid's two short radii equal it is a slide, three turns and the
  winging hinge, the slide held to (long - short radius) sin(elevation). Measured against OpenSim 4.6 (2026-12-01):
  the OpenSim chain within 0.013 mm of the original joint and every muscle's length within 0.0096 mm on 400 poses
  of Seth's trials; Teres major's wrap has two solutions in 4 of 1600 random poses past the trials' range, in OpenSim itself.
- **MyoConverter is vendored and fixed in place** (`vendor/myoconverter`, the owner, 2026-12-01: no fork; each fix
  marked `MOTOR:` in its file and listed in `NOTICE`): a turned child frame, joint positions, full-precision numbers,
  polynomial couplings, a coupled joint's moment arm, a muscle's joints across two branches. It still reads no
  PointConstraint and writes MuJoCo 2: the AC joint and MuJoCo 3's options are added after it (`_placed.finished`).
  It finds a joint's bodies from frame names `<body>_offset`.
- **An ellipsoid wrap surface has a stand-in in MuJoCo** (MuJoCo wraps only spheres and cylinders): an elongated one
  (the ribcage, 74 x 170 x 70 mm; the deltoid's) a cylinder along its long axis, a rounder one a sphere; each muscle
  gets its own copy, started and fitted with the muscle's points on that bone outside it, for step 2 to move and size.
- **Fitted over the trials' ranges** (`_trials`, owner, 2026-12-01): Seth leaves the scapula's and clavicle's
  coordinates at a full turn; MyoConverter fits over the range Seth's recorded trials cover plus 10 degrees, and keeps
  for each muscle only the wrap surfaces OpenSim bends it around in 400 trial poses. The paper's zip is an argument
  (from the bucket); nothing of it enters the repository.
- **Measured** (2026-12-01, MuJoCo 4.0.1, the converted file against OpenSim 4.6's chain model on 60 trial poses, the
  arm and clavicle at random): 29 of 33 muscles' moment arms within 15 % of OpenSim's at their worst joint, 22 exact.
  Left: Subscapularis_M 30 %, Infraspinatus_I 26 %, Infraspinatus_S 21 %, SerratusAnterior_M 19 % (2.4 to 4.4 mm).
  The three cuff muscles bend round two wrap surfaces on one stretch in OpenSim (a cylinder and the humeral head's);
  MuJoCo 4.0 holds one wrap surface between two points, so one is left out. MuJoCo 4.0's side sites (a tendon goes
  round the side its side site shows, even when its straight line misses) do what OpenSim's one-sided surfaces do.
  Steps 1 to 3 take about 21 minutes on this PC's 24 cores.
