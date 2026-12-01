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
- **An ellipsoid wrap is a sphere in MuJoCo** (MuJoCo has none): each muscle gets its own copy for step 2 to move and
  size. The ribcage's (74 x 170 x 70 mm) is the one that matters.
- **Measured** (2026-12-01, the converted file against OpenSim 4.6's chain model, every muscle's length on 150 poses
  of Seth's trials, the arm and clavicle posed at random): 21 of 33 muscles within 1.1 mm, 11 more within 7.3 mm,
  SerratusAnterior_M within 23 mm (its ribcage sphere). Steps 1 to 3 take about 40 minutes on this PC's CPU.
- **Its own Python**: MyoConverter needs OpenSim; it runs under `uv run --no-project` with the packages `__main__.py`
  lists, never in MOTOR's environment. The test reads only the converted file and Seth's released one, in MOTOR's.
- **Not yet validated against EMG** (owner, 2026-12-01): Seth as published is; the converted file must be held to the
  paper's motion and EMG, and the mix with Holzbaur's elbow muscles on its own.
