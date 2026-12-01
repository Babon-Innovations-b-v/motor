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
- **Holzbaur's elbow muscles** (`_holzbaur`, owner, 2026-12-01): Seth's humerus, ulna and radius are Holzbaur 2005's
  own frames (the same elbow and forearm places and axes), so TRIlat, TRImed, ANC, BRA and BRD and their wrap surfaces
  are read from vendor/holzbaur2005's SIMM files and added as written, each with Seth's TRIlong's muscle model. The
  elbow and forearm are unlocked (Seth's study held them locked), and Seth's TRIlong runs behind the elbow on
  Holzbaur's two lower humerus points to his olecranon: Seth's ulna attachment, 4 cm lower, made it a flexor past
  1.4 rad (+12.7 mm at 1.8). Not yet validated against EMG: the mix needs its own check (owner, 2026-12-01).
- **Measured** (2026-12-01, MuJoCo 4.0.1, the converted file against OpenSim 4.6's chain model on 60 trial poses, the
  arm, elbow and clavicle at random): 34 of 38 muscles' moment arms within 15 % of OpenSim's at their worst joint, 22
  exact; every elbow muscle within 7 %. Left: Subscapularis_M 30 %, Infraspinatus_S and _I 21 %, SerratusAnterior_M
  19 to 36 % (step 2's search is random: it varies run to run). The three cuff muscles bend round two wrap surfaces
  on one stretch in OpenSim (a cylinder and the humeral head's); MuJoCo 4.0 holds one wrap surface between two points.
  Steps 1 to 3 take about 21 minutes on this PC's 24 cores.
