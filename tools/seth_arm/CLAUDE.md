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
  1.4 rad (+12.7 mm at 1.8). The mix's own EMG check (owner, 2026-12-01): tools/seth_emg.
- **Muscle force: the length scale is the muscle's geometry** (step 3, `fitForceShape`, 2026-12-02): MyoConverter
  searched each muscle's length scale at random against its force at full activation, with the force-length curve
  fixed wide, so the scale bent (passive forces up to 4 times OpenSim's). Now a rigid tendon's fibre length sets the
  scale and least squares fits the curve's width, passive peak and force scale to OpenSim's force at full activation
  and at rest, against OpenSim's lengths (a fit pose by pose would bend the curve where MuJoCo's path is off). The
  passive curve has its own width (biasprm's lmax, apart from gainprm's): with one width the active curve set the
  passive one's, and Infraspinatus_S pulled 354 N at rest in Seth's default pose where OpenSim's pulls 242 N (now
  288 N). MuJoCo's passive curve is a parabola then a line, OpenSim's an exponential: Infraspinatus_I still pulls
  121 N there against 71 N.
- **Measured** (2026-12-02, MuJoCo 4.0.1, the converted file against OpenSim 4.6's chain model). Moment arms, 60 trial
  poses with the arm, elbow and clavicle at random: 34 of 38 muscles within 15 % of OpenSim's at their worst joint,
  21 exact; every elbow muscle within 7 %. Left: Subscapularis_M 30 %, Infraspinatus_S and _I 22 to 25 %,
  SerratusAnterior_M 19 to 52 % (step 2's search is random: it varies run to run). The three cuff muscles bend round
  two wrap surfaces on one stretch in OpenSim (a cylinder and the humeral head's); MuJoCo 4.0 holds one wrap surface
  between two points. Muscle force, 54 trial poses (3 a trial): at rest median miss 4.7 N, 90th percentile 15 N,
  worst 100 N (one curve width: 4.7, 18, 116; MyoConverter's search: 5.6, 62, 452); at full activation 17, 50, 171 N
  (19, 58, 171; 28, 80, 272). EMG: tools/seth_emg. Steps 1
  to 3 take about 25 minutes on this PC's 24 cores.
