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
- **Lee 2015's hand** (`_hand`, #17, 2026-12-02): Seth's rigid hand replaced by Lee's wrist, carpals, metacarpals,
  fingers and thumb (vendor/lee2015, MIT: Holzbaur's upper limb with fingers 3 to 5 jointed and the intrinsic muscles
  added), its 36 muscles across the wrist and hand and Holzbaur's pronators PT and PQ, each with Seth's TRIlong's
  muscle model. Found on the way, each fixed where it starts:
  - Lee's 12 intrinsic muscles (RI, LU_RB, UI_UB of fingers 2 to 5) had FDS's numbers (61.24 N, tendon slack 275 mm
    on a path 32 to 118 mm long: none pulled, in OpenSim too). They take Mirakhorlo et al. 2016's measured fibre
    length, pennation and PCSA (CC BY 4.0, one specimen; owner, 2026-12-02: not the paywalled Jacobson 1992), force
    PCSA times 55 N/cm2 (Mirakhorlo 2018's), the tendon slack putting the fibre at its optimal length in Lee's default
    pose (`measured`, #18).
  - OpenSim 4.6 reads a joint axis with no function as no turn: 79 of Lee's do, so Holzbaur's capitate never turned
    and its couplings did nothing. Each is given the identity (`identities`); OpenSim then matches the file's joints
    exactly (50 poses, 0.0000 mm).
  - OpenSim 4.6's torus wrapping jumps (ECRL, EDC3, EDC4 by 24 to 28 cm at some wrist angles) and MuJoCo has none:
    each retinaculum ring is a path point at its centre (`threaded`).
  - Holzbaur's supinator (SUP) wraps some 250 degrees round one cylinder on the radius, which OpenSim 4.6 holds only
    up to the neutral forearm (64 mm, then 105 mm at once). The part on the radius never changes length: it is points
    on the bone round the cylinder up to 250 degrees, and the cylinder takes only the rest, to the ulna, on any side
    (`wound`, #19). Against Rankin & Neptune 2012's fit of Holzbaur's own SUP (J Biomech 45:1739, its supplement, over
    pro_sup -45 to 45 degrees): moment arm within 1.7 mm (-6.0 to -8.5 mm against -6.7 to -7.7), 62.3 mm long at 0
    (61.4). Past -75 degrees it leaves the cylinder and pulls as a pronator, 1.9 mm at -90.
  - MyoConverter refused a curved coupling on a coordinate it rescales; it now composes the two (NOTICE).
  - MuJoCo's `flexion` is the lunate's turn, half the wrist's flexion: the capitate follows by the same amount.
    MyoConverter's step 2 compared OpenSim's moment arms about the whole angle with MuJoCo's about the half, and bent
    the flexors' wraps to halve theirs (PL, FDS, FDP: lengths up to 22 mm off); it now scales them (NOTICE).
  - OpenSim 4.6 takes FPL round its thumb IP cylinder the wrong way with that joint bent back past about 0.7 rad
    (17 of 300 random hand poses: 0.6 to 1.3 m against MuJoCo's 0.26 to 0.29 m); MuJoCo's path is kept.
  - Masses: Lee's are 0; Seth's hand's 0.465 kg is shared over the bones by their convex hulls' volumes.
- **Muscle force: the length scale is the muscle's geometry** (step 3, `fitForceShape`, 2026-12-02): MyoConverter
  searched each muscle's length scale at random against its force at full activation, with the force-length curve
  fixed wide, so the scale bent (passive forces up to 4 times OpenSim's). Now a rigid tendon's fibre length sets the
  scale and least squares fits the curve's width, passive peak and force scale to OpenSim's force at full activation
  and at rest, against OpenSim's lengths (a fit pose by pose would bend the curve where MuJoCo's path is off). The
  passive curve has its own width (biasprm's lmax, apart from gainprm's): with one width the active curve set the
  passive one's, and Infraspinatus_S pulled 354 N at rest in Seth's default pose where OpenSim's pulls 242 N (now
  288 N). MuJoCo's passive curve is a parabola then a line, OpenSim's an exponential: Infraspinatus_I still pulls
  121 N there against 71 N.
- **Measured** (2026-12-03, MuJoCo 4.0.1, the converted file with Lee's hand, its intrinsic muscles and SUP against
  OpenSim 4.6's chain model). Moment arms, 60 trial poses with the arm, elbow and clavicle at random: 53 of 58 muscles
  within 15 % of OpenSim's at their worst joint, 35 exact. Left: Subscapularis_M 30 %, PT 26 %, Infraspinatus_I 24 %,
  Infraspinatus_S 21 %, SerratusAnterior_M 18 % (step 2's search is random: it varies run to run). The three cuff
  muscles bend round two wrap surfaces on one stretch in OpenSim (a cylinder and the humeral head's); MuJoCo 4.0 holds
  one wrap surface between two points. The hand, 60 random poses of the wrist, fingers, elbow and forearm: every wrist,
  finger and intrinsic muscle's length within 0.5 mm of OpenSim's but the extensors through rings (EDC 2.3 to 3.1 mm,
  FCU 2.3 mm), EDM 2.2 mm, LU_RB5 1.1 mm and PT 4.1 mm, SUP within 0.03 mm; their moment arms within 14 % but EDM's
  (40 % at deviation) and LU_RB5's (29 % at mcp5_flexion); FPL's OpenSim fault aside. Muscle force, 54 trial poses (3 a trial): at rest
  median miss 2.2 N, 90th percentile 10 N, worst 100 N; at full activation 4.7, 34, 171 N. EMG: tools/seth_emg.
  Steps 1 to 3 took about 90 minutes on this PC's 24 cores, 145 on a 64-core POP2-HC, 29 and 56 of them OpenSim's
  moment arms, one muscle a process (PectoralisMajorClavicle_S alone, 3^9 points, set the time). In slices of each
  grid the 76 muscles' OpenSim moment arms take 6.2 minutes on this PC, the same to 0.005 mm (2026-12-02, #21); the
  whole conversion with SUP (77 muscles) 64 minutes.
