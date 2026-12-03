# tools/seth_emg/

The EMG check of the converted arm (`vendor/seth2019/mujoco`, #13): its muscle activations along Seth 2019's 18 trials
against the trials' EMG, beside Seth's published CMC.
`__main__.py` says how to run it. It reads the paper's zip in place; none of its participants' data is written into
the repository.

- **Seth's CMC is the reference** (owner, 2026-12-02, #20): MuJoCo's static optimisation per frame (least sum of
  squared activations, `_mujoco`) beside Seth's published CMC activations on his subject-scaled model. OpenSim's own
  StaticOptimization was dropped: it stops unconverged on every frame of Seth's model, released or converted (#20).
- **The inverse dynamics run on the motion's own acceleration**: `mj_forward` writes its own into `data.qacc`, so it is
  put back before `mj_inverse` (that bug left 30 to 70 N m unexplained and an EMG r of -0.09).
- **Measured** (2026-12-03, the arm with Lee's hand, its intrinsic muscles and SUP): mean r with EMG over Seth's 11
  muscles, MuJoCo 0.24, Seth's CMC 0.28; MuJoCo's activations against CMC's for the 9 muscles CMC works, median r 0.68
  (TRIlong -0.26: ours runs behind a moving elbow, Seth's study held the elbow locked); muscles' miss of the needed
  joint force 0.0077 N m (median).
