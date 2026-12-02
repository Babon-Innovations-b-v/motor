# tools/seth_emg/

The EMG check of the converted arm (`vendor/seth2019/mujoco`, #13): its muscle activations along Seth 2019's 18 trials
against the trials' EMG, beside OpenSim on the model it was converted from and beside Seth's published CMC.
`__main__.py` says how to run it. It reads the paper's zip in place; none of its participants' data is written into
the repository.

- **Same method on both sides.** Static optimisation per frame (least sum of squared activations), in MuJoCo
  (`_mujoco`) and in OpenSim's StaticOptimization (`_opensim`, on tools/seth_arm's chain model with Seth's AC point
  constraint put back: without it the clavicle and scapula balance apart and OpenSim scores 0.13 instead of 0.22).
  Seth's 0.28 is CMC on his subject-scaled model: a different method and model, shown for reference.
- **The inverse dynamics run on the motion's own acceleration**: `mj_forward` writes its own into `data.qacc`, so it is
  put back before `mj_inverse` (that bug left 30 to 70 N m unexplained and an EMG r of -0.09).
- **Measured** (2026-12-02, the arm of that day's tools/seth_arm run with the passive curve's own width): mean r with
  EMG over Seth's 11 muscles, MuJoCo 0.20, OpenSim 0.22, Seth's CMC 0.28; MuJoCo's activations against OpenSim's for
  the 11 muscles OpenSim works, median r 0.80 (TrapeziusClavicle_S lowest, 0.20; one curve width: 0.75 and 0.09);
  muscles' miss of the needed joint force 0.0035 N m (median). Arms of the same day scored 0.20 to 0.23: step 2's
  random search moves it by that much.
- **OpenSim runs one trial a process** and its .sto files are the record: OpenSim can end the process before Python's
  own buffered output is written.
