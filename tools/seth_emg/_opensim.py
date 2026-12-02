"""OpenSim's StaticOptimization on one trial, run as its own process (OpenSim may end the process before Python's
buffers are written; its .sto files are the result): the model with Seth's reserve actuators
(Simulations/CMC/CMC_Reserve_Actuators.xml), a reserve of optimal force 1 on each other free coordinate no muscle
spans, the hand's load in the loaded trials, the kinematics low-passed at _paper.CUTOFF.

Args: model (.osim), paper zip, trial, work folder. Writes <work>/<trial>/<trial>_StaticOptimization_activation.sto."""
import pathlib
import sys
import zipfile

import numpy as np
import opensim as osim

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _paper  # noqa: E402

STEP_INTERVAL = 4  # the motion's frames per solved frame (Seth's IK at 100 Hz: 25 Hz)


def _undriven(model, state, driven):
    """The free coordinates no muscle spans and no reserve drives."""
    muscles = model.getMuscles()
    coordinates = model.getCoordinateSet()
    found = []
    for index in range(coordinates.getSize()):
        coordinate = coordinates.get(index)
        if coordinate.getName() in driven or coordinate.get_locked() or coordinate.isDependent(state):
            continue
        if not any(abs(muscles.get(muscle).computeMomentArm(state, coordinate)) > 1e-6
                   for muscle in range(muscles.getSize())):
            found.append(coordinate.getName())
    return found


def prepared(model_path, reserves_path, loaded):
    """The model with the reserves, and the hand's load when `loaded`."""
    model = osim.Model(str(model_path))
    for force in osim.ForceSet(str(reserves_path)):
        model.addForce(force.clone())
    state = model.initSystem()
    driven = {osim.CoordinateActuator.safeDownCast(model.getForceSet().get(index)).get_coordinate()
              for index in range(model.getForceSet().getSize())
              if osim.CoordinateActuator.safeDownCast(model.getForceSet().get(index))}
    for name in _undriven(model, state, driven):
        reserve = osim.CoordinateActuator(name)
        reserve.setName(f"{name}_reserve")
        reserve.setOptimalForce(1.0)
        reserve.setMinControl(-np.inf)
        reserve.setMaxControl(np.inf)
        model.addForce(reserve)
    if loaded:
        hand = model.getBodySet().get(_paper.LOAD_BODY)
        hand.setMass(hand.getMass() + _paper.HAND_LOAD)
    model.finalizeConnections()
    return model


def run(model_path, paper_zip, trial, work):
    """The trial's static optimisation, written into `work`/`trial`."""
    work = pathlib.Path(work)
    work.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(paper_zip)
    reserves_path = work / f"{trial}_reserves.xml"  # each trial its own: they run side by side
    reserves_path.write_bytes(archive.read(f"{_paper.ROOT}/Simulations/CMC/CMC_Reserve_Actuators.xml"))
    motion = work / f"{trial}_IK.mot"
    motion.write_bytes(archive.read(f"{_paper.ROOT}/Results/IK/{trial}_IK.mot"))
    times, _ = _paper.kinematics(archive, trial)
    model = prepared(model_path, reserves_path, _paper.loaded(trial))
    optimisation = osim.StaticOptimization()
    optimisation.setStartTime(float(times[0]))
    optimisation.setEndTime(float(times[-1]))
    optimisation.setStepInterval(STEP_INTERVAL)
    optimisation.setModel(model)
    model.addAnalysis(optimisation)
    tool = osim.AnalyzeTool()
    tool.setName(trial)
    tool.setModel(model)
    tool.setCoordinatesFileName(str(motion))
    tool.setLowpassCutoffFrequency(_paper.CUTOFF)
    tool.setStartTime(float(times[0]))
    tool.setFinalTime(float(times[-1]))
    tool.setResultsDir(str(work / trial))
    state = model.initSystem()
    states = osim.Storage(str(motion))
    states.pad(states.getSize() // 2)
    states.lowpassIIR(_paper.CUTOFF)
    tool.setStatesFromMotion(state, states, True)
    tool.run()


if __name__ == "__main__":
    run(*sys.argv[1:5])
