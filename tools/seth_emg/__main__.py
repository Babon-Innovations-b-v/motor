"""The converted arm (vendor/seth2019/mujoco) against the EMG of Seth 2019's trials, beside OpenSim on the model it was
converted from and beside Seth's published CMC (#13; owner, 2026-12-01: the mix of Seth's shoulder and Holzbaur's elbow
muscles needs its own EMG check).

The same static optimisation on both sides, per frame, minimising the sum of squared activations: in MuJoCo
(`_mujoco`) and in OpenSim's StaticOptimization (`_opensim`) on tools/seth_arm's chain model with Seth's AC constraint,
the model MyoConverter converted. The measure is Seth's (PlotMuscleResults.m, EMG_CMCplot.m): Pearson's r of each of
his 11 muscles' activation with its EMG envelope over every trial, averaged over the 18 trials; and, for the muscles
OpenSim works (mean activation over 0.05), r of MuJoCo's activation with OpenSim's, all frames pooled.

The zip is the paper's (simtk.org/projects/thoracoscapular, a SimTK login), fetched by the caller from the bucket: its
participants' data never enters the repository. From the repository's root:
    uv run --no-project --python 3.12 --with mujoco==4.0.1 --with scipy --with numpy \
        python tools/seth_emg mujoco <zip> vendor/seth2019/mujoco/seth2019_shoulder.xml <mujoco.json>
    uv run --no-project --python 3.11 --with opensim==4.6 --with scipy --with numpy \
        python tools/seth_emg opensim <zip> <work folder> <opensim.json>
    uv run --no-project --python 3.12 --with scipy --with numpy \
        python tools/seth_emg score <zip> <mujoco.json> <opensim.json>
The first two take about 10 minutes each on 24 cores; the work folder holds OpenSim's files, delete it when done.
"""
import json
import pathlib
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "seth_arm"))
import _paper  # noqa: E402

SOURCE = HERE.parents[1] / "vendor" / "seth2019" / "Model" / "ThoracoscapularShoulderModel.osim"
WORKING = 0.05  # mean activation above which OpenSim's muscle counts as working


def mujoco_activations(paper_zip, mjcf, out_path):
    """Every trial's MuJoCo activations into `out_path` (json: trial: times, each muscle, the median miss)."""
    import mujoco
    import _mujoco
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    found = {}
    with zipfile.ZipFile(paper_zip) as archive:
        for trial in _paper.TRIALS:
            times, activations, miss = _mujoco.trial_activations(model, archive, trial)
            found[trial] = {"times": times.tolist(), "median_miss": miss,
                            **{name: values.tolist() for name, values in activations.items()}}
            print(trial, "frames", len(times), "median miss %.4f N m" % miss, flush=True)
    pathlib.Path(out_path).write_text(json.dumps(found))


def chain_with_ac(paper_zip, target):
    """tools/seth_arm's chain model (the one MyoConverter converts) with Seth's AC point constraint, at `target`."""
    import _chain
    import _hand
    import _trials
    own = _trials.free(ET.parse(SOURCE).getroot())
    _chain.chained(SOURCE, target, _trials.fitted(own, _trials.seen(paper_zip)), _hand.lee_root(target.parent))
    tree = ET.parse(target)
    tree.getroot().find(".//ConstraintSet/objects").append(
        ET.parse(SOURCE).getroot().find(".//PointConstraint[@name='AC']"))
    tree.write(target)


def opensim_activations(paper_zip, work, out_path):
    """Every trial's OpenSim activations into `out_path` (json as mujoco_activations'), each trial its own process."""
    work = pathlib.Path(work)
    work.mkdir(parents=True, exist_ok=True)
    model_path = work / "chain_ac.osim"
    chain_with_ac(paper_zip, model_path)
    runs = [subprocess.Popen([sys.executable, "-I", str(HERE / "_opensim.py"), str(model_path), str(paper_zip),
                              trial, str(work)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for trial in _paper.TRIALS]
    for process in runs:
        process.wait()
    found = {}
    for trial in _paper.TRIALS:
        result = work / trial / f"{trial}_StaticOptimization_activation.sto"
        if not result.exists():
            raise RuntimeError(f"OpenSim wrote no activations for {trial}: {result}")
        names, rows = _paper.table(result.read_text())
        found[trial] = {"times": rows[:, 0].tolist(), **{name: rows[:, index].tolist()
                                                         for index, name in enumerate(names) if name != "time"}}
        print(trial, "frames", len(rows), flush=True)
    pathlib.Path(out_path).write_text(json.dumps(found))


def correlation(first, second):
    """Pearson's r, or nan when either is constant."""
    if np.std(first) == 0 or np.std(second) == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def emg_scores(archive, activations):
    """{label: r with the EMG envelope, averaged over the trials} for Seth's 11 muscles."""
    found = {}
    for trial in _paper.TRIALS:
        times = np.array(activations[trial]["times"])
        measured = _paper.envelopes(archive, trial, times)
        for label, names, column, mvc in _paper.COMPARED:
            mine = np.mean([activations[trial][name] for name in names], axis=0)
            found.setdefault(label, []).append(correlation(mine, measured[column] / mvc))
    return {label: float(np.nanmean(values)) for label, values in found.items()}


def cmc_scores(archive, times_by_trial):
    """Seth's published CMC activations scored as emg_scores does, at the same frames."""
    activations = {}
    for trial, times in times_by_trial.items():
        activations[trial] = {"times": times, **{name: values.tolist() for name, values in
                                                 _paper.cmc_activations(archive, trial, np.array(times)).items()}}
    return emg_scores(archive, activations)


def agreement(mujoco_found, opensim_found):
    """{muscle: r of MuJoCo's activation with OpenSim's, all trials' frames pooled} for the muscles OpenSim works."""
    found = {}
    for name in opensim_found[_paper.TRIALS[0]]:
        if name == "times" or name not in mujoco_found[_paper.TRIALS[0]]:
            continue
        theirs = np.concatenate([opensim_found[trial][name] for trial in _paper.TRIALS])
        if theirs.mean() < WORKING:
            continue
        ours = np.concatenate([np.interp(opensim_found[trial]["times"], mujoco_found[trial]["times"],
                                         mujoco_found[trial][name]) for trial in _paper.TRIALS])
        found[name] = correlation(ours, theirs)
    return found


def score(paper_zip, mujoco_path, opensim_path):
    """Print the three sides' EMG scores and the two models' agreement."""
    mujoco_found = json.loads(pathlib.Path(mujoco_path).read_text())
    opensim_found = json.loads(pathlib.Path(opensim_path).read_text())
    with zipfile.ZipFile(paper_zip) as archive:
        sides = {"MuJoCo": emg_scores(archive, mujoco_found), "OpenSim": emg_scores(archive, opensim_found),
                 "Seth's CMC": cmc_scores(archive, {trial: mujoco_found[trial]["times"] for trial in _paper.TRIALS})}
    print("%-28s %8s %8s %11s" % ("r with EMG", *sides))
    for label, *_ in _paper.COMPARED:
        print("%-28s %8.2f %8.2f %11.2f" % (label, *(scores[label] for scores in sides.values())))
    print("%-28s %8.2f %8.2f %11.2f" % ("mean of the 11", *(np.mean(list(scores.values())) for scores in sides.values())))
    agreed = agreement(mujoco_found, opensim_found)
    print("MuJoCo against OpenSim, the %d muscles OpenSim works: median r %.2f; %s" % (
        len(agreed), np.median(list(agreed.values())),
        ", ".join("%s %.2f" % (name, value) for name, value in sorted(agreed.items(), key=lambda item: item[1]))))
    print("MuJoCo's median miss over the trials: %.4f N m" % np.median([found["median_miss"]
                                                                       for found in mujoco_found.values()]))


if __name__ == "__main__":
    MODES = {"mujoco": mujoco_activations, "opensim": opensim_activations, "score": score}
    MODES[sys.argv[1]](*sys.argv[2:5])
