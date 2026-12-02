"""The converted arm (vendor/seth2019/mujoco) against the EMG of Seth 2019's trials, beside Seth's published CMC (#13;
owner, 2026-12-01: the mix of Seth's shoulder and Holzbaur's elbow muscles needs its own EMG check).

MuJoCo's static optimisation per frame, minimising the sum of squared activations (`_mujoco`). Seth's CMC (his
activations in the paper's Results/CMC) is the reference: OpenSim's own static optimisation does not converge on his
model (#20, owner 2026-12-02: compare with Seth's CMC instead). The measure is Seth's (PlotMuscleResults.m,
EMG_CMCplot.m): Pearson's r of each of his 11 muscles' activation with its EMG envelope over every trial, averaged over
the 18 trials; and, for the muscles CMC works (mean activation over 0.05), r of MuJoCo's activation with CMC's, all
frames pooled.

The zip is the paper's (simtk.org/projects/thoracoscapular, a SimTK login), fetched by the caller from the bucket: its
participants' data never enters the repository. From the repository's root:
    uv run --no-project --python 3.12 --with mujoco==4.0.1 --with scipy --with numpy \
        python tools/seth_emg mujoco <zip> vendor/seth2019/mujoco/seth2019_shoulder.xml <mujoco.json>
    uv run --no-project --python 3.12 --with scipy --with numpy \
        python tools/seth_emg score <zip> <mujoco.json>
The first takes about 10 minutes on 24 cores.
"""
import json
import pathlib
import sys
import zipfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _paper  # noqa: E402

WORKING = 0.05  # mean activation above which CMC's muscle counts as working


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


def cmc_found(archive, times_by_trial):
    """Seth's published CMC activations at the given frames, in mujoco_activations' form."""
    return {trial: {"times": times, **{name: values.tolist() for name, values in
                                       _paper.cmc_activations(archive, trial, np.array(times)).items()}}
            for trial, times in times_by_trial.items()}


def agreement(mujoco_found, cmc):
    """{muscle: r of MuJoCo's activation with CMC's, all trials' frames pooled} for the muscles CMC works."""
    found = {}
    for name in cmc[_paper.TRIALS[0]]:
        if name == "times" or name not in mujoco_found[_paper.TRIALS[0]]:
            continue
        theirs = np.concatenate([cmc[trial][name] for trial in _paper.TRIALS])
        if theirs.mean() < WORKING:
            continue
        ours = np.concatenate([mujoco_found[trial][name] for trial in _paper.TRIALS])
        found[name] = correlation(ours, theirs)
    return found


def score(paper_zip, mujoco_path):
    """Print MuJoCo's and Seth's CMC's EMG scores and MuJoCo's agreement with CMC."""
    mujoco_found = json.loads(pathlib.Path(mujoco_path).read_text())
    with zipfile.ZipFile(paper_zip) as archive:
        cmc = cmc_found(archive, {trial: mujoco_found[trial]["times"] for trial in _paper.TRIALS})
        sides = {"MuJoCo": emg_scores(archive, mujoco_found), "Seth's CMC": emg_scores(archive, cmc)}
    print("%-28s %8s %11s" % ("r with EMG", *sides))
    for label, *_ in _paper.COMPARED:
        print("%-28s %8.2f %11.2f" % (label, *(scores[label] for scores in sides.values())))
    print("%-28s %8.2f %11.2f" % ("mean of the 11", *(np.mean(list(scores.values())) for scores in sides.values())))
    agreed = agreement(mujoco_found, cmc)
    print("MuJoCo against Seth's CMC, the %d muscles CMC works: median r %.2f; %s" % (
        len(agreed), np.median(list(agreed.values())),
        ", ".join("%s %.2f" % (name, value) for name, value in sorted(agreed.items(), key=lambda item: item[1]))))
    print("MuJoCo's median miss over the trials: %.4f N m" % np.median([found["median_miss"]
                                                                       for found in mujoco_found.values()]))


if __name__ == "__main__":
    MODES = {"mujoco": mujoco_activations, "score": score}
    MODES[sys.argv[1]](*sys.argv[2:])
