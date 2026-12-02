"""Seth 2019's paper materials (ThoracoscapularShoulderPaperMaterials.zip, simtk.org/projects/thoracoscapular), read in
place from the zip: the trials' inverse kinematics, EMG and CMC activations. Nothing of it is written out."""
import numpy as np
from scipy.signal import butter, filtfilt, lfilter

ROOT = "ThoracoscapularShoulderPaperMaterials"
TRIALS = ("abd01", "abd02", "abd03", "abd21", "abd22", "abd23", "flx01", "flx02", "flx03", "flx21", "flx22", "flx23",
          "shrug01", "shrug02", "shrug03", "shrug21", "shrug22", "shrug23")
# Seth's PlotMuscleResults.m: label, the model's muscles (their mean), the EMG file's column (Frame # is 1), the MVC
COMPARED = (("Trapezius scapula middle", ("TrapeziusScapula_M",), 6, 4.175),
            ("Trapezius scapula superior", ("TrapeziusScapula_S",), 5, 0.547),
            ("Trapezius scapula inferior", ("TrapeziusScapula_I",), 7, 3.202),
            ("Deltoid anterior", ("DeltoideusClavicle_A",), 2, 2.225),
            ("Deltoid (scapula P)", ("DeltoideusScapula_P",), 4, 1.378),
            ("Deltoid (scapula M)", ("DeltoideusScapula_M",), 3, 0.706),
            ("Pectoralis major clavicle", ("PectoralisMajorClavicle_S",), 12, 0.564),
            ("Serratus anterior", ("SerratusAnterior_I", "SerratusAnterior_M", "SerratusAnterior_S"), 9, 1.862),
            ("Infraspinatus", ("Infraspinatus_S",), 8, 0.173),
            ("Latissimus dorsi", ("LatissimusDorsi_M",), 10, 0.448),
            ("Teres major", ("TeresMajor",), 13, 1.155))
CUTOFF = 3.0  # Hz: the kinematics' low-pass in Seth's CMC setups
EMG_RATE = 1000.0  # Hz
HAND_LOAD = 2.0  # kg: Seth's batch_CMC.m adds it to the hand in the trials numbered 2x
LOAD_BODY = "thirdmc"  # the palm's middle bone (Lee 2015's hand, tools/seth_arm/_hand): the hand's load goes there


def loaded(trial):
    """Whether the trial carries Seth's 2 kg in the hand."""
    return trial[-2] == "2"


def table(text):
    """A .mot or .sto file's columns: (names, rows)."""
    body = text.split("endheader", 1)[1].strip().splitlines()
    return body[0].split("\t"), np.array([[float(value) for value in line.split()] for line in body[1:]])


def kinematics(archive, trial):
    """The trial's times and {coordinate: radians, or metres for a translation} from Seth's Results/IK."""
    text = archive.read(f"{ROOT}/Results/IK/{trial}_IK.mot").decode()
    names, rows = table(text)
    degrees = "inDegrees=yes" in text.split("endheader")[0]
    found = {}
    for index, name in enumerate(names[1:], start=1):
        turned = degrees and not name.endswith(("_tx", "_ty", "_tz"))
        found[name] = np.radians(rows[:, index]) if turned else rows[:, index]
    return rows[:, 0], found


def smoothed(times, values):
    """A coordinate low-passed at CUTOFF without lag (2nd-order Butterworth, forwards and back)."""
    rate = 1.0 / np.median(np.diff(times))
    low_b, low_a = butter(2, CUTOFF / (rate / 2))
    return filtfilt(low_b, low_a, values)


def envelopes(archive, trial, times):
    """The trial's EMG envelopes {column: values at `times`}, filtered as Seth's EMGfilter.m: high-pass 100 Hz
    (4th-order Butterworth, causal), rectified, low-pass 2.5 Hz (2nd-order Butterworth, forwards and back)."""
    lines = archive.read(f"{ROOT}/ExperimentalData/EMG/{trial}.exp").decode(errors="ignore").splitlines()
    start = next((index + 1 for index, line in enumerate(lines) if line.startswith("Frame")), 0)
    rows = np.array([[float(value) for value in line.split()] for line in lines[start:] if line.strip()])
    if rows.shape[1] == 14:  # the shrug trials' files: no header and no frame column
        rows = np.hstack([np.arange(len(rows))[:, None], rows])
    high_b, high_a = butter(4, 100 / (EMG_RATE / 2), "high")
    low_b, low_a = butter(2, 2.5 / (EMG_RATE / 2))
    seconds = rows[:, 0] / EMG_RATE
    found = {}
    for column in range(2, rows.shape[1] + 1):
        rectified = np.abs(lfilter(high_b, high_a, rows[:, column - 1]))
        found[column] = np.interp(times, seconds, filtfilt(low_b, low_a, rectified))
    return found


def cmc_activations(archive, trial, times):
    """Seth's CMC activations {muscle: values at `times`} (Results/CMC)."""
    names, rows = table(archive.read(f"{ROOT}/Results/CMC/{trial}/ThoracoscapularShoulderCMC_states.sto").decode())
    return {name.split("/")[2]: np.interp(times, rows[:, 0], rows[:, index])
            for index, name in enumerate(names) if name.endswith("/activation")}
