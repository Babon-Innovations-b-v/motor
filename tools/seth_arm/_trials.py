"""The range Seth 2019's recorded trials cover, per coordinate, read from the paper's zip at conversion time.

MyoConverter's step 2 fits each muscle's path over its coordinates' ranges; Seth's model leaves the scapula's and the
clavicle's at a full turn (-pi to pi) and the winging at +-90 degrees, so the fit ran mostly with the scapula spun
round the ribcage. Every free coordinate's range for the conversion is the trials' (Results/IK, inverse kinematics of
the study's participants) widened by MARGIN each way, within its own (owner, 2026-12-01); the converted file gets its
own back. The trials' poses also judge which wrap surfaces each muscle keeps (`poses`). These leave the zip only into
the conversion's own process and work folder: no participant data enters the repository.
"""
import math
import random
import zipfile

MARGIN = math.radians(10)


def _columns(text):
    """A .mot file's columns by name, in radians."""
    header, body = text.split("endheader", 1)
    degrees = "inDegrees=yes" in header
    lines = [line.split() for line in body.strip().splitlines()]
    names, rows = lines[0], [[float(value) for value in line] for line in lines[1:]]
    scale = math.pi / 180 if degrees else 1.0
    return {name: [row[index] * scale for row in rows] for index, name in enumerate(names) if name != "time"}


def seen(zip_path):
    """Each coordinate's lowest and highest value over every trial's inverse kinematics in the zip, widened by
    MARGIN each way."""
    found = {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if "/Results/IK/" not in name or not name.endswith("_IK.mot"):
                continue
            for coordinate, values in _columns(archive.read(name).decode()).items():
                low, high = found.get(coordinate, (math.inf, -math.inf))
                found[coordinate] = (min(low, min(values)), max(high, max(values)))
    if not found:
        raise ValueError(f"no inverse kinematics trials in {zip_path}")
    return {coordinate: (low - MARGIN, high + MARGIN) for coordinate, (low, high) in found.items()}


def free(source_root):
    """The coordinates of an OpenSim model (an ElementTree root) that are not locked, each with its own range."""
    found = {}
    for coordinate in source_root.iter("Coordinate"):
        if coordinate.findtext("locked", "false").strip() == "true":
            continue
        found[coordinate.get("name")] = tuple(float(value) for value in coordinate.findtext("range").split())
    return found


def fitted(own, seen_ranges):
    """The ranges to fit over: each free coordinate's trial range (`seen`) within its own (`free`); a coordinate the
    trials do not move keeps its own."""
    return {name: (max(low, seen_ranges[name][0]), min(high, seen_ranges[name][1]))
            for name, (low, high) in own.items() if name in seen_ranges}


def poses(zip_path, count, seed=0):
    """`count` poses drawn from every trial's inverse kinematics in the zip, each {coordinate: value}: the movement
    in which MyoConverter judges which wrap surfaces OpenSim bends each muscle around."""
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if "/Results/IK/" in name and name.endswith("_IK.mot"):
                columns = _columns(archive.read(name).decode())
                frames = len(next(iter(columns.values())))
                rows += [{coordinate: values[frame] for coordinate, values in columns.items()}
                         for frame in range(frames)]
    if not rows:
        raise ValueError(f"no inverse kinematics trials in {zip_path}")
    rng = random.Random(seed)
    return rng.sample(rows, min(count, len(rows)))
