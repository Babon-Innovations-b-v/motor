"""Level 1's unknowns (#70): `layout` names them (each landmark's link on its bone, a joint-defining one only across
the bone's long axis; its log trust; each group end's centre; each segment end's shift; the two global weights; a left
and right landmark one mirrored unknown, `paired`), `applied` turns them into a landmark table and weights, `offsets`
the centres' moves, `bounds` their reach, `prior` the pull to their starts and `sparsity` the Jacobian's pattern (a
landmark reaches its own groups and the groups next to them, `reached`; a global weight everything)."""
import numpy as np

from motor.calibration._ends import SIDEWAYS

LONG_AXIS = 1  # MyoFullBody's bodies run along their own y (OpenSim's convention): the axis a joint link keeps
VERTICAL = 1  # the foot's (calcn's) own y, up through the sole: the one axis a held plantar pad's link moves on
MIRROR = np.array([1.0, 1.0, -1.0])  # a right landmark's body-frame vector as its left one's
LATERAL = 2  # the body-frame axis MIRROR flips: a middle end's centre never moves along it (the mid-plane)
LINK_UNIT = 0.005  # metres per unknown's unit: finite-difference steps and bounds are in these units
LOG_UNIT = 0.25  # natural-log units per unknown's unit, for trusts and global weights
REACH = 0.030  # metres: no link ends further than this from its anatomical start (the bound)
END_REACH = 0.040  # metres: no group end's centre moves further than this from MyoFullBody's own (the bound)
PRIOR = 0.010  # metres: the anatomical start's spread (the prior's residual is the offset over it)
WEIGHT_REACH = 3.0  # unknown's units of log either way a trust or global weight may move (e^0.75: about 2x)
GLOBALS = ("marker goal", "end weight")
MOVES = ("link", "centre", "end")  # the unknowns that are a place (metres), each with its prior row
# SOMA's bone groups: each one's parent, and the skin region its bones are measured in
PARENT = {"Spine1": "Hips", "Spine2": "Spine1", "Chest": "Spine2", "Neck1": "Chest", "Neck2": "Neck1",
          "Head": "Neck2", **{f"{side}{part}": f"{side}{parent}" if parent else root
                              for side in ("Left", "Right") for part, parent, root in
                              (("Shoulder", None, "Chest"), ("Arm", "Shoulder", None), ("ForeArm", "Arm", None),
                               ("Hand", "ForeArm", None), ("Leg", None, "Hips"), ("Shin", "Leg", None),
                               ("Foot", "Shin", None), ("ToeBase", "Foot", None))}}
GROUNDED = ("pelvis", "spine", "thigh", "shin", "foot")  # the regions whose unknowns reach the floor row: the feet's
# lowest point rides the root (the pelvis, which the trunk's markers pull as well) and the legs below it (2026-12-06)
REGION = {"Hips": "pelvis", "Spine1": "spine", "Spine2": "spine", "Chest": "spine", "Neck1": "spine",
          "Neck2": "spine", "Head": "head", **{f"{side}{part}": region for side in ("Left", "Right") for part, region in
                                                (("Shoulder", "shoulder"), ("Arm", "shoulder"), ("ForeArm", "forearm"),
                                                 ("Hand", "hand"), ("Leg", "thigh"), ("Shin", "shin"),
                                                 ("Foot", "foot"), ("ToeBase", "foot"))}}


def paired(name):
    """The name a landmark shares its unknowns under (its left side's) and the factor that turns its vectors into it."""
    if name.endswith("_r"):
        return name[:-2] + "_l", MIRROR
    return name, np.ones(3)


def mirrored(segment):
    """A SOMA segment and its other side's ([one] for a middle one)."""
    for one, other in (("Left", "Right"), ("Right", "Left")):
        if segment.startswith(one):
            return [segment, other + segment[len(one):]]
    return [segment]


def centre_members(pool):
    """The group ends one centre unknown moves and each one's factor ([(centre, [3])]): a left end and its right twin
    mirrored, a middle end alone."""
    if pool.endswith("_l"):
        return [(pool, np.ones(3)), (pool[:-2] + "_r", MIRROR)]
    return [(pool, np.ones(3))]


def ended(groups, middles):
    """Each group end's MyoFullBody centre and the bone groups it starts ({centre: [segment]}): every group's start
    centre (`bone_groups.groups()`), a middle of two (`landmarks.MIDDLE_CENTRES`) as its two parts."""
    found = {}
    for segment, (_, (start, _), _, _) in groups.items():
        for part in middles.get(start, (start,)):
            found.setdefault(part, set()).add(segment)
    return {centre: sorted(segments) for centre, segments in found.items()}


def layout(table, held, joints, ends=None, shifted=None, padded=()):
    """The unknowns: [(pool, kind, axes or None, segments)], kind "link" (axes: the body-frame components it moves;
    a held landmark none, but a held plantar pad in `padded` its VERTICAL one: owner, 2026-12-06, the pads' height
    under the foot tuned against the floor term) or "trust", then each group end's centre ("centre": a left and right
    pair one, under the left's name, its three body-frame axes; a middle end's two, off LATERAL), then each segment
    end's shift ("end": a left and right pair one, under the left's name, the person's frame's three axes; a middle
    end's two, off `SIDEWAYS`; `_ends`), then each global weight ("global", None, None). `table` {name: row} (the
    harness's rows: "segment", "solver"), `held` names whose links stay, `joints` the joint-defining names, `ends`
    `ended`'s, `shifted` `segment_ends`'."""
    pools = {}
    for name, row in table.items():
        if row["solver"]:
            pools.setdefault(paired(name)[0], []).append(name)
    out = []
    for pool, names in pools.items():
        segments = sorted({side for name in names for side in mirrored(table[name]["segment"])})
        if not any(name in held for name in names):
            axes = [axis for axis in range(3) if axis != LONG_AXIS] if any(name in joints for name in names) \
                else [0, 1, 2]
            out.extend((pool, "link", axis, segments) for axis in axes)
        elif pool in padded:
            out.append((pool, "link", VERTICAL, segments))
        out.append((pool, "trust", None, segments))
    centres = {}
    for centre, segments in (ends or {}).items():
        centres.setdefault(paired(centre)[0], set()).update(segments)
    out.extend((centre, "centre", axis, sorted(segments)) for centre, segments in centres.items()
               for axis in range(3) if centre.endswith("_l") or axis != LATERAL)
    pooled = {}
    for end, segments in (shifted or {}).items():
        pooled.setdefault(paired(end)[0], set()).update(side for segment in segments for side in mirrored(segment))
    out.extend((end, "end", axis, sorted(segments)) for end, segments in pooled.items()
               for axis in range(3) if end.endswith("_l") or axis != SIDEWAYS)
    return out + [(name, "global", None, None) for name in GLOBALS]


def applied(unknowns, entries, starts, table, globals_):
    """The landmark table ({name: row}) and the global weights ({name: value}) at `unknowns` (the unknowns' units,
    0 = the start): each link its anatomical start (`starts` {name: link}) plus the move, mirrored on the right;
    each trust and global its start (`table`'s trust, `globals_`) times e^(LOG_UNIT * unknown)."""
    rows = {name: dict(row) for name, row in table.items()}
    weights = dict(globals_)
    members = {}
    for name, row in table.items():
        if row["solver"]:
            members.setdefault(paired(name)[0], []).append(name)
    moves = {pool: np.zeros(3) for pool in members}
    for value, (pool, kind, axis, _) in zip(unknowns, entries):
        if kind == "link":
            moves[pool][axis] = LINK_UNIT * value
        elif kind == "trust":
            for name in members[pool]:
                rows[name]["trust"] = float(table[name]["trust"] * np.exp(LOG_UNIT * value))
        elif kind == "global":
            weights[pool] = float(globals_[pool] * np.exp(LOG_UNIT * value))
    for pool, names in members.items():
        for name in names:
            rows[name]["link"] = [float(value) for value in np.asarray(starts[name]) + moves[pool] * paired(name)[1]]
    return rows, weights


def offsets(unknowns, entries):
    """Each group end's move off MyoFullBody's own centre ({centre: [3]}, metres in its body's frame, source model),
    a right end its left one's mirrored."""
    found = {}
    for value, (pool, kind, axis, _) in zip(unknowns, entries):
        if kind == "centre":
            for centre, factor in centre_members(pool):
                found.setdefault(centre, [0.0, 0.0, 0.0])[axis] = LINK_UNIT * float(value) * float(factor[axis])
    return found


def bounds(entries):
    """least_squares' bounds (lower, upper) in the unknowns' units: links within REACH, centres and end shifts within
    END_REACH, weights within WEIGHT_REACH."""
    reach = {"link": REACH / LINK_UNIT, "centre": END_REACH / LINK_UNIT, "end": END_REACH / LINK_UNIT}
    reach = np.array([reach.get(kind, WEIGHT_REACH) for _, kind, _, _ in entries])
    return -reach, reach


def prior(unknowns, entries):
    """The prior's residuals: each link's move from its anatomical start, each centre's from MyoFullBody's own and
    each end shift's from its start (the shift read at rest in SOMA's skin), over PRIOR."""
    return np.array([LINK_UNIT * value / PRIOR for value, (_, kind, _, _) in zip(unknowns, entries)
                     if kind in MOVES])

def reached(segments):
    """The segments a landmark on `segments` mainly moves: their own, their parents and their children."""
    near = set(segments)
    for segment in segments:
        near.add(PARENT.get(segment, segment))
        near.update(child for child, parent in PARENT.items() if parent == segment)
    return near


def sparsity(entries, rows, cases):
    """The Jacobian's pattern (residuals x unknowns, 0/1): `rows` one case's labels, repeated for `cases` cases, then
    the prior's rows (each link's and centre's own). A landmark or group end reaches the rows of the groups it
    reaches (`reached`) and their regions, the floor row when one of them is GROUNDED; a global weight every row; a
    trust no prior row."""
    links = [index for index, (_, kind, _, _) in enumerate(entries) if kind in MOVES]
    pattern = np.zeros((len(rows) * cases + len(links), len(entries)), dtype=np.int8)
    for column, (_, kind, _, segments) in enumerate(entries):
        near = reached(segments) if segments else None
        regions = {REGION[segment] for segment in near} if near else None
        grounded = near is None or bool(regions & set(GROUNDED))
        hit = [near is None or (grounded if label == "floor" else key in regions if label == "skin" else key in near)
               for label, key in rows]
        pattern[:len(rows) * cases, column] = np.tile(hit, cases)
    for row, column in enumerate(links):
        pattern[len(rows) * cases + row, column] = 1
    return pattern
