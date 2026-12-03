"""Level 1's objective (#70, owner 2026-11-03): one tuning case's raw rows (`case_residuals`, in `labels`' order:
each skin region's bones' depth outside SOMA's skin, then each segment's turn error against its bone group) and their
weights (`weights`): each of the two terms over its own mean square at level 1's start, so the two weigh alike."""
import numpy as np

TERMS = ("skin", "turn")  # the objective's two terms (owner, 2026-11-03), each over its own value at the start, weighed
# alike: a stated design choice, never tuned to pass a check


def labels(found):
    """One case's residual labels ([(kind, key)]) in a fixed order, from its measures (the harness's m.json): each skin
    region's, then each SOMA segment's turn against its bone group."""
    return ([("skin", key) for key in sorted(found["bones outside depth mm"])]
            + [("turn", key) for key in sorted(found["per group rms deg"])])


def case_residuals(found):
    """One case's raw rows in `labels`' order: each region's bones' depth outside SOMA's skin (mm, root mean square:
    smooth where the share outside, the judged measure, is a step; #70, 2026-10-30) and each segment's turn error
    against its bone group (deg, root mean square over frames, on the table the stage builds its follows targets
    from: `following.judged_turn`). `weights` scales them into the objective."""
    values = {"skin": found["bones outside depth mm"], "turn": found["per group rms deg"]}
    return np.array([values[kind][key] for kind, key in labels(found)], dtype=float)


def weights(start):
    """Each case's row weights ({case: [rows]}) from the start point's measures (`start` {case: measures}): the owner's
    two terms (2026-11-03: "aim at bones in skin, and segment orientation to bone group orientation error, aswell"),
    the bones outside the skin and the turns, each its rows' mean square over every case holding it divided by that
    mean square at the start, so each term is 1 there and they weigh alike (`TERMS`). A row's weight is
    1 / sqrt(rows of its kind in its case * cases holding the kind * the kind's start mean square)."""
    shares = {kind: [] for kind in TERMS}
    for found in start.values():
        rows = case_residuals(found)
        for kind in TERMS:
            mine = rows[[index for index, (label, _) in enumerate(labels(found)) if label == kind]]
            if mine.size:
                shares[kind].append(float(np.mean(np.square(mine))))
    means = {kind: float(np.mean(values)) if values else 1.0 for kind, values in shares.items()}
    found_weights = {}
    for case, found in start.items():
        kinds = [label for label, _ in labels(found)]
        found_weights[case] = np.array([1.0 / np.sqrt(kinds.count(kind) * len(shares[kind]) * means[kind])
                                        if means[kind] > 0 else 0.0 for kind in kinds])
    return found_weights
