"""Level 2's sampled frames posed on the card (#70, option A, 2026-10-30): one launch per frame for every set of a
body (`_sets.Sets`), each frame seeded by that set's previous frame, each recording restarted from its own start
(`Frames.start`), a frame whose gimbal rests on a range's end also fitted from that gimbal's mirror, the lower cost
kept (`restarted_across`, mink's `Frames.restarted`). Chosen over mink because mink stops on its
ConfigurationLimit bounds where the card does not (heavy_short_legged frame 16: cost 0.307 against 0.0094, the card
inside every range), and that holds level 2's right-arm constants on MARK_MOST."""
import numpy as np

from .._frames import refitted


def path_across(sets, turns, points, firsts, frames):
    """Every set's sampled frames' angles ([frames x nq] per set): `turns`, `points` one array per set, `firsts` the
    frame indices where a recording begins, `frames` each set's mink `Frames` (its `start` the seed there)."""
    count, found, seeds = len(turns[0]), [[] for _ in turns], None
    for index in range(count):
        frame_turns = [rows[index:index + 1] for rows in turns]
        frame_points = [rows[index:index + 1] for rows in points]
        if index in firsts:
            seeds = [np.array([own.start(at[0], to[0])]) for own, at, to in zip(frames, frame_turns, frame_points)]
        solved = [qpos for qpos, _ in sets.angles(frame_turns, frame_points, seeds)]
        seeds = restarted_across(sets, frames, frame_turns, frame_points, solved)
        for number, qpos in enumerate(seeds):
            found[number].append(qpos[0])
    return [np.array(rows) for rows in found]


def restarted_across(sets, frames, turns, points, found):
    """Each set's one frame (`found` [1, nq] per set, `turns`, `points` its targets [1, ...]) refitted off its gimbals'
    range ends (`_frames.refitted`, each round's seeds of every set in one launch, a set without one given its own fit
    again, unread): mink's `Frames.restarted`. A refit that does not stop is dropped, and a round's every one when its
    launch leaves a connect open."""
    def fits(at, seeds):
        own = [[index for index, number in enumerate(at) if number == owner] for owner in range(len(found))]
        given = [seeds[indices] if indices else row for indices, row in zip(own, found)]
        try:
            solved = sets.angles([np.repeat(rows, len(seed), axis=0) for rows, seed in zip(turns, given)],
                                 [np.repeat(rows, len(seed), axis=0) for rows, seed in zip(points, given)], given,
                                 marked=True)
        except ArithmeticError:
            return seeds, np.zeros(len(seeds), dtype=bool)
        poses, stopped = np.array(seeds, dtype=float), np.zeros(len(seeds), dtype=bool)
        for indices, (qpos, steps) in zip(own, solved):
            poses[indices], stopped[indices] = qpos[:len(indices)], steps[:len(indices)] >= 0
        return poses, stopped
    kept = refitted(frames, np.concatenate(found), np.concatenate(turns), np.concatenate(points), fits)
    return [row[None] for row in kept]


def recording_firsts(lengths):
    """The indices where each recording's frames begin, the recordings' `lengths` laid end to end."""
    return set(np.cumsum([0] + list(lengths))[:-1].tolist())
