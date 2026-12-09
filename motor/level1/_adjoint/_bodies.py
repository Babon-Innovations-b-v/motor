"""The pieces of one real tuning body for `_taped.TapedSites` (#70, numpy only): MyoFullBody batched per frame is one
Newton model holding a copy of the body per frame, its joint_q every copy's coordinates in turn. `copied_couplings`
turns the card's projection (`fit/_card/_project.Projection`'s fields, MuJoCo coordinates) into `TapedSites`'
`couplings=` for that model."""
import numpy as np

ROOT_COORDS = 7  # a free root's coordinates (place, turn): MuJoCo's and Newton's differ only in the turn's order


def copied_couplings(follower_coord, leader_coord, follower_rest, leader_rest, poly, frozen_coord, solved_rows):
    """`TapedSites`' couplings (free_coord, follower_coord, leader_free, follower_rest, leader_rest, poly, base) for
    a body copied once per row of `solved_rows` (frames, nq: the card's solved joint_q, Newton's order, laid copy
    by copy). The pose is every copy's free coordinates in turn: not a follower, not frozen. A follower of a frozen
    leader is constant, so it stays at its solved value; a follower led by another follower is refused (the tape
    reads a leader off the pose only)."""
    rows = np.asarray(solved_rows, dtype=float)
    frames, size = rows.shape
    followers = [int(coord) for coord in follower_coord]
    frozen = {int(coord) for coord in frozen_coord}
    if any(0 <= int(leader) and int(leader) in followers for leader in leader_coord):
        raise ValueError("a follower led by another follower: the tape reads leaders off the pose only")
    if any(coord < ROOT_COORDS for coord in followers + sorted(frozen)):
        raise ValueError("a root coordinate coupled or frozen: MuJoCo's and Newton's root orders differ there")
    kept = [index for index, leader in enumerate(leader_coord) if int(leader) not in frozen]
    free = [coord for coord in range(size) if coord not in set(followers) | frozen]
    place = {coord: index for index, coord in enumerate(free)}
    copied = lambda values, step: np.concatenate([np.asarray(values) + copy * step for copy in range(frames)])
    leaders = [place[int(leader_coord[index])] if int(leader_coord[index]) >= 0 else -1 for index in kept]
    return (copied(free, size).astype(int),
            copied([followers[index] for index in kept], size).astype(int),
            np.concatenate([[lead + copy * len(free) if lead >= 0 else -1 for lead in leaders]
                            for copy in range(frames)]).astype(int),
            np.tile(np.asarray(follower_rest, dtype=float)[kept], frames),
            np.tile(np.asarray(leader_rest, dtype=float)[kept], frames),
            np.tile(np.asarray(poly, dtype=float).reshape(-1, 5)[kept], (frames, 1)),
            rows.reshape(-1))


def pose_of(couplings, solved_rows):
    """The free pose (every copy's free coordinates in turn) of `solved_rows` under `copied_couplings`' map."""
    return np.asarray(solved_rows, dtype=float).reshape(-1)[couplings[0]]


TURN = slice(3, 7)  # a copy's root turn (Newton's x, y, z, w) inside its free coordinates


def tangent_basis(quat):
    """Three orthonormal columns (4, 3) spanning the directions perpendicular to the unit quaternion `quat`."""
    unit = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    spans, _, _ = np.linalg.svd(np.eye(4) - np.outer(unit, unit))
    return spans[:, :3]


class RootTurns:
    """The inner pose with each copy's root turn as 3 tangent dofs instead of its 4 coordinates, so the inner Hessian
    has no direction along the quaternion's norm: a copy's turn is (q0 + E w) / |q0 + E w|, q0 the solved turn, E its
    `tangent_basis`, w = 0 at the solved pose. `per_copy` is one copy's free-coordinate count (`copied_couplings`)."""

    def __init__(self, pose, per_copy):
        self.full_pose = np.asarray(pose, dtype=float).copy()
        self.per_copy = int(per_copy)
        self.copies = self.full_pose.size // self.per_copy
        turns = self.full_pose.reshape(self.copies, self.per_copy)[:, TURN]
        self.anchors = turns / np.linalg.norm(turns, axis=1, keepdims=True)
        self.bases = np.stack([tangent_basis(turn) for turn in self.anchors])

    def reduced(self):
        """The solved pose in the chart: each copy's free coordinates with its turn's 4 replaced by w = 0's 3."""
        rows = self.full_pose.reshape(self.copies, self.per_copy)
        return np.concatenate([rows[:, :TURN.start], np.zeros((self.copies, 3)), rows[:, TURN.stop:]], axis=1).ravel()

    def _split(self, reduced):
        rows = np.asarray(reduced, dtype=float).reshape(self.copies, self.per_copy - 1)
        return rows[:, :TURN.start], rows[:, TURN.start:TURN.start + 3], rows[:, TURN.start + 3:]

    def full(self, reduced):
        """The pose `TapedSites` takes (every copy's 4 turn coordinates, unit) at a chart point."""
        head, tangents, tail = self._split(reduced)
        raw = self.anchors + np.einsum("cij,cj->ci", self.bases, tangents)
        return np.concatenate([head, raw / np.linalg.norm(raw, axis=1, keepdims=True), tail], axis=1).ravel()

    def pulled(self, reduced, gradient):
        """The chart's gradient at `reduced` from the full pose's `gradient` there (the chain rule through the
        normalised turn: (I - n n^T) / |raw| E per copy)."""
        head, tangents, tail = self._split(reduced)
        rows = np.asarray(gradient, dtype=float).reshape(self.copies, self.per_copy)
        raw = self.anchors + np.einsum("cij,cj->ci", self.bases, tangents)
        length = np.linalg.norm(raw, axis=1, keepdims=True)
        unit = raw / length
        along = rows[:, TURN] - unit * np.sum(unit * rows[:, TURN], axis=1, keepdims=True)
        turned = np.einsum("cij,ci->cj", self.bases, along / length)
        return np.concatenate([rows[:, :TURN.start], turned, rows[:, TURN.stop:]], axis=1).ravel()

    def pulled_rows(self, reduced, rows):
        """Derivative rows (count, full pose size) over `TapedSites`' full pose as rows over the chart at `reduced`
        (each row through `pulled`), so `TapedMeasures`' rows meet the Body's inner unknowns."""
        return np.stack([self.pulled(reduced, row) for row in np.asarray(rows, dtype=float)])


class Pinned:
    """The inner unknowns with the bound-held entries kept in place, so every frame's block keeps one size: a held
    entry is read at its solved value whatever the inner point says (`whole`), and its gradient is the unit spring
    inner - solved (`gradient`), zero at the optimum with a unit row in H and no outer mix, so its derivative is zero
    and the free entries' is the one of the pose with it dropped. `held` a mask over `solved` (the inner point)."""

    def __init__(self, solved, held):
        self.solved = np.asarray(solved, dtype=float).copy()
        self.held = np.asarray(held, dtype=bool)

    def whole(self, inner):
        """`inner` with every held entry back at its solved value."""
        whole = np.array(inner, dtype=float)
        whole[self.held] = self.solved[self.held]
        return whole

    def gradient(self, inner, found):
        """`found` (the gradient at `whole(inner)`) with each held entry replaced by its spring inner - solved."""
        pinned = np.array(found, dtype=float)
        pinned[self.held] = np.asarray(inner, dtype=float)[self.held] - self.solved[self.held]
        return pinned

    def rows(self, rows):
        """Derivative rows over the inner unknowns with every held entry's column zero: `whole` never reads a held
        entry, so no residual moves with it."""
        kept = np.array(rows, dtype=float)
        kept[:, self.held] = 0.0
        return kept


class Held:
    """Level 3's inner unknowns with the connects it holds (`TapedSites(connects=)`, Seth's acromioclavicular joint):
    each frame's block is its chart pose (`chart` entries) then its connects' multipliers (`gaps` entries, 3 a
    connect), so the Body's gradient is the Lagrangian's stationarity and the gaps (the KKT system) and H its
    block-arrow KKT matrix. Without connects (`gaps` 0) every map gives its argument back unchanged."""

    def __init__(self, frames, chart, gaps):
        self.frames, self.chart, self.gaps = int(frames), int(chart), int(gaps)
        self.size = self.chart + self.gaps

    def split(self, inner):
        """(the chart poses, the multipliers), each flat frame by frame, from the Body's `inner`."""
        if not self.gaps:
            return inner, np.zeros(0)
        blocks = np.asarray(inner, dtype=float).reshape(self.frames, self.size)
        return blocks[:, :self.chart].ravel(), blocks[:, self.chart:].ravel()

    def joined(self, chart, multipliers):
        """The Body's inner (or gradient) from the chart part and the multipliers' (or gaps') part, frame by frame."""
        if not self.gaps:
            return chart
        return np.concatenate([np.asarray(chart, dtype=float).reshape(self.frames, self.chart),
                               np.asarray(multipliers, dtype=float).reshape(self.frames, self.gaps)], axis=1).ravel()

    def rows(self, rows):
        """Derivative rows over the chart poses as rows over the Body's inner, every multiplier's column zero (no row
        reads a multiplier)."""
        if not self.gaps:
            return rows
        rows = np.asarray(rows, dtype=float)
        return np.stack([self.joined(row, np.zeros(self.frames * self.gaps)) for row in rows])


def held_multipliers(gradient, held, chart):
    """Each frame's connect multipliers at level 3's solve, the chart point `chart`: the least squares lambda of
    g + A^T lambda = 0 on the frame's free entries (`gradient(multipliers)` the Body's at `chart`, its chart part
    linear in them, so A^T's columns are its change for a unit multiplier of every frame at once), the KKT point the
    card's held rows solve to. Raises where a frame's free entries do not move all its gaps (A short of full rank: no
    multiplier, a singular KKT block)."""
    base = held.split(gradient(held.joined(chart, np.zeros(held.frames * held.gaps))))[0].reshape(held.frames, -1)
    across = np.zeros((held.frames, held.chart, held.gaps))
    for gap in range(held.gaps):
        unit = np.zeros((held.frames, held.gaps))
        unit[:, gap] = 1.0
        moved = held.split(gradient(held.joined(chart, unit.ravel())))[0].reshape(held.frames, -1)
        across[:, :, gap] = moved - base
    found = []
    for frame in range(held.frames):
        multipliers, _, rank, _ = np.linalg.lstsq(across[frame], -base[frame], rcond=None)
        if rank < held.gaps:
            raise ValueError(f"frame {frame}: its free entries move {rank} of its {held.gaps} connect gaps")
        found.append(multipliers)
    return np.concatenate(found)


SETTLE_STEP = 1e-4  # `settled`'s Hessian differences, as `_check_columns`' arrow (its STEPS[0])
# `settled`'s Newton steps in turn, each kept per frame only where it lowers that frame's gradient: the commercial
# short_slim_lunge's frame 164 (2026-12-09, level 1's batch 2) stood at 1.06e-5 after one, 3.5e-7 after two
SETTLE_STEPS = 2


def settled(gradient, inner, frames, pose_size, step=SETTLE_STEP):
    """`inner` (frames blocks of `pose_size`, no constants; a frame's gradient reads its own block only) with each
    frame moved by one Newton step of `gradient` (of the inner point alone), its `arrow_hessian` block solved against
    minus its gradient there, where the step lowers that frame's largest gradient entry; a frame whose step raises it
    keeps its point (g19_kneel's frame 127, 2026-12-08: at 7e-7, the tape's float32 floor, its near-singular block
    read that noise into a 0.02 rad step that left 4.8e-4 and its connect 8.4e-5 m open)."""
    from motor.level1._adjoint import arrow_hessian
    inner = np.asarray(inner, dtype=float)
    blocks, _, _ = arrow_hessian(lambda point, _: gradient(point), inner, None, frames, pose_size, step)
    found = np.asarray(gradient(inner), dtype=float).reshape(frames, pose_size)
    stepped = inner + np.linalg.solve(blocks, -found[:, :, None]).ravel()
    after = np.asarray(gradient(stepped), dtype=float).reshape(frames, pose_size)
    lowered = np.abs(after).max(axis=1) < np.abs(found).max(axis=1)
    return np.where(np.repeat(lowered, pose_size), stepped, inner)


def level3_body(name, sites, turns, pinned, placed, size, frames, columns=None, step=1e-4, moved=None):
    """Level 3 as a `Body` over the poses only (`turns`' chart, `pinned`'s held entries kept), its outer point
    (theta, c): theta level 1's `size` unknowns, `placed(theta)` the taped outer (`sites`' offsets), c level 2's moves
    (`sites` built with `constants=`), so `mixed` over it gives g_q,theta then g_q,c; the residuals and gradient read
    the pose at `turns.full(pinned.whole(inner))`. `moved` (taped outer x c, `_real.end_moves` laid out) moves the
    taped outer with c too: the group ends laid again on the bodies level 2 moved (#78). With `columns` (placed's
    linear columns, taped outer x `size`) the Body has `products`: w^T dg/d(theta, c) for each weight column w, d/dq
    of d cost / d(theta, c) along w (H's symmetry), two taped outer gradients a column at the pose moved by `step`
    along w (normed), never one per theta. With connects held (`sites.gap_count`) each frame's block carries its
    multipliers after its chart pose (`Held`, the Body's `held`; R_q's rows laid by `held.rows`): the gradient is the
    Lagrangian's (the gradient the connects leave free, zero at the solve) then the gaps, the inner point the solve
    with `held_multipliers` (at theta and c zero), so the implicit derivative is the KKT system's and stays on the
    connects. The inner point is then `settled` (one Newton step at theta and c zero) onto the tape's own stationary
    point: the card's float32 solve stops short of it (the commercial short_kneel, 2026-12-08: frames 188 and 191
    2.5e-5 and 2.9e-5 on L3_L4_FE, 2e-5 to 4e-5 rad away; one step leaves every frame under 8.4e-7, the tape's float32
    floor 6e-7), each frame only where the step lowers its gradient, `SETTLE_STEPS` steps in turn."""
    from motor.level1._adjoint import Body
    held = Held(frames, turns.per_copy - 1, sites.gap_count // frames)

    def joined(chart, outer):
        return np.concatenate([turns.full(pinned.whole(chart)), np.asarray(outer, dtype=float)[size:]])

    def offsets(outer):
        outer = np.asarray(outer, dtype=float)
        laid = placed(outer[:size])
        return laid if moved is None else laid + np.asarray(moved) @ outer[size:]

    def gradient(inner, outer):
        chart, multipliers = held.split(inner)
        found = sites.gradient(joined(chart, outer), offsets(outer), multipliers)
        return held.joined(pinned.gradient(chart, turns.pulled(pinned.whole(chart), found[:turns.full_pose.size])),
                           sites.gaps())

    def residuals(inner, outer):
        return sites.residuals(joined(held.split(inner)[0], outer), offsets(outer))

    inner = turns.reduced()
    base = np.zeros(size + (sites.constants.size if sites.constants is not None else 0))
    if held.gaps:
        inner = held.joined(inner, held_multipliers(lambda point: gradient(point, base), held, inner))
    for _ in range(SETTLE_STEPS):
        inner = settled(lambda point: gradient(point, base), inner, frames, held.size)
    body = Body(name, residuals, gradient, inner, frames, held.size)
    body.held = held
    if columns is not None:
        def outer_gradient(inner, outer):
            chart, multipliers = held.split(inner)
            point, laid = joined(chart, outer), offsets(outer)
            by_outer = sites.outer_gradient(point, laid, multipliers)
            moves = (sites.gradient(point, laid, multipliers)[turns.full_pose.size:] if sites.constants is not None
                     else np.zeros(0))
            if moved is not None:
                moves = moves + np.asarray(moved).T @ by_outer
            return np.concatenate([np.asarray(columns).T @ by_outer, moves])

        body.products = lambda inner, outer, weights: directional_rows(outer_gradient, inner, outer, weights, step)
    return body


def directional_rows(outer_gradient, inner, outer, weights, step):
    """One row a column w of `weights`: the derivative of `outer_gradient(inner, outer)` along w, by central differences
    at `inner` +- (step / |w|) w, scaled back by |w| (a zero column a zero row)."""
    rows = []
    for weight in np.asarray(weights, dtype=float).T:
        size = float(np.linalg.norm(weight))
        if size == 0.0:
            rows.append(np.zeros(len(outer)))
            continue
        moved = (step / size) * weight
        rows.append(size * (outer_gradient(inner + moved, outer) - outer_gradient(inner - moved, outer)) / (2 * step))
    return np.stack(rows)
