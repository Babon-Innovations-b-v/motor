"""The person's constants (#70's level 2) by scipy's `least_squares` with bounds, solved together with the angles of
the frames given as one sparse problem (the recipe of 2026-10-28: alternating mink's angles and the constants
converged linearly, where the joint problem reached machine precision in 17 evaluations on 30 frames). The unknowns
are the constants (each free marker's move on its body and each joint inside a bone group's move in its parent; the
lengths are SOMA's, from the sizing, never solved here) and each frame's leading coordinates (the root's place and its turn as a rotation
vector off mink's, each leading hinge and slide; a follower set from its leader by the model's coupling, the held
fingers as they stand); the held markers' moves stand as given. The rows are every frame's turn errors and marker
place errors, weighed as mink weighs them (`_frames.weights`, OpenSim's), then a prior row per unknown constant: a marker's move to its landmark's link at its marker's own
weight (a move and its body's place trade one for one), within `MARK_MOST`; an inside joint's move to its file's
place at the markers' mean weight, within `MARK_MOST` too (as small as a landmark's correction). Warm from mink's
angles at the start constants (Cotton et al. 2026, the idea only: cold, theirs explained the markers with a wrong pose).
The leading joints' ranges are the box bounds; the followers' own are not held (`Fitting.limited_model`)."""
import mujoco
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigvalsh, qr
from scipy.optimize import least_squares
from scipy.sparse import csc_matrix, diags, lil_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.spatial.transform import Rotation

from motor.fit._frames import BOUND_SLACK, held_change, weights

POLISHED = 1e-10  # the free gradient a Gauss-Newton polish takes level 2's end to (scipy's trf/lsmr stalls 2.5-3 mm short, #70)
POLISH_ROUNDS = 80  # Gauss-Newton converges linearly here (about 0.64 a round): 30 rounds left 21 of 70 tuning cases at 1.5e-10 to 4.2e-9 (2026-10-31)
# where its step overshoots (0.912 a round on g01's commercial squat, 2026-12-06) or falls short the step goes to the
# cost's low along it (`lined`); near the low a Newton step (`newton`) where its own line confirms it (NEWTON_TRUSTED)
NEWTON_ITERATIONS = 8  # conjugate gradient steps a Newton step takes at most (converged ones took 2 to 7, 2026-12-07)
NEWTON_SETTLED = 1e-3  # a Newton step is solved once its equations' residual is this share of the gradient
NEWTON_TRUSTED = (0.5, 2.0)  # the cost's low along a Newton step, in its lengths, within which the step is taken
# (2026-12-07, g03's seed step: near the low 0.93 to 1.006; far off it, where Newton's model failed, 0.002 to 0.33)
NEWTON_NEAR = (0.25, 4.0)  # Gauss-Newton's own line low, in its lengths, within which a Newton step is tried: far off
# the low a refused try took up to 18 gradients (mid_tall's seed step on the card, 2026-12-07: the low at 0.06 to 0.29
# of Gauss-Newton's step for 32 rounds, the polish 50 s, Gauss-Newton's alone 18 s; tried only within this, 25 s, the
# same 50 rounds and end); on g03's seed step, before Newton settled it, the lows were 0.29 to 4.17
LENGTHENED_MOST = 8.0  # Gauss-Newton's steps a step's line low is taken at most (`lined`): twice the longest of 183
# lines measured on seven commercial seed bodies (4.17, g03's on the card, 2026-12-07)
CURVE_STEP = 1e-6  # the largest move a direction's central differences of the exact gradient take (`curved`)
STALLED_ROUNDS = 8  # rounds with no new lowest free gradient after which the polish stands at float64's floor
FLOOR = 1e-8  # the free gradient a stalled polish may stand at (14 of 70 tuning cases stood at 1.5e-10 to 7.45e-10 the
# same at 30 and at 80 rounds, 2026-10-31: the residuals' float64 noise, not too few rounds)
BOUND_HELD = 1e-5  # an unknown this near its bound is held there by the polish
CLOSED = 1e-12  # metres: a connect's gap this small ends the closure's Newton steps (`Problem.closure`; quadratic, so
# a step's 1e-8 is ~1e-16 after one more)
CLOSE_MOST = 16  # Newton steps a frame's closure takes at most (`Problem.closure`; pinned, then again unpinned). From
# a trial far off the connects 4 left the commercial seed step's 17.7 mm open (2026-12-06, every body raised). Measured
# 2026-12-06 with a cap of 100: every closure that closed did so within 11 steps (g01's seed step, 15 clips: start
# gaps to 156 mm; the fit test's girdle opened -1/0/1 rad at its five joints through staged: 10), none between 11 and
# 100 (a frame its pins leave open never closes pinned)
OPEN_MOST = 1e-9  # metres: a connect's gap a kept point's closure may leave (`Problem.closed` raises over it, a trial
# over it is refused); the fit test's LEVEL2_CLOSED_MM. Measured 2026-12-06: every kept point's closure under 1e-12 (the
# girdle toy and the commercial mean squat), the squat's LM trials up to 3.3e-9 (each refused by its cost)
MARK_MOST = 0.03  # metres a marker may move on its body off its landmark's link
INSIDE = 1e-9  # a start this far inside its bounds (least_squares wants a start within them)
TOLD = 1e-8  # an inside joint's column this far, relative, from the others' span is one the data cannot tell (tall,
# 2026-10-29: the untold at 1e-15, the least told, a scapula's y, at 4e-3)
ON_CARD = True  # level 2 by `_card._level2_lm` (the owner's "yes make", 2026-11-03) wherever `wide`; proved on every tuning body (fit/CLAUDE.md)
WELL_TOLD = 1e-4  # the others' smallest singular value over their largest above which their span is whole (far over TOLD:
# the Gram matrix's eigenvalues are good to ~1e-13 of the largest; heavy_kimodo 2026-10-29 at 0.07)


class Problem:
    """The constants' problem on a `Fitting` over the frames of `path` (frames x nq, mink's, the charts' centres) with
    their targets `turns` (frames x groups x 3 x 3) and `points` (frames x markers x 3); `given` the constants vector
    the held markers' moves are read from, `free` the markers that may move (by index)."""

    def __init__(self, fitting, path, turns, points, given, free=()):
        self.fitting, self.turns, self.points = fitting, turns, points
        self.path = np.asarray(path, dtype=float)  # float32 angles (the card's) rounded every qpos the residuals read (#70)
        self.given = np.asarray(given, dtype=float)
        model = fitting.model
        frozen = set(fitting.frozen)
        self.root = model.jnt_qposadr[0] if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE else None
        self.leading = [joint for joint in fitting.leaders if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE
                        and model.jnt_dofadr[joint] not in frozen]
        self.width = (6 if self.root is not None else 0) + len(self.leading)
        marked = 3 * len(fitting.marks)
        self.slots = np.array([3 * mark + axis for mark in free for axis in range(3)]
                              + [marked + 3 * joint + axis for joint in range(len(fitting.inside)) for axis in range(3)],
                              dtype=int)
        self.free = list(free)
        self.costs = weights(fitting)
        self.data = mujoco.MjData(model)
        self.couplings = [(int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq]), model.eq_data[eq, :5].copy())
                          for eq in range(model.neq) if model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT]
        self.connects, self.connect_cost = held_connects(fitting), float(np.mean(self.costs[1]))
        self.signs, self.kept = None, {}  # `connect_signs`, made once; `closure`'s last ones by key

    def constants(self, unknowns):
        """The whole constants vector: the given one with the unknowns laid in."""
        found = self.given.copy()
        found[self.slots] = unknowns[:len(self.slots)]
        return found

    def qpos(self, frame, values):
        """A frame's qpos from its leading coordinates."""
        qpos = self.path[frame].copy()
        start = 0
        if self.root is not None:
            at = self.root
            qpos[at:at + 3] = values[:3]
            turn = Rotation.from_quat(self.path[frame][at + 3:at + 7], scalar_first=True) * Rotation.from_rotvec(
                values[3:6])
            qpos[at + 3:at + 7] = turn.as_quat(scalar_first=True)
            start = 6
        qpos[self.fitting.model.jnt_qposadr[self.leading]] = values[start:]
        return self.fitting.coupled(qpos)

    def poses(self, unknowns):
        """Every frame's qpos (frames x nq) at `unknowns`, `qpos` over all frames in one pass (the card's
        `_level2_wide.Wide` reads it too)."""
        model = self.fitting.model
        values = unknowns[len(self.slots):].reshape(len(self.path), self.width)
        qpos = self.path.copy()
        start = 0
        if self.root is not None:
            at = self.root
            qpos[:, at:at + 3] = values[:, :3]
            turn = Rotation.from_quat(self.path[:, at + 3:at + 7], scalar_first=True) * Rotation.from_rotvec(
                values[:, 3:6])
            qpos[:, at + 3:at + 7] = turn.as_quat(scalar_first=True)
            start = 6
        qpos[:, model.jnt_qposadr[self.leading]] = values[:, start:]
        for follower, leader, coefficients in self.couplings:
            moved = qpos[:, model.jnt_qposadr[leader]] - model.qpos0[model.jnt_qposadr[leader]] if leader >= 0 else 0.0
            qpos[:, model.jnt_qposadr[follower]] = model.qpos0[model.jnt_qposadr[follower]] + sum(
                coefficients[power] * moved ** power for power in range(5))
        return qpos

    def mappings(self, poses, values):
        """Every frame's `_level2.dof_map` (frames x nv x width) in one pass: the root's place one for one, its rotation
        vector by J_r, a leader its dof, a follower by its polynomial's slope at the frame's pose."""
        from motor.fit._card._level2 import right_jacobian
        model = self.fitting.model
        found = np.zeros((len(self.path), model.nv, self.width))
        start = 0
        if self.root is not None:
            dof = model.jnt_dofadr[0]
            found[:, dof:dof + 3, :3] = np.eye(3)
            found[:, dof + 3:dof + 6, 3:6] = [right_jacobian(rotation) for rotation in values[:, 3:6]]
            start = 6
        column = {int(joint): start + index for index, joint in enumerate(self.leading)}
        for joint, at in column.items():
            found[:, model.jnt_dofadr[joint], at] = 1.0
        for follower, leader, coefficients in self.couplings:
            if leader in column:
                moved = poses[:, model.jnt_qposadr[leader]] - model.qpos0[model.jnt_qposadr[leader]]
                found[:, model.jnt_dofadr[follower], column[leader]] += sum(
                    power * coefficients[power] * moved ** (power - 1) for power in range(1, 5))
        return found

    def start(self):
        """The unknowns' start: the constants as given, then each frame's coordinates at the path's."""
        model, found = self.fitting.model, [self.given[self.slots]]
        for qpos in self.path:
            root = [qpos[self.root:self.root + 3], np.zeros(3)] if self.root is not None else []
            found.append(np.concatenate([*root, qpos[model.jnt_qposadr[self.leading]]]))
        return np.concatenate(found)

    def bounds(self):
        """The constants' bounds (within MARK_MOST), then each frame's: the leading joints' ranges (unbounded where unlimited)."""
        model = self.fitting.model
        low, high = np.full(len(self.slots), -MARK_MOST), np.full(len(self.slots), MARK_MOST)
        limited = model.jnt_limited[self.leading].astype(bool)
        joint_low = np.where(limited, model.jnt_range[self.leading, 0], -np.inf)
        joint_high = np.where(limited, model.jnt_range[self.leading, 1], np.inf)
        free = np.full(6 if self.root is not None else 0, np.inf)
        frames = len(self.path)
        return (np.concatenate([low, np.tile(np.concatenate([-free, joint_low]), frames)]),
                np.concatenate([high, np.tile(np.concatenate([free, joint_high]), frames)]))

    def exact(self, unknowns):
        """The residuals' exact Jacobian at `unknowns` on the host's MuJoCo kinematics (`_card._level2.jacobian`)."""
        from motor.fit._card._level2 import jacobian
        return jacobian(self, unknowns)

    def residuals(self, unknowns):
        """Every frame's weighed turn errors (the geodesic angle's rotation vector, mink's) and marker errors, then the
        constants' prior rows; given connects, each frame's errors at its coordinates put on them (`closure`) and its
        connects' gaps at its coordinates as given after them (`connect_cost` a metre)."""
        fitting, data, model = self.fitting, self.data, self.fitting.model
        constants = self.constants(unknowns)
        fitting.apply(constants)
        closure = self.closure(unknowns)
        point = self.closed(unknowns)
        turn_cost, place_costs = self.costs
        held = len(self.slots)
        found = []
        for frame in range(len(self.path)):
            values = point[held + frame * self.width:held + (frame + 1) * self.width]
            data.qpos[:] = self.qpos(frame, values)
            mujoco.mj_kinematics(model, data)
            seen = data.site_xmat[fitting.frame_sites].reshape(-1, 3, 3)
            off = Rotation.from_matrix(np.transpose(seen, (0, 2, 1)) @ self.turns[frame]).as_rotvec()
            found += [turn_cost * off.ravel(),
                      (place_costs[:, None] * (data.site_xpos[fitting.place_sites] - self.points[frame])).ravel()]
            found += [] if closure is None else [self.connect_cost * closure.gaps[frame]]
        moved = 3 * len(self.free)
        found += [(place_costs[self.free][:, None] * unknowns[:moved].reshape(-1, 3)).ravel(),
                  float(np.mean(place_costs)) * unknowns[moved:held]]
        return np.concatenate(found)

    def sparsity(self):
        """Which unknowns each row reads: a frame's turn rows its own coordinates; its place rows those, a marker's
        its own move and the moves of the inside joints it rides below; given connects, every row of a frame (its gap
        rows after its place rows) the moves of the inside joints carrying one connect's body and not the other's too
        (its closure's); a prior row its own constant."""
        fitting, held = self.fitting, len(self.slots)
        groups, marks = len(fitting.frame_sites), len(fitting.place_sites)
        per = 3 * (groups + marks + len(self.connects))
        frames = len(self.path)
        found = lil_matrix((frames * per + held, held + frames * self.width), dtype=int)
        carrying = [3 * (len(self.free) + joint) + axis for joint in np.nonzero(np.any(self.connect_signs(), axis=0))[0]
                    for axis in range(3)]
        for frame in range(frames):
            found[frame * per:(frame + 1) * per, held + frame * self.width:held + (frame + 1) * self.width] = 1
            for column in carrying:
                found[frame * per:(frame + 1) * per, column] = 1
            placed = frame * per + 3 * groups
            for index, mark in enumerate(self.free):
                found[placed + 3 * mark:placed + 3 * mark + 3, 3 * index:3 * index + 3] = 1
            for joint, riders in enumerate(fitting.riding):
                column = 3 * (len(self.free) + joint)
                for mark in riders:
                    found[placed + 3 * mark:placed + 3 * mark + 3, column:column + 3] = 1
        for slot in range(held):
            found[frames * per + slot, slot] = 1
        return found

    def connect_signs(self):
        """(connects x inside joints): +1 where the inside joint carries the connect's first body and not its second,
        -1 the reverse, else 0 (its move opens the connect as its parent turns it)."""
        model, inside = self.fitting.model, self.fitting.inside

        def carries(joint_body, body):
            """Whether `joint_body` is `body` or one of its ancestors."""
            while body > 0:
                if body == joint_body:
                    return True
                body = model.body_parentid[body]
            return False
        return np.array([[float(carries(joint, first)) - float(carries(joint, second)) for joint in inside]
                         for first, _, second, _ in self.connects]).reshape(len(self.connects), len(inside))

    def gap_rows(self, pose, mapping):
        """A frame's connect gaps at its qpos `pose` (the first point less the second, world, 3 a connect) and their
        Jacobian (gaps x (constants, the frame's coordinates)): the points' place Jacobians (mj_jac) through the
        frame's `mapping` (`mappings`), an inside joint's move by its parent's turn (`connect_signs`); the constants
        as laid on."""
        model, data, held = self.fitting.model, self.data, len(self.slots)
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        if self.signs is None:
            self.signs = self.connect_signs()
        gaps, across = np.zeros(3 * len(self.connects)), np.zeros((3 * len(self.connects), held + self.width))
        place = np.zeros((3, model.nv))
        for index, (first, first_point, second, second_point) in enumerate(self.connects):
            rows = slice(3 * index, 3 * index + 3)
            for body, point, sign in ((first, first_point, 1.0), (second, second_point, -1.0)):
                world = data.xpos[body] + data.xmat[body].reshape(3, 3) @ point
                mujoco.mj_jac(model, data, place, None, world, body)
                gaps[rows] += sign * world
                across[rows, held:] += sign * place @ mapping
            for joint in np.nonzero(self.signs[index])[0]:
                column = 3 * (len(self.free) + joint)
                parent = model.body_parentid[self.fitting.inside[joint]]
                across[rows, column:column + 3] = self.signs[index, joint] * data.xmat[parent].reshape(3, 3)
        return gaps, across

    def closure(self, unknowns):
        """Every frame's coordinates put on the model's connects (Seth's acromioclavicular joint) at the unknowns'
        constants (laid on the model), as level 3 puts its poses (`_frames.closed`, the card's `_solve.Closure`): up to
        CLOSE_MOST Newton steps on the gaps alone until they are under CLOSED, each the least change of the frame's
        coordinates meeting their linearisation (`_frames.held_change`: a coordinate on its bound it pushes out held),
        clipped into the bounds; every frame's poses and mappings a pass in one array pass. A coordinate on its bound
        as given stays there (so the closure is smooth where the polish holds a coordinate on its bound, and its
        tangent, every coordinate on its bound at the closed point held, exact): a frame those pins leave open after
        CLOSE_MOST steps is closed again from its given coordinates with them free. A `Closure`; the last one kept,
        and as the closure of its own closed point too (the same point, its gaps and their Jacobian there); None
        without connects. Its `left`: the largest gap at the values (the passes spent, or a bound held it)."""
        if not self.connects:
            return None
        self.fitting.apply(self.constants(unknowns))
        key = np.asarray(unknowns, dtype=float).tobytes() + self.fitting.model.body_pos.tobytes()
        if key in self.kept:
            return self.kept[key]
        held, width, frames = len(self.slots), self.width, len(self.path)
        low, high = (bound[held:held + width] for bound in self.bounds())
        found, ending = (Closure(frames, width, held, 3 * len(self.connects)) for _ in range(2))
        point = np.array(unknowns, dtype=float)
        values = point[held:].reshape(frames, width)
        given, steps, moving = values.copy(), np.zeros(frames, dtype=int), list(range(frames))
        pinned = (values <= low + BOUND_SLACK) | (values >= high - BOUND_SLACK)
        while moving:
            first = not steps.any()
            poses = self.poses(point)
            mappings = self.mappings(poses, values)
            for frame in list(moving):
                gaps, across = self.gap_rows(poses[frame], mappings[frame])
                if first:
                    found.gaps[frame], found.across[frame] = gaps, across
                ending.gaps[frame], ending.across[frame] = gaps, across
                if np.abs(gaps).max() <= CLOSED:
                    moving.remove(frame)
                elif steps[frame] == CLOSE_MOST and pinned[frame].any():
                    values[frame], pinned[frame], steps[frame] = given[frame], False, -1
                elif steps[frame] == CLOSE_MOST:
                    moving.remove(frame)
                else:
                    change = held_change(np.where(pinned[frame][None, :], 0.0, across[:, held:]), gaps,
                                         values[frame] <= low + BOUND_SLACK, values[frame] >= high - BOUND_SLACK)[0]
                    values[frame] = np.clip(values[frame] + change, low, high)
                steps[frame] += 1
        found.values, found.left = values, float(np.abs(ending.gaps).max())
        for frame, held_at in enumerate((values <= low + BOUND_SLACK) | (values >= high - BOUND_SLACK)):
            gap_turns = np.where(held_at[None, :], 0.0, ending.across[frame, :, held:])
            found.tangents[frame, :, held:] = np.eye(width)
            found.tangents[frame] -= np.linalg.lstsq(gap_turns, ending.across[frame], rcond=None)[0]
        ending.values, ending.tangents, ending.left = found.values, found.tangents, found.left
        self.kept = {key: found, point.tobytes() + self.fitting.model.body_pos.tobytes(): ending}
        return found

    def closed(self, unknowns):
        """The whole unknowns with every frame's coordinates put on the connects (`closure`); as given without.
        Raises when the closure leaves a gap over OPEN_MOST: a point kept or given back is on the connects."""
        closure = self.closure(unknowns)
        if closure is None:
            return unknowns
        if closure.left > OPEN_MOST:
            raise ArithmeticError(f"level 2's closure left a connect {1000 * closure.left:.2e} mm open after "
                                  f"{CLOSE_MOST} Newton steps")
        found = np.array(unknowns, dtype=float)
        found[len(self.slots):] = closure.values.ravel()
        return found


class Closure:
    """Every frame's coordinates put on the connects (`Problem.closure`): `values` (frames x width); the gaps (frames
    x 3 a connect) and their Jacobian `across` (frames x gaps x (constants + width)) at the coordinates as given; the
    `tangents` (frames x width x (constants + width)), the closed coordinates' derivative in the constants and the
    frame's coordinates at the closed point: [0 I] less the least change's (the columns of its coordinates on a
    bound zero) of [G_c G_q], exact on the connects (a step's linearisation there meets them to first order); `left`,
    the largest gap at `values`."""

    def __init__(self, frames, width, held, gaps):
        self.values = np.zeros((frames, width))
        self.gaps, self.across = np.zeros((frames, gaps)), np.zeros((frames, gaps, held + width))
        self.tangents = np.zeros((frames, width, held + width))
        self.left = 0.0


def held_connects(fitting):
    """The model's active connects (`_card._level2.connects`, Seth's acromioclavicular joint; none without any),
    refused when one is held on a marker's site (a move the closure does not carry)."""
    model = fitting.model
    active = [index for index in range(model.neq)
              if int(model.eq_type[index]) == int(mujoco.mjtEq.mjEQ_CONNECT) and model.eq_active0[index]]
    if not active:
        return []
    marked = {int(site) for site in fitting.mark_sites}
    if any(int(model.eq_objtype[index]) == int(mujoco.mjtObj.mjOBJ_SITE)
           and {int(model.eq_obj1id[index]), int(model.eq_obj2id[index])} & marked for index in active):
        raise ValueError("level 2's closure: a connect held on a marker's site moves with its constant")
    from motor.fit._card._level2 import connects
    return connects(model)


def told(problem, matrix):
    """The unknowns the data can tell (column indices of the whole unknowns, in order) from `matrix`, the problem's
    Jacobian at the start (#70 level 2, one rule): an inside joint's column (one axis of its move) whose part off the
    span of every other column (the markers' moves, the frames' coordinates, root place included; `off_span`) and of
    the inside columns before it in the model's order (QR without pivoting) is under TOLD of its own length is
    dropped; the constants' prior rows are left out, since they tell every column apart by construction. The model's
    order, never the pivoted QR's best-told-first: of two axes that move the markers alike (humphant_l's y and
    humphant1_l's on tall, 2026-10-31) the pivot kept whichever a 5 % change of one landmark's trust made a hair longer,
    so level 2's constants jumped by a centimetre between level 1's nudged sets and its trust columns read the jump."""
    held, marked = len(problem.slots), 3 * len(problem.free)
    data = csc_matrix(matrix)[:matrix.shape[0] - held]
    inside = np.arange(marked, held)
    others = np.setdiff1d(np.arange(data.shape[1]), inside)
    columns = data[:, inside].toarray()
    lengths = np.maximum(np.linalg.norm(columns, axis=0), 1e-300)
    _, upper = qr(off_span(data[:, others], columns) / lengths, mode="economic")
    kept = inside[np.abs(np.diag(upper)) >= TOLD] if len(inside) else inside
    return np.sort(np.concatenate([others, kept]))


def off_span(others, columns):
    """`columns` less their part in the span of the sparse `others`' columns, each scaled to unit length, as
    `qr_off_span` takes it: by the scaled columns' Gram matrix (sparse, Cholesky) when their smallest singular value
    is over WELL_TOLD of their largest, since then the pivoted QR's every diagonal is over TOLD of its first (|r_11| <=
    the largest, |r_kk| >= the smallest) and it keeps the whole span; else by that QR itself (2026-10-29: heavy_kimodo's
    11,610 x 1,350 at a ratio of 0.07, 0.2 s against the QR's 2.5 to 5.6 s, the same 58 of 96 axes kept)."""
    norms = np.sqrt(np.asarray(others.multiply(others).sum(axis=0))).ravel()
    scaled = others @ diags(1 / np.maximum(norms, 1e-300))
    gram = (scaled.T @ scaled).toarray()
    values = eigvalsh(gram)
    if len(values) and values[0] > (WELL_TOLD ** 2) * values[-1]:
        return columns - scaled @ cho_solve(cho_factor(gram), scaled.T @ columns)
    return qr_off_span(others.toarray(), columns)


def qr_off_span(others, columns):
    """`columns` less their part in the span of `others`' columns scaled to unit length, that span the column-pivoted
    QR's columns whose diagonal is over TOLD of its first (the rule's reference path)."""
    basis, upper, _ = qr(others / np.maximum(np.linalg.norm(others, axis=0), 1e-300), mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(upper))
    basis = basis[:, :int((diagonal > TOLD * diagonal[0]).sum())] if len(diagonal) else basis[:, :0]
    return columns - basis @ (basis.T @ columns)


def staged(fitting, path, turns, points, given, free=(), jacobian=None, wide=False, card=None):
    """The constants (the whole vector, as `Fitting.unpack` reads it) and the frames' angles (frames x nq) that best
    meet the frames' targets together, from `given` and mink's path; the model is left with the constants laid on,
    and the solve's evaluation count. Only the unknowns the data can tell are solved (`told`, from the exact Jacobian
    at the start in float64; an untold inside joint axis stays at its file's place). `jacobian(problem, unknowns)` (the
    exact one, `_card._level2.jacobian`) replaces scipy's 2-point differences in the problem's sparse pattern, the
    reference, when given. `wide`: the residuals and the exact Jacobian for least_squares and the polish
    from `_card._level2_wide.Wide` (every frame's float64 kinematics on the card; equal to the host's to float64's
    rounding), `jacobian` then unused; `told` reads the host's either way. `card` (default ON_CARD when `wide`; needs `wide`):
    scipy's least_squares replaced by `_card._level2_lm` (Levenberg-Marquardt, the frames eliminated on the card by
    the Schur complement), the same polish after it."""
    problem, begin, keep, bounds = prepared(fitting, path, turns, points, given, free, wide)
    if (ON_CARD and wide if card is None else card):
        if not wide:
            raise ValueError("level 2's card solve reads the card's float64 evaluator: staged(wide=True)")
        from motor.fit._card._level2_lm import Set, solved
        (unknowns,), (evaluations,) = solved([Set(problem, begin, keep, bounds)])
        return finished(problem, polished(problem, unknowns, keep, bounds), evaluations)
    low, high = bounds

    def whole(unknowns):
        """The whole unknowns: `begin` with the told ones laid in."""
        found = begin.copy()
        found[keep] = unknowns
        return found

    if wide:
        jacobian = lambda problem, unknowns: problem.exact(unknowns)  # noqa: E731
    exact = {"jac": lambda unknowns: jacobian(problem, whole(unknowns))[:, keep]} if jacobian is not None else {
        "jac_sparsity": problem.sparsity().tocsc()[:, keep]}
    # scipy's own tolerances: the polish settles (at ftol 1e-12 trf took ~400 s a real body and still stalled, #70)
    found = least_squares(lambda unknowns: problem.residuals(whole(unknowns)), begin[keep],
                          bounds=(low[keep], high[keep]), x_scale="jac", method="trf", tr_solver="lsmr", **exact)
    return finished(problem, polished(problem, whole(found.x), keep, bounds), int(found.nfev))


def staged_across(cases):
    """`staged(..., wide=True, card=True)` of several sets at once (`cases` [(fitting, path, turns, points, given,
    free)], one model): every set's frames eliminated in one card launch a round (`_card._level2_lm.solved`), each
    set polished on its own after. [(constants, angles, evaluations)] in the cases' order."""
    from motor.fit._card._level2_lm import Set, solved
    ready = [prepared(*case, True) for case in cases]
    found, evaluations = solved([Set(*one) for one in ready])
    return [finished(problem, polished(problem, unknowns, keep, bounds), count)
            for (problem, _, keep, bounds), unknowns, count in zip(ready, found, evaluations)]


def prepared(fitting, path, turns, points, given, free, wide):
    """A set's (problem, start, told columns, bounds): the problem the host's or, `wide`, the card's float64
    evaluator; the start the path's, just inside the bounds; `told` on the host's exact Jacobian there."""
    host = Problem(fitting, path, turns, points, given, free)
    low, high = host.bounds()
    begin = np.clip(host.start(), np.where(np.isfinite(low), low + INSIDE, low),
                    np.where(np.isfinite(high), high - INSIDE, high))
    # always the host's MuJoCo double kinematics: the card's floats blur TOLD, and even the card's float64 order of
    # sums flips the pivoted QR's pick between two equally told axes (tall 2026-10-31: the root's x or the thorax's,
    # 2.85 mm, the same residuals; the lumbar bones between them move)
    keep = told(host, host.exact(begin))
    if wide:
        from motor.fit._card._level2_wide import Wide
        return Wide(host), begin, keep, (low, high)
    return host, begin, keep, (low, high)


def finished(problem, unknowns, evaluations):
    """(constants, angles frames x nq, evaluations) at the solved whole `unknowns`, its frames put on the connects
    (`Problem.closed`), the constants laid on the model."""
    constants = problem.constants(unknowns)
    unknowns = problem.closed(unknowns)
    problem.fitting.apply(constants)
    held = len(problem.slots)
    angles = np.array([problem.qpos(frame, unknowns[held + frame * problem.width:held + (frame + 1) * problem.width])
                       for frame in range(len(problem.path))])
    return constants, angles, evaluations


def off_bounds(unknowns, keep, bounds):
    """The told unknowns (of `keep`) further than BOUND_HELD inside both their bounds."""
    low, high = bounds
    inside = (unknowns[keep] > low[keep] + BOUND_HELD) & (unknowns[keep] < high[keep] - BOUND_HELD)
    return np.asarray(keep)[inside]


def polished(problem, unknowns, keep, bounds):
    """`unknowns` moved by steps on the told unknowns off their bounds: a Newton step (`newton`), tried where the
    cost's low along Gauss-Newton's step lies within NEWTON_NEAR of its length, where the low along its own (`lined`)
    lies within NEWTON_TRUSTED of its length, else the Gauss-Newton step (the exact float64 Jacobian, `problem.exact`:
    the host's or `_card._level2_wide`'s, a sparse direct solve) to the cost's low along it; each halved until the
    cost falls and kept within the bounds, the frames put on the connects at the start and after each step
    (`Problem.closed`), until their gradient is under POLISHED, or the lowest it reached once STALLED_ROUNDS find none
    lower and that is under FLOOR; raises when POLISH_ROUNDS do neither."""
    low, high = bounds
    found = problem.closed(unknowns.copy())
    best, lowest, since = found, np.inf, 0
    for _round in range(POLISH_ROUNDS):
        free = off_bounds(found, keep, bounds)
        residuals = problem.residuals(found)
        matrix = problem.exact(found)[:, free].tocsc()
        gradient = matrix.T @ residuals
        if not len(free) or np.abs(gradient).max() < POLISHED:
            return found
        best, lowest, since = (found, np.abs(gradient).max(), 0) if np.abs(gradient).max() < lowest else (
            best, lowest, since + 1)
        if since >= STALLED_ROUNDS and lowest < FLOOR:
            return best
        normal = splu((matrix.T @ matrix).tocsc())
        gauss = normal.solve(-gradient)
        length = lined(problem, found, free, gauss, bounds, gradient)
        step = None
        if length is not None and NEWTON_NEAR[0] <= length <= NEWTON_NEAR[1]:
            solved = newton(problem, found, free, gradient, gauss, normal)
            step = trusted(problem, found, free, solved, bounds, gradient)
        if step is None:
            step = gauss * (length or 1.0)
        moved = descended(problem, found, free, step, (low, high))
        found = problem.closed(moved if moved is not found else steadied(problem, found, free, step, (low, high),
                                                                         gradient))
    raise ArithmeticError(f"level 2's polish left a free gradient of {np.abs(gradient).max():.2e} after {POLISH_ROUNDS} rounds")


def free_gradient(problem, unknowns, free):
    """The cost's exact gradient on the `free` unknowns at `unknowns` (half the cost's: J'r)."""
    return problem.exact(unknowns)[:, free].T @ problem.residuals(unknowns)


def curved(problem, unknowns, free, direction):
    """The cost's Hessian (half the cost's: J'J and the residuals' second-order term) times `direction` on the `free`
    unknowns, by central differences of the exact gradient (`free_gradient`) CURVE_STEP at most each way (one-sided
    ones stood the commercial mean's squat and arms raise at 1.24e-10 on the card, 2026-12-07; central: 2.4e-11)."""
    size = CURVE_STEP / max(np.abs(direction).max(), 1e-300)
    ahead, behind = unknowns.copy(), unknowns.copy()
    ahead[free] += size * direction
    behind[free] -= size * direction
    return (free_gradient(problem, ahead, free) - free_gradient(problem, behind, free)) / (2 * size)


class Unbent(Exception):
    """Conjugate gradients met a direction the cost's Hessian does not curve up along (`newton`)."""


def newton(problem, unknowns, free, gradient, gauss, normal):
    """The Newton step on the `free` unknowns (the cost's Hessian, `curved`, against -`gradient`) by scipy's conjugate
    gradients preconditioned by Gauss-Newton's matrix (its factor `normal`), from Gauss-Newton's step `gauss`; None
    when they meet a direction the Hessian does not curve up along (`bent`) or NEWTON_ITERATIONS leave the equations'
    residual over NEWTON_SETTLED of the gradient. Where the residuals' second-order term cancels most of
    Gauss-Newton's curvature its steps fall short, 0.96 a round (slim_long_legged's seed step: scapula abduction
    nearly parallel to winging), and where two directions differ in it they zigzag even when each is taken to its
    line's low (g03's seed step on the card, 2026-12-07: 0.43 and 1.07 of Gauss-Newton's curvature alternating, 0.68
    a round, standing at 3.9e-10); Newton's step takes both at once (g03: 7.9e-8 to 7.3e-13 in two)."""
    size = len(free)
    hessian = LinearOperator((size, size), lambda direction: bent(problem, unknowns, free, direction), dtype=float)
    preconditioner = LinearOperator((size, size), normal.solve, dtype=float)
    try:
        step, unsolved = cg(hessian, -gradient, x0=gauss.copy(), rtol=NEWTON_SETTLED, maxiter=NEWTON_ITERATIONS,
                            M=preconditioner)
    except Unbent:
        return None
    return None if unsolved else step


def bent(problem, unknowns, free, direction):
    """The cost's Hessian times `direction` (`curved`); raises Unbent where it does not curve up along it (scipy's
    conjugate gradients have no exit there)."""
    product = curved(problem, unknowns, free, direction)
    if float(direction @ product) <= 0:
        raise Unbent
    return product


def trusted(problem, unknowns, free, step, bounds, gradient):
    """The Newton `step` taken to the cost's low along it (`lined`) when that lies within NEWTON_TRUSTED of its
    length (so its quadratic model holds); else None. Far off the low the Hessian's model fails though its equations
    are solved (g03's seed step, 2026-12-07: the low at 0.002 of the step, the polish crawling 0.997 a round)."""
    length = None if step is None else lined(problem, unknowns, free, step, bounds, gradient)
    return None if length is None or not NEWTON_TRUSTED[0] <= length <= NEWTON_TRUSTED[1] else length * step


def lined(problem, unknowns, free, step, bounds, gradient):
    """The length, in `step`s, to where the cost's slope along `step` (on the `free` entries) crosses zero, by the
    secant of that slope at its start (`gradient`) and at the step's end (the exact gradient there), shortened to the
    bounds and to LENGTHENED_MOST: when the whole step stays within the bounds and on the connects (its closure within
    OPEN_MOST), starts downhill, the slope rises along it and the point taken is on the connects too; else None.
    Both ways: Gauss-Newton's own length overshoots where the residuals' curvature adds to the cost's (g01's
    commercial squat on the processors, 2026-12-06: the cost's curvature along it 1.91 times Gauss-Newton's, the
    polish 0.912 a round, alternating, standing at 1.59e-9 after 80 rounds; cut, 7.2e-11 in 33) and falls short where
    it takes from it (g03's seed step: 0.43 of it)."""
    low, high = bounds
    ended = unknowns.copy()
    ended[free] += step
    if np.any(ended[free] < low[free]) or np.any(ended[free] > high[free]):
        return None
    closure = problem.closure(ended)
    if closure is not None and closure.left > OPEN_MOST:
        return None
    start_slope = float(step @ gradient)
    end_slope = float(step @ free_gradient(problem, ended, free))
    if start_slope >= 0 or end_slope <= start_slope:
        return None
    room = np.inf
    for edge, rising in ((high[free], step > 0), (low[free], step < 0)):
        if rising.any():
            room = min(room, float(np.min((edge[rising] - unknowns[free][rising]) / step[rising])))
    length = min(start_slope / (start_slope - end_slope), room, LENGTHENED_MOST)
    taken = unknowns.copy()
    taken[free] += length * step
    closure = problem.closure(taken)
    return None if closure is not None and closure.left > OPEN_MOST else length


def descended(problem, unknowns, free, step, bounds):
    """`unknowns` with `step` laid on its `free` entries, clipped into the bounds and halved until the cost falls (the
    unknowns as they stand when no halving does). A fall is strict: an equal cost is one the cost cannot see, left to
    `steadied` (heavy_kimodo, 2026-10-30: with `<=` a halving 1e-13 long at an equal cost was taken every round, so the
    polish stood at a free gradient of 1.48e-10 for its last 10 rounds and `steadied` was never asked)."""
    low, high = bounds
    cost = float(np.sum(problem.residuals(unknowns) ** 2))
    for halving in range(30):
        moved = unknowns.copy()
        moved[free] = np.clip(unknowns[free] + step / 2 ** halving, low[free], high[free])
        if float(np.sum(problem.residuals(moved) ** 2)) < cost:
            return moved
    return unknowns


def steadied(problem, unknowns, free, step, bounds, gradient):
    """`unknowns` with the whole `step` laid on its `free` entries (clipped into the bounds) when there its free
    gradient is smaller than `gradient`, else `unknowns`: the polish's test once the cost cannot tell the step's fall
    (mean_kimodo, 2026-10-30: at a free gradient of 1.59e-10 the Gauss-Newton step's predicted fall was 4.4e-17 on a
    cost of 0.867, under the residuals' own float64 noise, so every halving was refused and the polish stood still)."""
    low, high = bounds
    moved = unknowns.copy()
    moved[free] = np.clip(unknowns[free] + step, low[free], high[free])
    reached = problem.exact(moved)[:, free].T @ problem.residuals(moved)
    return moved if np.abs(reached).max() < np.abs(gradient).max() else unknowns
