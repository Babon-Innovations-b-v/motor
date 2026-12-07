"""One real tuning body on the card for the adjoint (#70, Newton's Python only, never imported by `__init__.py`): its
`fit/_card/_clip.Clip` built as `evaluation/_card_batch.body_run` builds it (the module state `_case.prepared` lays,
the sizing, level 2's constants, `_clip.for_fitting`) and its clips' level 3 rows solved in one
`fit/_card/_sets.Sets([clip])` batch, each frame from its own seed, the rows in Newton's order (the free root's turn
x, y, z, w): the solved point `_bodies.copied_couplings` and `TapedSites` start from. `per_frame_model` is the body
copied once per frame for `TapedSites`, `frame_couplings` its `couplings=` off the clip's projection."""

import numpy as np

from motor.level1 import _evaluation as evaluation
from motor.level1._evaluation import _card_batch, _case
from motor.fit._card import _clip, _seeds
from motor.level1._adjoint._bodies import copied_couplings, pose_of
from motor.fit._card._sets import Sets
from motor.fit._skin import PosedSkins

# m: `per_frame_model`'s check that its file is the fitting's. Newton's float32 bodies at rest reach 0.0101 mm off
# MuJoCo's (tall_heavy's second exact step, cluster run of 2026-12-04; `_clip.MAPPED`, 0.01 mm, refused it); the lost
# write it guards moved bodies 8.7 to 31 mm (#78)
SAME_FILE = 1e-4

def set_up(table, weights, root, cases, saved, found=None):
    """One body's `Clip`, its `Fitting`, its clips' targets ({case: (turns, points)}) and the person's file for the set whose table.json,
    weights.json and rest.json are `table`, `weights` and `root`'s (`cases` {case: job path}, one body); `saved`
    (`_card_batch.Saved`) puts the module state back first, so a body never lays on top of another. `found`: the
    body's constants when solved already (`_check_columns.body_level2`, from every clip of the body), else solved from `cases`'."""
    saved.restore()
    recordings = _case.prepared(table, weights, root, cases)
    clips, rig, path, targets = _card_batch.laid_clips(root, cases, recordings)
    _, (job, person, _, worlds) = next(iter(clips.items()))
    _, _, fitting = _card_batch.cached_set_up(job, person, rig, worlds, path,
                                             _card_batch.recorded_targets(clips, targets), found)
    return _clip.for_fitting(fitting, path), fitting, targets, path


def soma_of(table, weights, root, cases, saved):
    """SOMA's side of the measures for the body `set_up` laid: (MyoFullBody's scales, SOMA's segments, every clip's
    worlds (frames, segments, 4, 4) clip after clip in `targets`' order, SOMA's rig); run after `set_up`, so the sizing
    is cached and the person's file at its path, which holds the constants, is not written again (#78: written back
    without them, `per_frame_model` built a model missing level 2's inside moves)."""
    saved.restore()
    clips, rig, path, _ = _card_batch.laid_clips(root, cases, _case.prepared(table, weights, root, cases))
    job, person, _, _ = next(iter(clips.values()))
    _, _, scales = _card_batch.sized(job, person, rig, path)
    return scales, person["segments"], np.concatenate([np.asarray(clip[3]) for clip in clips.values()]), rig


def joint_parts(clip, scales, segments, worlds):
    """`TapedMeasures`' joints on `per_frame_model`: {segment: (parts per frame [[(link, local point scaled, share)]],
    SOMA's joint per frame (frames, 3) in SOMA's frame)}, each joint's centre as `evaluation._measure.centre` reads it
    (CENTRES' bone and local point times its scale, a MIDDLE one the mean of its parts), link shifted copy by copy."""
    from motor import following as cpu
    bodies = clip.model.body_count
    joints = {}
    for segment in [segment for segment in cpu.JOINTS if segment in segments]:
        names = cpu.MIDDLE.get(cpu.JOINTS[segment], (cpu.JOINTS[segment],))
        parts = [(clip.body[cpu.CENTRES[name][0].replace("-", "_").replace(" ", "_")],
                  np.asarray(cpu.CENTRES[name][1], dtype=float) * scales[cpu.CENTRES[name][0]], 1 / len(names))
                 for name in names]
        joints[segment] = ([[(link + frame * bodies, local, share) for link, local, share in parts]
                            for frame in range(len(worlds))], worlds[:, segments.index(segment), :3, 3])
    return joints


def skin_parts(clip, rig, segments, worlds):
    """`TapedMeasures`' skins on `per_frame_model`: {scored region: (bone points per skin frame [[(link, local point in
    the link frame)]], SOMA's posed skin per skin frame [(verts, faces)])}, as `fit/_card/_measure` measures them (every
    EVERY-th frame of `worlds` taken as one clip, `fit/_skin.bone_meshes`' kept vertices, the hand's parts as "hand",
    `posed_skins`' points, a frame whose skin folds left out: `kept_skins`), each kept vertex moved off its geom into
    its body's frame, the link shifted copy by copy."""
    from scipy.spatial.transform import Rotation
    from motor.fit._card._measure import kept_skins, posed_skins, scored_labels
    from motor.fit._skin import EVERY, bone_meshes, envelope
    mjm, bodies, every = clip.mjm, clip.model.body_count, np.arange(0, len(worlds), EVERY)
    kept = kept_skins(rig, segments, worlds, every)
    frames = every[kept]
    links, locals_, bones = [], [], []
    for geom, vertices, label in bone_meshes(mjm):
        start = mjm.mesh_vertadr[mjm.geom_dataid[geom]]
        turn = Rotation.from_quat(mjm.geom_quat[geom], scalar_first=True).as_matrix()
        locals_.append(mjm.mesh_vert[start + vertices] @ turn.T + mjm.geom_pos[geom])
        links += [clip.body[label]] * len(vertices)
        bones += [label] * len(vertices)
    links, locals_, labels = np.array(links), np.concatenate(locals_), scored_labels(bones)
    skins = [(verts, envelope(rig)) for verts, keep in zip(posed_skins(rig, segments, worlds, every), kept) if keep]
    return {name: ([[(link + frame * bodies, local) for link, local in zip(links[labels == name], locals_[labels == name])]
                    for frame in frames], skins) for name in sorted(set(labels))}


def floor_parts(clip, rig, segments, worlds, rows):
    """`TapedMeasures`' floor on `per_frame_model`: the feet's colliders' surface points (`following.feet_colliders`,
    `contact.geom_surface` laid by each geom's place and turn in its body's frame) [(link, local point)] frame by frame
    over every frame of `worlds`, the link shifted copy by copy, each frame's floor (m: min(0, SOMA's lowest skin
    point, `fit/_card/_measure.skin_lowest`)) and each frame the solved `rows` hold at a leg joint's range end
    (`following.limit_held`, left out), as `following.under_floor` measures them."""
    from scipy.spatial.transform import Rotation
    from motor import following
    from motor.contact import geom_surface
    from motor.fit._card._measure import skin_lowest
    mjm, bodies, parts = clip.mjm, clip.model.body_count, []
    for geom in following.feet_colliders(mjm):
        turn = Rotation.from_quat(mjm.geom_quat[geom], scalar_first=True).as_matrix()
        link = clip.body[mjm.body(int(mjm.geom_bodyid[geom])).name]
        parts += [(link, local) for local in geom_surface(mjm, geom) @ turn.T + mjm.geom_pos[geom]]
    floors = np.minimum(0.0, np.asarray(skin_lowest(rig, segments, worlds)) / 1000)
    return ([(link + frame * bodies, local) for frame in range(len(worlds)) for link, local in parts], floors,
            following.limit_held(mjm, rows))


def turn_groups(clip, segments, worlds):
    """`TapedMeasures`' turns on `per_frame_model`: {segment: (FRAME_BODY's link per frame, identity offset, SOMA's
    turn per frame x y z w)}, the judged table folded into SOMA's side (TO_OWN.T @ the world's turn @
    `evaluation._measure.judged_turn`: the set's own table, read again from its centres), so
    each degree is `fit/_card/_measure.turn_errors`' angle between the link's turn and that one."""
    from scipy.spatial.transform import Rotation
    from motor import following as cpu
    from motor.model import TO_OWN
    frames = np.arange(len(worlds)) * clip.model.body_count
    return {segment: (frames + clip.body[cpu.FRAME_BODY[segment]], np.array([0, 0, 0, 1.0]),
                      Rotation.from_matrix(TO_OWN.T @ worlds[:, segments.index(segment), :3, :3]
                                           @ cpu.judged_turn(segment)).as_quat())
            for segment in segments if segment in cpu.FRAME_BODY}

def solved_rows(clip, targets, seeds):
    """Every clip's level 3 rows (frames x nq, Newton's order, clip after clip in `targets`' order) and steps from
    one `Sets([clip]).angles` batch, the skin rows as `evaluation.SKIN_ROWS`; `seeds` {case: qpos [frames, nq],
    MuJoCo's layout}."""
    for case, (turns, _, _) in targets.items():
        if len(seeds[case]) != len(turns):
            raise ValueError(f"{case}: {len(seeds[case])} seeds for {len(turns)} frames")
    ((qpos, steps),) = Sets([clip]).angles([np.concatenate([turns for turns, _, _ in targets.values()])],
                                           [np.concatenate([points for _, points, _ in targets.values()])],
                                           [np.concatenate([seeds[case] for case in targets])],
                                           [PosedSkins.joined([skins for _, _, skins in targets.values()])]
                                           if evaluation.SKIN_ROWS else None)
    return _seeds.newton_order(qpos), steps


def per_frame_model(fitting, path, frames):
    """Newton's model of the person's file at `path` (its inside joints moved as `fitting` holds them, as
    `_clip.for_fitting` builds it) copied `frames` times, joint_q copy by copy, built with requires_grad for the tape.
    Each copy its own world: copies in one world made Newton's finalize test every shape pair across all of them
    (`_find_shape_contact_pairs`, ~9 s of a block's ~45 s on tall_kimodo, 2026-10-31); nothing here collides."""
    import newton
    one = newton.ModelBuilder(up_axis=newton.Axis.Z)
    one.add_mjcf(str(path), convert_mjc_equality_constraints=False, parse_meshes=False)
    _clip.moved_inside(one, fitting)
    copied = newton.ModelBuilder(up_axis=newton.Axis.Z)
    for _ in range(frames):
        copied.add_world(one)
    model = copied.finalize(device=_clip.DEVICE, requires_grad=True)
    miss = body_miss(model, fitting, frames)
    if miss > SAME_FILE:
        raise ValueError(f"{path}: the per-frame model's bodies {miss * 1000:.4f} mm off the fitting's at rest "
                         "(the file is not the one the fitting was compiled from)")
    return model


def body_miss(model, fitting, frames):
    """The largest distance (m) between the first copy's body origins in `per_frame_model`'s `model` at qpos0 and
    MuJoCo's in `fitting.model` (its inside moves as the fitting holds them)."""
    import mujoco
    import newton
    data = mujoco.MjData(fitting.model)
    mujoco.mj_kinematics(fitting.model, data)
    model.joint_q.assign(np.tile(_seeds.newton_order(fitting.model.qpos0[None])[0], frames).astype(np.float32))
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    bodies = model.body_count // frames
    placed = state.body_q.numpy()[:bodies, :3].astype(float)
    wanted = [data.xpos[fitting.model.body(label.split("/")[-1]).id] for label in model.body_label[:bodies]]
    return float(np.max(np.linalg.norm(placed - np.array(wanted), axis=1)))


def frame_couplings(clip, rows):
    """`TapedSites`' couplings for `per_frame_model` at the solved `rows` (frames x nq, Newton's order) from the
    clip's projection (its one set's polynomials)."""
    projection = clip.projection
    return copied_couplings(projection.follower_coord.numpy(), projection.leader_coord.numpy(),
                            projection.follower_rest.numpy(), projection.leader_rest.numpy(),
                            projection.poly.numpy()[0], projection.frozen_coord.numpy(), rows)


def level2_constants(fitting, model, frames):
    """`TapedSites`' `constants=` on `per_frame_model`'s `model` of `frames` copies: level 2's free markers
    (`level2_free`, `fitting.place_sites`' order, which is its marks') and inside joints (as `_clip.inside_joints`, on the first copy), each
    as rows (frames, count) of every copy's own, in `fit/_constants.Problem`'s slots' order (free marks, then joints)."""
    free = np.asarray(level2_free(fitting), dtype=int)
    per_copy = model.joint_count // frames
    labels = [label.split("/")[-1] for label in model.body_label]
    into = {labels[child]: joint for joint, child in enumerate(model.joint_child.numpy()[:per_copy])}
    joints = np.array([into[fitting.model.body(int(body)).name] for body in fitting.inside], dtype=int)
    copies = np.arange(frames)[:, None]
    return free[None] + copies * len(fitting.place_sites), joints[None] + copies * per_copy


def taped_sites(clip, model, rows, targets, constants=None, fitting=None):
    """`TapedSites` on `per_frame_model`'s `model` holding level 3's whole cost as the card's `Clip.optimizer_for`
    lays it: each frame's marker sites (link, site_pos, its place cost, its target point), turn rows (link,
    site_quat x y z w, the turn cost, its target turn) and, with `evaluation.SKIN_ROWS`, bones-in-skin rows
    (`skin_rows`), copy by copy, with
    `frame_couplings` at the solved `rows`, the skin's closest features held at them (`TapedSites.hold_skin`), and the
    connects the card holds (`frame_connects`; none on a body without);
    `constants` (`level2_constants`) puts level 2's moves after the pose; `fitting` (the clip's `Fitting`) tapes its
    weights too (`trusted_outer`), the outer the offsets then the trusts and globals."""
    from scipy.spatial.transform import Rotation
    from motor.level1._adjoint._taped import TapedSites
    turns = np.concatenate([turned for turned, _, _ in targets.values()])
    points = np.concatenate([placed for _, placed, _ in targets.values()])
    frames, bodies = len(rows), clip.model.body_count
    shift = np.repeat(np.arange(frames) * bodies, len(clip.place_sites))
    links = np.tile([clip.link(site) for site in clip.place_sites], frames) + shift
    weights = np.tile(clip.place_costs, frames)
    offsets = np.array([clip.mjm.site_pos[site] for site in clip.place_sites]).ravel()
    turn_links = (np.tile([clip.link(site) for site in clip.frame_sites], frames)
                  + np.repeat(np.arange(frames) * bodies, len(clip.frame_sites)))
    turn_offsets = np.tile([clip.mjm.site_quat[site][[1, 2, 3, 0]] for site in clip.frame_sites], (frames, 1))
    wanted = Rotation.from_matrix(turns.reshape(-1, 3, 3)).as_quat()
    ends, tail = (None, []) if fitting is None else trusted_outer(fitting)  # 0 ends still weighs by the goal
    sites = TapedSites(model, links, weights, points.reshape(-1, 3),
                       turns=(turn_links, np.full(len(turn_links), clip.turn_cost), wanted, turn_offsets),
                       couplings=frame_couplings(clip, rows), constants=constants, trusted=fitting is not None,
                       ends=ends, copies=frames,
                       skin=skin_rows(clip, targets, frames) if evaluation.SKIN_ROWS else None,
                       connects=frame_connects(clip, frames))
    outer = np.concatenate([offsets, tail])
    pose = np.asarray(pose_of(frame_couplings(clip, rows), rows), dtype=np.float64)
    sites.hold_skin(np.concatenate([pose, np.zeros(0 if sites.constants is None else sites.constants.size)]), outer)
    return sites, outer


def frame_connects(clip, frames):
    """`TapedSites`' `connects=` on `per_frame_model`: the clip's model's connects (`fit/_card/_level2.connects`,
    Seth's acromioclavicular joint) on Newton's links as the card holds them (`_clip.connect_objectives`), copy by
    copy (first links, first points, second links, second points); None without any."""
    from motor.fit._card._level2 import connects
    found = connects(clip.mjm)
    if not found:
        return None
    shift = np.repeat(np.arange(frames) * clip.model.body_count, len(found))

    def links(end):
        return np.tile([clip.body[clip.mjm.body(connect[end]).name] for connect in found], frames) + shift

    def points(end):
        return np.tile([connect[end] for connect in found], (frames, 1))
    return links(0), points(1), links(2), points(3)


def skin_rows(clip, targets, frames):
    """`TapedSites`' `skin=` on `per_frame_model`: the clip's bone points copy by copy (`fit/_card/_skin_step.BoneSkin`,
    its links shifted copy by copy), each copy's frame's posed skin from `targets` (clip after clip), their cost; None
    without bone meshes."""
    bones = clip.bones()
    if bones is None:
        return None
    skins = PosedSkins.joined([skins for _, _, skins in targets.values()])
    if len(skins) != frames:
        raise ValueError(f"{len(skins)} posed skins for {frames} frames")
    links = np.repeat(bones.links, np.diff(bones.starts))
    copies = np.repeat(np.arange(frames), bones.count)
    held = skins.kept[copies]  # a copy whose skin folds has no rows (`fit._skin.unfolded`)
    return ((np.tile(links, frames) + copies * clip.model.body_count)[held], np.tile(bones.places, (frames, 1))[held],
            [(verts, skins.faces) for verts in skins.verts], copies[held], bones.cost)


def trusted_outer(fitting):
    """`TapedSites(trusted=True, ends=...)`'s ends count and the outer unknowns after the offsets at `fitting`: its
    group ends (`fit.END` marks, last in its place sites), the landmarks' trusts, then `_outer.TAPED_GLOBALS` (the
    ends' trust over the landmarks' mean, `fit.END_WEIGHT` when built by `fit.fitting`, and the markers' goal)."""
    from motor.fit import END
    ended = [name.startswith(END) for name in fitting.marks]
    ends = int(sum(ended))
    if any(ended[:len(ended) - ends]):
        raise ValueError(f"the group ends are not the last of {fitting.marks}")
    trusts = np.asarray(fitting.trusts, dtype=float)
    landmarks = trusts[:len(trusts) - ends]
    end_weight = float(trusts[-1] / landmarks.mean()) if ends else 0.0
    return ends, np.concatenate([landmarks, [end_weight, fitting.marker_goal]])



def ends_of(path, scales, segments):
    """`_outer`'s `ends` for the person's file at `path` sized by `scales`: [(own, {part: turn})] in `fit.fitting`'s
    end order (`group_ends(segments)`), own the end site's local point (`fit._model.end_site` moved by its
    `calibration.END_SHIFTS`, as the fitting lays it, `fit.end_marker`) and, for each centre part (a middle end's two),
    d(own) / d(the part's move in its source local point):
    its weight times (R_holder^T R_body) times its body's scale, at the model's rest pose (mj_kinematics)."""
    import mujoco
    from motor.fit import group_ends
    from motor.calibration import END_SHIFTS
    from motor.fit._model import end_site, filed, shifted_end
    from motor.landmarks import MIDDLE_CENTRES, myo_parts
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    found = []
    for _, centre in group_ends(segments):
        parts = myo_parts(centre)
        holder, own = end_site(model, [(filed(body), np.asarray(local, dtype=float) * scales[body], weight)
                                       for body, local, weight in parts])
        own = shifted_end(model, holder, own, END_SHIFTS.get(centre, (0.0, 0.0, 0.0)))
        holding = data.xmat[model.body(holder).id].reshape(3, 3)
        found.append((own, {part: weight * (holding.T @ data.xmat[model.body(filed(body)).id].reshape(3, 3))
                                * np.asarray(scales[body], dtype=float)
                                for part, (body, _, weight) in zip(MIDDLE_CENTRES.get(centre, (centre,)), parts)}))
    return found


def end_shifts(path, scales, segments):
    """`_outer`'s `shifting` for the person's file at `path`: [(end, turn)] in `ends_of`'s order, each end's name and
    d(its end site's local point) / d(its shift, m, the person's frame): -R_holder^T TO_OWN^T at the model's rest, as
    `fit._model.shifted_end` lays the shift (owner, 2026-11-03: level 1 shifts the segment ends' markers)."""
    import mujoco
    from motor.fit import group_ends
    from motor.fit._model import end_site, filed
    from motor.landmarks import myo_parts
    from motor.model import TO_OWN
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    found = []
    for _, centre in group_ends(segments):
        holder, _ = end_site(model, [(filed(body), np.asarray(local, dtype=float) * scales[body], weight)
                                     for body, local, weight in myo_parts(centre)])
        found.append((centre, -data.xmat[model.body(holder).id].reshape(3, 3).T @ TO_OWN.T))
    return found

def end_moves(path, scales, segments, inside, step=1e-4):
    """d(each group end's site local point) / d(level 2's inside joint moves) on the person's file at `path`:
    (ends, 3, 3 x len(inside)) in `ends_of`'s order, a move each inside body's body_pos in its parent (as
    `_clip.moved_inside` lays it). The evaluation's level 3 lays its ends again on the bodies the constants moved
    (`fit.ends_relaid`, `end_site` reads the rest places), so its end sites move with level 2's constants (#78);
    `end_site` is linear in the body places, so the central difference is exact to rounding."""
    import mujoco
    from motor.fit import end_marker, group_ends
    model = mujoco.MjModel.from_xml_path(str(path))
    centres = [centre for _, centre in group_ends(segments)]

    def laid():
        return [end_marker(model, centre, scales) for centre in centres]

    base = laid()
    found = np.zeros((len(centres), 3, 3 * len(inside)))
    for slot, (body, axis) in enumerate((body, axis) for body in inside for axis in range(3)):
        sides = []
        for sign in (1.0, -1.0):
            model.body_pos[body, axis] += sign * step
            sides.append(laid())
            model.body_pos[body, axis] -= sign * step
        for end, ((holder, _), (plus_holder, plus), (minus_holder, minus)) in enumerate(zip(base, *sides)):
            if not holder == plus_holder == minus_holder:
                raise ValueError(f"{centres[end]}: its end's holder changes under an inside move")
            found[end, :, slot] = (np.asarray(plus) - np.asarray(minus)) / (2 * step)
    return found


HELD = 1e-5  # rad or m: a coordinate this close to its bound is held there by the card's active set


def bound_held(clip, couplings, rows):
    """A mask over `RootTurns`' reduced pose (frames x (per copy - 1)): True where the solved row holds that
    coordinate at its limited range's bound (`clip.reduction`), so the inner optimum fixes it there and the pose
    drops it; the root's turn chart (3 tangent entries) is never held."""
    frames, size = rows.shape
    free = np.asarray(couplings[0][:len(couplings[0]) // frames]) % size
    reduced = np.concatenate([free[:3], [-1, -1, -1], free[7:]])
    lower, upper = np.full(size, -np.inf), np.full(size, np.inf)
    coordinates = clip.reduction.free_coord.numpy()
    lower[coordinates], upper[coordinates] = clip.reduction.lower.numpy(), clip.reduction.upper.numpy()
    held = np.zeros((frames, len(reduced)), dtype=bool)
    chosen = reduced >= 0
    values = rows[:, reduced[chosen]]
    held[:, chosen] = (values <= lower[reduced[chosen]] + HELD) | (values >= upper[reduced[chosen]] - HELD)
    return held.ravel()


def level2_free(fitting):
    """The markers level 2 may move (by index), as `fit.constants_on` picks them: not HELD's, not a group end."""
    from motor.fit import END, HELD as MARK_HELD
    return [index for index, name in enumerate(fitting.marks) if name not in MARK_HELD and not name.startswith(END)]


def level2_solved(fitting, turns, points, lengths):
    """Level 2's solve on one body's sampled targets as `fit.constants_on` runs it (`card_path`'s start angles,
    `wide`, `level2_free`), keeping what `constants_on` drops: (start path, constants vector, solved angles)."""
    from motor.fit import card_path
    from motor.fit._constants import staged
    path = card_path(fitting, turns, points, lengths)
    constants, angles, _ = staged(fitting, path, turns, points, fitting.neutral(), level2_free(fitting), wide=True)
    return path, constants, angles


def problem_at(applied, folder, cases, saved, path, given):
    """Level 2's `problem_at` for `_level2.level2_body` on one real body: `applied(outer)` the set's (table rows,
    weights) at level 1's point (`tuning.applied` bound to its entries, starts, table and globals), written into
    `folder` (holding rest.json) as `evaluation.set_written` writes them; the body's `Fitting` and sampled targets read
    again there (`_card_batch.body_unfitted`, `fit.sampled_targets`: the same frames at every point), and the
    `fit/_constants.Problem` over them about level 2's solved sampled angles `path` and constants vector `given`
    (both fixed, so `start()` is the optimum at the base point)."""
    import json
    from motor.fit import sampled_targets
    from motor.fit._constants import Problem

    def at(outer):
        """The Problem at `outer`."""
        rows, weights = applied(outer)
        (folder / "table.json").write_text(json.dumps(rows, indent=1))
        (folder / "weights.json").write_text(json.dumps(weights))
        fitting, recordings = _card_batch.body_unfitted(str(folder / "table.json"), str(folder / "weights.json"),
                                                        folder, cases, saved)
        turns, points, _ = sampled_targets(recordings)
        return Problem(fitting, path, turns, points, given, level2_free(fitting))
    return at
