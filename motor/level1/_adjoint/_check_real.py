"""The real body check's run in Newton's own Python (`python _check_real.py <this folder> <seeds root> <set folder>
<out root> <reference root> <case>=<job.json> ...`): one tuning body set up and solved by `_real` from the set's
table.json, weights.json and rest.json (copied into <out root>, where the person's file is written), its rows against
the card solve's own (<reference root>/<case>/angles.npz, Newton's order); prints JSON per case (frames, nq, the
largest |difference|), the per-frame model's check (`_real.per_frame_model` at the rows' pose through
`frame_couplings` and `RootTurns`' full(reduced()), its body_q against the clip's own model's at each row: the
largest |difference|), the trusted sites' rows (`taped_sites(fitting=)`, its weights taped) against the fixed weights'
at the solve ("trusted"), the joints' check (`TapedMeasures` on `_real.joint_parts` against
`evaluation._measure.centre` in MuJoCo: the largest |difference| of the misses; the turn groups'
degrees on `_real.turn_groups` against `fit/_card/_measure.turn_errors`: "turn most"; the bone points' depths outside
the skin on `_real.skin_parts` against `fit/_card/_measure.outside_marks`: "skin most", m) and the seconds; saves rows.npz (rows, steps, per case) into <out root>."""
import json
import pathlib
import shutil
import sys
import time

import newton
import numpy as np

from motor.level1._adjoint import _real
from motor.level1._adjoint._bodies import Pinned, RootTurns, level3_body, pose_of
from motor.level1._adjoint._taped import _Couplings
from motor.level1._adjoint import refused
from motor.level1._evaluation import _card_batch
from motor.model import TO_OWN
from motor.fit._card import _seeds

seeds_root, folder, out, reference = (pathlib.Path(arg) for arg in sys.argv[1:5])
cases = dict(given.split("=", 1) for given in sys.argv[5:])
out.mkdir(parents=True, exist_ok=True)
for name in ("table.json", "weights.json", "rest.json"):
    shutil.copyfile(folder / name, out / name)
began = time.time()
clip, fitting, targets, path = _real.set_up(str(out / "table.json"), str(out / "weights.json"), out, cases,
                                            _card_batch.Saved())
rows, steps = _real.solved_rows(clip, targets, {case: _seeds.first(seeds_root, case) for case in cases})
seconds = time.time() - began
found, start = {}, 0
for case in cases:
    wanted = _seeds.newton_order(_seeds.first(reference, case))
    mine = rows[start:start + len(wanted)]
    found[case] = {"frames": len(wanted), "nq": int(wanted.shape[1]), "most": float(np.max(np.abs(mine - wanted)))}
    start += len(wanted)
np.savez(out / "rows.npz", rows=rows, steps=steps)


def own_body_q(model, rows):
    """The clip's own model's body_q (frames, bodies, 7) at each solved row."""
    state, placed = model.state(), []
    for row in rows:
        model.joint_q.assign(row.astype(np.float32))
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        placed.append(state.body_q.numpy().copy())
    return np.stack(placed)


def copied_body_q(model, couplings, rows):
    """The per-frame model's body_q (frames, bodies, 7) at the rows' charted pose written through the couplings."""
    turns = RootTurns(pose_of(couplings, rows), len(couplings[0]) // len(rows))
    written = _Couplings(model.device, *couplings)
    written.write(turns.full(turns.reduced()), model.joint_q)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return state.body_q.numpy().reshape(len(rows), -1, 7)


# SOMA's side read before the per-frame model, as `_check_columns.case_block` does (#78)
scales, segments, worlds, rig = _real.soma_of(str(out / "table.json"), str(out / "weights.json"), out, cases,
                                         _card_batch.Saved())
began = time.time()
copied = _real.per_frame_model(fitting, path, len(rows))
gap = np.abs(copied_body_q(copied, _real.frame_couplings(clip, rows), rows) - own_body_q(clip.model, rows))
fk = {"most": float(gap.max()), "bodies": int(gap.shape[1]), "seconds": time.time() - began}
TOLERANCE = float(__import__('os').environ.get('MOTOR_ADJOINT_TOLERANCE', '1e-5'))  # float32's floor: interior 1.35e-6
began = time.time()
sites, offsets = _real.taped_sites(clip, copied, rows, targets)
couplings = _real.frame_couplings(clip, rows)
turns = RootTurns(pose_of(couplings, rows), len(couplings[0]) // len(rows))
held = _real.bound_held(clip, couplings, rows)


pinned = Pinned(turns.reduced(), held)
# level 3 as the adjoint differentiates it: with a connect held, the gradient it leaves free and its gaps
body = level3_body("heavy_kimodo", sites, turns, pinned, lambda theta: offsets + theta, len(offsets), len(rows))
moves = np.zeros(len(offsets))  # the outer point: the solve's own offsets
most = float(np.max(np.abs(body.gradient(body.inner, moves))))
taped = {"most": most, "refused": refused([body], moves, TOLERANCE), "held": int(held.sum()), "frames": body.frames,
         "pose size": body.pose_size, "inner": int(body.inner.size), "seconds": time.time() - began}
trusted_sites, trusted = _real.taped_sites(clip, copied, rows, targets, fitting=fitting)
at_solve = turns.full(turns.reduced())
plain_rows = sites.residuals(at_solve, offsets)
taped["trusted"] = {"outer": int(trusted.size), "ends": int(trusted_sites.ends), "largest": float(
    np.abs(plain_rows).max()), "most": float(np.abs(trusted_sites.residuals(at_solve, trusted) - plain_rows).max())}


def card_joints(clip, joints, scales, rows):
    """|MyoFullBody's centre - SOMA's joint| (joints, frames) m as `evaluation._measure.centre` reads it in MuJoCo."""
    import mujoco
    from motor import following as cpu
    from motor.model import TO_OWN
    data, found = mujoco.MjData(clip.mjm), []
    for frame, row in enumerate(rows):
        data.qpos[:] = np.concatenate([row[:3], row[[6, 3, 4, 5]], row[7:]])
        mujoco.mj_kinematics(clip.mjm, data)
        found.append([np.linalg.norm(cpu.centre(clip.mjm, data, cpu.JOINTS[name], scales) - TO_OWN.T @ soma[frame])
                      for name, (_, soma) in sorted(joints.items())])
    return np.array(found).T


def moved_ends(path, scales, segments, step=1e-4):
    """`_real.ends_of`'s turns against `end_site` re-run with each part's source local point moved by `step` along
    each axis: (the largest |difference|, the largest turn entry)."""
    import mujoco
    from motor.fit import group_ends
    from motor.calibration import END_SHIFTS
    from motor.fit._model import end_site, filed, shifted_end
    from motor.landmarks import MIDDLE_CENTRES, myo_parts
    model, most, largest = mujoco.MjModel.from_xml_path(str(path)), 0.0, 0.0
    for (_, centre), (own, turns) in zip(group_ends(segments), _real.ends_of(path, scales, segments)):
        parts = myo_parts(centre)
        for index, part in enumerate(MIDDLE_CENTRES.get(centre, (centre,))):
            for axis in range(3):
                moved = [(filed(body), (np.asarray(local, dtype=float) + step * (spot == index) * np.eye(3)[axis])
                          * scales[body], weight) for spot, (body, local, weight) in enumerate(parts)]
                holder, local = end_site(model, moved)
                column = (shifted_end(model, holder, local, END_SHIFTS.get(centre, (0.0, 0.0, 0.0))) - own) / step
                most = max(most, float(np.abs(column - turns[part][:, axis]).max()))
                largest = max(largest, float(np.abs(turns[part]).max()))
    return most, largest


began = time.time()
from motor.level1._adjoint._measures import TapedMeasures
ends_most, ends_largest = moved_ends(path, scales, segments)
joints = _real.joint_parts(clip, scales, segments, worlds)
groups = _real.turn_groups(clip, segments, worlds)
skins = _real.skin_parts(clip, rig, segments, worlds)
taped_joints = TapedMeasures(sites, joints, TO_OWN, groups, skins)
taped_joints._evaluate(turns.full(turns.reduced()), offsets)
mine = np.linalg.norm(taped_joints.differences.numpy().reshape(len(joints), len(rows), 3), axis=2)
wanted = card_joints(clip, joints, scales, rows)
from motor.fit._card import _measure as card
degrees = taped_joints.degrees.numpy().reshape(len(groups), len(rows))
card_degrees = card.turn_errors(clip.mjm, card.Posed(clip.mjm, np.concatenate(
    [rows[:, :3], rows[:, [6, 3, 4, 5]], rows[:, 7:]], axis=1), {0}), worlds, segments)
turned = np.array([card_degrees[name] for name in sorted(groups)])
card_skins = card.Skins(rig, segments, worlds)
card_data = card.Posed(clip.mjm, np.concatenate([rows[:, :3], rows[:, [6, 3, 4, 5]], rows[:, 7:]], axis=1),
                       set(card_skins.frames.tolist()))
card_depths = card.outside_marks(card_data, card_skins)[1][card_skins.kept]  # the folded frames left out, as the measures
labels = card.scored_labels(card_data.bones)
skin_wanted = np.concatenate([card_depths[:, labels == name].ravel() for name in sorted(skins)])
skin_mine = taped_joints.skins.depths.numpy().astype(float)
measures = {"joints": len(joints), "most": float(np.max(np.abs(mine - wanted))), "largest": float(wanted.max()),
            "groups": len(groups), "turn most": float(np.max(np.abs(degrees - turned))),
            "turn largest": float(turned.max()), "regions": len(skins),
            "skin points": int(skin_mine.size), "skin most": float(np.max(np.abs(skin_mine - skin_wanted))),
            "skin largest": float(skin_wanted.max()), "ends most": ends_most,
            "ends largest": ends_largest, "seconds": time.time() - began}
began = time.time()
from motor.level1._adjoint import case_rows
values, derivative = case_rows(taped_joints.measured(turns.full(turns.reduced()), offsets)[2], frames=len(rows))
charted = body.held.rows(pinned.rows(turns.pulled_rows(turns.reduced(), derivative)))
held_columns = body.held.joined(held, np.zeros(body.frames * body.held.gaps)).astype(bool)  # the multipliers' never
pulled = {"full": list(derivative.shape), "charted": list(charted.shape), "finite": bool(np.isfinite(charted).all()),
          "held columns most": float(np.max(np.abs(charted[:, held_columns]))), "seconds": time.time() - began}
print(json.dumps({"cases": found, "rows": int(rows.shape[0]), "seconds": seconds, "fk": fk, "taped": taped,
                  "measures": measures, "pulled": pulled}))
