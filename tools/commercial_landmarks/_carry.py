"""Each arm landmark and centre of MyoFullBody carried to the same bone of the commercial body (#16): by that bone's two
joint centres and its long axis, then put on the new bone's surface. No MoBL-ARMS mesh is read: the research body
gives only its joint places and its table's points."""
import re

import mujoco
import numpy as np
import warp
from scipy.spatial.transform import Rotation

from motor import myo

# Each arm bone's two joint centres (proximal, distal) on MyoFullBody, each a body whose joint anchor (its origin) it
# is: the bone's own and its child's on the arm's chain; a tip bone, with no child, its parent's and its own. The
# scapula's are its frame's origin and the shoulder: Seth's scapula frame is MoBL-ARMS's (the shoulder's centre in it
# within 0.1 mm, each scapula landmark on his surface within 0.01 mm), where his AC joint is 20 mm off the origin and
# his AC to shoulder span (42 mm) no long axis: carried by it, the inferior angle stood 88 mm off his bone.
SPANS = {"clavicle": ("clavicle", "scapula"), "scapula": ("scapula", "humerus"), "humerus": ("humerus", "ulna"),
         "ulna": ("ulna", "lunate"), "radius": ("radius", "lunate"), "lunate": ("lunate", "capitate"),
         "secondmc": ("secondmc", "2proxph"), "thirdmc": ("thirdmc", "3proxph"), "fifthmc": ("fifthmc", "5proxph"),
         "distal_thumb": ("proximal_thumb", "distal_thumb"), "2distph": ("2midph", "2distph"),
         "3distph": ("3midph", "3distph"), "5distph": ("5midph", "5distph")}
# The commercial body's own joint where it is not a body's anchor: Seth's AC joint, a connect of a site on each bone
# (tools/seth_arm `_placed`), his scapula not jointed to his clavicle: the clavicle's span ends at his clavicle's site
# ({bone: {SPANS body: site}}), the AC centre on the scapula is his scapula's site ({centre: site}).
SPAN_SITES = {"clavicle": {"scapula": "AC_clavicle"}}
CENTRE_SITES = {"acromioclavicular": "AC_scapula"}
SIDES = ("l", "r")


def lee(name):
    """A MyoFullBody hand body's name as Lee 2015's hand names it (`2distph_r` is `distph2_r`); others as they are."""
    return re.sub(r"^(\d)(proxph|midph|distph)", r"\2\1", name)


def _id(model, kind, name):
    """`name`'s id in `model`, refused when it has none."""
    found = mujoco.mj_name2id(model, kind, name)
    if found < 0:
        raise KeyError(f"{name} is not in the model")
    return found


def joint_centre(model, data, bone, joint, side, sites=None):
    """The joint centre `joint` (a SPANS body, MyoFullBody's name) in `bone`'s frame on `side` (m), on `model` posed
    by `data`: a site of `sites` ({joint: site}) where given, else the joint body's origin; hand bodies by Lee's
    names on the commercial body (`sites` given)."""
    rename = lee if sites is not None else (lambda name: name)
    frame = _id(model, mujoco.mjtObj.mjOBJ_BODY, rename(f"{bone}_{side}"))
    if sites and joint in sites:
        place = data.site_xpos[_id(model, mujoco.mjtObj.mjOBJ_SITE, f"{sites[joint]}_{side}")]
    else:
        place = data.xpos[_id(model, mujoco.mjtObj.mjOBJ_BODY, rename(f"{joint}_{side}"))]
    return data.xmat[frame].reshape(3, 3).T @ (place - data.xpos[frame])


def span(model, data, bone, side, commercial=False):
    """The two joint centres of `bone` (a SPANS key) on `side` in its own frame ([2, 3] m), on the research body or
    the commercial one (Lee's names, Seth's AC sites)."""
    sites = SPAN_SITES.get(bone, {}) if commercial else None
    return np.array([joint_centre(model, data, bone, joint, side, sites) for joint in SPANS[bone]])


def carried(point, research, commercial):
    """`point` (bone frame, m) on the research bone carried to the commercial bone, each bone's `span` given: its
    place along the long axis scaled by the bones' lengths, its offset across the axis kept, both turned by the least
    turn that lays the research axis on the commercial one; and that turn (scipy Rotation)."""
    research_axis, commercial_axis = research[1] - research[0], commercial[1] - commercial[0]
    turn = Rotation.align_vectors([commercial_axis], [research_axis])[0]
    unit = research_axis / np.linalg.norm(research_axis)
    offset = np.asarray(point, dtype=float) - research[0]
    along = offset @ unit
    ratio = np.linalg.norm(commercial_axis) / np.linalg.norm(research_axis)
    return commercial[0] + turn.apply(offset - along * unit + along * ratio * unit), turn


@warp.kernel
def _nearest(mesh: warp.uint64, points: warp.array(dtype=warp.vec3), found: warp.array(dtype=warp.vec3)):
    index = warp.tid()
    query = warp.mesh_query_point_no_sign(mesh, points[index], 1.0e6)
    found[index] = warp.mesh_eval_position(mesh, query.face, query.u, query.v)


def bone_mesh(model, bone):
    """`bone`'s drawn meshes as one triangle mesh in its own frame (vertices [n, 3] m, faces [m, 3])."""
    body = _id(model, mujoco.mjtObj.mjOBJ_BODY, bone)
    verts, faces = [], []
    for geom in np.flatnonzero((model.geom_bodyid == body) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        turn = np.empty(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
        faces.append(model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
                     + sum(len(part) for part in verts))
        verts.append(model.mesh_vert[start:start + count] @ turn.reshape(3, 3).T + model.geom_pos[geom])
    if not verts:
        raise ValueError(f"{bone} draws no mesh")
    return np.concatenate(verts), np.concatenate(faces)


def on_surface(model, bone, points):
    """Each of `points` ([n, 3], `bone`'s frame, m) put on the nearest point of `bone`'s drawn surface (Warp's
    mesh_query_point)."""
    verts, faces = bone_mesh(model, bone)
    mesh = warp.Mesh(points=warp.array(verts, dtype=warp.vec3, device="cpu"),
                     indices=warp.array(faces.reshape(-1).astype(np.int32), dtype=warp.int32, device="cpu"))
    found = warp.zeros(len(points), dtype=warp.vec3, device="cpu")
    warp.launch(_nearest, dim=len(points), inputs=[mesh.id, warp.array(np.asarray(points), dtype=warp.vec3,
                                                                        device="cpu"), found], device="cpu")
    return found.numpy().astype(float)


def models(folder):
    """The published MyoFullBody and the commercial body made of it, each posed at zero ({body: (model, data)})."""
    built = {myo.RESEARCH: mujoco.MjModel.from_xml_path(f"{folder}/{myo.SOURCE}"),
             myo.COMMERCIAL: myo._source_model(folder, myo.COMMERCIAL)}
    posed = {}
    for body, model in built.items():
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        posed[body] = (model, data)
    return posed


def _bone(body):
    """(SPANS key, side) of a sided MyoFullBody body name, or None when it is no arm bone."""
    bone, _, side = body.rpartition("_")
    return (bone, side) if bone in SPANS and side in SIDES else None


def _spans(built, bone, side):
    """`bone`'s `span` on `side` on the research body and on the commercial body."""
    return (span(*built[myo.RESEARCH], bone, side), span(*built[myo.COMMERCIAL], bone, side, commercial=True))


def landmark_rows(built, research):
    """The commercial body's landmark set ({name: row}, `research`'s shape and order: RESEARCH_LANDMARKS'): a row
    on no arm bone as it is; an arm row's bone point carried and put on the commercial bone's surface, its link turned
    with the bone and lengthened by the surface's step, so its skin point stays where it stood; and each arm row's
    (carry's move, surface's step) in metres."""
    commercial = built[myo.COMMERCIAL][0]
    rows, moves = {}, {}
    for name, row in research.items():
        found = _bone(row[3])
        if found is None:
            rows[name] = row
            continue
        point, turn = carried(row[4], *_spans(built, *found))
        surface = on_surface(commercial, lee(row[3]), point[None])[0]
        link = turn.apply(np.asarray(row[5], dtype=float)) + point - surface
        rows[name] = (row[0], row[1], row[2], lee(row[3]), _rounded(surface, 5), _rounded(link, 7), row[6], row[7])
        moves[name] = (float(np.linalg.norm(point - row[4])), float(np.linalg.norm(surface - point)))
    return rows, moves


def centre_rows(built, research):
    """The commercial body's joint centres ({name: (body, point)}, `research`'s shape and order: RESEARCH_CENTRES' or
    the measure's copy): a centre on no arm bone as it is; the commercial body's own joint where its body's anchor
    is not one (Seth's AC site on the scapula); else carried as a landmark is, not put on a surface (a joint centre
    is inside its bone)."""
    commercial, data = built[myo.COMMERCIAL]
    rows = {}
    for name, (body, local) in research.items():
        found = _bone(body)
        if found is None:
            rows[name] = (body, local)
            continue
        bone, side = found
        joint = name.rpartition("_")[0]
        if joint in CENTRE_SITES:
            point = joint_centre(commercial, data, bone, joint, side, CENTRE_SITES)
        else:
            point, _ = carried(local, *_spans(built, bone, side))
        rows[name] = (lee(body), _rounded(point, 5))
    return rows


def _rounded(values, digits):
    """A point as the table writes it: a tuple of floats rounded to `digits`, no negative zero."""
    return tuple(round(float(value), digits) + 0.0 for value in values)
