"""The commercial body (#13): MyoFullBody's spec with its MoBL-ARMS arms and hands (licensed for non-commercial use
only; the vendored files come without them since 2026-12-22, a job's own model folder may still have them) replaced by Seth 2019's converted shoulder and arm (vendor/seth2019/mujoco, CC BY 4.0, with Holzbaur 2005's elbow
muscles, BSD 3-clause) on each side.

`commercial(spec)` edits a spec of MyoFullBody in place:
- `without_arms`: each clavicle of MyoFullBody and everything below it go, and with them every tendon that runs over
  them, its muscle, every equality constraint and contact that names them, and the meshes nothing else draws;
- `bare_holder`: what MoBL-ARMS's arms left on MyoFullBody's thorax goes (their muscles' path points and wrap
  surfaces, a marker, an inertia of no known source, all unused once the arms are gone), its collision shapes
  (MuscleMimic's own) kept, and the empty `cervical_spine` the clavicles hung from;
- `seth_arm`: Seth's arm on his thorax, the thorax kept only as the frame his muscles start from and his rib wrap
  surfaces sit on (no joint, no mass, no mesh). His thorax frame is MyoFullBody's: both are OpenSim's thorax frame,
  the clavicles' joints within 2 mm of each other;
- `mirrored`: the left arm, Seth's right reflected through the thorax's sagittal plane, each joint turning the same
  way for the same angle;
- both attached to MyoFullBody's thorax, every name suffixed `_r` or `_l`;
- `seth_pose`: a keyframe (`KEY`, the body's rest: `model.rest_qpos`) with each shoulder girdle in Seth's default
  pose (his file's keyframe; at zero his scapula sits in the ribs), every other joint at zero.
The converted arm's hand is Lee 2015's (MIT, on Holzbaur 2005: tools/seth_arm `_hand`, #17): its wrist, carpals and
fingers jointed, their muscles in; MyoFullBody's fingers go with its arms (MoBL-ARMS's).
"""
import pathlib

import mujoco
import numpy as np

SETH = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "seth2019" / "mujoco" / "seth2019_shoulder.xml"
ARM_ROOTS = ("clavicle_r", "clavicle_l")  # MyoFullBody's arm bodies: these and everything below them
HOLDER = "thorax"  # the MyoFullBody body both arms hang from
HANGER = "cervical_spine"  # the empty body below HOLDER that MyoFullBody's clavicles hung from
SETH_POSE = "default-pose"  # Seth's file's keyframe: OpenSim's default coordinates
KEY = "seth_arms"  # no dash: the person's file keeps its names (myo._fixes.renamed) and its rest is this key
SAGITTAL = np.diag([1.0, 1.0, -1.0])  # OpenSim's thorax frame: z points to the right
SIDES = ("_r", "_l")
# Seth's shoulder girdle's bodies: the rest takes his default pose for their joints only (at zero his scapula sits in
# the ribs); his arm's default (shoulder elevated 0.32 rad, turned 1.03, the forearm pronated 0.60) is his trials',
# not the anatomical position MyoFullBody rests in.
GIRDLE = ("clavicle", "st_abd", "st_elev", "scapula")


def subtree(body):
    """A spec body and every body below it."""
    found = [body]
    for child in body.bodies:
        found.extend(subtree(child))
    return found


def without_arms(spec):
    """Delete MyoFullBody's arms, the meshes only they drew, and its keyframes (sized for the arms it had). MuJoCo's
    spec deletes with a body every tendon, muscle, equality constraint and contact that names it (the test holds it)."""
    meshes = arm_meshes(spec)
    for root in ARM_ROOTS:
        if spec.body(root) is not None:  # the vendored files come without them
            spec.delete(spec.body(root))
    for element in [mesh for mesh in spec.meshes if mesh.name in meshes] + list(spec.keys):
        spec.delete(element)
    return spec


def arm_meshes(spec):
    """The names of the meshes no geom outside MyoFullBody's arms draws (an asset stays in the model unused
    otherwise)."""
    arm = {body.name for root in ARM_ROOTS if spec.body(root) is not None for body in subtree(spec.body(root))}
    used_elsewhere = {geom.meshname for body in subtree(spec.worldbody) if body.name not in arm for geom in body.geoms
                      if geom.type == mujoco.mjtGeom.mjGEOM_MESH}
    return {mesh.name for mesh in spec.meshes} - used_elsewhere


def bare_holder(spec):
    """MyoFullBody's thorax left a frame with its collision shapes, `HANGER` deleted (both emptied by `without_arms`)."""
    holder = spec.body(HOLDER)
    for element in list(holder.sites) + [geom for geom in holder.geoms if geom.classname.name == "wrap"]:
        spec.delete(element)
    holder.mass = 0.0
    holder.inertia = [0.0, 0.0, 0.0]
    holder.ipos = [0.0, 0.0, 0.0]
    holder.explicitinertial = True
    if spec.body(HANGER) is not None:
        spec.delete(spec.body(HANGER))
    return spec


def seth_arm():
    """Seth's arm on his thorax, the thorax only a frame: its joints, mass, meshes and turn to a z-up world gone."""
    spec = mujoco.MjSpec.from_file(str(SETH))
    for mesh in spec.meshes:  # absolute: a file written from the joined spec keeps only MyoFullBody's meshdir
        mesh.file = str(SETH.parent / mesh.file)
    thorax = spec.body("thorax")
    gone = {joint.name for joint in thorax.joints}
    for eq in [eq for eq in spec.equalities if eq.name1 in gone or eq.name2 in gone]:
        spec.delete(eq)  # Seth's locks on his thorax's joints
    for joint in list(thorax.joints):
        spec.delete(joint)
    for geom in [geom for geom in thorax.geoms if geom.type == mujoco.mjtGeom.mjGEOM_MESH]:
        spec.delete(geom)
    for key in list(spec.keys):
        spec.delete(key)
    thorax.pos = [0.0, 0.0, 0.0]
    thorax.quat = [1.0, 0.0, 0.0, 0.0]
    thorax.mass = 0.001
    thorax.inertia = [1e-6, 1e-6, 1e-6]
    thorax.explicitinertial = True
    return spec


def _reflected_turn(quat):
    """A frame's orientation reflected through the sagittal plane (SAGITTAL R SAGITTAL, a proper turn)."""
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=float))
    turned = np.zeros(4)
    mujoco.mju_mat2Quat(turned, (SAGITTAL @ matrix.reshape(3, 3) @ SAGITTAL).flatten())
    return turned


def _reflected_body(body):
    """One body's frame, inertia, joints, geoms and sites reflected; a hinge's axis negated after the reflection
    (an axis is a turn's), so the same angle turns the mirror image the same way."""
    if body.name != "thorax":
        body.pos = SAGITTAL @ body.pos
        body.quat = _reflected_turn(body.quat)
    body.ipos = SAGITTAL @ body.ipos
    body.iquat = _reflected_turn(body.iquat)
    for joint in body.joints:
        joint.pos = SAGITTAL @ joint.pos
        reflected = SAGITTAL @ joint.axis
        joint.axis = reflected if joint.type == mujoco.mjtJoint.mjJNT_SLIDE else -reflected
    for element in list(body.geoms) + list(body.sites):
        element.pos = SAGITTAL @ element.pos
        element.quat = _reflected_turn(element.quat)


def mirrored(spec):
    """Seth's right arm made a left arm: every body reflected, every mesh flipped, each connect's anchors moved."""
    for body in subtree(spec.body("thorax")):
        _reflected_body(body)
    for mesh in spec.meshes:
        mesh.scale = SAGITTAL @ mesh.scale
    for eq in spec.equalities:
        if eq.type == mujoco.mjtEq.mjEQ_CONNECT:
            eq.data[0:3] = SAGITTAL @ eq.data[0:3]
            eq.data[3:6] = SAGITTAL @ eq.data[3:6]
    return spec


def seth_pose(spec):
    """A keyframe `KEY` of the compiled spec: every joint at its reference (MyoFullBody's anatomical position, the
    arm hanging, the fingers at their rest), each shoulder girdle (GIRDLE's bodies) in Seth's default pose."""
    model = spec.compile()
    qpos = model.qpos0.copy()
    seth = mujoco.MjModel.from_xml_path(str(SETH))
    pose = seth.key(SETH_POSE).qpos
    for joint in range(seth.njnt):
        name = mujoco.mj_id2name(seth, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if mujoco.mj_id2name(seth, mujoco.mjtObj.mjOBJ_BODY, seth.jnt_bodyid[joint]) not in GIRDLE:
            continue
        for side in SIDES:
            target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name + side)
            if target >= 0:
                qpos[model.jnt_qposadr[target]] = pose[seth.jnt_qposadr[joint]]
    spec.add_key(name=KEY, qpos=qpos)
    return spec


def commercial(spec):
    """MyoFullBody's spec made the commercial body, in place (the module's docstring); returned."""
    bare_holder(without_arms(spec))
    holder = spec.body(HOLDER)
    for side, arm in zip(SIDES, (seth_arm(), mirrored(seth_arm()))):
        holder.add_frame().attach_body(arm.body("thorax"), "", side)
    return seth_pose(spec)
