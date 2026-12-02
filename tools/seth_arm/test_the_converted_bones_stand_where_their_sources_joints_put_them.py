"""The converted arm's bones stand where their sources' joints put them: the scapula where Seth 2019's
ScapulothoracicJoint does, over the trials' range; the wrist's, hand's and fingers' bones on the radius where Lee
2015's joints do (vendor/lee2015), over their ranges.

Each answer comes from the joint's own definition, read off the released file. The scapula: OpenSim's ellipsoid frame
on the thorax turned Pi/2 about z, the scapula's frame M turned by body-fixed X, Y, Z (abduction, elevation, upward
rotation) with its origin at diag(radii) times M's z axis (the radii's x and y swapped into that frame), then winging
about the y axis of M Rz(-pi/2), then the joint's frame on the scapula undone; measured against OpenSim 4.6 itself on
2000 poses (2026-12-01): 0.0000 mm, 0.0000 degrees. The hand: each joint's parent offset, then its axes' turns in
body-fixed order and its shifts, then its child offset undone; the axes' splines as OpenSim evaluates them
(Forsythe, Malcolm and Moler's: a parabola through three knots), an axis that names a coordinate but no function the
identity (tools/seth_arm/_hand.identities), each coupled coordinate from its coupler; measured against OpenSim 4.6 on
50 poses (2026-12-02): 0.0000 mm, 0.0000 degrees.

Breaks (each applied once, seen red, reverted), 2026-12-01: the scapula placed as MyoConverter places it (its joint's
child offset subtracted unturned); the ellipsoid's frame written rounded (pi/2 as 1.571); the slide's coupling left
out (st_slide held at zero). 2026-12-02, on step 1's file: MyoConverter's rescaled coordinate's curved coupling
left uncomposed (39 mm, 17 degrees); Lee's couplings left behind in `_hand.grafted` (125 mm, 57 degrees). An axis
frozen instead of given the identity is refused by MyoConverter itself.
"""
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = pathlib.Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor" / "seth2019"
LEE = ROOT / "vendor" / "lee2015" / "Model" / "2nd_Hand_Model_An_attachments.osim"
CONVERTED = VENDOR / "mujoco" / "seth2019_shoulder.xml"
COORDINATES = ("scapula_abduction", "scapula_elevation", "scapula_upward_rot", "scapula_winging")
# Seth's trials (Results/IK of the paper's materials) move these over -37..12, -8..7, 6..86 and -17..8 degrees;
# 10 degrees more each way.
LOW, HIGH = np.radians([-47.0, -18.0, -4.0, -27.0]), np.radians([22.0, 17.0, 96.0, 18.0])
POSES = 300
LIMITS = {"scapula": (0.05, 0.001), "hand": (0.05, 0.001)}  # mm, degrees


def seths_scapula(joint, angles):
    """The scapula's rotation and position in the thorax's frame by the ScapulothoracicJoint's definition."""
    frames = {frame.get("name"): frame for frame in joint.find("frames")}
    parent, child = frames[joint.findtext("socket_parent_frame")], frames[joint.findtext("socket_child_frame")]
    turned = np.array(parent.findtext("orientation").split(), float) + [0.0, 0.0, np.pi / 2]
    ellipsoid = Rotation.from_euler("XYZ", turned)
    radii = np.array(joint.findtext("thoracic_ellipsoid_radii_x_y_z").split(), float)[[1, 0, 2]]
    turn = Rotation.from_euler("XYZ", angles[:3])
    origin = np.array(parent.findtext("translation").split(), float)
    origin = origin + ellipsoid.apply(radii * turn.as_matrix()[:, 2])
    winging = turn * Rotation.from_euler("XYZ", [0.0, 0.0, -np.pi / 2]) * Rotation.from_rotvec([0.0, angles[3], 0.0])
    on_scapula = Rotation.from_euler("XYZ", np.array(child.findtext("orientation").split(), float))
    rotation = ellipsoid * winging * on_scapula.inv()
    return rotation, origin - rotation.apply(np.array(child.findtext("translation").split(), float))


def relative(model, data, base, body):
    """A body's rotation and position in another's frame, after mj_kinematics."""
    base_id, body_id = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in (base, body))
    to_base = data.xmat[base_id].reshape(3, 3).T
    return (Rotation.from_matrix(to_base @ data.xmat[body_id].reshape(3, 3)),
            to_base @ (data.xpos[body_id] - data.xpos[base_id]))


def coupled_joints(model, data):
    """Every joint-coupling equality's follower set from its leader, in the equalities' order, twice (a follower may
    lead another)."""
    for _ in range(2):
        for eq in range(model.neq):
            if int(model.eq_type[eq]) == int(mujoco.mjtEq.mjEQ_JOINT) and model.eq_obj2id[eq] >= 0:
                leader = data.qpos[model.jnt_qposadr[model.eq_obj2id[eq]]]
                data.qpos[model.jnt_qposadr[model.eq_obj1id[eq]]] = np.polynomial.polynomial.polyval(
                    leader, model.eq_data[eq][:5])


def converted_scapula(model, data, angles):
    """The converted scapula's rotation and position in its thorax's frame, st_slide on its coupling."""
    data.qpos[:] = model.qpos0
    for name, angle in zip(COORDINATES, angles):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = angle
    coupling = model.eq_data[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "st_slide_coupling")][:5]
    slide = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "st_slide")]
    data.qpos[slide] = np.polynomial.polynomial.polyval(angles[1], coupling)
    mujoco.mj_kinematics(model, data)
    return relative(model, data, "thorax", "scapula")


def scapula_misses(model, data):
    """The worst miss (mm, degrees) of the converted scapula over POSES poses."""
    joint = ET.parse(VENDOR / "Model" / "ThoracoscapularShoulderModel.osim").getroot().find(
        ".//JointSet/objects/ScapulothoracicJoint")
    worst_mm, worst_degrees = 0.0, 0.0
    for angles in np.random.default_rng(0).uniform(LOW, HIGH, (POSES, 4)):
        want_rotation, want_position = seths_scapula(joint, angles)
        rotation, position = converted_scapula(model, data, angles)
        worst_mm = max(worst_mm, 1000 * np.linalg.norm(position - want_position))
        worst_degrees = max(worst_degrees, np.degrees((rotation.inv() * want_rotation).magnitude()))
    return worst_mm, worst_degrees


def _numbers(text):
    return np.array(text.split(), float)


def spline(xs, ys):
    """Forsythe, Malcolm and Moler's cubic spline through the knots (netlib spline.f, seval.f), as OpenSim evaluates
    its NaturalCubicSpline: a line through two knots, a parabola through three."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    count = len(x)
    if count < 3:
        return lambda at: float(y[0] + (y[1] - y[0]) * (at - x[0]) / (x[1] - x[0]))
    b, c, d = np.zeros(count), np.zeros(count), np.zeros(count)
    d[0], c[1] = x[1] - x[0], (y[1] - y[0]) / (x[1] - x[0])
    for i in range(1, count - 1):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    b[0], b[-1], c[0], c[-1] = -d[0], -d[count - 2], 0.0, 0.0
    if count > 3:
        c[0] = (c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])) * d[0] ** 2 / (x[3] - x[0])
        c[-1] = -(c[-2] / (x[-1] - x[-3]) - c[-3] / (x[-2] - x[-4])) * d[count - 2] ** 2 / (x[-1] - x[-4])
    for i in range(1, count):
        factor = d[i - 1] / b[i - 1]
        b[i] -= factor * d[i - 1]
        c[i] -= factor * c[i - 1]
    c[-1] /= b[-1]
    for i in range(count - 2, -1, -1):
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
    b[-1] = (y[-1] - y[-2]) / d[count - 2] + d[count - 2] * (c[-2] + 2.0 * c[-1])
    for i in range(count - 1):
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[-1], d[-1] = 3.0 * c[-1], d[count - 2]

    def value(at):
        i = int(np.clip(np.searchsorted(x, at, side="right") - 1, 0, count - 1))
        step = at - x[i]
        return float(y[i] + step * (b[i] + step * (c[i] + step * d[i])))
    return value


def function(element):
    """A callable of an OpenSim 3 function element; none the identity."""
    if element is None:
        return lambda at: at
    kind = element[0] if len(element) else element
    if kind.tag == "Constant":
        return lambda at: float(kind.findtext("value"))
    if kind.tag == "LinearFunction":
        slope, offset = _numbers(kind.findtext("coefficients"))
        return lambda at: slope * at + offset
    return spline(_numbers(kind.findtext("x")), _numbers(kind.findtext("y")))


def lee_joints(root):
    """{child body: (parent body, joint element)} of Lee's OpenSim 3 file."""
    return {body.get("name"): (body.find("Joint")[0].findtext("parent_body").strip(), body.find("Joint")[0])
            for body in root.iter("Body") if body.find("Joint") is not None and len(body.find("Joint"))}


def lee_local(joint, values):
    """A child body's frame in its parent's by its joint: (rotation, position)."""
    in_parent = Rotation.from_euler("XYZ", _numbers(joint.findtext("orientation_in_parent")))
    in_child = Rotation.from_euler("XYZ", _numbers(joint.findtext("orientation")))
    turn, shift = Rotation.identity(), np.zeros(3)
    for axis in joint.iter("TransformAxis"):
        names = (axis.findtext("coordinates") or "").split()
        amount = function(axis.find("function"))(values.get(names[0], 0.0) if names else 0.0)
        direction = _numbers(axis.findtext("axis"))
        if axis.get("name").startswith("rotation"):
            turn = turn * Rotation.from_rotvec(amount * direction / np.linalg.norm(direction))
        else:
            shift = shift + amount * direction
    rotation = in_parent * turn * in_child.inv()
    return rotation, _numbers(joint.findtext("location_in_parent")) + in_parent.apply(shift) - rotation.apply(
        _numbers(joint.findtext("location")))


def lee_placed(root, values, body):
    """A body's frame in the radius's by Lee's joints: (rotation, position)."""
    joints, chain = lee_joints(root), []
    while body != "radius":
        body, joint = joints[body]
        chain.append(joint)
    rotation, position = Rotation.identity(), np.zeros(3)
    for joint in reversed(chain):
        turn, shift = lee_local(joint, values)
        position, rotation = position + rotation.apply(shift), rotation * turn
    return rotation, position


def lee_hand(root):
    """Lee's bones below the radius (bodies that draw a mesh) and his free coordinates there: (bones, {name:
    (low, high, the function its own joint turns by)})."""
    joints = lee_joints(root)
    driven = {constraint.findtext("dependent_coordinate_name").strip()
              for constraint in root.iter("CoordinateCouplerConstraint")}
    bones, free = [], {}
    for body in joints:
        at = body
        while at in joints and at != "radius":
            at = joints[at][0]
        if at != "radius" or body == "radius":
            continue
        if _bone_meshes(root, body):
            bones.append(body)
        for coordinate in joints[body][1].iter("Coordinate"):
            name = coordinate.get("name")
            if name in driven:
                continue
            axis = next(axis for axis in joints[body][1].iter("TransformAxis")
                        if (axis.findtext("coordinates") or "").split() == [name])
            free[name] = (*_numbers(coordinate.findtext("range")), function(axis.find("function")))
    return bones, free


def _bone_meshes(root, body):
    """The mesh files a body of Lee's file draws."""
    element = next(found for found in root.iter("Body") if found.get("name") == body)
    return [name for geometry in element.iter("geometry_files") for name in (geometry.text or "").split()]


def lee_coupled(root, values):
    """`values` with each coupler's dependent coordinate from its independent one."""
    values = dict(values)
    for constraint in root.iter("CoordinateCouplerConstraint"):
        independent = constraint.findtext("independent_coordinate_names").split()[0]
        if independent in values:
            values[constraint.findtext("dependent_coordinate_name").strip()] = function(
                constraint.find("coupled_coordinates_function"))(values[independent])
    return values


def hand_misses(model, data):
    """The worst miss (mm, degrees) of the converted hand's bones over POSES poses within Lee's ranges; each
    MuJoCo joint set to its coordinate's own turn (MyoConverter's joint is the turn: the lunate's for the wrist's
    flexion, half of it), its couplings followed."""
    root = ET.parse(LEE).getroot()
    bones, free = lee_hand(root)
    rng = np.random.default_rng(0)
    worst_mm, worst_degrees = 0.0, 0.0
    for _ in range(POSES):
        values = {name: rng.uniform(low, high) for name, (low, high, _) in free.items()}
        data.qpos[:] = model.qpos0
        for name, (_, _, turn) in free.items():
            data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = turn(values[name])
        coupled_joints(model, data)
        mujoco.mj_kinematics(model, data)
        truth = lee_coupled(root, values)
        for bone in bones:
            want_rotation, want_position = lee_placed(root, truth, bone)
            rotation, position = relative(model, data, "radius", bone)
            worst_mm = max(worst_mm, 1000 * np.linalg.norm(position - want_position))
            worst_degrees = max(worst_degrees, np.degrees((rotation.inv() * want_rotation).magnitude()))
    return worst_mm, worst_degrees


@pytest.mark.parametrize("part", ["scapula", "hand"])
def test_the_converted_bones_stand_where_their_sources_joints_put_them(part):
    model = mujoco.MjModel.from_xml_path(str(CONVERTED))
    data = mujoco.MjData(model)
    worst_mm, worst_degrees = (scapula_misses if part == "scapula" else hand_misses)(model, data)
    millimetres, degrees = LIMITS[part]
    assert worst_mm < millimetres and worst_degrees < degrees, (part, worst_mm, worst_degrees)
