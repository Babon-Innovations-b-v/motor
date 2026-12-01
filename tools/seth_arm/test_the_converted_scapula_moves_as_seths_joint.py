"""The converted shoulder's scapula stands where Seth 2019's ScapulothoracicJoint puts it, over the trials' range.

The answer comes from the joint's own definition, read off Seth's released file (vendor/seth2019): OpenSim's
ellipsoid frame on the thorax turned Pi/2 about z, the scapula's frame M turned by body-fixed X, Y, Z (abduction,
elevation, upward rotation) with its origin at diag(radii) times M's z axis (the radii's x and y swapped into that
frame), then winging about the y axis of M Rz(-pi/2), then the joint's frame on the scapula undone. Measured against
OpenSim 4.6 itself on 2000 poses (2026-12-01): 0.0000 mm, 0.0000 degrees. The converted file must match it within
0.05 mm and 0.001 degrees (its slide's cubic is within 0.036 mm of the sine over +-45 degrees).

Breaks (each applied once, seen red, reverted), 2026-12-01: the scapula placed as MyoConverter places it (its joint's
child offset subtracted unturned); the ellipsoid's frame written rounded (pi/2 as 1.571); the slide's coupling left
out (st_slide held at zero).
"""
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

VENDOR = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "seth2019"
CONVERTED = VENDOR / "mujoco" / "seth2019_shoulder.xml"
COORDINATES = ("scapula_abduction", "scapula_elevation", "scapula_upward_rot", "scapula_winging")
# Seth's trials (Results/IK of the paper's materials) move these over -37..12, -8..7, 6..86 and -17..8 degrees;
# 10 degrees more each way.
LOW, HIGH = np.radians([-47.0, -18.0, -4.0, -27.0]), np.radians([22.0, 17.0, 96.0, 18.0])
POSES = 300
MILLIMETRES, DEGREES = 0.05, 0.001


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


def converted_scapula(model, data, angles):
    """The converted scapula's rotation and position in its thorax's frame, st_slide on its coupling."""
    data.qpos[:] = model.qpos0
    for name, angle in zip(COORDINATES, angles):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = angle
    coupling = model.eq_data[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "st_slide_coupling")][:5]
    slide = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "st_slide")]
    data.qpos[slide] = np.polynomial.polynomial.polyval(angles[1], coupling)
    mujoco.mj_kinematics(model, data)
    thorax, scapula = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ("thorax", "scapula"))
    to_thorax = data.xmat[thorax].reshape(3, 3).T
    return (Rotation.from_matrix(to_thorax @ data.xmat[scapula].reshape(3, 3)),
            to_thorax @ (data.xpos[scapula] - data.xpos[thorax]))


def test_the_converted_scapula_moves_as_seths_joint():
    joint = ET.parse(VENDOR / "Model" / "ThoracoscapularShoulderModel.osim").getroot().find(
        ".//JointSet/objects/ScapulothoracicJoint")
    model = mujoco.MjModel.from_xml_path(str(CONVERTED))
    data = mujoco.MjData(model)
    poses = np.random.default_rng(0).uniform(LOW, HIGH, (POSES, 4))
    worst_mm, worst_degrees = 0.0, 0.0
    for angles in poses:
        want_rotation, want_position = seths_scapula(joint, angles)
        rotation, position = converted_scapula(model, data, angles)
        worst_mm = max(worst_mm, 1000 * np.linalg.norm(position - want_position))
        worst_degrees = max(worst_degrees, np.degrees((rotation.inv() * want_rotation).magnitude()))
    assert worst_mm < MILLIMETRES and worst_degrees < DEGREES, (worst_mm, worst_degrees)
