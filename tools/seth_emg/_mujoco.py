"""Static optimisation of a MuJoCo arm along a recorded motion: per frame, the muscle activations in [0, 1] whose forces,
with the equality constraints' (the AC joint, the couplings), give every joint force the motion needs, at the least sum
of squared activations."""
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import lsq_linear

import _paper

MISS_WEIGHT = 30.0  # the cost of a joint force's miss, per (N m) squared, against one squared activation
STEP = 0.02  # s: the frames solved (50 Hz)
THORAX = ("ground_thorax_tx", "ground_thorax_ty", "ground_thorax_tz", "ground_thorax_rot_x", "ground_thorax_rot_y",
          "ground_thorax_rot_z")


def couplings(model):
    """Each active joint coupling: (follower qpos address, leader qpos address, polynomial coefficients)."""
    found = []
    for eq in range(model.neq):
        if int(model.eq_type[eq]) == int(mujoco.mjtEq.mjEQ_JOINT) and model.eq_active0[eq] and model.eq_obj2id[eq] >= 0:
            found.append((model.jnt_qposadr[model.eq_obj1id[eq]], model.jnt_qposadr[model.eq_obj2id[eq]],
                          model.eq_data[eq][:5]))
    return found


def trajectory(model, times, coordinates):
    """qpos, qvel and qacc along the motion: each coordinate low-passed and splined, coupled joints following."""
    count = len(times)
    qpos = np.tile(model.qpos0, (count, 1))
    qvel, qacc = np.zeros((count, model.nv)), np.zeros((count, model.nv))
    for name, values in coordinates.items():
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0:
            continue
        spline = CubicSpline(times, _paper.smoothed(times, values))
        at = model.jnt_qposadr[joint]
        qpos[:, at], qvel[:, at], qacc[:, at] = spline(times), spline(times, 1), spline(times, 2)
    polynomial = np.polynomial.polynomial
    for follower, leader, coefficients in couplings(model):
        slope = polynomial.polyder(coefficients)
        bend = polynomial.polyder(slope)
        angle, speed, acceleration = qpos[:, leader], qvel[:, leader], qacc[:, leader]
        qpos[:, follower] = polynomial.polyval(angle, coefficients)
        qvel[:, follower] = polynomial.polyval(angle, slope) * speed
        qacc[:, follower] = polynomial.polyval(angle, bend) * speed ** 2 + polynomial.polyval(angle, slope) * acceleration
    return qpos, qvel, qacc


def free_dofs(model):
    """The dofs the muscles must drive: all but the thorax's (the ground's, held by Seth's reserves)."""
    thorax = {model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in THORAX}
    return [dof for dof in range(model.nv) if dof not in thorax]


def _dense(model, values, rownnz, rowadr, colind, rows):
    """A sparse matrix of `rows` by nv, dense."""
    matrix = np.zeros((rows, model.nv))
    mujoco.mju_sparse2dense(matrix, values, rownnz, rowadr, colind)
    return matrix


def frame_activations(model, data, qpos, qvel, qacc, dofs):
    """One frame's activations, and each of `dofs`' miss (N m): the forces the motion needs, by inverse dynamics on
    the motion's own acceleration, met by the muscles' active forces (their passive ones given) and the equality
    constraints' free forces."""
    data.qpos[:], data.qvel[:] = qpos, qvel
    data.act[:] = 0.0
    mujoco.mj_forward(model, data)
    passive = data.actuator_force.copy()
    data.act[:] = 1.0
    mujoco.mj_forward(model, data)
    active = data.actuator_force.copy() - passive
    moment = _dense(model, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind,
                    model.nu)
    data.act[:] = 0.0
    mujoco.mj_forward(model, data)
    equality = [row for row in range(data.nefc) if int(data.efc_type[row]) == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)]
    if mujoco.mj_isSparse(model):
        jacobian = _dense(model, data.efc_J, data.efc_J_rownnz, data.efc_J_rowadr, data.efc_J_colind, data.nefc)
    else:
        jacobian = data.efc_J.reshape(data.nefc, model.nv).copy()
    data.qacc[:] = qacc  # mj_forward wrote its own acceleration there
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    mujoco.mj_inverse(model, data)
    model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    needed = data.qfrc_inverse.copy()
    muscles = (moment.T * active)[dofs]
    constraints = jacobian[equality].T[dofs]
    target = needed[dofs] - (moment.T @ passive)[dofs]
    weight = np.sqrt(MISS_WEIGHT)
    matrix = np.vstack([np.hstack([weight * muscles, weight * constraints]),
                        np.hstack([np.eye(model.nu), np.zeros((model.nu, len(equality)))])])
    rhs = np.concatenate([weight * target, np.zeros(model.nu)])
    low = np.concatenate([np.zeros(model.nu), np.full(len(equality), -np.inf)])
    high = np.concatenate([np.ones(model.nu), np.full(len(equality), np.inf)])
    found = lsq_linear(matrix, rhs, bounds=(low, high), method="trf", lsmr_tol="auto")
    activations = found.x[:model.nu]
    return activations, muscles @ activations + constraints @ found.x[model.nu:] - target


def trial_activations(model, archive, trial):
    """The trial's frames (STEP apart) and each muscle's activation there {name: values}; the hand carries Seth's
    load in the loaded trials. Also the median over frames of the misses' root mean square (N m)."""
    data = mujoco.MjData(model)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _paper.LOAD_BODY)
    mass = model.body_mass[hand]
    model.body_mass[hand] = mass + (_paper.HAND_LOAD if _paper.loaded(trial) else 0.0)
    times, coordinates = _paper.kinematics(archive, trial)
    qpos, qvel, qacc = trajectory(model, times, coordinates)
    every = max(1, int(round(STEP / np.median(np.diff(times)))))
    dofs = free_dofs(model)
    solved, misses = [], []
    for frame in range(0, len(times), every):
        activations, miss = frame_activations(model, data, qpos[frame], qvel[frame], qacc[frame], dofs)
        solved.append(activations)
        misses.append(np.sqrt(np.mean(miss ** 2)))
    model.body_mass[hand] = mass
    solved = np.array(solved)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index) for index in range(model.nu)]
    return times[::every], {name: solved[:, index] for index, name in enumerate(names)}, float(np.median(misses))
