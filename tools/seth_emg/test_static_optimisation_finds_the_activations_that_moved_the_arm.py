"""The static optimisation finds the activations that made the motion: a pendulum with a muscle each side is moved by
known activations (MuJoCo's forward dynamics give the acceleration), and `_mujoco.frame_activations`, given only that
pose, speed and acceleration, returns those activations, missing no joint force by over 0.01 N m. Only one muscle pulls, so the
least squared activations are the true ones.

Breaks (each applied once, seen red, reverted), 2026-12-02: the inverse dynamics run on the acceleration mj_forward
leaves in data.qacc (the check's first bug: residuals of 30 to 70 N m on Seth's trials); the passive forces left out
of the target.
"""
import pathlib
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _mujoco  # noqa: E402

PENDULUM = """
<mujoco>
  <worldbody>
    <site name="above" pos="0 0 0.06"/>
    <site name="below" pos="0 0 -0.06"/>
    <body name="arm">
      <joint name="hinge" type="hinge" axis="0 1 0" range="-90 90"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="1.5"/>
      <site name="front" pos="0.08 0 0.015"/>
      <site name="back" pos="0.08 0 -0.015"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="upper"><site site="above"/><site site="front"/></spatial>
    <spatial name="lower"><site site="below"/><site site="back"/></spatial>
  </tendon>
  <actuator>
    <muscle name="lifter" tendon="upper" force="300" lengthrange="0.04 0.10"/>
    <muscle name="lowerer" tendon="lower" force="300" lengthrange="0.04 0.10"/>
  </actuator>
</mujoco>
"""


@pytest.mark.parametrize("pulled", [(0.4, 0.0), (0.0, 0.7), (0.9, 0.0)])
def test_static_optimisation_finds_the_activations_that_moved_the_arm(pulled):
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    data = mujoco.MjData(model)
    qpos, qvel = np.array([0.3]), np.array([0.5])
    data.qpos[:], data.qvel[:], data.act[:] = qpos, qvel, pulled
    mujoco.mj_forward(model, data)
    qacc = data.qacc.copy()
    activations, miss = _mujoco.frame_activations(model, data, qpos, qvel, qacc, [0])
    assert np.allclose(activations, pulled, atol=0.002), (activations, pulled)
    assert np.abs(miss).max() < 0.01  # N m: the activations' cost buys this much miss; Seth's reserves carry 0.01
