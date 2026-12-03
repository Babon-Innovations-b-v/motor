"""model: on a small model Newton builds (a free root, a leading hinge and a hinge MuJoCo couples to it by a known
polynomial), the couplings set the follower and its derivative as worked out by hand (to 1e-6: Newton keeps the
polynomial in float32), a body is found by its own name, and the low-pass keeps a still path still, its root turn's
sign kept continuous, a path of MuJoCo's own compile is carried onto Newton's joint by joint, and Newton's build with
its spec's bodies listed once (`listed_once`) is the build without it, field for field, its excluded pairs too, a body
added inside it is listed, and MuJoCo's own listing is back after it; a model's rest is its keyframe
put together so its connects hold, by the least move (#16: Seth's AC joint), else its zero pose.
It runs in MOTOR's own Python (Newton and MuJoCo, the pins in pyproject.toml).

Breaks (each applied once with the env linked into a sandbox home, seen red, reverted), 2026-10-28:
- Couplings.apply's `sum(poly[power] * moved ** power for power in range(5))` made `poly[0]`: the follower stays at
  the polynomial's constant.
- filtered's sign loop `if turn[frame] @ turn[frame - 1] < 0: turn[frame] *= -1` made `pass`: q and -q averaged.
- carried's `{...: 7, ...: 4}.get(int(source.jnt_type[joint]), 1)` made `1`: the root's place is carried, its turn
  not.
- (2026-11-06) listed_once's `kept.clear()` made `pass`: a body added inside it is not listed.
- (2026-11-06) listed_once's `mujoco.MjSpec.bodies = listing` made `pass`: the kept listing stays after it.
- (2026-12-03, #16) rest_qpos returning qpos0 always; _between back on `model.jnt_type[joint] in (enum, ...)` (no
  joint found: numpy's int32 against the enum); assembled's Jacobian with its sites swapped: the keyed rest red.

Not tested: `limited` never clamps a joint today (its `model.jnt_type[joint] in (mujoco.mjtJoint.mjJNT_HINGE, ...)`
is False for numpy's int32 against MuJoCo's enum, measured 2026-10-28 in the env: `==` is True, `in` False); the
move to this module kept it as it was (#70: behaviour unchanged first).

Run: .venv/bin/python -m pytest motor/model/test_couplings_keep_a_follower_on_its_leader.py
"""
import pathlib
import tempfile

import pytest

INSIDE = pathlib.Path(__file__).resolve().parents[1]
TOY = """<mujoco model="toy">
  <compiler angle="radian"/>
  <worldbody>
    <body name="root" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="sphere" size="0.1" mass="5"/>
      <body name="leader" pos="0 0 -0.2">
        <joint name="lead" type="hinge" axis="1 0 0" limited="true" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.04" mass="2"/>
        <body name="follower" pos="0 0 -0.3">
          <joint name="follow" type="hinge" axis="1 0 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.04" mass="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="follow" joint2="lead" polycoef="0.1 0.5 0.2 0 0"/>
  </equality>
</mujoco>
"""


def built_toy(folder):
    from motor import model
    path = pathlib.Path(folder) / "toy.xml"
    path.write_text(TOY)
    return model.built(path, 9.81)


def the_follower_follows_its_leader():
    """follow = 0.1 + 0.5 lead + 0.2 lead^2: at lead 0.5 the follower is 0.4 and d(follow)/d(lead) 0.7; the leading
    dofs are the root's six and the leader."""
    from motor import model
    with tempfile.TemporaryDirectory() as folder:
        found = built_toy(folder)
    couplings = model.Couplings(found)
    lead, follow = (found.jnt_qposadr[joint] for joint in _joint_ids(found))
    qpos = found.qpos0.copy()
    qpos[lead] = 0.5
    qpos = couplings.apply(qpos)
    problems = [] if abs(qpos[follow] - 0.4) < 1e-6 else [f"follower at {qpos[follow]}, not 0.4"]
    slope = couplings.map(qpos)[found.jnt_dofadr[_joint_ids(found)[1]], 6]
    problems += [] if abs(slope - 0.7) < 1e-6 else [f"d follow / d lead {slope}, not 0.7"]
    return problems + ([] if len(couplings.leads) == 7 else [f"{len(couplings.leads)} leading dofs, not 7"])


def the_low_pass_keeps_a_still_turn_still():
    """The leader's body is found by its own name; a still path stays still through the low-pass, also when its root
    turn is written as q on even frames and -q on odd ones (one turn: the low-pass keeps its sign continuous)."""
    from motor import model
    import numpy as np
    with tempfile.TemporaryDirectory() as folder:
        found = built_toy(folder)
    couplings = model.Couplings(found)
    problems = [] if found.body_parentid[model.body_index(found, "leader")] > 0 else ["the leader is not found"]
    still = np.tile(couplings.apply(found.qpos0.copy()), (20, 1))
    still[:, 3:7] = [0.6, 0.0, 0.0, 0.8]
    flipped = still.copy()
    flipped[1::2, 3:7] *= -1
    for name, path in (("still", still), ("flipped", flipped)):
        filtered = model.filtered(found, couplings, path, 30.0)
        if np.abs(filtered - still).max() > 1e-9:
            problems.append(f"the {name} path moved in the low-pass by {np.abs(filtered - still).max():.3g}")
    return problems


def _joint_ids(found):
    import mujoco
    names = [mujoco.mj_id2name(found, mujoco.mjtObj.mjOBJ_JOINT, joint) or "" for joint in range(found.njnt)]
    return [next(joint for joint, name in enumerate(names) if name.endswith(wanted)) for wanted in ("lead", "follow")]


def a_path_is_carried_joint_by_joint():
    """Two frames of MuJoCo's own compile of the toy (the root at (1, 2, 3) and turned 90 degrees about x, the leader
    at 0.3 and 0.6, the follower at -0.2) carried onto Newton's: every joint's coordinates as they were."""
    import mujoco
    from motor import model
    import numpy as np
    with tempfile.TemporaryDirectory() as folder:
        found = built_toy(folder)
        own = mujoco.MjModel.from_xml_path(str(pathlib.Path(folder) / "toy.xml"))
    path = np.array([[1.0, 2.0, 3.0, np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0, lead, -0.2] for lead in (0.3, 0.6)])
    carried = model.carried(own, found, path)
    names = [mujoco.mj_id2name(found, mujoco.mjtObj.mjOBJ_JOINT, joint) or "" for joint in range(found.njnt)]
    problems = []
    for joint in range(own.njnt):
        name = mujoco.mj_id2name(own, mujoco.mjtObj.mjOBJ_JOINT, joint)
        width = 7 if own.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE else 1
        target = next(index for index, full in enumerate(names) if full.endswith(name))
        start, at = own.jnt_qposadr[joint], found.jnt_qposadr[target]
        if not np.array_equal(carried[:, at:at + width], path[:, start:start + width]):
            problems.append(f"{name} carried as {carried[:, at:at + width]}")
    return problems


def the_bodies_listed_once_build_the_same_model():
    """The toy built with its bodies listed once (`built`) and without (`listed_once` a no-op): every MjModel array
    equal, its excluded pairs among them; inside it a body added to a spec is listed; after it MjSpec's own listing
    and add_body stand again."""
    import contextlib
    import mujoco
    from motor import model
    import numpy as np
    with tempfile.TemporaryDirectory() as folder:
        once = built_toy(folder)
        kept, model.listed_once = model.listed_once, contextlib.nullcontext
        try:
            plain = built_toy(folder)
        finally:
            model.listed_once = kept
    arrays = [name for name in dir(plain) if not name.startswith("_") and isinstance(getattr(plain, name), np.ndarray)]
    problems = [f"{name} differs" for name in arrays if not np.array_equal(getattr(plain, name), getattr(once, name),
                                                                           equal_nan=True)]
    problems += [] if plain.nexclude > 0 else ["the toy has no excluded pair to compare"]
    listing, adding = mujoco.MjSpec.__dict__["bodies"], mujoco.MjsBody.__dict__["add_body"]
    with model.listed_once():
        spec = mujoco.MjSpec.from_string(TOY)
        before = len(spec.bodies)
        spec.worldbody.add_body(name="added")
        problems += [] if len(spec.bodies) == before + 1 else [f"{len(spec.bodies)} bodies listed after one added"]
    problems += [] if mujoco.MjSpec.__dict__["bodies"] is listing else ["MjSpec's own listing not back"]
    return problems + ([] if mujoco.MjsBody.__dict__["add_body"] is adding else ["MjsBody's own add_body not back"])


CLOSED = """<mujoco model="closed">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <body name="left" pos="-0.05 0 0">
        <joint name="left" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.01" mass="1"/>
        <site name="left_end" pos="0.1 0 0"/>
      </body>
      <body name="right" pos="0.05 0 0">
        <joint name="right" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 -0.1 0 0" size="0.01" mass="1"/>
        <site name="right_end" pos="-0.1 0 0"/>
      </body>
      <body name="other" pos="0 0 -0.2">
        <joint name="other" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.1" size="0.01" mass="1"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <connect site1="left_end" site2="right_end"/>
  </equality>
  <keyframe>
    <key name="seth_arms" qpos="1.0 -1.1 0.7"/>
  </keyframe>
</mujoco>
"""


def a_keyed_rest_is_assembled_by_the_least_move():
    """Two arms 0.1 long on a base 0.1 apart, their ends' sites joined by a connect: turned about y by a and b, the
    ends meet when b = -a and 0.2 cos a = 0.1, a = pi/3. The rest (`rest_qpos`) from the key (1.0, -1.1, 0.7) is
    (pi/3, -pi/3), the hinge off their chain left at 0.7; the coupled toy, with no such key, rests at its zero pose."""
    import mujoco
    import numpy as np
    from motor import model
    closed = mujoco.MjModel.from_xml_string(CLOSED)
    found = model.rest_qpos(closed)
    wanted = [np.pi / 3, -np.pi / 3, 0.7]
    problems = [] if np.allclose(found, wanted, atol=1e-6) else [f"rest {found}, not {wanted}"]
    toy = mujoco.MjModel.from_xml_string(TOY)
    return problems + ([] if np.array_equal(model.rest_qpos(toy), toy.qpos0) else ["the keyless toy not at zero"])


CASES = (the_follower_follows_its_leader, the_low_pass_keeps_a_still_turn_still, a_path_is_carried_joint_by_joint,
         the_bodies_listed_once_build_the_same_model, a_keyed_rest_is_assembled_by_the_least_move)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_couplings_keep_a_follower_on_its_leader(case):
    assert case() == []
