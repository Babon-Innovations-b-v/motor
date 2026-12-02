"""The commercial body holds nothing of MyoFullBody's MoBL-ARMS arms (#13's acceptance: no file and no parameter
derived from MoBL-ARMS, checked by a test that fails if one comes back): its bodies, joints, tendons, muscles, meshes,
equality constraints and contact pairs and exclusions are exactly MyoFullBody's without its arms' and Seth's arm's on
each side. Both sides of the
comparison are read from the files themselves (vendor/myofullbody, vendor/seth2019/mujoco), never from a list kept
here.

Breaks (each applied once, seen red, reverted), 2026-12-02: `without_arms` deleting the right arm only; keeping the
meshes only the arms drew; Seth's arm attached on the right only.
"""
import functools
import pathlib

import mujoco
import pytest

from motor import commercial

MYOFULLBODY = (pathlib.Path(__file__).resolve().parents[2] / "vendor" / "myofullbody" / "musclemimic_models" / "model"
               / "body" / "myofullbody.xml")
KINDS = {"bodies": mujoco.mjtObj.mjOBJ_BODY, "joints": mujoco.mjtObj.mjOBJ_JOINT,
         "tendons": mujoco.mjtObj.mjOBJ_TENDON, "actuators": mujoco.mjtObj.mjOBJ_ACTUATOR,
         "meshes": mujoco.mjtObj.mjOBJ_MESH}
COUNTS = {"bodies": "nbody", "joints": "njnt", "tendons": "ntendon", "actuators": "nu", "meshes": "nmesh"}


def _owner(model, kind, target):
    """The body a tendon's path element sits on, or -1 for a pulley."""
    if kind == int(mujoco.mjtWrap.mjWRAP_JOINT):
        return model.jnt_bodyid[target]
    if kind == int(mujoco.mjtWrap.mjWRAP_SITE):
        return model.site_bodyid[target]
    if kind in (int(mujoco.mjtWrap.mjWRAP_SPHERE), int(mujoco.mjtWrap.mjWRAP_CYLINDER)):
        return model.geom_bodyid[target]
    return -1


def arm_tendons(spec, bodies):
    """The names of the spec's tendons with a path element on any of `bodies` (names)."""
    model = spec.compile()
    found = set()
    for tendon in range(model.ntendon):
        start = model.tendon_adr[tendon]
        for wrap in range(start, start + model.tendon_num[tendon]):
            owner = _owner(model, int(model.wrap_type[wrap]), model.wrap_objid[wrap])
            if owner >= 0 and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, owner) in bodies:
                found.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, tendon))
    return found


def arm_parts(spec):
    """MyoFullBody's arms as name sets: bodies, joints, sites, geoms, tendons."""
    bodies = [body for root in commercial.ARM_ROOTS for body in commercial.subtree(spec.body(root))]
    body_names = {body.name for body in bodies}
    return {"bodies": body_names,
            "joints": {joint.name for body in bodies for joint in body.joints},
            "sites": {site.name for body in bodies for site in body.sites},
            "geoms": {geom.name for body in bodies for geom in body.geoms},
            "tendons": arm_tendons(spec, body_names)}


def research_spec():
    """MyoFullBody as published, its scene's texture files and floor left out (MOTOR's own loading does the same)."""
    spec = mujoco.MjSpec.from_file(str(MYOFULLBODY))
    spec.meshdir = spec.texturedir = str(MYOFULLBODY.parents[1])
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    return spec


def names(model, kind):
    return {mujoco.mj_id2name(model, KINDS[kind], index) for index in range(getattr(model, COUNTS[kind]))}


@functools.cache
def sides():
    """(research model, its arms' names by kind, Seth's arm model, the commercial model)."""
    spec = research_spec()
    arms = arm_parts(spec)
    arms["meshes"] = commercial.arm_meshes(spec)
    research = spec.compile()
    arms["actuators"] = {mujoco.mj_id2name(research, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)
                         for actuator in range(research.nu)
                         if mujoco.mj_id2name(research, mujoco.mjtObj.mjOBJ_TENDON, research.actuator_trnid[actuator, 0])
                         in arms["tendons"]}
    arms["neq"] = sum(1 for eq in spec.equalities
                      if {eq.name1, eq.name2} & (arms["bodies"] | arms["joints"] | arms["sites"]))
    arms["npair"] = sum(1 for pair in spec.pairs if {pair.geomname1, pair.geomname2} & arms["geoms"])
    arms["nexclude"] = sum(1 for exclude in spec.excludes
                           if {exclude.bodyname1, exclude.bodyname2} & arms["bodies"])
    seth = commercial.seth_arm()
    for body in [body for body in seth.worldbody.bodies if body.name != "thorax"]:
        seth.delete(body)  # what is attached: the thorax and everything below it
    return research, arms, seth.compile(), commercial.commercial(research_spec()).compile()


@pytest.mark.parametrize("kind", [*KINDS, "neq", "npair", "nexclude"])
def test_the_commercial_body_holds_nothing_of_mobl_arms(kind):
    research, arms, seth, built = sides()
    if kind not in KINDS:  # equality constraints, contact pairs and exclusions: unnamed, so counted
        assert getattr(built, kind) == getattr(research, kind) - arms[kind] + 2 * getattr(seth, kind)
        return
    seths = names(seth, kind) - {"world"}
    expected = (names(research, kind) - arms[kind]) | {name + side for name in seths for side in commercial.SIDES}
    found = names(built, kind)
    assert not (found - expected), f"{kind} not from MyoFullBody's rest or Seth: {sorted(found - expected)[:10]}"
    assert not (expected - found), f"{kind} missing: {sorted(expected - found)[:10]}"
