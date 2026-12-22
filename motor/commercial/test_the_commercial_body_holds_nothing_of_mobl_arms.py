"""The commercial body holds nothing of MyoFullBody's MoBL-ARMS arms (#13's acceptance: no file and no parameter
derived from MoBL-ARMS, checked by a test that fails if one comes back). Three things are held:
- the vendored files (vendor/myofullbody) carry none of them (removed 2026-12-22, #29): no licence text, no arm body, no
  empty body they hung from, and on the thorax nothing but MuscleMimic's collision shapes;
- the commercial body's bodies, joints, sites, geoms, tendons, muscles, meshes, equality constraints and contact pairs
  and exclusions are exactly the vendored files' and Seth's arm's on each side;
- a model folder that still has arms (MuscleMimic's own wheel, a job's "model") loses them: the same body comes out
  when a toy arm hangs where MyoFullBody's did, with a site and a wrap surface on the thorax and a muscle over them.

Breaks (each applied once, seen red, reverted), 2026-12-22: `without_arms`
deleting the right arm only; `bare_holder` keeping the thorax's sites; a clavicle back in the vendored arm file;
MoBL-ARMS's licence text back.
"""
import functools
import pathlib

import mujoco
import pytest

from motor import commercial

VENDORED = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "myofullbody"
MYOFULLBODY = VENDORED / "musclemimic_models" / "model" / "body" / "myofullbody.xml"
KINDS = {"bodies": mujoco.mjtObj.mjOBJ_BODY, "joints": mujoco.mjtObj.mjOBJ_JOINT, "sites": mujoco.mjtObj.mjOBJ_SITE,
         "geoms": mujoco.mjtObj.mjOBJ_GEOM,
         "tendons": mujoco.mjtObj.mjOBJ_TENDON, "actuators": mujoco.mjtObj.mjOBJ_ACTUATOR,
         "meshes": mujoco.mjtObj.mjOBJ_MESH}
COUNTS = {"bodies": "nbody", "joints": "njnt", "sites": "nsite", "geoms": "ngeom", "tendons": "ntendon", "actuators": "nu", "meshes": "nmesh"}


def vendored_spec(arms=False):
    """MyoFullBody as vendored, its scene's floor left out (MOTOR's own loading does the same); with `arms`, a toy arm
    on each side as MyoFullBody's own hung: its bodies, and what they leave on the thorax."""
    spec = mujoco.MjSpec.from_file(str(MYOFULLBODY))
    spec.meshdir = spec.texturedir = str(MYOFULLBODY.parents[1])
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    if arms:
        holder = spec.body(commercial.HOLDER)
        hanger = holder.add_body(name=commercial.HANGER)
        for root in commercial.ARM_ROOTS:
            holder.add_site(name=f"{root}_start")
            holder.add_geom(spec.find_default("wrap"), name=f"{root}_wrap", size=[0.01, 0.0, 0.0])
            arm = hanger.add_body(name=root, pos=[0.0, 0.0, 0.1], mass=0.1, inertia=[1e-4, 1e-4, 1e-4],
                                  explicitinertial=True)
            arm.add_joint(name=f"{root}_joint", axis=[1.0, 0.0, 0.0])
            arm.add_site(name=f"{root}_end", pos=[0.0, 0.1, 0.0])
            tendon = spec.add_tendon(name=f"{root}_tendon")
            tendon.wrap_site(f"{root}_start")
            tendon.wrap_site(f"{root}_end")
            spec.add_actuator(name=f"{root}_muscle", target=f"{root}_tendon", trntype=mujoco.mjtTrn.mjTRN_TENDON)
    return spec


def carried():
    """What the vendored files still carry of MyoFullBody's arms."""
    spec = vendored_spec()
    holder = spec.body(commercial.HOLDER)
    found = [path.name for path in (VENDORED / "licenses").iterdir() if "mobl" in path.name.lower()]
    found += [name for name in (*commercial.ARM_ROOTS, commercial.HANGER) if spec.body(name) is not None]
    found += [site.name for site in holder.sites]
    return found + [geom.name for geom in holder.geoms if geom.classname.name != "myo_coll"]


@functools.cache
def sides():
    """(the vendored model, Seth's arm model, the commercial model, the same from a source with toy arms)."""
    seth = commercial.seth_arm()
    for body in [body for body in seth.worldbody.bodies if body.name != "thorax"]:
        seth.delete(body)  # what is attached: the thorax and everything below it
    return (vendored_spec().compile(), seth.compile(), commercial.commercial(vendored_spec()).compile(),
            commercial.commercial(vendored_spec(arms=True)).compile())


def names(model, kind, side=""):
    """The model's names of one kind, each with `side` added; an unnamed geom as its body's name (with `side`) and
    its place among that body's unnamed geoms."""
    found, unnamed = set(), {}
    for index in range(getattr(model, COUNTS[kind])):
        name = mujoco.mj_id2name(model, KINDS[kind], index)
        if name:
            found.add(name + side)
            continue
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[index]) + side
        unnamed[body] = unnamed.get(body, -1) + 1
        found.add(f"unnamed {unnamed[body]} on {body}")
    return found


def rest_key(built):
    """The joints of `built` whose rest keyframe (`commercial.KEY`) is not what it should be: Seth's default pose for
    each shoulder girdle's joints (his file's keyframe), zero for every other joint (the anatomical position)."""
    seth = mujoco.MjModel.from_xml_path(str(commercial.SETH))
    pose = seth.key(commercial.SETH_POSE).qpos
    girdle = {mujoco.mj_id2name(seth, mujoco.mjtObj.mjOBJ_JOINT, joint) + side: pose[seth.jnt_qposadr[joint]]
              for joint in range(seth.njnt) for side in commercial.SIDES
              if mujoco.mj_id2name(seth, mujoco.mjtObj.mjOBJ_BODY, seth.jnt_bodyid[joint]) in commercial.GIRDLE}
    key = built.key(commercial.KEY).qpos
    found = []
    for joint in range(built.njnt):
        name = mujoco.mj_id2name(built, mujoco.mjtObj.mjOBJ_JOINT, joint)
        width = {0: 7, 1: 4}.get(int(built.jnt_type[joint]), 1)
        wanted = built.qpos0[built.jnt_qposadr[joint]:][:width].copy()
        if name in girdle:
            wanted[0] = girdle[name]
        if not abs(key[built.jnt_qposadr[joint]:][:width] - wanted).max() < 1e-12:
            found.append(name)
    return found


@pytest.mark.parametrize("kind", [*KINDS, "neq", "npair", "nexclude", "key", "files"])
def test_the_commercial_body_holds_nothing_of_mobl_arms(kind):
    vendored, seth, built, stripped = sides()
    if kind == "files":
        assert not carried(), f"MyoFullBody's arms are back in the vendored files: {carried()[:10]}"
        return
    if kind == "key":  # the rest: Seth's girdle in his default pose, every other joint at zero
        assert not rest_key(built), f"keyed off its rest: {rest_key(built)[:10]}"
        return
    if kind not in KINDS:  # equality constraints, contact pairs and exclusions: unnamed, so counted
        assert getattr(built, kind) == getattr(vendored, kind) + 2 * getattr(seth, kind)
        assert getattr(stripped, kind) == getattr(built, kind)
        return
    expected = names(vendored, kind).union(*(names(seth, kind, side) - {"world" + side} for side in commercial.SIDES))
    for found in (names(built, kind), names(stripped, kind)):
        assert not (found - expected), f"{kind} not from the vendored files or Seth: {sorted(found - expected)[:10]}"
        assert not (expected - found), f"{kind} missing: {sorted(expected - found)[:10]}"
