"""The commercial body holds nothing of MyoFullBody's MoBL-ARMS arms (#13's acceptance: no file and no parameter
derived from MoBL-ARMS, checked by a test that fails if one comes back): its bodies, joints, sites, geoms, tendons,
muscles, meshes, equality constraints and contact pairs and exclusions are exactly MyoFullBody's without its arms'
and Seth's arm's on each side. The arms' are their bodies' and what they left on the thorax they hung from: the sites
and wrap surfaces no other tendon uses, its marker, the empty body between, and every mesh nothing else draws. Both sides of the
comparison are read from the files themselves (vendor/myofullbody, vendor/seth2019/mujoco), never from a list kept
here.

Breaks (each applied once, seen red, reverted), 2026-12-02: `without_arms` deleting the right arm only; keeping the
meshes only the arms drew; Seth's arm attached on the right only; `bare_holder` keeping the thorax's sites; keeping
`cervical_spine`; `arm_meshes` missing the meshes no geom draws (the thorax's). 2026-12-03 (#16, its rest): `seth_pose`
keying the humerus's joints too: "keyed off its rest: ['plane_elv_r', 'shoulder_elv_r', 'axial_rot_r', ...]".
"""
import functools
import pathlib

import mujoco
import pytest

from motor import commercial

MYOFULLBODY = (pathlib.Path(__file__).resolve().parents[2] / "vendor" / "myofullbody" / "musclemimic_models" / "model"
               / "body" / "myofullbody.xml")
KINDS = {"bodies": mujoco.mjtObj.mjOBJ_BODY, "joints": mujoco.mjtObj.mjOBJ_JOINT, "sites": mujoco.mjtObj.mjOBJ_SITE,
         "geoms": mujoco.mjtObj.mjOBJ_GEOM,
         "tendons": mujoco.mjtObj.mjOBJ_TENDON, "actuators": mujoco.mjtObj.mjOBJ_ACTUATOR,
         "meshes": mujoco.mjtObj.mjOBJ_MESH}
COUNTS = {"bodies": "nbody", "joints": "njnt", "sites": "nsite", "geoms": "ngeom", "tendons": "ntendon", "actuators": "nu", "meshes": "nmesh"}


def _owner(model, kind, target):
    """The body a tendon's path element sits on, or -1 for a pulley."""
    if kind == int(mujoco.mjtWrap.mjWRAP_JOINT):
        return model.jnt_bodyid[target]
    if kind == int(mujoco.mjtWrap.mjWRAP_SITE):
        return model.site_bodyid[target]
    if kind in (int(mujoco.mjtWrap.mjWRAP_SPHERE), int(mujoco.mjtWrap.mjWRAP_CYLINDER)):
        return model.geom_bodyid[target]
    return -1


def _paths(model):
    """Each tendon's name with its path's elements: (wrap type, object id) pairs."""
    return {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, tendon):
            [(int(model.wrap_type[wrap]), model.wrap_objid[wrap])
             for wrap in range(model.tendon_adr[tendon], model.tendon_adr[tendon] + model.tendon_num[tendon])]
            for tendon in range(model.ntendon)}


def arm_tendons(spec, bodies):
    """The names of the spec's tendons with a path element on any of `bodies` (names)."""
    model = spec.compile()
    return {name for name, path in _paths(model).items()
            if any(_owner(model, kind, target) >= 0
                   and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, _owner(model, kind, target)) in bodies
                   for kind, target in path)}


def left_on_holder(spec, tendons):
    """The holder's sites and wrap surfaces no tendon but `tendons` uses, its markers, and the body the arms hung
    from: (sites, geoms, bodies), names."""
    model = spec.compile()
    holder = model.body(commercial.HOLDER).id
    used = {(kind, target) for name, path in _paths(model).items() if name not in tendons for kind, target in path}
    wraps = (int(mujoco.mjtWrap.mjWRAP_SPHERE), int(mujoco.mjtWrap.mjWRAP_CYLINDER))
    sites = {model.site(site).name for site in range(model.nsite) if model.site_bodyid[site] == holder
             and (int(mujoco.mjtWrap.mjWRAP_SITE), site) not in used}
    geoms = {model.geom(geom).name for geom in range(model.ngeom) if model.geom_bodyid[geom] == holder
             and model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0
             and not any((kind, geom) in used for kind in wraps)}
    hangers = {model.body(body).name for body in range(model.nbody) if model.body_parentid[body] == holder
               and model.body(body).name not in commercial.ARM_ROOTS
               and all(model.body_parentid[child] != body or model.body(child).name in commercial.ARM_ROOTS
                       for child in range(model.nbody))
               and model.body_geomnum[body] == 0 and model.body_jntnum[body] == 0}
    return sites, geoms, hangers


def arm_parts(spec):
    """MyoFullBody's arms as name sets: bodies, joints, sites, geoms, tendons; with what they left on the holder."""
    bodies = [body for root in commercial.ARM_ROOTS for body in commercial.subtree(spec.body(root))]
    body_names = {body.name for body in bodies}
    tendons = arm_tendons(spec, body_names)
    sites, geoms, hangers = left_on_holder(spec, tendons)
    return {"bodies": body_names | hangers,
            "joints": {joint.name for body in bodies for joint in body.joints},
            "sites": {site.name for body in bodies for site in body.sites} | sites,
            "geoms": {geom.name for body in bodies for geom in body.geoms if geom.name} | geoms
            | {f"unnamed {index} on {body.name}" for body in bodies
               for index in range(sum(1 for geom in body.geoms if not geom.name))},
            "tendons": tendons}


def research_spec():
    """MyoFullBody as published, its scene's texture files and floor left out (MOTOR's own loading does the same)."""
    spec = mujoco.MjSpec.from_file(str(MYOFULLBODY))
    spec.meshdir = spec.texturedir = str(MYOFULLBODY.parents[1])
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    return spec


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


@functools.cache
def sides():
    """(research model, its arms' names by kind, Seth's arm model, the commercial model)."""
    spec = research_spec()
    arms = arm_parts(spec)
    research = spec.compile()
    drawn = {research.geom_dataid[geom] for geom in range(research.ngeom)
             if research.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
             and mujoco.mj_id2name(research, mujoco.mjtObj.mjOBJ_BODY, research.geom_bodyid[geom]) not in arms["bodies"]}
    arms["meshes"] = {mujoco.mj_id2name(research, mujoco.mjtObj.mjOBJ_MESH, mesh) for mesh in range(research.nmesh)
                      if mesh not in drawn}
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


@pytest.mark.parametrize("kind", [*KINDS, "neq", "npair", "nexclude", "key"])
def test_the_commercial_body_holds_nothing_of_mobl_arms(kind):
    research, arms, seth, built = sides()
    if kind == "key":  # the rest: Seth's girdle in his default pose, every other joint at zero
        assert not rest_key(built), f"keyed off its rest: {rest_key(built)[:10]}"
        return
    if kind not in KINDS:  # equality constraints, contact pairs and exclusions: unnamed, so counted
        assert getattr(built, kind) == getattr(research, kind) - arms[kind] + 2 * getattr(seth, kind)
        return
    seths = set().union(*(names(seth, kind, side) - {"world" + side} for side in commercial.SIDES))
    expected = (names(research, kind) - arms[kind]) | seths
    found = names(built, kind)
    assert not (found - expected), f"{kind} not from MyoFullBody's rest or Seth: {sorted(found - expected)[:10]}"
    assert not (expected - found), f"{kind} missing: {sorted(expected - found)[:10]}"
