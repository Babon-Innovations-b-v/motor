"""MyoFullBody (MyoSuite's musculoskeletal body: its bones, 123 joints, 416 muscles and their tendons) made ready for
Newton and sized to one person (#65): `person_file` writes the person's file and returns its record.

The model is the pinned wheel the stage fetched (musclemimic_models 1.0.6, `SOURCE` in it). Each person's file is the
model with:
- its floor gone (the person stands on the scene's own ground);
- each bone group sized to the person's SOMA body (a limb's width by its girth), its masses from SOMA's volumes
  (`sizing`);
- each muscle's length range scaled by its path's length at the model's zero pose over the model's (OpenSim's
  muscle scaling: optimal fibre and tendon slack length with the path); its peak isometric force kept (#64: strength
  does not scale here); then its tendon slack length lengthened where it stands stretched (`resting`);
- #60's import fixes (`_fixes`): names without '-' or spaces, every muscle's full gain, bias and dynamics parameters,
  explicit inertials, a body with several joints split into 1 g wrapper bodies (one joint each), Euler written out.
"""
import copy
import pathlib

import mujoco

from motor import bone_groups, calibration, following, resting
from motor.calibration import fingers
from motor.commercial import commercial
from motor.fit import _frozen
from motor.landmarks import _table
from motor.myo._fixes import full_muscles, multi_joint_bodies, renamed, split
from motor.myo._movable import _knuckles, movable
from motor.myo._rested import rested
from motor.sizing import WRAPPER_KG, assumed, balanced, kept_bodies, path_lengths, sized, ungrouped_kg

SOURCE = "musclemimic_models/model/body/myofullbody.xml"
RESEARCH = "research"  # MyoFullBody as published: its MoBL-ARMS arms are licensed for non-commercial use only
COMMERCIAL = "commercial"  # MyoFullBody with Seth's and Lee's arms (`motor.commercial`)
BODIES = (RESEARCH, COMMERCIAL)


def _known(body):
    """`body`, refused when it is none of BODIES."""
    if body not in BODIES:
        raise ValueError(f"body {body!r}: not one of {BODIES}")
    return body


# Each table that names a body's bones, as every module reads it, and its own per body (#16: each body its tables).
TABLES = ((bone_groups.GROUPS, {RESEARCH: bone_groups.RESEARCH_GROUPS, COMMERCIAL: bone_groups.COMMERCIAL_GROUPS}),
          (bone_groups.TIED, {RESEARCH: bone_groups.RESEARCH_TIED, COMMERCIAL: bone_groups.COMMERCIAL_TIED}),
          (_table.LANDMARKS, {RESEARCH: _table.RESEARCH_LANDMARKS, COMMERCIAL: _table.COMMERCIAL_LANDMARKS}),
          (_table.CENTRES, {RESEARCH: _table.RESEARCH_CENTRES, COMMERCIAL: _table.COMMERCIAL_CENTRES}),
          (following.CENTRES, {RESEARCH: following.RESEARCH_CENTRES, COMMERCIAL: following.COMMERCIAL_CENTRES}),
          (following.FRAME_BODY, {RESEARCH: following.RESEARCH_FRAME_BODY,
                                  COMMERCIAL: following.COMMERCIAL_FRAME_BODY}),
          *((getattr(calibration, name), {RESEARCH: getattr(calibration, f"RESEARCH_{name}"),
                                          COMMERCIAL: getattr(calibration, f"COMMERCIAL_{name}")})
            for name in ("TABLE", "FINGERS", "END_SHIFTS", "END_READS")),
          (_frozen.TABLE, {RESEARCH: _frozen.RESEARCH_TABLE, COMMERCIAL: _frozen.COMMERCIAL_TABLE}))


def laid(body):
    """`body`'s tables (one of BODIES) laid in place of each table of TABLES, where every module reads them: a run
    solves one body, laid before anything reads them."""
    for table, by_body in TABLES:
        table.clear()
        table.update(copy.deepcopy(by_body[_known(body)]))


def _source_model(folder, body=RESEARCH):
    """The published model as `body`, compiled: MyoFullBody as published, or its spec made the commercial body."""
    if _known(body) == RESEARCH:
        return mujoco.MjModel.from_xml_path(f"{folder}/{SOURCE}")
    spec = mujoco.MjSpec.from_file(f"{folder}/{SOURCE}")
    return commercial(spec).compile()


def _fresh(source, body=RESEARCH):
    """A new spec of the published model, its floor gone, movable above the lower back (`movable`), made the
    commercial body when `body` is (its arms replaced after `movable`: the girdle, finger and wrist changes are
    MyoFullBody's arms'; Lee's knuckles bend back as MyoFullBody's do, `_movable.KNUCKLES`), then its held fingers at
    SOMA's hand's rest (`rested`, the laid `calibration.FINGERS`: Lee's fingers' joints have MyoFullBody's names)."""
    spec = mujoco.MjSpec.from_file(source)
    spec.meshdir = spec.texturedir = str(pathlib.Path(source).parents[1])
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    movable(spec)
    if _known(body) == COMMERCIAL:
        _knuckles(commercial(spec))
    rested(spec, fingers())
    return spec


def _filed(name):
    """A body's name as the person's file names it (myo._fixes.renamed's)."""
    return name.replace("-", "_").replace(" ", "_")


def inside_moved(spec, joints):
    """Each joint inside a bone group moved in its parent by the fit's found move ({body as the person's file names
    it: [3] m}; #70's level 2), on the sized places."""
    for body in spec.bodies:
        filed = _filed(body.name)
        if filed in joints:
            body.pos = body.pos + joints[filed]


class Sized:
    """One person's MyoFullBody sized (`sized_body`), before the fit's constants: what `written` makes every file of
    that person from, so a second file (the fitted one) is not sized again (#70)."""

    def __init__(self, folder, size, kg, body=RESEARCH):
        self.folder, self.size, self.kg, self.body = folder, size, kg, body
        source = f"{folder}/{SOURCE}"
        self.model = _source_model(folder, body)
        self.scales = size.scales(self.model)
        spec = _fresh(source, body)
        self.wrappers = multi_joint_bodies(spec)
        sized(spec, self.model, self.scales, kg, self.wrappers)
        self.sized = spec
        self.rest = path_lengths(_fresh(source, body).compile())  # the published model's paths at the same rest

    def spec(self, joints):
        """A new spec of the sized body with the inside joints moved by `joints` (`inside_moved`)."""
        spec = self.sized.copy()
        inside_moved(spec, joints)
        return spec


def sized_body(folder, size, kg, body=RESEARCH):
    """The person's MyoFullBody (`body`, one of BODIES) sized by `size` (a `sizing.Size` of the person's SOMA) to `kg`
    (`Sized`)."""
    return Sized(folder, size, kg, body)


def person_file(folder, size, kg, path, constants=None, body=RESEARCH):
    """One person's MyoFullBody (`body`, one of BODIES), written at `path`, sized by `size` (a `sizing.Size` of the
    person's SOMA) and, when given, the fit's `constants` ({"joints": each inside joint's move, `inside_moved`}; the
    lengths are the sizing's, the fit scales nothing): `written` on a new `sized_body`."""
    return written(sized_body(folder, size, kg, body), path, constants)


def written(body, path, constants=None):
    """The person's file of `body` (`Sized`) written at `path` with the fit's `constants` when given ({"joints": each
    inside joint's move, `inside_moved`}), and (its record, each body's scale): the record holds which body it is
    (BODIES), each group's scale and its length against SOMA's, the inertia scale per group, its muscles' length
    scale, its total mass and what is assumed."""
    size, kg, model, scales, wrappers = body.size, body.kg, body.model, body.scales, body.wrappers
    spec = body.spec(constants.get("joints", {}) if constants else {})
    grown = spec.compile()
    factors = size.weigh(spec, grown, scales, kg - wrappers * WRAPPER_KG - ungrouped_kg(grown, size.table))
    balanced(spec)
    grown = spec.compile()
    stretch = path_lengths(grown) / body.rest  # both at the same rest
    for actuator in spec.actuators:
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator.name)
        actuator.lengthrange = model.actuator_lengthrange[index] * stretch[index]
    stretched = spec.compile()
    moves = resting.slack_moves(stretched)
    for actuator in spec.actuators:
        index = mujoco.mj_name2id(stretched, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator.name)
        actuator.lengthrange = stretched.actuator_lengthrange[index] + moves[index]
    final = spec.compile()
    xml = spec.to_xml()
    if "integrator=" not in xml:  # MjSpec.to_xml drops Euler (MuJoCo's default) and Newton would pick implicitfast
        xml = xml.replace("<option ", '<option integrator="Euler" ', 1)
    # an inertia written out to 6 digits may miss A + B >= C by a rounding
    xml = xml.replace("<compiler ", '<compiler balanceinertia="true" ', 1)
    path.write_text(split(full_muscles(renamed(xml), final)))
    return {"body": body.body,
            "scales": {name: [round(float(axis), 4) for axis in scale] for name, scale in scales.items()
                       if name in kept_bodies(size.table)},
            "lengths": size.record(final, scales), "inertia scale": {group: round(factor, 3)
                                                                     for group, factor in factors.items()},
            "centre of mass moved cm": size.moved,
            "muscle length scale": [round(float(stretch.min()), 4), round(float(stretch.max()), 4)],
            "kg": round(float(final.body_subtreemass[0]) + wrappers * WRAPPER_KG, 3),
            "resting": resting.record(stretched, final, moves),
            "assumed": assumed(final, scales, size.rig)}, scales
