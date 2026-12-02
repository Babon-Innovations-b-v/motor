"""Holzbaur 2005's elbow muscles (the Stanford-VA upper limb model, vendor/holzbaur2005, BSD 3-clause) added to Seth
2019's model, which crosses the elbow with three muscles only (owner, 2026-12-01: add them; the mix needs its own EMG
validation).

Seth's humerus, ulna and radius are Holzbaur's own frames (the elbow at (0.0061, -0.2904, -0.0123) in the humerus,
axis (0.0494, 0.0366, 0.998); the radius at (0.0004, -0.0115, 0.0200) in the ulna, axis (-0.017, 0.993, -0.120): the
same in both files), so a muscle's points and its wrap surfaces carry over as written. SIMM's files: `.msl` muscles
(points `x y z segment <name>`, an optional `ranges 1 <coordinate> (lo, hi)` in degrees, forces in N, lengths in m,
pennation in degrees), `.jnt` wrap objects (rotations in degrees). Each muscle is written as Seth's own TRIlong
(Millard 2012, its curves and time constants) with Holzbaur's force, lengths and pennation.
"""
import copy
import math
import re
import xml.etree.ElementTree as ET

# The elbow's flexors and extensors Seth leaves out (Holzbaur's names); the forearm's, wrist's and hand's come with Lee
# 2015's hand (`_hand`).
ELBOW = ("TRIlat", "TRImed", "ANC", "BRA", "BRD")
TEMPLATE = "TRIlong"  # Seth's own elbow extensor, whose muscle model the added muscles take
SEGMENTS = {"humerus", "ulna", "radius"}  # the bodies whose frames the two models share
COORDINATES = {"elbow_flexion": "/jointset/elbow/elbow_flexion", "pro_sup": "/jointset/radioulnar/pro_sup"}
POINT = re.compile(r"^\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+segment\s+(\w+)"
                   r"(?:\s+ranges\s+1\s+(\w+)\s*\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\))?")


def _blocks(text, kind, names):
    """Each named `begin<kind> <name>` ... `end<kind>` block of a SIMM file, its lines."""
    found, current, lines = {}, None, []
    for line in text.replace("\r", "").splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] == f"begin{kind}" and words[1] in names:
            current, lines = words[1], []
        elif current is not None and words[:1] == [f"end{kind}"]:
            found[current], current = lines, None
        elif current is not None:
            lines.append(line)
    missing = set(names) - set(found)
    if missing:
        raise ValueError(f"no {kind} {sorted(missing)} in the SIMM file")
    return found


def _value(lines, key):
    """A block's `key value` line's value."""
    for line in lines:
        words = line.split()
        if words[:1] == [key]:
            return words[1:]
    raise ValueError(f"no {key} in a SIMM block")


def muscles(msl_text):
    """ELBOW's muscles from a SIMM .msl (`muscles_named`)."""
    return muscles_named(msl_text, ELBOW)


def muscles_named(msl_text, names):
    """The named muscles from a SIMM .msl: {name: {points: [(x, y, z, segment, range or None)], force, fibre,
    tendon, pennation (rad), wraps}}, a range (coordinate, lo, hi) in radians; a point on a body whose frame Seth's
    model does not share is refused."""
    found = {}
    for name, lines in _blocks(msl_text, "muscle", names).items():
        points = []
        for line in lines:
            match = POINT.match(line)
            if match:
                x, y, z, segment, coordinate, low, high = match.groups()
                if segment not in SEGMENTS and name in ELBOW:
                    raise ValueError(f"{name}'s point on {segment}, a body Seth's model has in another frame")
                ranged = (coordinate, math.radians(float(low)), math.radians(float(high))) if coordinate else None
                points.append((float(x), float(y), float(z), segment, ranged))
        wraps = [line.split()[1] for line in lines if line.split()[:1] == ["wrapobject"]]
        found[name] = {"points": points, "force": float(_value(lines, "max_force")[0]),
                       "fibre": float(_value(lines, "optimal_fiber_length")[0]),
                       "tendon": float(_value(lines, "tendon_slack_length")[0]),
                       "pennation": math.radians(float(_value(lines, "pennation_angle")[0])), "wraps": wraps}
    return found


def wraps(jnt_text, names):
    """The named wrap objects of a SIMM .jnt as OpenSim XML elements, each with the body it rides."""
    found = {}
    for name, lines in _blocks(jnt_text, "wrapobject", names).items():
        kind = _value(lines, "wraptype")[0]
        body = _value(lines, "segment")[0]
        turn = " ".join(repr(math.radians(float(angle))) for angle in _value(lines, "xyz_body_rotation"))
        place = " ".join(_value(lines, "translation"))
        quadrant = _value(lines, "quadrant")[0] if any(line.split()[:1] == ["quadrant"] for line in lines) else "all"
        if kind == "cylinder":
            shape = (f"<radius>{_value(lines, 'radius')[0]}</radius>"
                     f"<length>{float(_value(lines, 'height')[0])!r}</length>")
            tag = "WrapCylinder"
        elif kind == "ellipsoid":
            shape, tag = f"<dimensions>{' '.join(_value(lines, 'radius'))}</dimensions>", "WrapEllipsoid"
        else:
            raise ValueError(f"wrap object {name} of type {kind}")
        found[name] = (body, ET.fromstring(
            f'<{tag} name="{name}"><active>true</active><xyz_body_rotation>{turn}</xyz_body_rotation>'
            f"<translation>{place}</translation><quadrant>{quadrant}</quadrant>{shape}</{tag}>"))
    return found


def _point(muscle, index, point):
    """One path point as OpenSim XML: a PathPoint, or a ConditionalPathPoint for a ranged one."""
    x, y, z, segment, ranged = point
    head = f'name="{muscle}-P{index + 1}"><socket_parent_frame>/bodyset/{segment}</socket_parent_frame>'
    location = f"<location>{x!r} {y!r} {z!r}</location>"
    if ranged is None:
        return ET.fromstring(f"<PathPoint {head}{location}</PathPoint>")
    coordinate, low, high = ranged
    return ET.fromstring(f"<ConditionalPathPoint {head}{location}<range>{low!r} {high!r}</range>"
                         f"<socket_coordinate>{COORDINATES[coordinate]}</socket_coordinate></ConditionalPathPoint>")


def _muscle(template, name, given):
    """Seth's `template` muscle element as Holzbaur's `name`: its points, wraps, force, lengths and pennation."""
    muscle = copy.deepcopy(template)
    muscle.set("name", name)
    points = muscle.find("GeometryPath/PathPointSet/objects")
    for old in list(points):
        points.remove(old)
    for index, point in enumerate(given["points"]):
        points.append(_point(name, index, point))
    path_wraps = muscle.find("GeometryPath/PathWrapSet/objects")
    for old in list(path_wraps):
        path_wraps.remove(old)
    for index, wrap in enumerate(given["wraps"]):
        path_wraps.append(ET.fromstring(f'<PathWrap name="pathwrap{index + 1}"><wrap_object>{wrap}</wrap_object>'
                                        "<method>hybrid</method><range>-1 -1</range></PathWrap>"))
    for tag, value in (("max_isometric_force", given["force"]), ("optimal_fiber_length", given["fibre"]),
                       ("tendon_slack_length", given["tendon"]), ("pennation_angle_at_optimal", given["pennation"])):
        muscle.find(tag).text = repr(value)
    return muscle


def _behind_the_elbow(template, holzbaur_trilong):
    """Seth's TRIlong held behind the elbow as Holzbaur's is: from Seth's scapula point through Holzbaur's two lower
    humerus points to Holzbaur's olecranon attachment, round the TRI cylinder. Seth's study held the elbow locked, so its TRIlong ran straight from scapula to
    ulna and turned flexor once the elbow bent (+12.7 mm at 1.0 rad, +31.5 mm at 1.8, measured 2026-12-01)."""
    points = template.find("GeometryPath/PathPointSet/objects")
    ulna, scapula = list(points)
    for old in (ulna, scapula):
        points.remove(old)
    kept = [point for point in holzbaur_trilong["points"] if point[3] in ("humerus", "ulna")][-3:]
    # Holzbaur's order, scapula to ulna, and his olecranon attachment: Seth's sits 4 cm lower on the ulna, and the line
    # to it passed in front of the elbow past 1.4 rad whatever the cylinder (his study held the elbow locked)
    points.append(scapula)
    for index, point in enumerate(kept):
        points.append(_point("TRIlong_elbow", index, point))
    template.find("GeometryPath/PathWrapSet/objects").append(ET.fromstring(
        '<PathWrap name="pathwrap_elbow"><wrap_object>TRI</wrap_object><method>hybrid</method>'
        "<range>-1 -1</range></PathWrap>"))


def added(root, msl_text, jnt_text):
    """Holzbaur's elbow muscles and their wrap surfaces added to an OpenSim model's root, and Seth's TRIlong held
    behind the elbow as Holzbaur's, in place."""
    given = muscles(msl_text)
    trilong = muscles_named(msl_text, ("TRIlong",))["TRIlong"]
    needed = sorted({wrap for muscle in given.values() for wrap in muscle["wraps"]} | {"TRI"})
    for name, (body, element) in wraps(jnt_text, needed).items():
        holder = next(found for found in root.iter("Body") if found.get("name") == body)
        holder.find("WrapObjectSet/objects").append(element)
    forces = root.find(".//ForceSet/objects")
    template = next(found for found in forces if found.get("name") == TEMPLATE)
    for name in ELBOW:
        forces.append(_muscle(template, name, given[name]))
    _behind_the_elbow(template, trilong)


def unlocked(root, names=tuple(COORDINATES)):
    """The named coordinates unlocked in place: Seth's model holds its elbow and forearm locked."""
    for coordinate in root.iter("Coordinate"):
        if coordinate.get("name") in names:
            coordinate.find("locked").text = "false"
