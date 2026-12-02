"""Seth 2019's ScapulothoracicJoint written as plain OpenSim joints that move the scapula the same way (an XML edit).

OpenSim builds the joint on Simbody's ellipsoid mobilizer: its frame M turns by body-fixed X, Y, Z (abduction,
elevation, upward rotation) and its origin sits at diag(radii) times M's z axis on the thorax ellipsoid; a pin about
M Rz(-pi/2)'s y axis (winging) follows. With the ellipsoid's two short radii equal (82.9975 and 83.001 mm in Seth
2019, taken as their mean here: 1.75 um each way) the origin is Rx(abduction) ((a - c) sin(elevation), 0, 0) plus
Rx(abduction) Ry(elevation) (0, 0, c), so the joint is the chain
    thorax -[st_abduction: x slide st_slide, x turn abduction]- st_abd
           -[st_elevation: y turn elevation, z turn upward rotation]- st_elev
           -[st_winging: y turn of Rz(-pi/2) at (0, 0, c)]- scapula,
with st_slide held to (a - c) sin(elevation) by a coupling: a cubic, as MuJoCo's couplings stop at the fourth power.
"""
import math
import pathlib
import xml.etree.ElementTree as ET

import _hand
import _holzbaur

# sin(q) as c1 q + c3 q^3, least squares over +-45 degrees: within 0.036 mm of (a - c) sin(q) there for Seth's ellipsoid.
SINE_CUBIC = (0.9992575521898673, -0.16102898755816497)
EQUAL_RADII = 1e-5  # metres: the chain needs the ellipsoid's two short radii equal to this
CONSTANT = '<Constant name="function"><value>0</value></Constant>'
LINEAR = '<LinearFunction name="function"><coefficients> 1 0</coefficients></LinearFunction>'
SLIDE = ('<Coordinate name="st_slide"><default_value>0</default_value><range>-0.2 0.2</range>'
         '<clamped>false</clamped><locked>false</locked></Coordinate>')
HELD = [("1 0 0", None), ("0 1 0", None), ("0 0 1", None)]


def _axis(name, vector, coordinate):
    """One TransformAxis: a turn or slide by `coordinate` about `vector`, or held at zero when `coordinate` is None."""
    function = CONSTANT if coordinate is None else LINEAR
    return (f'<TransformAxis name="{name}"><coordinates>{coordinate or ""}</coordinates>'
            f"<axis>{vector}</axis>{function}</TransformAxis>")


def _offset(body, translation, orientation):
    """A PhysicalOffsetFrame on `body`, named `<body>_offset` as MyoConverter finds a joint's bodies by that name."""
    return (f'<PhysicalOffsetFrame name="{body}_offset"><socket_parent>/bodyset/{body}</socket_parent>'
            f"<translation>{translation}</translation><orientation>{orientation}</orientation></PhysicalOffsetFrame>")


def _custom(name, parent_frame, child_frame, coordinates, turns, slides):
    """A CustomJoint between two offset frames: three turns and three slides, each (axis, coordinate or None)."""
    axes = "".join(_axis(f"rotation{index + 1}", *turn) for index, turn in enumerate(turns))
    axes += "".join(_axis(f"translation{index + 1}", *slide) for index, slide in enumerate(slides))
    parent_name, child_name = ET.fromstring(parent_frame).get("name"), ET.fromstring(child_frame).get("name")
    return ET.fromstring(
        f'<CustomJoint name="{name}"><socket_parent_frame>{parent_name}</socket_parent_frame>'
        f"<socket_child_frame>{child_name}</socket_child_frame><coordinates>{''.join(coordinates)}</coordinates>"
        f"<frames>{parent_frame}{child_frame}</frames><SpatialTransform>{axes}</SpatialTransform></CustomJoint>")


def _radii(joint):
    """The ellipsoid's long radius and its short one, refusing a joint the chain does not equal."""
    radii = [float(value) for value in joint.findtext("thoracic_ellipsoid_radii_x_y_z").split()]
    if abs(radii[0] - radii[2]) > EQUAL_RADII:
        raise ValueError(f"the chain needs the thorax ellipsoid's x and z radii equal: {radii}")
    origin = [float(value) for value in joint.findtext("scapula_winging_axis_origin").split()]
    if float(joint.findtext("scapula_winging_axis_direction")) != 0 or origin != [0.0, 0.0]:
        raise ValueError("the chain needs the winging axis at the joint's origin, direction 0")
    return radii[1], 0.5 * (radii[0] + radii[2])


def _joints(joint, short_axis):
    """The three CustomJoints standing in for the ScapulothoracicJoint `joint`."""
    frames = {frame.get("name"): frame for frame in joint.find("frames")}
    parent = frames[joint.findtext("socket_parent_frame")]
    child = frames[joint.findtext("socket_child_frame")]
    turned = [float(value) for value in parent.findtext("orientation").split()]
    turned[2] += math.pi / 2  # OpenSim turns the ellipsoid's frame Pi/2 about z on the thorax
    coordinates = {made.get("name"): ET.tostring(made, encoding="unicode") for made in joint.find("coordinates")}
    first = _custom("st_abduction", _offset("thorax", parent.findtext("translation"), " ".join(map(repr, turned))),
                    _offset("st_abd", "0 0 0", "0 0 0"), [coordinates["scapula_abduction"], SLIDE],
                    [("1 0 0", "scapula_abduction"), ("0 1 0", None), ("0 0 1", None)],
                    [("1 0 0", "st_slide"), ("0 1 0", None), ("0 0 1", None)])
    second = _custom("st_elevation", _offset("st_abd", "0 0 0", "0 0 0"), _offset("st_elev", "0 0 0", "0 0 0"),
                     [coordinates["scapula_elevation"], coordinates["scapula_upward_rot"]],
                     [("0 1 0", "scapula_elevation"), ("0 0 1", "scapula_upward_rot"), ("1 0 0", None)], HELD)
    third = _custom("st_winging", _offset("st_elev", f"0 0 {short_axis!r}", f"0 0 {-math.pi / 2!r}"),
                    _offset("scapula", child.findtext("translation"), child.findtext("orientation")),
                    [coordinates["scapula_winging"]],
                    [("0 1 0", "scapula_winging"), ("0 0 1", None), ("1 0 0", None)], HELD)
    return first, second, third


def _coupling(gap):
    """st_slide held to gap sin(scapula_elevation) as SINE_CUBIC (OpenSim's PolynomialFunction lists the
    coefficients highest power first)."""
    coefficients = " ".join(repr(value) for value in (gap * SINE_CUBIC[1], 0.0, gap * SINE_CUBIC[0], 0.0))
    return ET.fromstring(
        '<CoordinateCouplerConstraint name="st_slide_coupling"><isEnforced>true</isEnforced>'
        f'<coupled_coordinates_function><PolynomialFunction name="function"><coefficients>{coefficients}'
        "</coefficients></PolynomialFunction></coupled_coordinates_function>"
        "<independent_coordinate_names>scapula_elevation</independent_coordinate_names>"
        "<dependent_coordinate_name>st_slide</dependent_coordinate_name><scale_factor>1</scale_factor>"
        "</CoordinateCouplerConstraint>")


def _narrowed(root, ranges):
    """Each coordinate named in `ranges` given that (low, high) range, in place."""
    for coordinate in root.iter("Coordinate"):
        if coordinate.get("name") in ranges:
            coordinate.find("range").text = " ".join(repr(value) for value in ranges[coordinate.get("name")])


HOLZBAUR = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "holzbaur2005"


def chained(source, target, ranges, lee_root):
    """Write Seth's `source` model to `target` with its ScapulothoracicJoint as the chain, without its AC
    PointConstraint (MyoConverter reads neither; `_placed` puts the AC joint back in MuJoCo), and with the coordinates
    in `ranges` given those ranges (the ones MyoConverter fits over, `_trials`); Holzbaur's elbow muscles added and
    the elbow and forearm unlocked (`_holzbaur`); his rigid hand replaced by Lee 2015's hand (`lee_root`, `_hand`)."""
    tree = ET.parse(source)
    _holzbaur.unlocked(tree.getroot())
    _holzbaur.added(tree.getroot(), (HOLZBAUR / "Stanford VA upper limb model.msl").read_text(),
                    (HOLZBAUR / "Stanford VA upper limb model.jnt").read_text())
    _hand.grafted(tree.getroot(), lee_root, _hand.GEOMETRY)
    _narrowed(tree.getroot(), ranges)
    joint_set = tree.getroot().find(".//JointSet/objects")
    joint = joint_set.find("ScapulothoracicJoint")
    long_axis, short_axis = _radii(joint)
    place = list(joint_set).index(joint)
    for index, made in enumerate(_joints(joint, short_axis)):
        joint_set.insert(place + index + 1, made)
    joint_set.remove(joint)
    bodies = tree.getroot().find(".//BodySet/objects")
    for name in ("st_abd", "st_elev"):
        bodies.append(ET.fromstring(f'<Body name="{name}"><mass>1e-06</mass><mass_center>0 0 0</mass_center>'
                                    "<inertia>1e-09 1e-09 1e-09 0 0 0</inertia></Body>"))
    constraints = tree.getroot().find(".//ConstraintSet/objects")
    point = constraints.find("PointConstraint[@name='AC']")
    constraints.remove(point)
    constraints.append(_coupling(long_axis - short_axis))
    tree.write(target, xml_declaration=True, encoding="UTF-8")
