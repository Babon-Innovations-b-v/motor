"""Lee 2015's wrist, hand and fingers (vendor/lee2015, MIT) put on Seth 2019's radius in place of his rigid hand
(#17), with the muscles that cross them and Holzbaur's two pronators.

Lee's model is Holzbaur 2005's upper limb (the same bodies and frames, every mass 0) with joints for fingers 3 to 5
and the intrinsic finger muscles added. Seth's humerus, ulna and radius are Holzbaur's frames and his hand's weld sits
where Holzbaur's wrist does (0.018, -0.242, 0.025 on the radius), so Lee's bodies, joints, couplings, wrap surfaces
and muscle paths carry over as written. Lee's file is OpenSim 3's: `upgraded` writes it as OpenSim 4.6 reads it. Each
muscle takes Seth's TRIlong's muscle model with Lee's force, lengths and pennation, as `_holzbaur`'s do.

Rings: OpenSim 4.6's torus wrapping jumps on this model (ECRL, EDC3 and EDC4 by 24 to 28 cm at some wrist angles,
EDC3 by 8.5 cm at the neutral wrist), and MuJoCo has no torus. Each torus a muscle threads (an extensor's or flexor's
retinaculum ring, inner radius 1 to 9 mm) is a path point at the ring's centre instead (`threaded`), so the tendon
still passes through it, in OpenSim and in MuJoCo alike.

Masses: Lee's are all 0. Seth's hand's mass is shared over the hand's bones by the volume of each bone's convex hull
(two of the meshes are not closed), its centre and inertia that hull's; the bodies that only carry a moving path
point weigh next to nothing.
"""
import copy
import pathlib
import random
import xml.etree.ElementTree as ET

import numpy as np

HAND = ("ECRL ECRB ECU FCR FCU PL FDS2 FDS3 FDS4 FDS5 FDP2 FDP3 FDP4 FDP5 EDC2 EDC3 EDC4 EDC5 EDM EIP EPL EPB FPL APL "
        "RI2 LU_RB2 UI_UB2 RI3 LU_RB3 UI_UB3 RI4 LU_RB4 UI_UB4 RI5 LU_RB5 UI_UB5").split()  # cross the wrist or hand
# Mirakhorlo et al. 2016, "Anatomical parameters for musculoskeletal modeling of the hand and wrist", Int Biomech
# 3(1):40-49, doi:10.1080/23335432.2016.1191373 (CC BY 4.0), Table 2 as printed: optimal fibre length (mm), pennation
# (degrees; recorded only above 10, 0 below; none printed for Lumbricales I) and PCSA (mm2) of one specimen.
MIRAKHORLO = {"Lumbricales I": (78.4, 0.0, 7.2), "Lumbricales 2FDPIII": (73.7, 0.0, 12.8),
              "Lumbricales III": (68.8, 0.0, 11.0), "Lumbricales V": (61.1, 0.0, 7.7),
              "Dorsal Interosseus 1MC1": (39.6, 15.0, 62.1), "Dorsal Interosseus 1MC2": (19.6, 40.0, 110.9),
              "Dorsal Interosseus 2": (19.9, 15.0, 123.5), "Dorsal Interosseus 3": (16.9, 25.0, 112.2),
              "Dorsal Interosseus IV": (18.2, 20.0, 114.2), "Palmar Interosseus II": (25.6, 0.0, 51.7),
              "Palmar Interosseus III": (20.9, 19.0, 58.9), "Palmar Interosseus V": (17.6, 0.0, 64.6),
              "Abductor Digiti Minimi": (37.7, 0.0, 90.4)}
# Lee's intrinsic elements (Lee et al. 2015: RI the radial interosseous to the proximal phalanx, UI_UB the ulnar one
# through the ulnar band, LU_RB the lumbrical through the radial band), each the muscle on that side of its finger. The
# middle finger's two dorsal interossei by origin: Mirakhorlo's "Dorsal Interosseus 3" rises from MC2/MC3 (the radial
# one), "2" from MC3/MC4. Dorsal interosseous 1's two heads are one element.
INTRINSIC = {"RI2": ("Dorsal Interosseus 1MC1", "Dorsal Interosseus 1MC2"), "UI_UB2": ("Palmar Interosseus II",),
             "LU_RB2": ("Lumbricales I",), "RI3": ("Dorsal Interosseus 3",), "UI_UB3": ("Dorsal Interosseus 2",),
             "LU_RB3": ("Lumbricales 2FDPIII",), "RI4": ("Palmar Interosseus III",),
             "UI_UB4": ("Dorsal Interosseus IV",), "LU_RB4": ("Lumbricales III",),
             "RI5": ("Palmar Interosseus V",), "UI_UB5": ("Abductor Digiti Minimi",), "LU_RB5": ("Lumbricales V",)}
SPECIFIC_TENSION = 0.55  # N/mm2: Mirakhorlo et al. 2018's (doi:10.1080/10255842.2018.1490952), from O'Brien et al.
FOREARM = ("PT", "PQ", "SUP")  # Holzbaur's pronators and supinator: on the humerus, ulna and radius only
SUP_LEAVES = 250.0  # degrees round SUP's cylinder (its frame, from +x) where the supinator leaves the radius (`wound`)
SUP_STEP = 25.0  # degrees between the supinator's points on the radius
SUP_OFF = 0.0085  # m: the supinator's points on the radius from its cylinder's axis, 0.5 mm outside its 8 mm radius
SETH_HAND, SETH_WRIST = "hand", "rc"  # Seth's rigid hand and its weld to the radius
LEFT_OUT = ("bicpt", "bicpt2")  # Holzbaur's biceps' moving points: Seth's biceps are his own
TEMPLATE = "TRIlong"
POINT_MASS = 1e-6  # kg: a body that only carries a moving path point
MUSCLE_TAGS = {"max_isometric_force": ("max_isometric_force",), "optimal_fiber_length": ("optimal_fiber_length",),
               "tendon_slack_length": ("tendon_slack_length",),
               "pennation_angle_at_optimal": ("pennation_angle_at_optimal", "pennation_angle")}


def upgraded(lee_osim, target):
    """Lee's OpenSim 3 model written to `target` as OpenSim 4.6 reads it."""
    import opensim
    opensim.Model(str(lee_osim)).printToXML(str(target))


def _base(joint, socket):
    """The body a joint's parent or child frame sits on (its offset frame's parent, or the body itself)."""
    name = joint.findtext(socket)
    for frame in joint.iter("PhysicalOffsetFrame"):
        if frame.get("name") == name:
            return frame.findtext("socket_parent").split("/")[-1]
    return name.split("/")[-1]


def _joints(root):
    """Every joint of a model: {child body: (parent body, joint element)}."""
    return {_base(joint, "socket_child_frame"): (_base(joint, "socket_parent_frame"), joint)
            for joint in root.find(".//JointSet/objects")}


def hand_bodies(lee_root):
    """The names of Lee's bodies below the radius, Holzbaur's biceps points left out."""
    joints = _joints(lee_root)
    found = []
    for body in joints:
        at = body
        while at in joints and at != "radius":
            at = joints[at][0]
        if at == "radius" and body not in (*LEFT_OUT, "radius"):
            found.append(body)
    return found


def coordinates(lee_root, bodies):
    """The hand's free coordinates (none a coupling drives): {name: (low, high)} of the joints whose child is one of
    `bodies`."""
    joints = _joints(lee_root)
    driven = {constraint.findtext("dependent_coordinate_name", "").strip()
              for constraint in lee_root.find(".//ConstraintSet/objects")}
    return {coordinate.get("name"): tuple(float(value) for value in coordinate.findtext("range").split())
            for body in bodies for coordinate in joints[body][1].iter("Coordinate")
            if coordinate.get("name") not in driven}


def _without_seth_hand(root):
    """Seth's rigid hand and its weld deleted."""
    bodies = root.find(".//BodySet/objects")
    bodies.remove(next(body for body in bodies if body.get("name") == SETH_HAND))
    joints = root.find(".//JointSet/objects")
    joints.remove(next(joint for joint in joints if joint.get("name") == SETH_WRIST))


def _wraps_used(muscles):
    """The names of the wrap surfaces the muscle elements' paths use."""
    return {wrap.findtext("wrap_object") for muscle in muscles for wrap in muscle.iter("PathWrap")}


def _path_bodies(muscles):
    """The names of the bodies the muscle elements' path points sit on."""
    return {frame.text.strip().split("/")[-1] for muscle in muscles for frame in muscle.iter("socket_parent_frame")}


def _wrap_owner(root):
    """{wrap surface name: (body name, element)} of a model."""
    return {wrap.get("name"): (body.get("name"), wrap) for body in root.iter("Body")
            for objects in body.iter("WrapObjectSet") for wrap in objects.find("objects")}


def _descendants(root, body):
    """`body` and every body below it in a model's joints."""
    joints = _joints(root)
    found, grown = {body}, True
    while grown:
        more = {child for child, (parent, _) in joints.items() if parent in found}
        grown, found = bool(more - found), found | more
    return found


def threaded(root, muscle):
    """A muscle element's torus wraps (on `root`'s bodies) each made a path point at the ring's centre, placed before
    the first point on the ring's body or any body below it."""
    tori = {wrap.get("name"): (body, wrap) for body, wrap in
            ((body.get("name"), wrap) for body in root.iter("Body") for objects in body.iter("WrapObjectSet")
             for wrap in objects.find("objects")) if wrap.tag == "WrapTorus"}
    wraps = muscle.find("GeometryPath/PathWrapSet/objects")
    points = muscle.find("GeometryPath/PathPointSet/objects")
    if wraps is None:
        return muscle
    for path_wrap in [wrap for wrap in wraps if wrap.findtext("wrap_object").strip() in tori]:
        name = path_wrap.findtext("wrap_object").strip()
        body, torus = tori[name]
        below = _descendants(root, body)
        place = next(index for index, point in enumerate(points)
                     if point.findtext("socket_parent_frame").strip().split("/")[-1] in below)
        points.insert(place, ET.fromstring(
            f'<PathPoint name="{muscle.get("name")}-{name}-ring"><socket_parent_frame>/bodyset/{body}'
            f'</socket_parent_frame><location>{torus.findtext("translation").strip()}</location></PathPoint>'))
        wraps.remove(path_wrap)
    return muscle


def _muscle(template, lee_muscle):
    """Seth's `template` muscle element as Lee's muscle: its path, force, lengths and pennation."""
    muscle = copy.deepcopy(template)
    muscle.set("name", lee_muscle.get("name"))
    muscle.remove(muscle.find("GeometryPath"))
    muscle.append(copy.deepcopy(lee_muscle.find("GeometryPath")))
    for tag, sources in MUSCLE_TAGS.items():
        muscle.find(tag).text = next(lee_muscle.findtext(source) for source in sources
                                     if lee_muscle.find(source) is not None).strip()
    return muscle


def _hull(mesh_path):
    """A bone mesh's convex hull (trimesh), in its body's frame."""
    import pyvista
    import trimesh
    surface = pyvista.read(str(mesh_path)).triangulate().clean()
    return trimesh.Trimesh(surface.points, surface.faces.reshape(-1, 4)[:, 1:]).convex_hull


def _mesh_files(body):
    """The mesh files a body element draws."""
    return [mesh.findtext("mesh_file").strip() for mesh in body.iter("Mesh")]


def weighed(bodies, geometry, total):
    """Each body element given its share of `total` kg by its bones' convex hull volume, with that hull's centre and
    inertia about it; a body with no bone POINT_MASS."""
    hulls = {body.get("name"): [_hull(geometry / name) for name in _mesh_files(body)] for body in bodies}
    volume = sum(hull.volume for found in hulls.values() for hull in found)
    for body in bodies:
        found = hulls[body.get("name")]
        if not found:
            mass, centre, inertia = POINT_MASS, np.zeros(3), np.full(3, POINT_MASS * 1e-4)
            products = np.zeros(3)
        else:
            import trimesh
            joined = trimesh.util.concatenate(found).convex_hull
            mass = total * sum(hull.volume for hull in found) / volume
            joined.density = mass / joined.volume
            centre, tensor = joined.center_mass, joined.moment_inertia
            inertia, products = np.diag(tensor), np.array([tensor[0, 1], tensor[0, 2], tensor[1, 2]])
        body.find("mass").text = repr(float(mass))
        body.find("mass_center").text = " ".join(repr(float(value)) for value in centre)
        body.find("inertia").text = " ".join(repr(float(value)) for value in (*inertia, *products))


def grafted(root, lee_root, geometry):
    """Seth's model `root` with his rigid hand replaced in place by Lee's hand (`lee_root`, upgraded), its joints,
    couplings, wrap surfaces and muscles (HAND), and FOREARM's muscles; masses from Seth's hand (`weighed`, the bone
    meshes in `geometry`)."""
    total = float(next(body for body in root.iter("Body") if body.get("name") == SETH_HAND).findtext("mass"))
    _without_seth_hand(root)
    lee_muscles = {muscle.get("name"): muscle for muscle in lee_root.find(".//ForceSet/objects")}
    chosen = [lee_muscles[name] for name in (*HAND, *FOREARM)]
    seth_names = {body.get("name") for body in root.iter("Body")}
    names = hand_bodies(lee_root)
    names += sorted(_path_bodies(chosen) - seth_names - set(names))  # moving points off the forearm (PT's)
    lee_bodies = {body.get("name"): body for body in lee_root.find(".//BodySet/objects")}
    added_bodies = [copy.deepcopy(lee_bodies[name]) for name in names]
    root.find(".//BodySet/objects").extend(added_bodies)
    weighed(added_bodies, geometry, total)
    joints = _joints(lee_root)
    root.find(".//JointSet/objects").extend(copy.deepcopy(joints[name][1]) for name in names)
    hand_coordinates = {coordinate.get("name") for name in names for coordinate in joints[name][1].iter("Coordinate")}
    root.find(".//ConstraintSet/objects").extend(
        copy.deepcopy(constraint) for constraint in lee_root.find(".//ConstraintSet/objects")
        if constraint.findtext("dependent_coordinate_name", "").strip() in hand_coordinates)
    lee_wraps, seth_wraps = _wrap_owner(lee_root), _wrap_owner(root)
    seth_bodies = {body.get("name"): body for body in root.iter("Body")}
    for wrap in sorted(_wraps_used([threaded(lee_root, copy.deepcopy(muscle)) for muscle in chosen])
                       - set(seth_wraps)):
        body, element = lee_wraps[wrap]
        if body not in names:  # a hand body brought its own
            seth_bodies[body].find("WrapObjectSet/objects").append(copy.deepcopy(element))
    forces = root.find(".//ForceSet/objects")
    template = next(force for force in forces if force.get("name") == TEMPLATE)
    forces.extend(threaded(lee_root, _muscle(template, muscle)) for muscle in chosen)


def posed(poses, ranges, seed=0):
    """Each pose with every coordinate of `ranges` ({name: (low, high)}) drawn at random within its range: the hand
    moves through all it can while MyoConverter judges its wrap surfaces."""
    rng = random.Random(seed)
    return [{**pose, **{name: rng.uniform(low, high) for name, (low, high) in ranges.items()}} for pose in poses]


GEOMETRY = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "lee2015" / "Model" / "Geometry"
SOURCE = GEOMETRY.parent / "2nd_Hand_Model_An_attachments.osim"


def absolute(root):
    """Every frame path of a model written from its root (`/bodyset/radius`), as Seth's file and MyoConverter have
    them; OpenSim 4.6 writes an upgraded file's relative (`../../../bodyset/radius`)."""
    for element in root.iter():
        text = (element.text or "").strip()
        if text.startswith("../") and "bodyset/" in text:
            element.text = "/bodyset/" + text.split("bodyset/", 1)[1]
    return root


def identities(root):
    """Every joint axis that names a coordinate but no function given the identity (OpenSim's meaning of none, which
    MyoConverter needs written: Holzbaur's capitate joint has two)."""
    for axis in root.iter("TransformAxis"):
        if (axis.findtext("coordinates") or "").strip() and not any(child.get("name") == "function" for child in axis):
            ET.SubElement(ET.SubElement(axis, "LinearFunction", name="function"), "coefficients").text = "1 0"
    return root


def architecture(labels):
    """One element's (optimal fibre length m, pennation rad, PCSA mm2) from Mirakhorlo's rows: PCSAs summed, fibre
    length and pennation weighted by PCSA."""
    rows = np.array([MIRAKHORLO[label] for label in labels])
    weights = rows[:, 2] / rows[:, 2].sum()
    return float(weights @ rows[:, 0]) / 1000, float(np.radians(weights @ rows[:, 1])), float(rows[:, 2].sum())


def rest_lengths(root, names, work):
    """The named muscles' path lengths (m) in Lee's default pose, by OpenSim."""
    import opensim
    path = work / "lee2015_paths.osim"
    ET.ElementTree(root).write(path)
    model = opensim.Model(str(path))
    state = model.initSystem()
    model.realizePosition(state)
    return {name: model.getMuscles().get(name).getLength(state) for name in names}


def measured(root, work):
    """Lee's intrinsic muscles given Mirakhorlo's architecture in place (his file gives each FDS2's numbers, 61.24 N
    and a 275 mm tendon on 32 to 118 mm paths, so none ever pulled): force PCSA times SPECIFIC_TENSION, and a tendon
    slack length that puts the fibre at its optimal length in Lee's default pose."""
    lengths = rest_lengths(root, INTRINSIC, work)
    muscles = {muscle.get("name"): muscle for muscle in root.find(".//ForceSet/objects")}
    for name, labels in INTRINSIC.items():
        fibre, pennation, area = architecture(labels)
        values = {"max_isometric_force": area * SPECIFIC_TENSION, "optimal_fiber_length": fibre,
                  "tendon_slack_length": lengths[name] - fibre * np.cos(pennation),
                  "pennation_angle_at_optimal": pennation}
        for tag, value in values.items():
            for source in MUSCLE_TAGS[tag]:
                if muscles[name].find(source) is not None:
                    muscles[name].find(source).text = repr(float(value))
    return root


def _in_cylinder(root, work):
    """SUP's insertion (SUP-P2, on the radius) and origin (SUP-P3, on the ulna) in its cylinder's frame, in Lee's
    default pose, by OpenSim."""
    import opensim
    from scipy.spatial.transform import Rotation
    path = work / "lee2015_supinator.osim"
    ET.ElementTree(root).write(path)
    model = opensim.Model(str(path))
    state = model.initSystem()
    radius = model.getBodySet().get("radius")
    points = model.getMuscles().get("SUP").getGeometryPath().getPathPointSet()
    found = []
    for name in ("SUP-P2", "SUP-P3"):
        point = opensim.PathPoint.safeDownCast(points.get(name))
        where = point.getParentFrame().findStationLocationInAnotherFrame(state, point.get_location(), radius)
        found.append(np.array([where.get(index) for index in range(3)]))
    wrap = next(element for element in root.iter("WrapCylinder") if element.get("name") == "SUP")
    rotation = Rotation.from_euler("XYZ", np.array(wrap.findtext("xyz_body_rotation").split(), float)).as_matrix()
    centre = np.array(wrap.findtext("translation").split(), float)
    return [rotation.T @ (point - centre) for point in found], rotation, centre


def wound(root, work):
    """Holzbaur's supinator (SUP) wound round the radius: points on the bone every SUP_STEP degrees round its cylinder
    from its insertion to SUP_LEAVES, their height along the axis spread evenly towards its origin's, and the cylinder
    only from the last of them to its origin on the ulna, on any side (that wrap stays under half a turn; held to -y,
    OpenSim jumps 29 mm at pro_sup -0.28). His path wraps some 250 degrees round the one cylinder, which OpenSim 4.6
    holds only up to the neutral forearm (64 mm, then 105 mm at once, #19); the part on the radius keeps its length in
    every pose, so points carry it."""
    (insertion, origin), rotation, centre = _in_cylinder(root, work)
    first = np.degrees(np.arctan2(insertion[1], insertion[0]))
    last = np.degrees(np.arctan2(origin[1], origin[0])) % 360
    turns = np.linspace(first, SUP_LEAVES, int(np.ceil((SUP_LEAVES - first) / SUP_STEP)) + 1)[1:]
    heights = insertion[2] + (turns - first) / (last - first) * (origin[2] - insertion[2])
    supinator = next(muscle for muscle in root.find(".//ForceSet/objects") if muscle.get("name") == "SUP")
    points = supinator.find("GeometryPath/PathPointSet/objects")
    for slot, (turn, height) in enumerate(zip(np.radians(turns), heights)):
        point = copy.deepcopy(points[1])
        point.set("name", f"SUP-R{slot + 1}")
        on_cylinder = np.array([SUP_OFF * np.cos(turn), SUP_OFF * np.sin(turn), height])
        point.find("location").text = " ".join(repr(float(value)) for value in centre + rotation @ on_cylinder)
        points.insert(2 + slot, point)
    next(element for element in root.iter("WrapCylinder") if element.get("name") == "SUP").find("quadrant").text = "all"
    wrap = supinator.find("GeometryPath/PathWrapSet/objects")[0]
    span = wrap.find("range") if wrap.find("range") is not None else ET.SubElement(wrap, "range")
    span.text = f"{2 + len(turns)} {3 + len(turns)}"
    return root


def lee_root(work):
    """Lee's model, upgraded into `work`, parsed, its frame paths absolute, its joint axes' functions written, its
    intrinsic muscles measured (`measured`) and its supinator wound round the radius (`wound`)."""
    target = work / "lee2015_v4.osim"
    upgraded(SOURCE, target)
    return wound(measured(identities(absolute(ET.parse(target).getroot())), work), work)
