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

HAND = ("ECRL ECRB ECU FCR FCU PL FDS2 FDS3 FDS4 FDS5 FDP2 FDP3 FDP4 FDP5 EDC2 EDC3 EDC4 EDC5 EDM EIP EPL EPB FPL APL"
        ).split()  # cross the wrist or hand. Lee's intrinsic muscles (RI, LU_RB, UI_UB 2 to 5) are left out: his file
# gives each FDS's numbers (61.24 N, tendon slack 275 mm) on a path of 32 to 118 mm, so none ever pulls, in OpenSim too
FOREARM = ("PT", "PQ")  # Holzbaur's pronators: on the humerus, ulna and radius only. His supinator (SUP) is left out:
# OpenSim 4.6 takes its path the long way round its cylinder past the neutral forearm (64 mm to 105 mm at once, #19)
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


def lee_root(work):
    """Lee's model, upgraded into `work`, parsed, its frame paths absolute and its joint axes' functions written."""
    target = work / "lee2015_v4.osim"
    upgraded(SOURCE, target)
    return identities(absolute(ET.parse(target).getroot()))
