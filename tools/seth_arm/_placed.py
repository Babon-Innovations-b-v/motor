"""MyoConverter's last MuJoCo file of the chain model finished as MuJoCo 3's: Seth's AC joint added, MuJoCo 2's
collision option dropped."""
import xml.etree.ElementTree as ET


def _numbers(values):
    """Numbers as MuJoCo's attribute text, unrounded."""
    return " ".join(repr(float(value)) for value in values)


def _add_ac(source, mujoco_root):
    """The AC joint, Seth's PointConstraint: a connect holding a site on the clavicle and one on the scapula, each at
    the constraint's own location on its body (MuJoCo 3's site form; its anchor form takes the scapula's point from
    the compile pose instead)."""
    point = source.find(".//ConstraintSet/objects/PointConstraint[@name='AC']")
    for name, body, location in (("AC_clavicle", "clavicle", "location_body_1"),
                                 ("AC_scapula", "scapula", "location_body_2")):
        ET.SubElement(mujoco_root.find(f".//body[@name='{body}']"), "site", name=name,
                      pos=_numbers(point.findtext(location).split()))
    ET.SubElement(mujoco_root.find("equality"), "connect", name="AC", site1="AC_clavicle", site2="AC_scapula")


def _ranges_back(ranges, mujoco_root):
    """Each joint named in `ranges` given back that (low, high) range, Seth's own."""
    for name, (low, high) in ranges.items():
        joint = mujoco_root.find(f".//joint[@name='{name}']")
        if joint is not None:
            joint.set("range", _numbers((low, high)))


def finished(source_path, mujoco_path, ranges):
    """Add Seth's (`source_path`) AC joint to MyoConverter's last file at `mujoco_path`, give the joints in `ranges`
    Seth's own ranges back (the conversion fitted over narrower ones) and drop MuJoCo 2's option: the file is then
    MuJoCo 3's (the AC joint's site form is MuJoCo 3's)."""
    source = ET.parse(source_path).getroot()
    tree = ET.parse(mujoco_path, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    _add_ac(source, tree.getroot())
    _ranges_back(ranges, tree.getroot())
    option = tree.getroot().find("option")
    if option is not None:
        option.attrib.pop("collision", None)
    tree.write(mujoco_path, encoding="unicode")
