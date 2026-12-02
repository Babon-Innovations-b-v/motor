"""Convert Seth 2019's shoulder (vendor/seth2019/Model, as released) to MuJoCo: vendor/seth2019/mujoco.

Its ScapulothoracicJoint is written as plain joints first (`_chain`), Holzbaur 2005's elbow muscles added
(`_holzbaur`), its rigid hand replaced by Lee 2015's wrist, hand and fingers (`_hand`), MyoConverter (MyoHub,
Apache-2.0; vendored in vendor/myoconverter at its commit cadf380, MOTOR's fixes listed in NOTICE) converts that model
and fits its muscle paths and forces against OpenSim, and its last file gets the AC joint back (`_placed.finished`).

MyoConverter runs in its own Python, not MOTOR's: OpenSim 4.6 and MuJoCo 4.0.1, MOTOR's own, so it fits under the rules MOTOR
runs (#15; MuJoCo 4's side sites). From the repository's root:
    uv run --no-project --python 3.11 --with opensim==4.6 --with mujoco==4.0.1 --with lxml --with loguru \
        --with scipy --with scikit-learn --with matplotlib --with trimesh --with pyvista --with networkx \
        --with fpdf2 --with seaborn python tools/seth_arm <ThoracoscapularShoulderPaperMaterials.zip> <work folder>
The zip is the paper's, from simtk.org/projects/thoracoscapular (a SimTK login), fetched by the caller from the
bucket; the tool reads only its trials' joint ranges (`_trials`).
The work folder is emptied first (MyoConverter starts from any later file it finds there) and holds MyoConverter's
plots and logs afterwards; delete it when done.
"""
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _chain  # noqa: E402
import _hand  # noqa: E402
import _placed  # noqa: E402
import _trials  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

CONVERTER = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "myoconverter"
VENDOR = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "seth2019"
SOURCE = VENDOR / "Model" / "ThoracoscapularShoulderModel.osim"
NAME = "seth2019_shoulder"
TRIAL_POSES = 400  # trial poses in which MyoConverter judges which wrap surfaces each muscle keeps


def _converter():
    """MyoConverter's pipeline from its vendored copy (vendor/myoconverter, with MOTOR's fixes: NOTICE)."""
    sys.path.insert(0, str(CONVERTER))
    from myoconverter.O2MPipeline import O2MPipeline
    return O2MPipeline


def _geometry(work):
    """One folder in `work` with Seth's and Lee's bone meshes, the one MyoConverter reads."""
    folder = work / "osim_geometry"
    shutil.copytree(SOURCE.parent / "Geometry", folder)
    shutil.copytree(_hand.GEOMETRY, folder, dirs_exist_ok=True)
    return folder


def _run(pipeline, chain_path, work, steps, poses):
    """MyoConverter's steps on the chain model, judging wrap surfaces in `poses`, its validation reports off (the
    tool's test is the check)."""
    pipeline(str(chain_path), str(_geometry(work)), str(work), convert_steps=steps, muscle_list=None,
             osim_data_overwrite=True, conversion=True, validation=False, speedy=False, generate_pdf=False,
             add_ground_geom=False, treat_as_normal_path_point=False, wrap_poses=poses)


def main(paper_zip, work):
    """Convert Seth's shoulder into vendor/seth2019/mujoco, fitting over the ranges of the trials in `paper_zip`,
    using the folder `work`."""
    pipeline = _converter()
    own = _trials.free(ET.parse(SOURCE).getroot())
    ranges = _trials.fitted(own, _trials.seen(paper_zip))
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    chain_path = work / f"{NAME}.osim"
    lee = _hand.lee_root(work)
    _chain.chained(SOURCE, chain_path, ranges, lee)
    hand = _hand.coordinates(lee, _hand.hand_bodies(lee))
    _run(pipeline, chain_path, work, [1, 2, 3], _hand.posed(_trials.poses(paper_zip, TRIAL_POSES), hand))
    converted = work / f"{NAME}_cvt3.xml"
    _placed.finished(SOURCE, converted, {name: own[name] for name in ranges})
    target = VENDOR / "mujoco"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(work / "Geometry", target / "Geometry")
    shutil.copy(converted, target / f"{NAME}.xml")
    print(f"written {target / NAME}.xml")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
