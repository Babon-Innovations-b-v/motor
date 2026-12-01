"""Convert Seth 2019's shoulder (vendor/seth2019/Model, as released) to MuJoCo: vendor/seth2019/mujoco.

Its ScapulothoracicJoint is written as plain joints first (`_chain`), MyoConverter (MyoHub, Apache-2.0; vendored in
vendor/myoconverter at its commit cadf380, MOTOR's fixes listed in NOTICE) converts that model and fits its muscle
paths and forces against OpenSim, and its last file gets the AC joint back (`_placed.finished`).

MyoConverter runs in its own Python, not MOTOR's: OpenSim 4.6 and MuJoCo 2.3.7 (its own MuJoCo; OpenSim 4.6's numpy 2
works with it). From the repository's root:
    uv run --no-project --python 3.11 --with opensim==4.6 --with mujoco==2.3.7 --with lxml --with loguru \
        --with scipy --with scikit-learn --with matplotlib --with trimesh --with pyvista --with networkx \
        --with fpdf2 --with seaborn python tools/seth_arm <work folder>
The work folder is emptied first (MyoConverter starts from any later file it finds there) and holds MyoConverter's
plots and logs afterwards; delete it when done.
"""
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _chain  # noqa: E402
import _placed  # noqa: E402

CONVERTER = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "myoconverter"
VENDOR = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "seth2019"
SOURCE = VENDOR / "Model" / "ThoracoscapularShoulderModel.osim"
NAME = "seth2019_shoulder"


def _converter():
    """MyoConverter's pipeline from its vendored copy (vendor/myoconverter, with MOTOR's fixes: NOTICE)."""
    sys.path.insert(0, str(CONVERTER))
    from myoconverter.O2MPipeline import O2MPipeline
    return O2MPipeline


def _run(pipeline, chain_path, work, steps):
    """MyoConverter's steps on the chain model, its validation reports off (the tool's test is the check)."""
    pipeline(str(chain_path), str(SOURCE.parent / "Geometry"), str(work), convert_steps=steps, muscle_list=None,
             osim_data_overwrite=True, conversion=True, validation=False, speedy=False, generate_pdf=False,
             add_ground_geom=False, treat_as_normal_path_point=False)


def main(work):
    """Convert Seth's shoulder into vendor/seth2019/mujoco, using the folder `work`."""
    pipeline = _converter()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    chain_path = work / f"{NAME}.osim"
    _chain.chained(SOURCE, chain_path)
    _run(pipeline, chain_path, work, [1, 2, 3])
    converted = work / f"{NAME}_cvt3.xml"
    _placed.finished(SOURCE, converted)
    target = VENDOR / "mujoco"
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(work / "Geometry", target / "Geometry")
    shutil.copy(converted, target / f"{NAME}.xml")
    print(f"written {target / NAME}.xml")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
