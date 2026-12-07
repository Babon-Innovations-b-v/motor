"""Runs inside Blender (5.0, Cycles): a demo clip's frames from prepare.py's arrays of every frame of one trial, in the
teaser's look (figures/teaser/render.py: its materials, lights, camera and activation colours). One camera framed on
the skin over the whole clip, so the body moves through a fixed view; per frame the same three passes as the teaser,
`skin`, `inside` and `shadow`, PNG each, transparent behind. A frame already on disk is skipped, so a stopped run
resumes.

    blender -b --python render_clip.py -- <clip.npz> <out folder> <width> <height> <samples> [<part> <parts>]
        [--camera <camera.json>]

<part> of <parts> renders every <parts>-th frame from <part>, so several Blenders share one clip. --camera takes a
fixed camera instead of the framing on the skin (another film's camera, so its layers line up):
{"location": [x, y, z], "rotation_euler": [rx, ry, rz], "lens_mm", "sensor_mm", "resolution": [w, h]} in the person's
frame (Y up, the job's targets' frame), the rotation Blender's XYZ order in that frame, the camera looking down its own
-Z with +Y up (Blender's camera), the sensor its width; <width> <height> must equal its resolution.

FARM_CYCLES_GPU=1 renders on the card (OptiX, else CUDA)."""
import json
import pathlib
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "teaser"))
import render as teaser  # noqa: E402

FILL = 0.92  # of the frame's height or width, whichever binds first, that the skin over the whole clip spans
SHADES = 101  # activation steps 0, 0.01, ..., 1: one shared material each, below any visible colour difference


def shade_materials():
    """One muscle material per activation step, coloured by the teaser's RAMP."""
    return [teaser.material(f"muscle{step}", teaser.ramp(step / (SHADES - 1)), 0.4) for step in range(SHADES)]


def muscles_of(points, counts, activations, shades):
    """One curve, a spline a muscle, its material the shade of its activation (teaser.muscle_object's tubes)."""
    curve = bpy.data.curves.new("muscles", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = teaser.MUSCLE_RADIUS
    curve.bevel_resolution = 4
    curve.use_fill_caps = True
    for made in shades:
        curve.materials.append(made)
    start = 0
    for index, count in enumerate(counts):
        mine = points[start:start + count]
        start += count
        if count < 2:
            continue
        spline = curve.splines.new("POLY")
        spline.points.add(count - 1)
        placed = np.concatenate([teaser.blender_frame(mine), np.ones((count, 1))], axis=1)
        spline.points.foreach_set("co", placed.astype(np.float32).ravel())
        spline.material_index = int(round(float(np.clip(activations[index], 0, 1)) * (SHADES - 1)))
    thing = bpy.data.objects.new("muscles", curve)
    bpy.context.scene.collection.objects.link(thing)
    return thing


def spread(scene, points):
    """How far the points reach from the frame's centre, as a share of its half-width or half-height (the larger)."""
    seen = np.array([tuple(world_to_camera_view(scene, scene.camera, Vector(point)))[:2] for point in points])
    return float(np.abs(seen - 0.5).max() * 2)


def close_in(scene, skins, centre):
    """Move the camera along its line of sight until the skin over every frame spans FILL of the frame (the teaser
    frames one still; a clip's fixed view holds the whole motion)."""
    points = teaser.blender_frame(skins[::max(len(skins) // 30, 1), ::7].reshape(-1, 3))
    camera = scene.camera
    for _ in range(4):
        bpy.context.view_layer.update()
        reach = spread(scene, points)
        camera.location = Vector(centre) + (camera.location - Vector(centre)) * (reach / FILL)


Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # teaser.blender_frame as a matrix


def euler_matrix(angles):
    """Blender's XYZ Euler turn (about x first, then y, then z, all fixed axes) as a 3 x 3 matrix."""
    (cos_x, cos_y, cos_z), (sin_x, sin_y, sin_z) = np.cos(angles), np.sin(angles)
    about_x = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]])
    about_y = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]])
    about_z = np.array([[cos_z, -sin_z, 0], [sin_z, cos_z, 0], [0, 0, 1]])
    return about_z @ about_y @ about_x


def camera_placed(given):
    """A camera file's pose (the person's frame, Y up) in Blender's frame (Z up): a 4 x 4 world matrix."""
    placed = np.eye(4)
    placed[:3, :3] = Y_UP_TO_Z_UP @ euler_matrix(np.asarray(given["rotation_euler"], dtype=float))
    placed[:3, 3] = Y_UP_TO_Z_UP @ np.asarray(given["location"], dtype=float)
    return placed


def camera_given(scene, path, width, height, skins):
    """The scene's camera set from a camera file (`camera_placed`, its lens and sensor width) and never moved; the
    level look toward it from the skin's centre and that centre, as `teaser.camera_on` gives them, for the lights."""
    given = json.loads(pathlib.Path(path).read_text())
    if list(given["resolution"]) != [width, height]:
        raise ValueError(f"camera {path}: resolution {given['resolution']} is not the render's {[width, height]}")
    lens = bpy.data.cameras.new("camera")
    lens.lens = float(given["lens_mm"])
    lens.sensor_fit = "HORIZONTAL"
    lens.sensor_width = float(given["sensor_mm"])
    camera = bpy.data.objects.new("camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.matrix_world = Matrix(camera_placed(given).tolist())
    points = teaser.blender_frame(skins.reshape(-1, 3))
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    toward = Vector(camera_placed(given)[:3, 3] - centre)
    toward.z = 0.0
    if toward.length < 1e-9:
        raise ValueError(f"camera {path} stands straight above or below the body: no side to light it from")
    return toward.normalized(), Vector(centre)


def move_mesh(thing, points):
    """Set a mesh object's vertices to one frame's points."""
    thing.data.vertices.foreach_set("co", teaser.blender_frame(points).astype(np.float32).ravel())
    thing.data.update()


def drop(thing):
    """Remove a curve object and its data."""
    data = thing.data
    bpy.data.objects.remove(thing)
    bpy.data.curves.remove(data)


def main(clip, folder, width, height, samples, part, parts, camera=None):
    data = dict(np.load(clip))  # read each array once, not once a frame
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scene = teaser.scene_of(width, height, samples)
    skins = data["skin_points"]
    bones = teaser.mesh_object("bones", data["bone_points"][0], data["bone_faces"],
                               teaser.material("bone", teaser.BONE, 0.5), False)
    solid = teaser.mesh_object("skin", skins[0], data["skin_faces"], teaser.opaque_skin(), True)
    clear = teaser.mesh_object("glass skin", skins[0], data["skin_faces"], teaser.translucent_skin(), True)
    clear.visible_shadow = False
    shades = shade_materials()
    if camera is None:
        look, centre = teaser.camera_on(scene, skins.reshape(-1, 3), data["forward"])
        close_in(scene, skins, centre)
    else:
        look, centre = camera_given(scene, camera, width, height, skins)
    plane = teaser.floor(centre, float(np.min(teaser.blender_frame(skins.reshape(-1, 3))[:, 2])))
    lights = teaser.lights(scene, look, centre)
    passes = (("skin", ("solid",), ("key", "fill", "rim")),
              ("inside", ("bones", "clear", "muscles"), ("key", "fill", "rim")),
              ("shadow", ("plane", "solid"), ("overhead",)))
    for index in range(part, len(skins), parts):
        if all((folder / f"{panel}_{index:04d}.png").exists() for panel, _, _ in passes):
            continue
        move_mesh(bones, data["bone_points"][index])
        move_mesh(solid, skins[index])
        move_mesh(clear, skins[index])
        muscles = muscles_of(data["muscle_points"][index], data["muscle_counts"][index], data["activations"][index],
                             shades)
        things = {"solid": solid, "bones": bones, "clear": clear, "muscles": muscles, "plane": plane}
        for panel, shown, lit in passes:
            for name, thing in things.items():
                thing.hide_render = name not in shown
            for name, light in lights.items():
                light.hide_render = name not in lit
            solid.visible_camera = panel != "shadow"
            scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0 if panel == "shadow" else \
                teaser.AMBIENT
            scene.render.filepath = str(folder / f"{panel}_{index:04d}.png")
            bpy.ops.render.render(write_still=True)
        drop(muscles)
        print(f"clip render: frame {index + 1} of {len(skins)}", flush=True)


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    camera = None
    if "--camera" in arguments:
        at = arguments.index("--camera")
        camera = arguments[at + 1]
        del arguments[at:at + 2]
    main(arguments[0], arguments[1], int(arguments[2]), int(arguments[3]), int(arguments[4]),
         *(int(argument) for argument in (arguments[5:7] or (0, 1))), camera=camera)
