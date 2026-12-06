"""following: level 1's floor row (`under_floor`, owner 2026-12-06) counts the feet only under each frame's floor,
min(0, SOMA's lowest skin point that frame): a frame where SOMA itself goes under 0 (kneel, sit_stand) asks no more
than SOMA does, a frame in the air never asks the feet down to SOMA's skin, a foot above its floor gives 0 however high,
and the row is the depths' root mean square over the frames; a frame whose legs hold a joint at its range end
(`limit_held`: a knee at 120 deg on a squat, the foot far under; the owner's rule, held limits are success) is left
out of the row, and only the legs' own joints hold it, never the knee's couplings' followers. Hand-worked numbers and
a five-hinge model; runs in under a second.

Breaks (each applied once, seen red, reverted), 2026-12-06:
- the floor `np.minimum(0.0, skin)` made `0.0` (the floor at 0 on every frame): the kneeling frame counts, red.
- the floor made `skin` (SOMA's skin itself): the airborne frame asks the feet down to SOMA's lowest point, red.
- the depth's `np.maximum(0.0, ...)` dropped: the feet above their floor lower the row, red.
- `under_floor`'s `[kept]` dropped from the feet and the skin (the held frames counted): the squat's 150 mm, red.
- `limit_held`'s `<= LIMIT_HELD` made `<= np.radians(0.5)` (held by a loose band): the knee 1e-3 rad short, red.
- `limit_held`'s range end read from the follower too (LEG_JOINTS given `knee_angle_translation1`): red.
"""
import mujoco
import numpy as np

from motor import following

# frames: standing with the toe 3 mm through, toe-off 5 mm through, a foot 40 mm up, airborne (SOMA's lowest at
# +20 mm, the feet at +5), kneeling (SOMA's knee 50 mm under 0, the feet 60 mm under: 10 mm past SOMA's own) and
# kneeling with the feet 30 mm under (above SOMA's 50), and a squat held at the knee's range end, the feet 150 mm under
FEET = [-3.0, -5.0, 40.0, 5.0, -60.0, -30.0, -150.0]
SKIN = [0.0, 0.0, 0.0, 20.0, -50.0, -50.0, 0.0]
HELD = [False] * 6 + [True]
# a leg's hip flexion and knee (each limited), the knee's coupled slide (a follower, limited) and an unlimited hinge
MODEL = """<mujoco><compiler angle="radian"/><worldbody>
<body name="femur_r"><joint name="hip_flexion_r" range="-0.5 2"/><geom size="0.1"/>
<body name="tibia_l" pos="0 0 -0.4"><joint name="knee_angle_l" range="0 2.0944"/><geom size="0.05"/>
<body name="patella_l" pos="0 0.05 0"><joint name="knee_angle_translation1_l" type="slide" range="-0.01 0.01"/>
<geom size="0.02"/></body>
<body name="talus_l" pos="0 0 -0.4"><joint name="ankle_angle_l"/><geom size="0.03"/></body></body></body>
</worldbody></mujoco>"""
# qpos (hip flexion, knee, the follower, ankle): free; the knee at its end; the follower alone at its end; the hip
# 1e-6 rad off its lower end; the knee 1e-3 rad short of its end
ANGLES = [[0.3, 1.0, 0.0, 3.0], [0.3, 2.0944, 0.0, 0.0], [0.3, 1.0, 0.01, 0.0], [-0.5 + 1e-6, 1.0, 0.0, 0.0],
          [0.3, 2.0934, 0.0, 0.0]]


def test_the_feet_count_only_under_each_frames_floor():
    depths = [3.0, 5.0, 0.0, 0.0, 10.0, 0.0]
    assert np.isclose(following.under_floor(FEET, SKIN, HELD), np.sqrt(np.mean(np.square(depths))))
    assert following.under_floor([1.0, 400.0], [0.0, 0.0], [False, False]) == 0.0
    assert following.under_floor([-150.0], [0.0], [True]) == 0.0
    held = following.limit_held(mujoco.MjModel.from_xml_string(MODEL), ANGLES)
    assert held.tolist() == [False, True, False, True, False], held
