"""following: level 1's floor row (`under_floor`, owner 2026-12-06) counts the feet only under each frame's floor,
min(0, SOMA's lowest skin point that frame): a frame where SOMA itself goes under 0 (kneel, sit_stand) asks no more
than SOMA does, a frame in the air never asks the feet down to SOMA's skin, a foot above its floor gives 0 however high,
and the row is the depths' root mean square over the frames. Hand-worked numbers; runs in under a second.

Breaks (each applied once, seen red, reverted), 2026-12-06:
- the floor `np.minimum(0.0, skin)` made `0.0` (the floor at 0 on every frame): the kneeling frame counts, red.
- the floor made `skin` (SOMA's skin itself): the airborne frame asks the feet down to SOMA's lowest point, red.
- the depth's `np.maximum(0.0, ...)` dropped: the feet above their floor lower the row, red.
"""
import numpy as np

from motor import following

# frames: standing with the toe 3 mm through, toe-off 5 mm through, a foot 40 mm up, airborne (SOMA's lowest at
# +20 mm, the feet at +5), kneeling (SOMA's knee 50 mm under 0, the feet 60 mm under: 10 mm past SOMA's own) and
# kneeling with the feet 30 mm under (above SOMA's 50)
FEET = [-3.0, -5.0, 40.0, 5.0, -60.0, -30.0]
SKIN = [0.0, 0.0, 0.0, 20.0, -50.0, -50.0]


def test_the_feet_count_only_under_each_frames_floor():
    depths = [3.0, 5.0, 0.0, 0.0, 10.0, 0.0]
    assert np.isclose(following.under_floor(FEET, SKIN), np.sqrt(np.mean(np.square(depths))))
    assert following.under_floor([1.0, 400.0], [0.0, 0.0]) == 0.0
