from t2a_lib import *
# @part walls
walls = box((3.0, 2.4, 1.8), at=(0, 0), color="sand")
cut(walls, box((0.6, 0.5, 1.1), at=(0, -1.2, 0.55)))
for x in (-0.95, 0.95):
    cut(walls, box((0.5, 0.5, 0.5), at=(x, -1.2, 1.1)))
# @part roof
extrude([(-1.5, 0), (1.5, 0), (0, 1.2)], 3.4, at=(0, 0, 1.8 + 0.6), axis="x", color="dark red", bevel=0.04)
# @part chimney
box((0.4, 0.4, 0.9), at=(0.8, 0.5, 2.7), color="stone")
# @part door
box((0.5, 0.06, 1.0), at=(0, -0.98, 0.5), color="dark brown")
# @part windows
for x in (-0.95, 0.95):
    box((0.4, 0.06, 0.4), at=(x, -0.98, 1.1), color="light blue", mat="glass")
