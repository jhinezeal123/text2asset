from t2a_lib import *
# @part body
box((2.0, 3.8, 0.7), at=(0, 0, 0.75), color="bright red", bevel=0.12)
# @part cabin
box((1.7, 1.7, 0.75), on="body", at=(0, 0.45), color="white", bevel=0.12)
# @part windshield
wedge((1.6, 0.6, 0.7), on="body", at=(0, -0.7), color="light blue", mat="glass")
# @part wheels
for y in (-1.2, 1.2):
    cylinder((0.4, 0.85, 0.85), at=(0.95, y, 0.43), axis="x", color="black", mirror=True)
# @part lights
box((0.35, 0.08, 0.18), at=(0.6, -1.92, 0.85), color="bright yellow", mat="neon", mirror=True)
