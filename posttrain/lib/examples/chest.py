from t2a_lib import *
# @part base
box((2.4, 1.5, 1.0), at=(0, 0), color="wood", bevel=0.05)
# @part lid
lid = cylinder((2.4, 1.5, 1.5), at=(0, 0, 1.0), axis="x", color="light wood", sides=20)
cut(lid, box((2.6, 1.7, 0.8), at=(0, 0, 0.6)))
# @part bands
for x in (-0.8, 0.8):
    box((0.18, 1.56, 1.04), at=(x, 0, 0.5), color="gold", mat="metal")
# @part rivets
array(sphere(0.1, at=(-0.9, -0.76, 0.85), color="gold", mat="metal", segments=8), 4, (0.6, 0, 0))
# @part lock
top = get("base").top
box((0.36, 0.12, 0.42), at=(0, -0.78, top - 0.08), color="gold", mat="metal", bevel=0.03)
