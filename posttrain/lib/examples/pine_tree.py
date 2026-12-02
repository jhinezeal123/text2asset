from t2a_lib import *
# @part trunk
cylinder((0.45, 0.45, 1.0), at=(0, 0), color="brown", sides=8)
# @part leaves
for i, (w, z) in enumerate([(2.4, 0.8), (1.9, 1.6), (1.3, 2.35)]):
    cone((w, w, 1.3), at=(0, 0, z + 0.65), color="dark green" if i % 2 == 0 else "green", sides=10)
# @part star
extrude(star(5, 0.28, 0.12), 0.08, at=(0, 0, 3.55), axis="y", color="gold", mat="neon")
