from t2a_lib import *
# @part blade
extrude([(-0.14, 0), (0.14, 0), (0.14, 2.2), (0, 2.55), (-0.14, 2.2)], 0.06, at=(0, 0, 1.0 + 2.55 / 2),
        axis="y", color="silver", mat="metal")
# @part guard
box((0.9, 0.16, 0.14), at=(0, 0, 0.95), color="gold", mat="metal", bevel=0.03)
# @part grip
cylinder((0.13, 0.13, 0.7), at=(0, 0, 0.55), color="dark brown", sides=10)
# @part pommel
sphere(0.26, at=(0, 0), color="gold", mat="metal", segments=12)
