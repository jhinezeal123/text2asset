from t2a_lib import *
# @part tower
cylinder((1.6, 1.6, 3.2), at=(0, 0), top=0.6, color="white", sides=12)
# @part cap
cone((1.3, 1.3, 0.8), at=(0, 0, 3.6), color="red", sides=12)
# @part hub
cylinder((0.4, 0.5, 0.4), at=(0, -0.7, 2.8), axis="y", color="dark grey")
# @part blades
blade = box((0.35, 0.08, 1.6), at=(0, -0.97, 2.8 + 0.95), color="light wood")
ring(blade, 4, axis="y", center=(0, -0.97, 2.8))
# @part door
box((0.45, 0.1, 0.8), at=(0, -0.78, 0.4), color="brown")
