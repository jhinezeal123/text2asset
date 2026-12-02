from t2a_lib import *
# @part bottle
lathe([(0, 0), (0.55, 0), (0.75, 0.3), (0.8, 0.7), (0.6, 1.15), (0.22, 1.4), (0.22, 1.85), (0, 1.85)],
      at=(0, 0), color="#8fd8ff", mat="glass", sides=20)
# @part rim
torus(0.24, 0.1, at=(0, 0, 1.8), color="#8fd8ff", mat="glass")
# @part cork
cylinder((0.36, 0.36, 0.35), at=(0, 0, 1.98), top=1.15, color="light wood", sides=12)
# @part label
extrude(rect(0.7, 0.45, r=0.08), 0.04, at=(0, -0.78, 0.7), axis="y", color="tan")
# @part heart
extrude(star(5, 0.18, 0.08), 0.03, at=(0, -0.81, 0.7), axis="y", color="hot pink")
