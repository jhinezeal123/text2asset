from t2a_lib import *
# @part body
loft([(0, 1.0, 1.0), (0.5, 1.3, 1.3), (2.6, 1.3, 1.3), (3.5, 0.9, 0.9), (4.2, 0, 0)], at=(0, 0, 2.4), color="white", sides=12)
# @part fins
ring(extrude([(0, 0), (0.9, 0), (0, 1.5)], 0.14, at=(1.0, 0, 0.75), axis="y", color="red"), 3)
# @part window
cylinder((0.55, 0.15, 0.55), at=(0, -0.6, 2.9), axis="y", color="light blue", mat="glass")
# @part nozzle
taper(cylinder((0.7, 0.7, 0.4), at=(0, 0, 0.25), color="dark grey", sides=10), 0.6)
# @part antenna
sweep(rect(0.08, 0.08), [(0, 0, 4.4), (0, 0, 4.9), (0.2, 0, 5.2)], color="red")
