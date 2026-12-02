from t2a_lib import *
# @part body
sphere((1.6, 1.8, 1.5), at=(0, 0.1, 1.05), color="bright yellow")
# @part head
sphere(1.1, on="body", at=(0, -0.45, -0.35), color="bright yellow")
# @part beak
cone((0.3, 0.45, 0.3), at=(0, -1.12, 2.0), axis="y", rot=(0, 0, 180), color="orange", sides=8)
# @part eyes
sphere(0.16, at=(0.25, -0.93, 2.15), color="black", mirror=True)
# @part wings
mirror(sphere((0.25, 1.0, 0.7), at=(0.8, 0.15, 1.1), rot=(20, 0, 0), color="yellow"))
# @part tail
tube([(0, 0.95, 1.2), (0, 1.2, 1.45), (0, 1.25, 1.7)], [0.18, 0.1, 0.0], color="yellow")
# @part legs
capsule((0.3, 0, 0.45), (0.3, -0.1, 0.05), 0.07, color="orange", mirror=True)
box((0.32, 0.4, 0.08), at=(0.3, -0.2), color="orange", mirror=True)
