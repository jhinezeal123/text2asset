from t2a_lib import *
# @part rocks
hull([(-0.9, -0.6, 0), (0.8, -0.7, 0), (0.9, 0.6, 0), (-0.7, 0.8, 0), (-0.3, -0.2, 0.6), (0.4, 0.2, 0.5), (0, 0.5, 0.35)], color="stone")
# @part post
p = box((0.3, 0.3, 3.0), on="rocks", at=(0, 0, -0.1), color="dark grey")
twist(p, 90)
bend(p, 50, toward="-y")
# @part lantern
t = get("post")
hull([(0, 0, 0.5), (0, 0, -0.5), (0.25, 0, 0), (-0.25, 0, 0), (0, 0.25, 0), (0, -0.25, 0)], at=(0, t.min.y + 0.1, t.top - 0.5), color="cyan", mat="neon")
# @part cap
mesh([(-0.3, -0.3, 0), (0.3, -0.3, 0), (0.3, 0.3, 0), (-0.3, 0.3, 0), (0, 0, 0.3)], [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], at=(0, t.min.y + 0.1, t.top), color="dark grey")
