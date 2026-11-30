"""Pure-bpy procedural library for building detailed creatures with short programs.

Axes: +Z up, the creature faces -Y, body runs along Y, feet on z = 0, X = left(+)/right(-).
Parts are placed relative to named joints instead of absolute numbers: c.at("head", forward=0.3, up=0.1, side=0.2).

Example:
    import creature_lib as cl
    c = cl.quadruped(body_length=2.0, leg_length=0.7, neck_length=0.5, tail_length=1.4, head_size=0.32)
    c.horn("head", side=0.12, up=0.15, length=0.5, curl=40, mirror=True)
    c.spikes("spine", count=9, length=0.18)
    body = c.build(voxel=0.012)
    c.detail(body, "scales", strength=0.012, scale=0.05, region="back")
    c.detail(body, "wrinkles", strength=0.006, scale=0.15, region="belly")
    c.eyes("head", forward=0.22, up=0.1, side=0.13, radius=0.05)
    c.paint(body, base=(0.25, 0.4, 0.15), belly=(0.8, 0.75, 0.5), pattern="spots", pattern_color=(0.1, 0.15, 0.05))
    c.finalize(max_tris=20000)
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

__all__ = ["Creature", "quadruped", "biped", "serpent", "tapered_tube", "material"]

FWD, UP, LEFT = Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0))


# ------------------------------------------------------------------------------------------------- tiện ích mesh
def _link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _bake(obj):
    """Áp dụng toàn bộ modifier bằng depsgraph (không cần context/ops)."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    old = obj.data if obj.type == "MESH" else None
    if obj.type != "MESH":
        new = bpy.data.objects.new(obj.name, me)
        new.matrix_world = obj.matrix_world
        for k in obj.keys():
            new[k] = obj[k]
        _link(new)
        bpy.data.objects.remove(obj, do_unlink=True)
        return new
    obj.modifiers.clear()
    obj.data = me
    if old is not None and old.users == 0:
        bpy.data.meshes.remove(old)
    return obj


def _merge(objs, name="merged"):
    """Gộp nhiều object (mesh/metaball/curve) thành một mesh (world space)."""
    bm = bmesh.new()
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        me.transform(o.matrix_world)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    return _link(bpy.data.objects.new(name, me))


def _shade_smooth(obj):
    for p in obj.data.polygons:
        p.use_smooth = True


def tapered_tube(points, radii, sides=12, name="tube", cap=True):
    """Tapered tube along a polyline (horns, claws, teeth, spikes); radii per point, 0 = sharp tip."""
    pts = [Vector(p) for p in points]
    bm = bmesh.new()
    rings = []
    for i, (p, r) in enumerate(zip(pts, radii)):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        a = t.orthogonal().normalized()
        b = t.cross(a).normalized()
        if r <= 1e-5:
            rings.append([bm.verts.new(p)])
            continue
        rings.append([bm.verts.new(p + r * (math.cos(2 * math.pi * k / sides) * a +
                                            math.sin(2 * math.pi * k / sides) * b)) for k in range(sides)])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        if len(r1) == 1:
            for k in range(len(r0)):
                bm.faces.new((r0[k], r0[(k + 1) % len(r0)], r1[0]))
        elif len(r0) == 1:
            for k in range(len(r1)):
                bm.faces.new((r0[0], r1[(k + 1) % len(r1)], r1[k]))
        else:
            for k in range(sides):
                bm.faces.new((r0[k], r0[(k + 1) % sides], r1[(k + 1) % sides], r1[k]))
    if cap and len(rings[0]) > 1:
        bm.faces.new(list(reversed(rings[0])))
    if cap and len(rings[-1]) > 1:
        bm.faces.new(rings[-1])
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    o = _link(bpy.data.objects.new(name, me))
    _shade_smooth(o)
    return o


def _curve_points(start, direction, length, curl_deg, curl_axis, n=10):
    """Polyline cong đều: bắt đầu tại start theo direction, uốn tổng cộng curl_deg quanh curl_axis."""
    d = Vector(direction).normalized()
    ax = Vector(curl_axis).normalized() if Vector(curl_axis).length > 1e-6 else d.orthogonal()
    pts, p = [Vector(start)], Vector(start)
    step = length / (n - 1)
    for i in range(1, n):
        rot = Matrix.Rotation(math.radians(curl_deg) * i / (n - 1), 3, ax)
        p = p + (rot @ d) * step
        pts.append(p.copy())
    return pts


# ------------------------------------------------------------------------------------------------- vật liệu
def _mix(nt, fac, a, b):
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    ins = {s.identifier: s for s in m.inputs}
    outs = {s.identifier: s for s in m.outputs}
    if isinstance(fac, (int, float)):
        ins["Factor_Float"].default_value = fac
    else:
        nt.links.new(fac, ins["Factor_Float"])
    for key, v in (("A_Color", a), ("B_Color", b)):
        if isinstance(v, tuple):
            ins[key].default_value = (*v[:3], 1.0)
        else:
            nt.links.new(v, ins[key])
    return outs["Result_Color"]


def material(name, base=(0.5, 0.5, 0.5), belly=None, pattern=None, pattern_color=(0.1, 0.1, 0.1),
             pattern_scale=6.0, roughness=0.6, metallic=0.0, z_range=(0.0, 1.0), seed=0):
    """Vật liệu procedural: màu nền, bụng sáng theo chiều cao (z_range trong toạ độ object),
    pattern ∈ {None, 'spots', 'stripes', 'scales', 'mottled', 'bands'}."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    tc = nt.nodes.new("ShaderNodeTexCoord")
    col = _mix(nt, 0.0, base, base)
    if pattern:
        if pattern in ("spots", "scales"):
            tex = nt.nodes.new("ShaderNodeTexVoronoi")
            tex.feature = "F1" if pattern == "spots" else "DISTANCE_TO_EDGE"
            nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
            tex.inputs["Scale"].default_value = pattern_scale
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            nt.links.new(tex.outputs["Distance"], ramp.inputs["Fac"])
            e = ramp.color_ramp.elements
            if pattern == "spots":
                e[0].position, e[1].position = 0.25, 0.32
                e[0].color, e[1].color = (1, 1, 1, 1), (0, 0, 0, 1)
            else:
                e[0].position, e[1].position = 0.0, 0.06
                e[0].color, e[1].color = (1, 1, 1, 1), (0, 0, 0, 1)
            fac = ramp.outputs["Color"]
        else:
            tex = nt.nodes.new("ShaderNodeTexNoise" if pattern == "mottled" else "ShaderNodeTexWave")
            nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
            tex.inputs["Scale"].default_value = pattern_scale
            if pattern == "mottled":
                tex.inputs["Detail"].default_value = 6.0
            else:
                tex.wave_type = "BANDS"
                tex.bands_direction = "Y" if pattern == "stripes" else "Z"
                tex.inputs["Distortion"].default_value = 4.0
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            nt.links.new(tex.outputs["Fac"] if "Fac" in tex.outputs else tex.outputs[0], ramp.inputs["Fac"])
            ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.45, 0.55
            ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (1, 1, 1, 1), (0, 0, 0, 1)
            fac = ramp.outputs["Color"]
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(fac, sep.inputs["Color"])
        col = _mix(nt, sep.outputs[0], pattern_color, base)
    if belly is not None:
        xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], xyz.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        nt.links.new(xyz.outputs["Z"], mr.inputs["Value"])
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = z_range
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 1.0, 0.0
        col = _mix(nt, mr.outputs["Result"], col, belly)
    nt.links.new(col, bsdf.inputs["Base Color"])
    return mat


# ------------------------------------------------------------------------------------------------- creature
class Creature:
    """Skeleton of named joints with radii -> one watertight body (union of ellipsoids + elliptic tubes, voxel remesh); parts are placed relative to joints."""

    def __init__(self, name="creature", seed=0):
        self.name = name
        self.joints = {}       # tên → (Vector pos, (rx, ry), parent)
        self.order = []
        self.chains = {}       # tên chuỗi → [tên khớp]
        self.blobs = []        # (center, size)
        self.extras = []       # object gộp vào thân khi build (sừng, gai, vuốt)
        self.attachments = []  # object rời nhưng chạm thân (mắt)
        self.body = None
        self.rng = random.Random(seed)
        self.seed = seed

    # ---------------- khung xương
    def joint(self, name, pos, radius, parent=None):
        """Add a joint; radius = r or (r_side, r_vertical), the true surface radius there; parent links a tube."""
        r = radius if isinstance(radius, (tuple, list)) else (radius, radius)
        self.joints[name] = (Vector(pos), tuple(r), parent)
        self.order.append(name)
        return name

    def chain(self, name, points, radii, parent=None):
        """Joint chain (spine, neck, tail, limb) named name.0..name.k; returns the joint names."""
        names, prev = [], parent
        for i, (p, r) in enumerate(zip(points, radii)):
            prev = self.joint(f"{name}.{i}", p, r, prev)
            names.append(prev)
        self.chains[name] = names
        return names

    def limb(self, name, root, offsets, radii, mirror=True):
        """Limb attached to joint root; offsets are (side, forward, up) points relative to root for the LEFT side (+X).
        mirror=True also creates the right side. Chains are named name.L / name.R."""
        base = self.joints[root][0]
        out = []
        for s, suffix in ((1, ".L"), (-1, ".R")) if mirror else ((1, ""),):
            pts = [base + LEFT * (o[0] * s) + FWD * o[1] + UP * o[2] for o in offsets]
            self.chain(name + suffix, pts, radii, parent=root)
            out.append(name + suffix)
        return out

    def pos(self, joint):
        """World position of a joint."""
        return self.joints[joint][0].copy()

    def radius(self, joint):
        """Largest radius of a joint."""
        return max(self.joints[joint][1])

    def at(self, joint, forward=0.0, up=0.0, side=0.0):
        """Point relative to a joint: forward (-Y), up (+Z), side (+X = left)."""
        return self.pos(joint) + FWD * forward + UP * up + LEFT * side

    def end(self, chain):
        """Name of the last joint of a chain (tip of a limb or tail)."""
        return self.chains[chain][-1]

    def blob(self, center, size):
        """Bulge (muscle, belly, cheek, hump): ellipsoid with half-axes size, fused into the body by build()."""
        self.blobs.append((Vector(center), tuple(size) if isinstance(size, (tuple, list)) else (size,) * 3))

    # ---------------- phụ kiện (gộp vào thân khi build)
    def horn(self, joint, forward=0.0, up=0.0, side=0.0, length=0.4, radius=None, direction=(0, 0.3, 1),
             curl=30.0, mirror=False, segments=10):
        """Curved tapered horn. curl > 0 bends backwards. mirror=True makes a symmetric pair across X."""
        r0 = radius or self.radius(joint) * 0.35
        for s in ((1, -1) if mirror else (1,)):
            start = self.at(joint, forward, up, side * s)
            d = Vector((direction[0] * s, direction[1], direction[2]))
            pts = _curve_points(start, d, length, curl, LEFT * s if abs(d.x) < 0.9 else FWD, segments)
            radii = [r0 * (1 - i / (segments - 1)) ** 1.2 for i in range(segments)]
            o = tapered_tube(pts, radii, name="horn")
            o["t2a_part"] = "horn"
            self.extras.append(o)

    def spikes(self, chain, count=8, length=0.15, radius=None, direction=(0, 0.4, 1), start=0.1, stop=0.95,
               taper=0.5):
        """Row of spikes along a chain (spine/tail) between fractions start..stop; tallest in the middle (taper)."""
        names = self.chains[chain]
        pts = [self.joints[n][0] for n in names]
        rads = [max(self.joints[n][1]) for n in names]
        for i in range(count):
            t = start + (stop - start) * i / max(count - 1, 1)
            f = t * (len(pts) - 1)
            k = min(int(f), len(pts) - 2)
            u = f - k
            p = pts[k].lerp(pts[k + 1], u)
            r = rads[k] * (1 - u) + rads[k + 1] * u
            h = length * (1 - taper * abs(2 * t - 1))
            base = p + UP * (r * 0.85)
            tip = base + Vector(direction).normalized() * h
            o = tapered_tube([base - UP * r * 0.3, base, tip], [radius or h * 0.35, radius or h * 0.3, 0.0],
                             sides=8, name="spike")
            o["t2a_part"] = "spikes"
            self.extras.append(o)

    def claws(self, chain, count=3, length=0.08, spread=0.05, mirror_chains=True):
        """Claws at the tip of a limb chain (applied to both .L/.R when they exist)."""
        names = [c for c in self.chains if c == chain or (mirror_chains and c in (chain + ".L", chain + ".R"))]
        for cn in names:
            tipj = self.chains[cn][-1]
            p, r = self.pos(tipj), self.radius(tipj)
            s = 1 if cn.endswith(".L") or not cn.endswith(".R") else -1
            for i in range(count):
                off = (i - (count - 1) / 2) * spread
                base = p + LEFT * (off * s) + FWD * r * 0.7 - UP * r * 0.6
                pts = _curve_points(base, FWD + UP * 0.2, length, -50, LEFT, 6)
                o = tapered_tube(pts, [r * 0.3 * (1 - j / 5) for j in range(6)], sides=6, name="claw")
                o["t2a_part"] = "claws"
                self.extras.append(o)

    def teeth(self, joint, forward=0.0, up=0.0, width=0.15, count=8, length=0.05, down=True):
        """Row of pointed teeth on a half-ellipse arc in front of a joint (mouth)."""
        for i in range(count):
            a = math.pi * (i + 0.5) / count
            base = self.at(joint, forward + math.sin(a) * width * 0.6, up, math.cos(a) * width)
            tip = base + (-UP if down else UP) * length
            o = tapered_tube([base + UP * length * 0.3 * (1 if down else -1), base, tip],
                             [length * 0.3, length * 0.28, 0.0], sides=6, name="tooth")
            o["t2a_part"] = "teeth"
            self.extras.append(o)

    def wing(self, joint, side=1, span=1.5, chord=0.8, fingers=4, thickness=0.04, sweep=20.0, mirror=True):
        """Bat/dragon membrane wing: finger bones from a shoulder joint + membrane between fingers."""
        for s in ((1, -1) if mirror else (side,)):
            root = self.pos(joint)
            tips = []
            for f in range(fingers):
                ang = math.radians(10 + 55 * f / max(fingers - 1, 1))
                d = (LEFT * s * math.cos(ang) + UP * 0.35 + (-FWD) * math.sin(ang)).normalized()
                d = Matrix.Rotation(math.radians(sweep) * s, 3, UP) @ d
                L = span * (1 - 0.15 * f)
                pts = _curve_points(root, d, L, 15, FWD, 6)
                o = tapered_tube(pts, [thickness * 2 * (1 - j / 6) + thickness * 0.3 for j in range(6)], sides=6,
                                 name="wing_bone")
                o["t2a_part"] = "wings"
                self.extras.append(o)
                tips.append(pts)
            bm = bmesh.new()
            vs = [bm.verts.new(root)]
            for pts in tips:
                vs.append(bm.verts.new(pts[-1]))
            back = root - FWD * chord + LEFT * s * span * 0.2
            vs.append(bm.verts.new(back))
            for i in range(1, len(vs) - 1):
                mid = (vs[i].co + vs[i + 1].co) / 2
                sag = bm.verts.new(mid.lerp(root, 0.25) - UP * 0.05)
                bm.faces.new((vs[0], vs[i], sag))
                bm.faces.new((vs[0], sag, vs[i + 1]))
            me = bpy.data.meshes.new("membrane")
            bm.to_mesh(me)
            bm.free()
            o = _link(bpy.data.objects.new("membrane", me))
            sol = o.modifiers.new("solid", "SOLIDIFY")
            sol.thickness = thickness
            sub = o.modifiers.new("sub", "SUBSURF")
            sub.levels = 2
            o["t2a_part"] = "wings"
            self.extras.append(o)

    # ---------------- dựng thân
    def build(self, voxel=0.015, smooth=0.5, fuse=True, sides=20):
        """Fuse skeleton (ellipsoids at joints + tapered elliptic tubes) + blobs + horns/spikes/claws/teeth/wings
        into ONE watertight mesh by voxel remesh, then smooth the seams. Returns the body object.
        Smaller voxel = finer detail but slower; smooth in [0,1]."""
        bm = bmesh.new()

        def ellipsoid(center, rx, ry, rz):
            g = bmesh.ops.create_uvsphere(bm, u_segments=sides, v_segments=max(sides // 2, 6), radius=1.0)
            bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(center)) @ Matrix.Diagonal((rx, ry, rz, 1.0)),
                                verts=g["verts"])

        def segment(p0, r0, p1, r1, n=6):
            d = p1 - p0
            if d.length < 1e-6:
                return
            t = d.normalized()
            a = t.cross(UP)
            a = a.normalized() if a.length > 0.2 else LEFT.copy()
            b = a.cross(t).normalized()
            if b.z < 0:
                b = -b
            rings = []
            for i in range(n + 1):
                u = i / n
                c = p0.lerp(p1, u)
                ra, rb = r0[0] * (1 - u) + r1[0] * u, r0[1] * (1 - u) + r1[1] * u
                rings.append([bm.verts.new(c + ra * math.cos(2 * math.pi * k / sides) * a +
                                           rb * math.sin(2 * math.pi * k / sides) * b) for k in range(sides)])
            for q0, q1 in zip(rings[:-1], rings[1:]):
                for k in range(sides):
                    bm.faces.new((q0[k], q0[(k + 1) % sides], q1[(k + 1) % sides], q1[k]))
            bm.faces.new(list(reversed(rings[0])))
            bm.faces.new(rings[-1])

        for n in self.order:
            p, (rx, rz), par = self.joints[n]
            ellipsoid(p, rx, rx, rz)
            if par is not None:
                segment(self.joints[par][0], self.joints[par][1], p, (rx, rz))
        for c, size in self.blobs:
            ellipsoid(c, *size)
        me = bpy.data.meshes.new(self.name + "_skel")
        bm.normal_update()
        bm.to_mesh(me)
        bm.free()
        parts = [_link(bpy.data.objects.new(self.name, me))]
        if fuse:
            parts += self.extras
            self.extras = []
        body = _merge(parts, self.name)
        if fuse:
            rm = body.modifiers.new("remesh", "REMESH")
            rm.mode = "VOXEL"
            rm.voxel_size = voxel
            body = _bake(body)
            if smooth > 0:
                sm = body.modifiers.new("smooth", "CORRECTIVE_SMOOTH")
                sm.factor = 0.5 + 0.5 * min(smooth, 1.0)
                sm.iterations = int(4 + 16 * smooth)
                sm.use_only_smooth = True
                body = _bake(body)
        _shade_smooth(body)
        body["t2a_part"] = "body"
        self.body = body
        return body

    def detail(self, obj, kind="bumps", strength=0.01, scale=0.1, region="all", seed=None):
        """Procedural displacement detail on the body. kind in {'scales','bumps','wrinkles','ridges','pores'};
        region in {'all','back','belly','head','tail', <joint name>}; strength in meters; scale = feature size."""
        types = {"scales": "VORONOI", "bumps": "CLOUDS", "wrinkles": "MARBLE", "ridges": "STUCCI",
                 "pores": "VORONOI"}
        tex = bpy.data.textures.new(f"{kind}_tex", types[kind])
        tex.noise_scale = max(scale, 1e-3)
        if kind == "scales":
            tex.distance_metric = "DISTANCE"
            tex.color_mode = "INTENSITY"
            tex.noise_intensity = 1.0
        elif kind == "pores":
            tex.distance_metric = "DISTANCE_SQUARED"
        elif kind == "wrinkles":
            tex.marble_type = "SHARPER"
            tex.noise_depth = 2
        elif kind == "bumps":
            tex.noise_depth = 3
        vg = None
        if region != "all":
            vg = obj.vertex_groups.new(name=f"rg_{kind}")
            w = self._region_weights(obj, region)
            for i, wi in enumerate(w):
                if wi > 0:
                    vg.add([i], wi, "REPLACE")
        mod = obj.modifiers.new(f"disp_{kind}", "DISPLACE")
        mod.texture = tex
        mod.texture_coords = "LOCAL"
        mod.strength = -strength if kind in ("scales", "pores") else strength
        mod.mid_level = 0.5
        if vg is not None:
            mod.vertex_group = vg.name
        return _bake(obj)

    def _region_weights(self, obj, region):
        me = obj.data
        out = []
        for v in me.vertices:
            n = v.normal
            if region == "back":
                w = max(0.0, n.z) ** 0.7
            elif region == "belly":
                w = max(0.0, -n.z) ** 0.7
            else:
                key = {"head": "head", "tail": None}.get(region, region)
                if region == "tail":
                    tails = [c for c in self.chains if c.startswith("tail")]
                    js = self.chains[tails[0]] if tails else []
                else:
                    js = [key] if key in self.joints else []
                w = 0.0
                for j in js:
                    p, r = self.joints[j][0], max(self.joints[j][1])
                    d = (v.co - p).length
                    w = max(w, max(0.0, 1 - d / (r * 2.2)))
            out.append(w)
        return out

    def eyes(self, joint, forward=0.0, up=0.0, side=0.1, radius=0.04, color=(0.9, 0.7, 0.1), pupil=(0.02, 0.02, 0.02)):
        """Pair of eyes (sphere + slit pupil) mirrored across X, placed on the head surface."""
        mat = material("eye", base=color, roughness=0.15)
        pm = material("pupil", base=pupil, roughness=0.1)
        for s in (1, -1):
            p = self.at(joint, forward, up, side * s)
            bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=p, segments=24, ring_count=12)
            e = bpy.context.active_object
            e.name = "eye"
            e.data.materials.append(mat)
            _shade_smooth(e)
            e["t2a_part"] = "eyes"
            bpy.ops.mesh.primitive_uv_sphere_add(radius=radius * 0.55, location=p + FWD * radius * 0.6,
                                                 segments=16, ring_count=8)
            pu = bpy.context.active_object
            pu.scale = (0.35, 0.6, 1.0)
            pu.data.materials.append(pm)
            pu["t2a_part"] = "eyes"
            self.attachments += [e, pu]

    def paint(self, obj, base=(0.4, 0.4, 0.4), belly=None, pattern=None, pattern_color=(0.1, 0.1, 0.1),
              pattern_scale=6.0, roughness=0.55, metallic=0.0):
        """Procedural skin material: base color, lighter belly gradient, pattern in {None,'spots','stripes','scales','mottled','bands'}."""
        zs = [v.co.z for v in obj.data.vertices]
        mat = material(self.name + "_skin", base, belly, pattern, pattern_color, pattern_scale, roughness, metallic,
                       z_range=(min(zs), min(zs) + (max(zs) - min(zs)) * 0.55), seed=self.seed)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        return mat

    def finalize(self, max_tris=20000, ground=True):
        """Decimate to the triangle budget (Roblox <= 20K per MeshPart) and put the feet on z=0. Call last."""
        objs = [o for o in [self.body] + self.extras + self.attachments if o is not None]
        total = 0
        for o in objs:
            o.data.calc_loop_triangles()
            total += len(o.data.loop_triangles)
        if self.body is not None and total > max_tris:
            self.body.data.calc_loop_triangles()
            other = total - len(self.body.data.loop_triangles)
            ratio = max(0.02, (max_tris - other) / max(len(self.body.data.loop_triangles), 1))
            if ratio < 1:
                dec = self.body.modifiers.new("decimate", "DECIMATE")
                dec.ratio = ratio
                dec.use_collapse_triangulate = True
                self.body = _bake(self.body)
                _shade_smooth(self.body)
        if ground and objs:
            zmin = min((o.matrix_world @ v.co).z for o in objs for v in o.data.vertices)
            for o in objs:
                o.location.z -= zmin
        return self.body


# ------------------------------------------------------------------------------------------------- template
def quadruped(body_length=2.0, girth=0.35, leg_length=0.7, leg_thickness=0.12, neck_length=0.5,
              tail_length=1.2, head_size=0.3, snout=0.25, name="quadruped", seed=0, spine_n=7):
    """Quadruped template. Chains: 'spine' (tail end->shoulder), 'neck', 'tail', 'foreleg.L/R', 'hindleg.L/R'; joints 'head', 'snout'. Returns a Creature to extend."""
    c = Creature(name, seed)
    h = leg_length + girth * 0.6
    L = body_length
    sp = [Vector((0, L / 2 - L * i / (spine_n - 1), h + 0.05 * math.sin(math.pi * i / (spine_n - 1))))
          for i in range(spine_n)]
    rad = [(girth * (0.8 + 0.25 * math.sin(math.pi * i / (spine_n - 1))), girth * 0.95) for i in range(spine_n)]
    spine = c.chain("spine", sp, rad)
    hip, shoulder = spine[1], spine[-2]
    nk = [sp[-1] + Vector((0, -neck_length * (i + 1) / 3, neck_length * 0.8 * (i + 1) / 3)) for i in range(3)]
    neck = c.chain("neck", nk, [girth * (0.7 - 0.12 * i) for i in range(3)], parent=spine[-1])
    hp = nk[-1] + Vector((0, -head_size * 0.6, head_size * 0.2))
    c.joint("head", hp, (head_size * 0.75, head_size * 0.7), neck[-1])
    c.joint("snout", hp + Vector((0, -head_size * 0.5 - snout, -head_size * 0.15)),
            (head_size * 0.42, head_size * 0.38), "head")
    tl = [sp[0] + Vector((0, tail_length * (i + 1) / 6, -0.1 * (i + 1) / 6 * tail_length)) for i in range(6)]
    c.chain("tail", tl, [girth * 0.55 * (1 - i / 6) + 0.02 for i in range(6)], parent=spine[0])
    for nm, root in (("foreleg", shoulder), ("hindleg", hip)):
        w = girth * 0.75
        c.limb(nm, root, [(w, 0.0, -girth * 0.3), (w, -0.05 if nm == "foreleg" else 0.08, -leg_length * 0.5 - girth * 0.3),
                          (w, 0.0, -h + leg_thickness * 0.8), (w, 0.1, -h + leg_thickness * 0.5)],
               [leg_thickness * 1.6, leg_thickness, leg_thickness * 0.8, leg_thickness * 0.7])
    return c


def biped(height=1.8, girth=0.25, leg_length=0.85, arm_length=0.7, head_size=0.22, name="biped", seed=0):
    """Upright biped template. Chains: 'spine' (hip->chest), 'neck', 'arm.L/R', 'leg.L/R'; joint 'head'."""
    c = Creature(name, seed)
    hip_z = leg_length + 0.05
    torso = max(0.3, height - hip_z - girth * 0.8 - head_size * 2.1)
    sp = [Vector((0, 0, hip_z + torso * i / 4)) for i in range(5)]
    spine = c.chain("spine", sp, [(girth * (1.0 + 0.2 * math.sin(math.pi * i / 4)), girth * 0.8) for i in range(5)])
    top = sp[-1].z + girth * 0.8
    nk = c.chain("neck", [Vector((0, 0, top - girth * 0.2)), Vector((0, -0.01, top + head_size * 0.2))],
                 [girth * 0.5, girth * 0.4], parent=spine[-1])
    c.joint("head", Vector((0, -0.03, top + head_size * 1.05)), (head_size * 0.85, head_size), nk[-1])
    c.limb("arm", spine[-1], [(girth * 1.25, 0, -0.02), (girth * 1.55, 0.03, -arm_length * 0.5),
                              (girth * 1.7, -0.06, -arm_length)], [girth * 0.42, girth * 0.32, girth * 0.27])
    c.limb("leg", spine[0], [(girth * 0.5, 0, -0.05), (girth * 0.55, 0, -leg_length * 0.5),
                             (girth * 0.55, 0, -hip_z + 0.06), (girth * 0.55, 0.12, -hip_z + 0.04)],
           [girth * 0.5, girth * 0.38, girth * 0.3, girth * 0.25])
    return c


def serpent(length=4.0, girth=0.2, coils=1.5, amplitude=0.5, head_size=0.22, name="serpent", seed=0, n=18):
    """Serpent template: sinuous chain 'body' (tail->neck) on the ground + joints 'head', 'snout'."""
    c = Creature(name, seed)
    pts = [Vector((amplitude * math.sin(2 * math.pi * coils * i / (n - 1)), length / 2 - length * i / (n - 1),
                   girth)) for i in range(n)]
    rad = [girth * (0.25 + 0.75 * math.sin(math.pi * min(1.0, 0.15 + 0.85 * i / (n - 1)))) for i in range(n)]
    body = c.chain("body", pts, rad)
    c.joint("head", pts[-1] + Vector((0, -head_size * 0.9, girth * 0.4)), (head_size * 0.8, head_size * 0.6), body[-1])
    c.joint("snout", pts[-1] + Vector((0, -head_size * 1.6, girth * 0.3)), (head_size * 0.45, head_size * 0.35), "head")
    return c
