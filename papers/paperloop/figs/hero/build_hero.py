"""Hero figure for the hydroid paper: ROV + catamaran ASV + torpedo AUV at TRUE relative scale in an 18 x 12 m pool.

ILLUSTRATIVE render (not an experimental observation). Vehicle principal dimensions, part layout and thruster/fin
poses come from vehicles.json, exported from the study's own vehicle definitions by export_geom.py
(hydroid.gen.named: bluerov2_heavy, roboboat_cat, remus100; hydroid.tasks: eight-task reference path).

    nice -n 15 blender -b -t 4 -P build_hero.py -- --variant split --width 2400 --samples 256 --out out.png [--blend f]

Frames: vehicle FRD (x fwd, y stbd, z down) -> Blender (x, -y, -z). Pool: centre at origin, x along the 18 m
length, y across the 12 m width, water surface z = 0, floor z = -DEPTH.
"""
import argparse
import json
import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="split", choices=["split", "deck"])
ap.add_argument("--width", type=int, default=800)
ap.add_argument("--aspect", type=float, default=16 / 9)
ap.add_argument("--samples", type=int, default=32)
ap.add_argument("--out", default=os.path.join(HERE, "test.png"))
ap.add_argument("--blend", default="")
ap.add_argument("--path", type=int, default=-1, help="draw the eight-task reference path")
ap.add_argument("--wgrid", type=float, default=0.03, help="water surface grid spacing (m)")
A = ap.parse_args(argv)

V = json.load(open(os.path.join(HERE, "vehicles.json")))
L_POOL, W_POOL = V["eight_ref"]["arena"]          # 18 x 12 m (hydroid.planar Vehicle.arena, pool18x12)
DEPTH = 3.0                                         # assumed (illustrative): the study's arena is planar
DECK = 0.12                                         # deck height above the water surface
RNG = np.random.default_rng(7)


# ======================================================================================================== helpers
def frd(p):
    return Vector((p[0], -p[1], -p[2]))


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def new_obj(name, mesh, parent=None, mat=None):
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    if mat is not None:
        ob.data.materials.append(mat)
    return ob


def mesh_from(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    me.validate()
    me.update()
    return me


def smooth(ob, angle=35):
    me = ob.data
    for p in me.polygons:
        p.use_smooth = True
    # mark sharp edges by angle (replacement for legacy auto smooth)
    bm = bmesh.new()
    bm.from_mesh(me)
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(angle):
            e.smooth = False
    bm.to_mesh(me)
    bm.free()


def bevel(ob, w=0.002, seg=2):
    m = ob.modifiers.new("bev", "BEVEL")
    m.width, m.segments, m.limit_method = w, seg, "ANGLE"
    m.harden_normals = False
    return m


def box(name, center, dims, mat, parent=None, bev=0.002, rot=None):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * dims[0], v.co.y * dims[1], v.co.z * dims[2]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = new_obj(name, me, parent, mat)
    ob.location = center
    if rot is not None:
        ob.rotation_euler = rot
    if bev:
        bevel(ob, bev, 2)
    return ob


def cyl(name, p0, p1, r, mat, parent=None, n=40, bev=0.0015, hollow=0.0, caps=True):
    """Cylinder from p0 to p1 (Blender coords). hollow > 0: tube with inner radius hollow."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    bm = bmesh.new()
    if hollow > 0:
        th = np.linspace(0, 2 * np.pi, n + 1)[:-1]
        rings = []
        for rr, z in ((r, -L / 2), (r, L / 2), (hollow, L / 2), (hollow, -L / 2)):
            rings.append([bm.verts.new((rr * math.cos(t), rr * math.sin(t), z)) for t in th])
        for a, b in zip(rings, rings[1:] + rings[:1]):
            for j in range(n):
                k = (j + 1) % n
                bm.faces.new((a[j], a[k], b[k], b[j]))
    else:
        bmesh.ops.create_cone(bm, cap_ends=caps, cap_tris=False, segments=n, radius1=r, radius2=r, depth=L)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = new_obj(name, me, parent, mat)
    ob.location = (p0 + p1) / 2
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    smooth(ob, 40)
    if bev:
        bevel(ob, bev, 2)
    return ob


def revolve(name, xs, rs, mat, parent=None, n=72, mat_index_fn=None):
    """Surface of revolution about the local x axis; tips (r ~ 0) collapse to one vertex."""
    th = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    verts, faces, idx = [], [], []
    for x, r in zip(xs, rs):
        if r < 1e-6:
            idx.append([len(verts)])
            verts.append((x, 0, 0))
        else:
            idx.append(list(range(len(verts), len(verts) + n)))
            verts += [(x, r * math.cos(t), r * math.sin(t)) for t in th]
    fx = []
    for a, b, x in zip(idx, idx[1:], 0.5 * (np.asarray(xs[:-1]) + np.asarray(xs[1:]))):
        if len(a) == 1 and len(b) == 1:
            continue
        for j in range(n):
            k = (j + 1) % n
            if len(a) == 1:
                faces.append((a[0], b[k], b[j]))
            elif len(b) == 1:
                faces.append((a[j], a[k], b[0]))
            else:
                faces.append((a[j], a[k], b[k], b[j]))
            fx.append(x)
    me = mesh_from(name, verts, faces)
    ob = new_obj(name, me, parent, mat if not isinstance(mat, list) else None)
    if isinstance(mat, list):
        for m in mat:
            ob.data.materials.append(m)
        for p, x in zip(ob.data.polygons, fx):
            p.material_index = mat_index_fn(x)
    smooth(ob, 60)
    # outward normals
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


# ======================================================================================================== materials
def mat_principled(name, color, rough=0.4, metal=0.0, coat=0.0, trans=0.0, ior=1.45, emit=None, estr=0.0,
                   spec=0.5, aniso=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Transmission Weight"].default_value = trans
    b.inputs["IOR"].default_value = ior
    b.inputs["Specular IOR Level"].default_value = spec
    if aniso:
        b.inputs["Anisotropic"].default_value = aniso
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = estr
    return m


def _nodes(m):
    nt = m.node_tree
    return nt, nt.nodes, nt.links


def mat_tiles(name, base, grout, tile=0.25, axes="xy", rough=0.12, lanes=False):
    """Glazed ceramic pool tiles from world position (axes picks the 2 in-plane coordinates)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt, N, Lk = _nodes(m)
    b = N["Principled BSDF"]
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    Lk.new(geo.outputs["Position"], sep.inputs[0])
    comb = N.new("ShaderNodeCombineXYZ")
    Lk.new(sep.outputs[axes[0].upper()], comb.inputs[0])
    Lk.new(sep.outputs[axes[1].upper()], comb.inputs[1])
    br = N.new("ShaderNodeTexBrick")
    br.offset = 0.0
    br.squash = 1.0
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Brick Width"].default_value = tile
    br.inputs["Row Height"].default_value = tile
    br.inputs["Mortar Size"].default_value = 0.004
    br.inputs["Mortar Smooth"].default_value = 0.3
    br.inputs["Color1"].default_value = (*base, 1)
    br.inputs["Color2"].default_value = (*[c * 0.93 for c in base], 1)
    br.inputs["Mortar"].default_value = (*grout, 1)
    br.inputs["Bias"].default_value = 0.0
    Lk.new(comb.outputs[0], br.inputs["Vector"])
    # subtle per-tile variation + grime
    noi = N.new("ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 0.6
    Lk.new(comb.outputs[0], noi.inputs["Vector"])
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.12
    Lk.new(br.outputs["Color"], mix.inputs["A"])
    Lk.new(noi.outputs["Color"], mix.inputs["B"])
    Lk.new(mix.outputs["Result"], b.inputs["Base Color"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.002
    Lk.new(br.outputs["Fac"], bump.inputs["Height"])
    Lk.new(bump.outputs["Normal"], b.inputs["Normal"])
    # grout is rough, glaze is glossy
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = rough
    mr.inputs["To Max"].default_value = 0.6
    Lk.new(br.outputs["Fac"], mr.inputs["Value"])
    Lk.new(mr.outputs["Result"], b.inputs["Roughness"])
    return m


def mat_water():
    m = bpy.data.materials.new("water")
    m.use_nodes = True
    nt, N, Lk = _nodes(m)
    N.remove(N["Principled BSDF"])
    out = N["Material Output"]
    g = N.new("ShaderNodeBsdfGlass")
    g.inputs["IOR"].default_value = 1.333
    g.inputs["Roughness"].default_value = 0.01
    g.inputs["Color"].default_value = (1, 1, 1, 1)
    Lk.new(g.outputs[0], out.inputs["Surface"])
    # clear chlorinated pool water: absorption sigma_a ~ (0.33, 0.07, 0.035) /m, weak forward scattering
    ab = N.new("ShaderNodeVolumeAbsorption")
    ab.inputs["Color"].default_value = (math.exp(-0.30), math.exp(-0.08), math.exp(-0.06), 1)
    ab.inputs["Density"].default_value = 1.0
    sc = N.new("ShaderNodeVolumeScatter")
    sc.inputs["Color"].default_value = (0.55, 0.85, 0.95, 1)
    sc.inputs["Density"].default_value = float(os.environ.get("HERO_SCAT", "0.045"))
    sc.inputs["Anisotropy"].default_value = 0.75
    add = N.new("ShaderNodeAddShader")
    Lk.new(ab.outputs[0], add.inputs[0])
    Lk.new(sc.outputs[0], add.inputs[1])
    Lk.new(add.outputs[0], out.inputs["Volume"])
    return m


def mat_emit(name, color, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt, N, Lk = _nodes(m)
    N.remove(N["Principled BSDF"])
    e = N.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1)
    e.inputs["Strength"].default_value = strength
    Lk.new(e.outputs[0], N["Material Output"].inputs["Surface"])
    return m


def mat_glow_path():
    m = bpy.data.materials.new("path_glow")
    m.use_nodes = True
    nt, N, Lk = _nodes(m)
    N.remove(N["Principled BSDF"])
    e = N.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (1.0, 0.42, 0.08, 1)
    e.inputs["Strength"].default_value = 5.0
    tr = N.new("ShaderNodeBsdfTransparent")
    mx = N.new("ShaderNodeMixShader")
    mx.inputs["Fac"].default_value = 0.55
    Lk.new(tr.outputs[0], mx.inputs[1])
    Lk.new(e.outputs[0], mx.inputs[2])
    Lk.new(mx.outputs[0], N["Material Output"].inputs["Surface"])
    return m


MAT = {}


def materials():
    MAT["hdpe"] = mat_principled("hdpe_black", (0.012, 0.012, 0.014), rough=0.42, spec=0.45)
    MAT["alu"] = mat_principled("alu_anod", (0.62, 0.64, 0.67), rough=0.28, metal=1.0, aniso=0.4)
    MAT["alu_blue"] = mat_principled("alu_anod_blue", (0.05, 0.16, 0.42), rough=0.3, metal=1.0)
    MAT["alu_dark"] = mat_principled("alu_anod_dark", (0.06, 0.06, 0.07), rough=0.32, metal=1.0)
    MAT["acrylic"] = mat_principled("acrylic", (0.95, 0.97, 1.0), rough=0.02, trans=1.0, ior=1.49)
    MAT["pcb"] = mat_principled("electronics", (0.02, 0.09, 0.05), rough=0.5)
    MAT["foam"] = mat_principled("foam", (0.035, 0.04, 0.045), rough=0.75, spec=0.3)
    MAT["thr"] = mat_principled("t200_plastic", (0.015, 0.015, 0.017), rough=0.35)
    MAT["prop"] = mat_principled("prop", (0.02, 0.05, 0.12), rough=0.3)
    MAT["lead"] = mat_principled("lead", (0.16, 0.16, 0.17), rough=0.6, metal=0.6)
    MAT["lamp"] = mat_principled("lamp", (0.9, 0.9, 0.85), rough=0.1, emit=(1.0, 0.86, 0.68), estr=60.0)
    MAT["grp_white"] = mat_principled("grp_white", (0.82, 0.83, 0.82), rough=0.18, coat=0.6)
    MAT["grp_yellow"] = mat_principled("grp_yellow", (0.85, 0.52, 0.02), rough=0.2, coat=0.6)
    MAT["auv_yellow"] = mat_principled("auv_yellow", (0.92, 0.42, 0.0), rough=0.22, coat=0.5)
    MAT["auv_grey"] = mat_principled("auv_grey", (0.18, 0.19, 0.2), rough=0.35, coat=0.3)
    MAT["auv_seam"] = mat_principled("auv_seam", (0.02, 0.02, 0.02), rough=0.5)
    MAT["box_grey"] = mat_principled("box_grey", (0.32, 0.34, 0.35), rough=0.45)
    MAT["tether"] = mat_principled("tether", (0.02, 0.05, 0.16), rough=0.45)
    MAT["green_led"] = mat_principled("led", (0.1, 1, 0.2), emit=(0.15, 1.0, 0.3), estr=30)
    MAT["water"] = mat_water()
    MAT["floor"] = mat_tiles("floor_tiles", (0.62, 0.8, 0.86), (0.4, 0.5, 0.52), axes="xy", rough=0.3)
    MAT["lane"] = mat_tiles("lane_tiles", (0.02, 0.07, 0.2), (0.15, 0.2, 0.25), axes="xy")
    MAT["wallx"] = mat_tiles("wall_tiles_x", (0.62, 0.8, 0.86), (0.4, 0.5, 0.52), axes="xz")
    MAT["wally"] = mat_tiles("wall_tiles_y", (0.62, 0.8, 0.86), (0.4, 0.5, 0.52), axes="yz")
    MAT["deck"] = mat_tiles("deck_tiles", (0.55, 0.53, 0.5), (0.3, 0.3, 0.3), tile=0.3, axes="xy", rough=0.45)
    MAT["coping"] = mat_principled("coping", (0.75, 0.74, 0.7), rough=0.35)
    MAT["hall"] = mat_principled("hall_wall", (0.16, 0.17, 0.18), rough=0.85)
    MAT["ceil"] = mat_principled("ceiling", (0.12, 0.13, 0.14), rough=0.8)
    MAT["panel"] = mat_emit("ceiling_panel", (1.0, 0.97, 0.92), 9.0)
    MAT["window"] = mat_emit("window", (0.75, 0.85, 1.0), 4.0)
    MAT["buoy"] = mat_principled("buoy", (0.95, 0.18, 0.02), rough=0.35, coat=0.3)
    MAT["rail"] = mat_principled("ladder_steel", (0.8, 0.8, 0.82), rough=0.15, metal=1.0)
    MAT["path"] = mat_glow_path()


# ======================================================================================================== vehicles
def t200(name, pos, direc, parent):
    """BlueRobotics T200 class thruster: duct (nozzle), motor hub, 3 blades, nose cone. pos/dir in Blender coords
    in the parent frame. Duct OD ~ 100 mm, length ~ 60 mm; overall ~ 113 mm."""
    pos, d = Vector(pos), Vector(direc).normalized()
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    root.parent = parent
    root.location = pos
    root.rotation_mode = "QUATERNION"
    root.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
    cyl(name + "_duct", (0, 0, -0.03), (0, 0, 0.03), 0.050, MAT["thr"], root, n=48, hollow=0.046)
    cyl(name + "_hub", (0, 0, -0.055), (0, 0, 0.035), 0.021, MAT["thr"], root, n=32)
    nose = revolve(name + "_nose", [0.035, 0.05, 0.058], [0.021, 0.014, 0.0], MAT["thr"], root, n=24)
    nose.rotation_euler = (0, -math.pi / 2, 0)
    for k in range(3):
        a = 2 * math.pi * k / 3
        bl = box(name + f"_blade{k}", (0.033 * math.cos(a), 0.033 * math.sin(a), 0.0), (0.026, 0.006, 0.0025),
                 MAT["prop"], root, bev=0.001)
        bl.rotation_euler = (0, 0, a)
        bl.rotation_mode = "XYZ"
        bl.rotation_euler = Euler((math.radians(35), 0, a), "ZXY")
    for k in range(3):                                   # duct stator struts
        a = 2 * math.pi * k / 3 + 0.5
        box(name + f"_strut{k}", (0.034 * math.cos(a), 0.034 * math.sin(a), -0.024), (0.025, 0.003, 0.008),
            MAT["thr"], root, bev=0.0).rotation_euler = (0, 0, a)
    return root


def build_rov(loc, yaw):
    R = V["rov"]
    root = bpy.data.objects.new("ROV", None)
    bpy.context.scene.collection.objects.link(root)
    cg = R["cg"]
    root.location = Vector(loc)
    root.rotation_euler = (0, 0, yaw)
    org = bpy.data.objects.new("ROV_design_origin", None)        # design coords relative to CG
    bpy.context.scene.collection.objects.link(org)
    org.parent = root
    org.location = -frd(cg)
    P = {p["name"]: p for p in R["prims"]}
    for p in R["prims"]:
        c, dm, nm = frd(p["pos"]), p["dims"], p["name"]
        if p["role"] == "plate":
            ob = box(nm, c, (dm[0], dm[1], dm[2]), MAT["hdpe"], org, bev=0.003)
            # side-panel cutouts: removed area ~ porosity (0.5) of the plate, as in the CFD tiling
            nx, nz = 3, 2
            cw, ch = 0.55 * dm[0] / nx * 1.55, 0.46 * dm[2] / nz * 1.6
            cw, ch = min(cw, dm[0] / nx - 0.025), min(ch, dm[2] / nz - 0.025)
            for i in range(nx):
                for j in range(nz):
                    cx = c.x + (i + 0.5) * dm[0] / nx - dm[0] / 2
                    cz = c.z + (j + 0.5) * dm[2] / nz - dm[2] / 2
                    cut = box(nm + f"_cut{i}{j}", (cx, c.y, cz), (cw, 0.05, ch), None, org, bev=0.012)
                    cut.modifiers["bev"].segments = 4
                    cut.hide_render = True
                    cut.hide_viewport = True
                    bo = ob.modifiers.new(f"cut{i}{j}", "BOOLEAN")
                    bo.object, bo.operation, bo.solver = cut, "DIFFERENCE", "EXACT"
            ob.modifiers.move(0, len(ob.modifiers) - 1)   # bevel after booleans
        elif p["role"] == "frame":
            box(nm, c, (dm[0], dm[1], dm[2]), MAT["alu_blue"], org, bev=0.002)
        elif nm == "elec_tube":
            r, L = dm
            a, b = c + Vector((-L / 2, 0, 0)), c + Vector((L / 2, 0, 0))
            cyl(nm, a, b, r, MAT["acrylic"], org, n=64, hollow=r - 0.006)
            cyl(nm + "_cap_rear", a + Vector((-0.012, 0, 0)), a + Vector((0.02, 0, 0)), r + 0.004, MAT["alu"], org, n=64)
            cyl(nm + "_flange_front", b + Vector((-0.02, 0, 0)), b + Vector((0.004, 0, 0)), r + 0.004, MAT["alu"], org, n=64)
            cyl(nm + "_tray", a + Vector((0.02, 0, -0.01)), b + Vector((-0.03, 0, -0.01)), 0.036, MAT["pcb"], org, n=6)
            for k, yy in enumerate((-0.025, 0.0, 0.025)):     # penetrators on the rear cap
                cyl(nm + f"_pen{k}", a + Vector((-0.03, yy, -0.02)), a + Vector((-0.012, yy, -0.02)), 0.006,
                    MAT["alu"], org, n=16)
        elif nm == "dome":
            r = dm[0]
            th = np.linspace(np.pi / 2, 0, 24)
            dob = revolve(nm, list(c.x + r * np.sin(th)), list(r * np.cos(th)), MAT["acrylic"], org, n=64)
            dob.location = (0, c.y, c.z)
            cyl(nm + "_cam", c + Vector((-0.01, 0, 0)), c + Vector((0.02, 0, 0)), 0.016, MAT["thr"], org, n=32)
            cyl(nm + "_lens", c + Vector((0.02, 0, 0)), c + Vector((0.024, 0, 0)), 0.009, MAT["acrylic"], org, n=32)
        elif nm == "batt_tube":
            r, L = dm
            a, b = c + Vector((-L / 2, 0, 0)), c + Vector((L / 2, 0, 0))
            cyl(nm, a, b, r, MAT["alu_dark"], org, n=64)
            cyl(nm + "_capf", b, b + Vector((0.008, 0, 0)), r - 0.004, MAT["alu"], org, n=64)
        elif nm.startswith("light"):
            r, L = dm
            a, b = c + Vector((-L / 2, 0, 0)), c + Vector((L / 2, 0, 0))
            cyl(nm, a, b, r, MAT["alu_dark"], org, n=32)
            cyl(nm + "_lens", b + Vector((-0.001, 0, 0)), b + Vector((0.003, 0, 0)), r * 0.8, MAT["lamp"], org, n=32)
        elif p["role"] == "ballast":
            box(nm, c, dm, MAT["lead"], org, bev=0.002)
        elif p["role"] == "foam":
            box(nm, c, dm, MAT["foam"], org, bev=0.006)
    for t in R["thrusters"]:
        t200("ROV_" + t["name"], frd(t["pos"]), frd(t["dir"]), org)
    # Lumen-style light beams: two narrow spots ahead (warm), make the vehicle read in the water
    for nm in ("light0", "light1"):
        c = frd(P[nm]["pos"])
        ld = bpy.data.lights.new(nm + "_beam", "SPOT")
        ld.energy, ld.spot_size, ld.spot_blend, ld.shadow_soft_size = 60.0, math.radians(55), 0.6, 0.02
        ld.color = (1.0, 0.88, 0.72)
        lo = bpy.data.objects.new(nm + "_beam", ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.parent = org
        lo.location = c + Vector((0.035, 0, 0))
        lo.rotation_euler = (0, math.radians(90), 0)       # -z of the spot -> +x (forward)
    return root


def demihull(h, fb, nx=90, nz=26):
    """One RoboBoat demihull: wet part from the study's hull family y = B/2 (1-|2x/L|^p)(1-(z/T)^q), and a topside
    whose length grows linearly from the waterline length (1.10 m) to the STL overall length (1.287 m) at the deck."""
    Lw, B, T, p, q, yc = h["L"], h["B"], h["T"], h["p"], h["q"], h["y"]
    Loa = 1.287
    zs = list(T * (1 - np.cos(np.linspace(0, np.pi / 2, nz)))[::-1])          # keel (T) .. waterline (0)
    zs = zs + list(-np.linspace(0, fb, 10)[1:])                                # topside up to the deck
    s = 0.5 * (1 - np.cos(np.linspace(0, np.pi, nx)))
    verts, rings = [], []
    for z in zs:
        Lz = Lw if z >= 0 else Lw + (Loa - Lw) * (-z / fb)
        xs = (s - 0.5) * Lz
        if z >= 0:
            hb = 0.5 * B * np.clip(1 - np.abs(2 * xs / Lz) ** p, 0, None) * max(1 - (z / T) ** q, 0.012)
        else:
            flare = 1.0 + 0.10 * (-z / fb)                                     # slight topside flare
            hb = 0.5 * B * flare * np.clip(1 - np.abs(2 * xs / Lz) ** (p + 0.6 * (-z / fb)), 0, None)
        hb = np.maximum(hb, 0.0015)
        ring = [(x, y, -z) for x, y in zip(xs, hb)] + [(x, -y, -z) for x, y in zip(xs[::-1][1:-1], hb[::-1][1:-1])]
        rings.append(list(range(len(verts), len(verts) + len(ring))))
        verts += ring
    faces = []
    for a, b in zip(rings, rings[1:]):
        n = len(a)
        for j in range(n):
            k = (j + 1) % n
            faces.append((a[j], a[k], b[k], b[j]))
    faces.append(tuple(rings[-1][::-1]))
    faces.append(tuple(rings[0]))
    verts = [(x, y - yc, z) for x, y, z in verts]                              # FRD y -> Blender -y
    return verts, faces


def build_cat(loc, yaw):
    C = V["cat"]
    root = bpy.data.objects.new("CAT", None)
    bpy.context.scene.collection.objects.link(root)
    root.location = Vector(loc)
    root.rotation_euler = (0, 0, yaw)
    fb = C["hull"]["freeboard"]
    for i, h in enumerate(C["hull"]["hulls"]):
        v_, f_ = demihull(h, fb)
        ob = new_obj(f"cat_hull{i}", mesh_from(f"cat_hull{i}", v_, f_), root)
        ob.data.materials.append(MAT["grp_white"])
        ob.data.materials.append(MAT["grp_yellow"])
        for poly in ob.data.polygons:                                         # yellow sheer band + deck
            zc = poly.center.z
            poly.material_index = 1 if zc > 0.62 * fb else 0
        smooth(ob, 50)
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(ob.data)
        bm.free()
    ys = [-h["y"] for h in C["hull"]["hulls"]]
    for xb in (0.30, -0.30):                                                   # aluminium cross beams
        cyl(f"cat_beam{xb}", (xb, min(ys) - 0.06, fb + 0.02), (xb, max(ys) + 0.06, fb + 0.02), 0.019, MAT["alu"], root)
    deck = [p for p in C["prims"] if p["name"] == "deck"][0]
    c, dm = frd(deck["pos"]), deck["dims"]
    box("cat_ebox", c + Vector((0, 0, -0.03)), (dm[0], 0.62 * dm[1], dm[2] - 0.06), MAT["box_grey"], root, bev=0.008)
    box("cat_ebox_lid", c + Vector((0, 0, dm[2] / 2 - 0.05)), (dm[0] + 0.01, 0.62 * dm[1] + 0.01, 0.018),
        MAT["hdpe"], root, bev=0.004)
    top = c.z + dm[2] / 2 - 0.04
    cyl("cat_mast", (-0.12, 0, top), (-0.12, 0, top + 0.32), 0.012, MAT["alu"], root)
    cyl("cat_puck", (-0.12, 0, top + 0.32), (-0.12, 0, top + 0.39), 0.045, MAT["hdpe"], root, n=48)
    box("cat_cam", (0.24, 0, top + 0.05), (0.05, 0.12, 0.04), MAT["hdpe"], root, bev=0.004)
    cyl("cat_led", (0.0, 0.1, top + 0.0), (0.0, 0.1, top + 0.03), 0.01, MAT["green_led"], root)
    for t in C["thrusters"]:
        p = frd(t["pos"])
        t200("CAT_" + t["name"], p, frd(t["dir"]), root)
        box("CAT_" + t["name"] + "_pylon", p + Vector((0, 0, 0.07)), (0.04, 0.012, 0.09), MAT["thr"], root)
    return root


def build_auv(loc, yaw, pitch=0.0):
    U = V["auv"]
    root = bpy.data.objects.new("AUV", None)
    bpy.context.scene.collection.objects.link(root)
    root.location = Vector(loc)
    root.rotation_euler = (0, pitch, yaw)
    x, r = np.asarray(U["x"]), np.asarray(U["r"])
    h = U["hull"]
    Lh = h["a"] + h["b"] + h["c"]
    x_nose = Lh / 2 - h["a"] * 0.75
    x_tail = -Lh / 2 + h["c"] * 0.92
    seams = [Lh / 2 - h["a"], Lh / 2 - h["a"] - 0.30, -Lh / 2 + h["c"]]

    def mi(xc):
        if any(abs(xc - s) < 0.003 for s in seams):
            return 2
        if xc > x_nose or xc < x_tail:
            return 1
        return 0
    # densify stations near seams so bands are crisp
    xs = np.unique(np.concatenate([x, *[np.array([s - 0.003, s + 0.003]) for s in seams]]))[::-1]
    rs = np.interp(xs, x[::-1], r[::-1])
    rs[0] = rs[-1] = 0.0
    revolve("auv_hull", xs, rs, [MAT["auv_yellow"], MAT["auv_grey"], MAT["auv_seam"]], root, n=96, mat_index_fn=mi)
    for f in U["fins"]:
        p = frd(f["pos"])
        ch, sp, tk = f["chord"], f["span"], f["thickness"] * f["chord"]
        root_r = math.hypot(p.y, p.z)
        dirv = Vector((0, p.y, p.z)).normalized()
        cen = Vector((p.x - 0.25 * ch + 0.5 * ch, 0, 0)) + dirv * (root_r - 0.006 + 0.5 * (sp + 0.006))
        dims = (ch, tk, sp + 0.006) if abs(dirv.z) > 0.5 else (ch, sp + 0.006, tk)
        fob = box("auv_" + f["name"], cen, dims, MAT["auv_grey"], root, bev=min(tk * 0.45, 0.004))
        fob.modifiers["bev"].segments = 3
    t = U["thrusters"][0]
    p = frd(t["pos"])
    Dp = t["prop_d"]
    cyl("auv_prop_hub", p + Vector((-0.02, 0, 0)), p + Vector((0.03, 0, 0)), 0.016, MAT["auv_grey"], root, n=32)
    for k in range(3):
        a = 2 * math.pi * k / 3
        bl = box(f"auv_blade{k}", p + Vector((0, 0.5 * 0.5 * Dp * math.cos(a), 0.5 * 0.5 * Dp * math.sin(a))),
                 (0.004, 0.022, 0.45 * Dp), MAT["auv_seam"], root, bev=0.001)
        bl.rotation_euler = (a + math.pi / 2, math.radians(30), 0)
    # prop shroud (guard ring) on two struts
    cyl("auv_shroud", p + Vector((-0.025, 0, 0)), p + Vector((0.02, 0, 0)), 0.5 * Dp + 0.012, MAT["auv_grey"], root,
        n=64, hollow=0.5 * Dp + 0.006)
    for k in range(2):
        a = math.pi / 4 + k * math.pi
        box(f"auv_shroud_strut{k}", p + Vector((0.01, 0.5 * (0.5 * Dp + 0.01) * math.cos(a), 0.5 * (0.5 * Dp + 0.01) *
                                             math.sin(a))), (0.02, 0.004, 0.5 * Dp + 0.01), MAT["auv_grey"], root,
            rot=(a - math.pi / 2, 0, 0))
    return root


# ======================================================================================================== pool + hall
def water_height(X, Y):
    """Calm indoor pool surface: a sum of small directional ripples (mm) plus decaying rings from the catamaran
    hulls and the ROV tether. Purely visual."""
    H = np.zeros_like(X)
    if os.environ.get("HERO_FLAT"):
        return H
    rng = np.random.default_rng(3)
    for k in range(18):
        lam = rng.uniform(0.18, 1.6)
        amp = 0.0011 * (lam / 1.0) ** 0.9
        th = rng.uniform(0, 2 * np.pi)
        kx, ky = 2 * np.pi / lam * np.cos(th), 2 * np.pi / lam * np.sin(th)
        H += amp * np.sin(kx * X + ky * Y + rng.uniform(0, 2 * np.pi))
    for (cx, cy, a0, lam) in RIPPLES:
        Rr = np.hypot(X - cx, Y - cy)
        H += a0 * np.exp(-Rr / 1.6) * np.sin(2 * np.pi * Rr / lam) / np.sqrt(1 + Rr)
    return H


RIPPLES = []
DOME = None


def build_water(x0, x1, y0, y1, dx):
    nx, ny = int(round((x1 - x0) / dx)) + 1, int(round((y1 - y0) / dx)) + 1
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = water_height(X, Y)
    if DOME is not None:                       # over-under: calm water around the dome port
        Rr = np.hypot(X - DOME[0], Y - DOME[1])
        Z *= np.clip((Rr - 0.4) / 1.6, 0, 1) ** 2
    top = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = list(np.stack([a, b, c, d], 1))
    # boundary ring (counter-clockwise seen from above) and its copy on the floor
    ring = list(idx[:, 0]) + list(idx[-1, 1:]) + list(idx[::-1, -1][1:]) + list(idx[0, ::-1][1:-1])
    nb = len(ring)
    bot = top[ring].copy()
    bot[:, 2] = -DEPTH - 0.01
    off = len(top)
    for i in range(nb):
        j = (i + 1) % nb
        faces.append([ring[j], ring[i], off + i, off + j])
    faces.append(list(range(off + nb - 1, off - 1, -1)))
    verts = np.concatenate([top, bot])
    me = bpy.data.meshes.new("water")
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    quads = [f for f in faces if len(f) == 4]
    others = [f for f in faces if len(f) != 4]
    loops = np.concatenate([np.asarray(quads).ravel(), *[np.asarray(f) for f in others]])
    sizes = [4] * len(quads) + [len(f) for f in others]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops.astype(np.int32))
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", starts.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(sizes), bool))
    me.update(calc_edges=True)
    me.validate()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = new_obj("water", me, None, MAT["water"])
    if DOME is not None:
        # hemispherical dome port: an air cavity centred on the lens, so rays cross the interface at normal
        # incidence (no flat-port magnification), and the waterline passes through the lens height
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=DOME[2], location=(DOME[0], DOME[1], 0.0))
        sp = bpy.context.active_object
        sp.hide_render = True
        bo = ob.modifiers.new("dome", "BOOLEAN")
        bo.object, bo.operation, bo.solver = sp, "DIFFERENCE", "EXACT"
    ob.visible_shadow = False        # sun/caustic light reaches the floor; caustics come from the light texture
    return ob


def build_pool():
    hx, hy = L_POOL / 2, W_POOL / 2
    box("pool_floor", (0, 0, -DEPTH - 0.05), (L_POOL, W_POOL, 0.1), MAT["floor"], bev=0)
    H = DEPTH + DECK
    zc = -DEPTH + H / 2
    box("wall_px", (hx + 0.05, 0, zc), (0.1, W_POOL + 0.2, H), MAT["wally"], bev=0)
    box("wall_nx", (-hx - 0.05, 0, zc), (0.1, W_POOL + 0.2, H), MAT["wally"], bev=0)
    box("wall_py", (0, hy + 0.05, zc), (L_POOL + 0.2, 0.1, H), MAT["wallx"], bev=0)
    box("wall_ny", (0, -hy - 0.05, zc), (L_POOL + 0.2, 0.1, H), MAT["wallx"], bev=0)
    # lane lines (FINA-style: 0.25 m dark line, T-bar 1 m long 2 m from the end wall), 5 lanes of 2.4 m
    for k in range(4):
        y = -hy + 2.4 * (k + 1)
        box(f"lane{k}", (0, y, -DEPTH + 0.002), (L_POOL - 4.0, 0.25, 0.004), MAT["lane"], bev=0)
        for s in (1, -1):
            box(f"laneT{k}{s}", (s * (hx - 2.0), y, -DEPTH + 0.002), (0.25, 1.0, 0.004), MAT["lane"], bev=0)
            box(f"wallT{k}{s}", (s * (hx - 0.002), y, -0.3 - 0.5 * (DEPTH - 0.6)), (0.004, 0.25, DEPTH - 0.9),
                MAT["lane"], bev=0)
    # coping and deck
    for nm, c, d in (("cop_px", (hx + 0.2, 0, DECK + 0.02), (0.4, W_POOL + 0.8, 0.08)),
                     ("cop_nx", (-hx - 0.2, 0, DECK + 0.02), (0.4, W_POOL + 0.8, 0.08)),
                     ("cop_py", (0, hy + 0.2, DECK + 0.02), (L_POOL + 0.8, 0.4, 0.08)),
                     ("cop_ny", (0, -hy - 0.2, DECK + 0.02), (L_POOL + 0.8, 0.4, 0.08))):
        box(nm, c, d, MAT["coping"], bev=0.02)
    E = 4.5                       # deck width around the pool
    for nm, c, d in (("deck_px", (hx + E / 2, 0, DECK - 0.1), (E, W_POOL + 2 * E, 0.2)),
                     ("deck_nx", (-hx - E / 2, 0, DECK - 0.1), (E, W_POOL + 2 * E, 0.2)),
                     ("deck_py", (0, hy + E / 2, DECK - 0.1), (L_POOL, E, 0.2)),
                     ("deck_ny", (0, -hy - E / 2, DECK - 0.1), (L_POOL, E, 0.2))):
        box(nm, c, d, MAT["deck"], bev=0)
    # hall
    HX, HY, HZ = hx + E, hy + E, 8.0
    box("hall_px", (HX + 0.1, 0, HZ / 2), (0.2, 2 * HY, HZ), MAT["hall"], bev=0).visible_shadow = False
    box("hall_nx", (-HX - 0.1, 0, HZ / 2), (0.2, 2 * HY, HZ), MAT["hall"], bev=0).visible_shadow = False
    box("hall_py", (0, HY + 0.1, HZ / 2), (2 * HX, 0.2, HZ), MAT["hall"], bev=0).visible_shadow = False
    box("hall_ny", (0, -HY - 0.1, HZ / 2), (2 * HX, 0.2, HZ), MAT["hall"], bev=0).visible_shadow = False
    box("hall_ceil", (0, 0, HZ + 0.1), (2 * HX, 2 * HY, 0.2), MAT["ceil"], bev=0).visible_shadow = False
    for i in range(6):                                           # window band on the +y long wall
        box(f"win{i}", (-HX + (i + 0.5) * 2 * HX / 6, HY - 0.01, 4.6), (2 * HX / 6 - 0.5, 0.02, 3.4),
            MAT["window"], bev=0)
    for i in range(4):                                           # ceiling light panels / skylights
        for j in range(3):
            box(f"panel{i}{j}", (-9 + 6 * i, -6 + 6 * j, HZ - 0.02), (2.2, 1.2, 0.03), MAT["panel"], bev=0)
    for j in range(4):                                           # high window band on the far (-x) end wall
        box(f"winx{j}", (-HX + 0.01, -HY + (j + 0.5) * 2 * HY / 4, 5.2), (0.02, 2 * HY / 4 - 0.6, 2.2),
            MAT["window"], bev=0)
    # life ring on the far end wall (scale cue, colour accent)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.30, minor_radius=0.055, major_segments=64, minor_segments=24,
                                     location=(-HX + 0.08, 2.5, 1.9), rotation=(0, math.radians(90), 0))
    ring = bpy.context.active_object
    ring.data.materials.append(MAT["buoy"])
    smooth(ring, 80)
    box("buoy_hook", (-HX + 0.03, 2.5, 2.25), (0.06, 0.04, 0.1), MAT["rail"], bev=0.005)
    # pool ladder (scale cue) on the -y wall
    for s in (-0.25, 0.25):
        pts = [(3.0 + s, -hy - 0.35, DECK + 0.9), (3.0 + s, -hy - 0.35, DECK + 1.0), (3.0 + s, -hy + 0.05, DECK + 0.9),
               (3.0 + s, -hy + 0.2, 0.0), (3.0 + s, -hy + 0.2, -1.4)]
        tube_path(f"ladder{s}", pts, 0.022, MAT["rail"])
    for k in range(3):
        box(f"rung{k}", (3.0, -hy + 0.12, -0.3 - 0.4 * k), (0.5, 0.1, 0.03), MAT["rail"], bev=0.004)


def tube_path(name, pts, r, mat, smoothc=True):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 4
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS" if smoothc else "POLY")
    sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (*q, 1)
    if smoothc:
        sp.order_u = min(4, len(pts))
        sp.use_endpoint_u = True
        sp.resolution_u = 24
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def eight_path(z):
    xy = np.asarray(V["eight_ref"]["xy"])
    pts = [(float(x), float(-y), z) for x, y in xy[::3]]           # world frame NED-ish y -> Blender -y
    ob = tube_path("eight_reference", pts, float(os.environ.get("HERO_PATHR", "0.008")), MAT["path"], smoothc=False)
    ob.visible_shadow = False
    return ob, xy


# ======================================================================================================== lights
def caustic_light():
    """Daylight through the roof light. Cycles path tracing cannot converge true refractive caustics cheaply, so the
    water surface is invisible to shadow rays and a 'caustic cookie' just above the surface (seen ONLY by shadow
    rays) imprints a caustic network (Voronoi edge distance, two octaves) on the sun: floor caustics, dappled
    light on submerged parts, and light shafts in the scattering water volume all come from the same pattern."""
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy = float(os.environ.get("HERO_SUN", "6.0"))
    ld.angle = math.radians(0.6)
    ld.color = (1.0, 0.96, 0.9)
    ob = bpy.data.objects.new("sun", ld)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_euler = (Vector((0, 0, 0)) - Vector((7.0, 9.0, 46.0))).to_track_quat("-Z", "Y").to_euler()
    m = bpy.data.materials.new("caustic_cookie")
    m.use_nodes = True
    nt, N, Lk = _nodes(m)
    N.remove(N["Principled BSDF"])
    geo = N.new("ShaderNodeNewGeometry")
    pat = None
    for sc, w, dist in ((1 / 0.42, 1.0, 0.07), (1 / 0.19, 0.5, 0.06)):
        no = N.new("ShaderNodeTexNoise")
        no.inputs["Scale"].default_value = sc * 0.6
        no.inputs["Detail"].default_value = 1.5
        Lk.new(geo.outputs["Position"], no.inputs["Vector"])
        mixv = N.new("ShaderNodeVectorMath")
        mixv.operation = "MULTIPLY_ADD"
        mixv.inputs[1].default_value = (0.6 / sc, 0.6 / sc, 0.0)
        Lk.new(no.outputs["Color"], mixv.inputs[0])
        Lk.new(geo.outputs["Position"], mixv.inputs[2])
        vo = N.new("ShaderNodeTexVoronoi")
        vo.feature = "DISTANCE_TO_EDGE"
        vo.inputs["Scale"].default_value = sc
        Lk.new(mixv.outputs[0], vo.inputs["Vector"])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = dist
        mr.inputs["To Min"].default_value = w
        mr.inputs["To Max"].default_value = 0.0
        mr.interpolation_type = "SMOOTHSTEP"
        Lk.new(vo.outputs["Distance"], mr.inputs["Value"])
        if pat is None:
            pat = mr.outputs["Result"]
        else:
            ad = N.new("ShaderNodeMath")
            ad.operation = "ADD"
            ad.use_clamp = True
            Lk.new(pat, ad.inputs[0])
            Lk.new(mr.outputs["Result"], ad.inputs[1])
            pat = ad.outputs[0]
    sc_ = N.new("ShaderNodeMapRange")
    sc_.inputs["To Min"].default_value = float(os.environ.get("HERO_CFLOOR", "0.28"))
    sc_.inputs["To Max"].default_value = 1.0
    Lk.new(pat, sc_.inputs["Value"])
    tr = N.new("ShaderNodeBsdfTransparent")
    Lk.new(sc_.outputs["Result"], tr.inputs["Color"])
    Lk.new(tr.outputs[0], N["Material Output"].inputs["Surface"])
    off = Vector((7.0, 9.0, 46.0)) / 46.0 * 7.8
    hx, hy, m_ = L_POOL / 2 + 0.6, W_POOL / 2 + 0.6, 30.0
    for nm, c, d in (("sky_px", (off.x + hx + m_ / 2, off.y, 7.8), (m_, 2 * (hy + m_), 0.02)),
                     ("sky_nx", (off.x - hx - m_ / 2, off.y, 7.8), (m_, 2 * (hy + m_), 0.02)),
                     ("sky_py", (off.x, off.y + hy + m_ / 2, 7.8), (2 * hx, m_, 0.02)),
                     ("sky_ny", (off.x, off.y - hy - m_ / 2, 7.8), (2 * hx, m_, 0.02))):
        o = box(nm, c, d, MAT["ceil"], bev=0)
        for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                     "visible_volume_scatter"):
            setattr(o, attr, False)
    ck = box("caustic_cookie", (0, 0, 0.03), (L_POOL, W_POOL, 0.0), m, bev=0)
    for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                 "visible_volume_scatter"):
        setattr(ck, attr, False)
    return ob


def area(name, loc, size, energy, color=(1, 1, 1), target=(0, 0, 0)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = size
    ld.energy = energy
    ld.color = color
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    ob.visible_glossy = False
    ob.visible_transmission = False
    return ob


# ======================================================================================================== scene
def setup_render(width, aspect, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 4
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 16
    sc.cycles.transmission_bounces = 16
    sc.cycles.glossy_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.volume_bounces = 1
    sc.cycles.transparent_max_bounces = 16
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = True
    sc.cycles.blur_glossy = 1.0
    sc.cycles.sample_clamp_indirect = 8.0
    sc.render.resolution_x = width
    sc.render.resolution_y = int(round(width / aspect))
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.055, 0.06, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.5
    sc.world = w


def camera(loc, target, lens, shift_y=0.0, dof=None):
    cd = bpy.data.cameras.new("cam")
    cd.lens = lens
    cd.sensor_width = 36
    cd.shift_y = shift_y
    cd.clip_start = 0.02
    ob = bpy.data.objects.new("cam", cd)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if dof:
        cd.dof.use_dof = True
        cd.dof.focus_distance, cd.dof.aperture_fstop = dof
    bpy.context.scene.camera = ob
    return ob


def tether(rov_root, rov_tail_local, deck_pt):
    p0 = rov_root.matrix_world @ rov_tail_local
    surf = Vector((0.5 * (p0.x + deck_pt[0]), 0.5 * (p0.y + deck_pt[1]), 0.0))
    pts = [tuple(p0), tuple(p0 + Vector((0.6, -0.2, -0.15)).normalized() * 0.0 + (p0 - rov_root.location).normalized()
                             * 0.35), (p0.x + (surf.x - p0.x) * 0.45, p0.y + (surf.y - p0.y) * 0.45, p0.z * 0.6 - 0.25),
           (surf.x, surf.y, -0.05), (surf.x + (deck_pt[0] - surf.x) * 0.6, surf.y + (deck_pt[1] - surf.y) * 0.6, 0.0),
           (deck_pt[0], deck_pt[1], DECK + 0.06), (deck_pt[0] + 0.8, deck_pt[1] - 0.3, DECK + 0.03)]
    ob = tube_path("tether", pts, 0.0038, MAT["tether"])
    RIPPLES.append((surf.x, surf.y, 0.0012, 0.12))
    return ob


def main():
    clear()
    setup_render(A.width, A.aspect, A.samples)
    materials()
    xy = np.asarray(V["eight_ref"]["xy"])
    # ---- placements (illustrative). ROV mid-water ON the eight reference path, heading along it.
    target_x = 5.0 if A.variant == "split" else 4.6
    k_rov = int(np.argmin(np.abs(xy[:, 0] - target_x) + 10 * (xy[:, 1] < 0)))
    d = xy[min(k_rov + 1, len(xy) - 1)] - xy[k_rov]
    rov_xy = xy[k_rov]
    z_rov = -1.0
    rov = build_rov((rov_xy[0], -rov_xy[1], z_rov), math.atan2(-d[1], d[0]))
    if A.variant == "split":
        cat_loc, cat_yaw = (3.7, 0.45, 0.0), math.radians(215)
        auv_loc, auv_yaw = (-1.2, -0.3, -1.45), math.radians(100)
    else:
        cat_loc, cat_yaw = (3.4, -2.3, 0.0), math.radians(150)
        auv_loc, auv_yaw = (-5.8, 1.2, -1.7), math.radians(-160)
    cat = build_cat(cat_loc, cat_yaw)
    auv = build_auv(auv_loc, auv_yaw, pitch=math.radians(-3))
    # ripples around the cat hulls (it is holding station: small rings, no wake)
    for s in (1, -1):
        off = Matrix.Rotation(cat_yaw, 3, "Z") @ Vector((0, s * 0.33, 0))
        RIPPLES.append((cat_loc[0] + off.x, cat_loc[1] + off.y, 0.0012, 0.16))
    tail = Vector((-0.28, 0.0, 0.0)) - frd(V["rov"]["cg"])
    if A.variant == "split":
        tether(rov, tail, (7.5, -6.3))
    else:
        tether(rov, tail, (9.0, -3.2))
    build_pool()
    if A.path == 1 or (A.path == -1 and A.variant == "deck"):
        eight_path(z_rov)
    caustic_light()
    area("hall_fill", (0, 0, 7.6), (16, 10), 2500, (1.0, 0.97, 0.93))
    area("window_fill", (0, 10.3, 4.6), (24, 3.4), 1800, (0.8, 0.88, 1.0), target=(0, 0, 0))
    area("end_fill", (12.5, 0, 3.0), (10, 4), 1500, (1.0, 0.97, 0.93), target=(0, 0, 0.5))
    if A.variant == "split":
        # over-under: lens at the waterline, the water body is cut by a flat port 6 cm in front of the camera
        global DOME
        DOME = (7.6, -1.3, 0.3)
        build_water(-L_POOL / 2, L_POOL / 2, -W_POOL / 2, W_POOL / 2, A.wgrid)
        camera((DOME[0], DOME[1], 0.002), (0.0, -1.2, -1.3), 24, shift_y=0.0, dof=None)
    else:
        build_water(-L_POOL / 2, L_POOL / 2, -W_POOL / 2, W_POOL / 2, A.wgrid)
        camera((11.0, -7.4, 3.4), (1.2, -0.6, -1.2), 30)
    if os.environ.get("HERO_CAM"):                                  # debug camera override
        c = [float(v) for v in os.environ["HERO_CAM"].split(",")]
        camera(tuple(c[:3]), tuple(c[3:6]), c[6])
    bpy.context.scene.render.filepath = A.out
    if A.blend:
        bpy.ops.wm.save_as_mainfile(filepath=A.blend, compress=True)
    if os.environ.get("HERO_NORENDER"):
        exec(open("/tmp/hero_dbg.py").read()); return
    bpy.ops.render.render(write_still=True)


main()
