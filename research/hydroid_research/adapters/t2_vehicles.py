"""T2 (Stonefish) vehicle scenarios built from public geometry and mass properties only.

Nothing here reads a hydroid coefficient card (planar.py Theta / M_A) or a HydroGen chain: the hull/frame geometry,
weighed mass and yaw inertia are public measured quantities, and Stonefish derives added mass and drag itself
(geometry-based: per-face Newtonian form drag + skin friction, ellipsoid/cylinder added-mass approximations, Rudder
lift). Actuator layout/gains (thruster positions, bollard-pull thrust, lag, command limits) are the user-measured
actuator spec, the same numbers every tier uses, so tier differences isolate the hydrodynamics.

Sources (geometry):
  * BlueROV2 Heavy: Blue Robotics spec sheet (457 x 575 x 254 mm, 4" electronics tube, 3" battery tube, T200
    thrusters 100 mm dia / 113 mm long, HDPE side panels; frame porosity 0.5 assumed, as in gen/named.py);
    weighed mass 13.665 kg (platform-sub v3 profile). Thruster layout: hydroid planar.bluerov2_heavy() (actuator spec).
  * REMUS 100: Prestero (2001) Myring hull (a, b, c, n, theta, D as in gen/named.remus100_params), m = 30.51 kg,
    Izz = 3.45 kg m^2 (measured mass properties), fin area 0.00665 m^2 per fin, fins 0.638 m aft of the CB.
    Fin lift slope from Helmbold low-aspect-ratio theory with hull reflection (AR_eff = 2 span/chord), not from
    Prestero's coefficient tables.

``viscous`` selects the skin-friction model: "default" = Stonefish's built-in Cf = 0.1 * Cd (as shipped);
"ittc" = Cf from the ITTC-57 line at the vehicle's pool Reynolds number, linearised at pool speed (still geometry
and flow-physics only).
"""
from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RHO = {"rov": 1000.0, "torpedo": 1030.0}


def _obj_write(path, V, F):
    with open(path, "w") as f:
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def cube_obj(path, h=0.01):
    V = np.array([[x, y, z] for z in (-h, h) for y in (-h, h) for x in (-h, h)])
    # vertices: 0..7 = (x,y,z) bits; outward-facing triangles
    F = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (1, 3, 7), (1, 7, 5),
         (3, 2, 6), (3, 6, 7), (2, 0, 4), (2, 4, 6)]
    _obj_write(path, V, F)


def myring_profile(a, b, c, n, theta, D, nx=60):
    """Myring (1976) body of revolution: radius vs axial station from the nose (Prestero 2001 eq. 2.1-2.2)."""
    xs = np.concatenate([a * (1 - np.cos(np.linspace(0, np.pi / 2, nx // 3))),       # cluster at the nose
                         np.linspace(a, a + b, nx // 3)[1:],
                         a + b + np.linspace(0, c, nx // 3 + 1)[1:]])
    r = np.empty_like(xs)
    for i, x in enumerate(xs):
        if x <= a:
            r[i] = 0.5 * D * (1 - ((x - a) / a) ** 2) ** (1.0 / n)
        elif x <= a + b:
            r[i] = 0.5 * D
        else:
            s = x - a - b
            r[i] = 0.5 * D - (3 * D / (2 * c * c) - np.tan(theta) / c) * s * s + (D / c ** 3 - np.tan(theta) / c ** 2) * s ** 3
    r = np.maximum(r, 0.0)
    return xs, r


def revolution_obj(path, xs, r, x_shift, nth=32):
    """Closed triangulated body of revolution about the x axis (x forward, so the nose is at max x)."""
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    V, F = [], []
    rings = []
    for x, rr in zip(xs, r):
        if rr < 1e-6:
            rings.append([len(V)])
            V.append((x_shift - x, 0.0, 0.0))
        else:
            idx = []
            for t in th:
                idx.append(len(V))
                V.append((x_shift - x, rr * np.cos(t), rr * np.sin(t)))
            rings.append(idx)
    if len(rings[-1]) > 1:                       # close the tail with an apex point
        rings.append([len(V)])
        V.append((x_shift - xs[-1] - 1e-4, 0.0, 0.0))
    for A, B in zip(rings[:-1], rings[1:]):
        if len(A) == 1 and len(B) == 1:
            continue
        if len(A) == 1:
            for k in range(nth):
                F.append((A[0], B[(k + 1) % nth], B[k]))
        elif len(B) == 1:
            for k in range(nth):
                F.append((A[k], A[(k + 1) % nth], B[0]))
        else:
            for k in range(nth):
                k2 = (k + 1) % nth
                F.append((A[k], A[k2], B[k2]))
                F.append((A[k], B[k2], B[k]))
    V = np.asarray(V)
    # orientation check: signed volume must be positive (outward normals)
    vol = sum(np.dot(V[i], np.cross(V[j], V[k])) for i, j, k in F) / 6.0
    if vol < 0:
        F = [(i, k, j) for i, j, k in F]
        vol = -vol
    _obj_write(path, V, F)
    return vol


def ittc_cf(U, L, nu_k=1.0e-6):
    Re = max(U * L / nu_k, 1e4)
    return 0.075 / (np.log10(Re) - 2) ** 2


# --------------------------------------------------------------------------------------------------------------- #
HEADER = """<?xml version="1.0"?>
<scenario>
 <environment><ned latitude="0.0" longitude="0.0"/><ocean><water density="{rho}" jerlov="0.2"/><waves height="0.0"/></ocean></environment>
 <materials><material name="Neutral" density="1000.0" restitution="0.5"/><friction_table><friction material1="Neutral" material2="Neutral" static="0.5" dynamic="0.2"/></friction_table></materials>
 <looks><look name="gray" gray="0.5" roughness="0.5"/></looks>
"""


def _thruster(name, xyz, yaw, kf, kr, lag, dia=0.1, zero_order=False):
    rd = ('<rotor_dynamics type="zero_order"/>' if zero_order or lag <= 0 else
          f'<rotor_dynamics type="first_order"><time_constant value="{lag}"/></rotor_dynamics>')
    return f"""  <actuator name="{name}" type="thruster">
   <specs max_setpoint="1.0" inverted_setpoint="false" normalized_setpoint="true"/>
   <propeller diameter="{dia}" right="true"><mesh filename="cube.obj" scale="1.0"/><material name="Neutral"/><look name="gray"/></propeller>
   {rd}
   <thrust_model type="quadratic"><thrust_coeff forward="{kf}" reverse="{kr}"/></thrust_model>
   <origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0.0 0.0 {yaw}"/>
  </actuator>
"""


def _part(name, typ, dims, xyz, rpy, mass, external=True, hydro=None):
    tag = "external_part" if external else "internal_part"
    if typ == "box":
        d = f'<dimensions xyz="{dims[0]} {dims[1]} {dims[2]}"/>'
    elif typ == "cylinder":
        d = f'<dimensions radius="{dims[0]} " height="{dims[1]}"/>'
    else:
        raise ValueError(typ)
    hy = "" if hydro is None else f'<hydrodynamics viscous_drag="{hydro} {hydro} {hydro}"/>'
    return f"""   <{tag} name="{name}" type="{typ}" physics="submerged" buoyant="true">
    {d}<origin xyz="0 0 0" rpy="0 0 0"/><material name="Neutral"/><mass value="{mass}"/>{hy}<look name="gray"/>
    <compound_transform xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="{rpy[0]} {rpy[1]} {rpy[2]}"/>
   </{tag}>
"""


def rov_scenario(viscous="default", zero_order=False):
    """BlueROV2 Heavy as a compound of its main external parts."""
    from hydroid_research import planar as P            # actuator spec only (layout, bollard gains, lag)
    v = P.bluerov2_heavy()
    hp = np.pi / 2
    Cf = None
    if viscous == "ittc":                     # linear-in-v skin friction F = rho*Cf_lin*S*v ~ 0.5 rho Cf U_pool S v
        Cf = 0.5 * ittc_cf(0.3, 0.457) * 0.3
    parts = []
    porous_h = 0.254 * 0.5                    # side panels: 50 % open area (assumed) -> equivalent solid height
    for s, nm in ((1, "PanelS"), (-1, "PanelP")):
        parts.append(_part(nm, "box", (0.457, 0.012, porous_h), (0.0, s * 0.163, 0.0), (0, 0, 0), 0.6, hydro=Cf))
    parts.append(_part("MainTube", "cylinder", (0.057, 0.30), (0.03, 0.0, -0.06), (0, hp, 0), 2.6, hydro=Cf))
    parts.append(_part("BattTube", "cylinder", (0.0445, 0.30), (-0.02, 0.0, 0.07), (0, hp, 0), 1.7, hydro=Cf))
    for s, nm in ((1, "FoamS"), (-1, "FoamP")):
        parts.append(_part(nm, "box", (0.40, 0.09, 0.06), (0.0, s * 0.105, -0.10), (0, 0, 0), 0.25, hydro=Cf))
    B = v.params["B"]
    lay = [(0.1342, 0.098, 0.7431, -0.6691), (0.1342, -0.0973, 0.7431, 0.6691),
           (-0.1534, 0.0969, -0.6691, -0.7431), (-0.1534, -0.0963, -0.6691, 0.7431)]
    for i, (x, y, dx, dy) in enumerate(lay):      # horizontal T200 bodies (drag only)
        yaw = np.arctan2(dy, dx)
        parts.append(_part(f"T200h{i}", "cylinder", (0.05, 0.113), (x, y, 0.0), (0, hp, yaw), 0.344, hydro=Cf))
    for i, (x, y) in enumerate([(0.12, 0.22), (0.12, -0.22), (-0.12, 0.22), (-0.12, -0.22)]):
        parts.append(_part(f"T200v{i}", "cylinder", (0.05, 0.113), (x, y, 0.0), (0, 0, 0), 0.344, hydro=Cf))
    m_ext = 2 * 0.6 + 2.6 + 1.7 + 2 * 0.25 + 8 * 0.344
    m_int = 13.665 - m_ext                       # frame bars, ballast, lights, electronics (internal, no drag)
    parts.append(_part("Ballast", "box", (0.30, 0.25, 0.03), (0.0, 0.0, 0.11), (0, 0, 0), round(m_int, 4),
                       external=False))
    acts = "".join(_thruster(f"T{i}", (x, y, 0.0), np.arctan2(dy, dx), v.params["kf"][i], v.params["kr"][i],
                             v.params["lag"][i], zero_order=zero_order) for i, (x, y, dx, dy) in enumerate(lay))
    body = (' <dynamic name="Vehicle" type="compound" physics="submerged">\n  <base_part>\n' if False else
            ' <dynamic name="Vehicle" type="compound" physics="submerged">\n')
    xml = HEADER.format(rho=RHO["rov"]) + body + "".join(parts) + \
        '  <world_transform xyz="0.0 0.0 5.0" rpy="0.0 0.0 0.0"/>\n' + acts + " </dynamic>\n</scenario>\n"
    return xml


def torpedo_scenario(viscous="default", zero_order=False, outdir=None):
    """REMUS 100: Myring hull mesh (CB at the origin), two rudders, stern propeller."""
    from hydroid_research import planar as P            # actuator spec only (prop gains, lags, rudder limits)
    from hydroid_research.gen import named
    v = P.torpedo()
    pr = named.remus100_params()
    xs, r = myring_profile(pr["a"], pr["b"], pr["c"], pr["n"], pr["theta"], pr["D"])
    L = xs[-1]
    # CB of a body of revolution = volume centroid along x
    w = np.pi * r ** 2
    xcb = np.trapezoid(w * xs, xs) / np.trapezoid(w, xs)
    outdir = outdir or os.path.join(HERE, "stonefish", "scn")
    os.makedirs(outdir, exist_ok=True)
    vol = revolution_obj(os.path.join(outdir, "remus_hull.obj"), xs, r, x_shift=xcb)
    Cf = None
    if viscous == "ittc":
        Cf = 0.5 * ittc_cf(1.0, L) * 1.0
    hy = "" if Cf is None else f'<hydrodynamics viscous_drag="{Cf} {Cf} {Cf}"/>'
    span, chord = pr["fin_span"], pr["fin_chord"]
    area = span * chord
    AR = 2 * span / chord
    cla = 2 * np.pi * AR / (2 + np.sqrt(AR ** 2 + 4))       # Helmbold
    x_fin = -0.638
    rate = 0.0 if zero_order else 3.5           # rad/s servo slew (assumed); 0 = instantaneous
    rud = ""
    for s, nm in ((1, "RudderU"), (-1, "RudderL")):
        rud += f"""  <actuator name="{nm}" type="rudder">
   <specs lift_coeff="{cla:.4f}" drag_coeff="0.1" max_angle="{float(v.cmd_hi[1])}" area="{area:.6f}" stall_angle="0.45" max_angular_rate="{rate}" inverted="false"/>
   <visual><mesh filename="cube.obj" scale="1.0"/><material name="Neutral"/><look name="gray"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
   <origin xyz="{x_fin} 0.0 {s * 0.12}" rpy="0.0 0.0 0.0"/>
  </actuator>
"""
    prop = _thruster("Prop", (-(L - xcb) - 0.02, 0.0, 0.0), 0.0, v.params["kf"][0], v.params["kr"][0],
                     v.params["lag"][0], dia=0.1, zero_order=zero_order)
    xml = HEADER.format(rho=RHO["torpedo"]) + f""" <dynamic name="Vehicle" type="model" physics="submerged" buoyant="true">
  <physical><mesh filename="remus_hull.obj" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
  <material name="Neutral"/><mass value="30.51"/><inertia xyz="0.177 3.45 3.45"/>{hy}<look name="gray"/>
  <world_transform xyz="0.0 0.0 5.0" rpy="0.0 0.0 0.0"/>
{prop}{rud} </dynamic>
</scenario>
"""
    return xml, dict(L=float(L), xcb=float(xcb), vol=float(vol), fin_cla=float(cla), fin_area=float(area))


def write_scenario(family, viscous="default", zero_order=False, outdir=None):
    outdir = outdir or os.path.join(HERE, "stonefish", "scn")
    os.makedirs(outdir, exist_ok=True)
    cube_obj(os.path.join(outdir, "cube.obj"))
    info = {}
    if family == "rov":
        xml = rov_scenario(viscous, zero_order)
    elif family == "torpedo":
        xml, info = torpedo_scenario(viscous, zero_order, outdir)
    else:
        raise ValueError(f"T2 family {family!r} not built (rov, torpedo)")
    path = os.path.join(outdir, f"{family}_{viscous}{'_zo' if zero_order else ''}.scn")
    with open(path, "w") as f:
        f.write(xml)
    return path, info
