"""Aetheria — Stylized Floating Sky Sanctuary Island Diorama (Karv Showcase).

Run via:
  karv run floating_island.py --local --projects-dir <dir>
"""

import karv
import math

# ---------------------------------------------------------------------------
# Deterministic noise & spatial helpers
# ---------------------------------------------------------------------------

def _hash2(x, z, seed=1):
    n = math.sin(x * 127.1 + z * 311.7 + seed * 74.7) * 43758.5453123
    return n - math.floor(n)


def fbm2(x, z, seed=1, octaves=3):
    val = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        px = x * freq
        pz = z * freq
        ix = math.floor(px)
        iz = math.floor(pz)
        fx = px - ix
        fz = pz - iz
        ux = fx * fx * (3.0 - 2.0 * fx)
        uz = fz * fz * (3.0 - 2.0 * fz)
        a = _hash2(ix, iz, seed + i * 17)
        b = _hash2(ix + 1, iz, seed + i * 17)
        c = _hash2(ix, iz + 1, seed + i * 17)
        d = _hash2(ix + 1, iz + 1, seed + i * 17)
        n = (a * (1.0 - ux) + b * ux) * (1.0 - uz) + (c * (1.0 - ux) + d * ux) * uz
        val += (n * 2.0 - 1.0) * amp
        norm += amp
        amp *= 0.5
        freq *= 2.05
    return val / norm if norm else 0.0


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# Global layout anchors (single source of truth!)
WF_THETA = 1.323  # atan2(0.95, 0.24)
TERRACE_CX, TERRACE_CZ = -0.26, -0.26
TERRACE_TOP_Y = 0.455
STAIR_DIR = 1.48
POND_CX, POND_CZ = 0.26, 0.16
WATER_LEVEL = 0.232
BRIDGE_CX, BRIDGE_CZ = 0.24, 0.58


def island_radius(theta, scale=1.0):
    r = (
        1.07
        + 0.08 * math.cos(theta * 2.0 - 0.35)
        + 0.065 * math.sin(theta * 3.0 + 0.65)
        + 0.04 * math.cos(theta * 5.0 - 1.0)
        + 0.02 * math.sin(theta * 7.0 + 0.4)
    )
    d_wf = math.atan2(math.sin(theta - WF_THETA), math.cos(theta - WF_THETA))
    notch = 0.075 * math.exp(-(d_wf * d_wf) / 0.06)
    d_tw = math.atan2(math.sin(theta + 2.35), math.cos(theta + 2.35))
    bulge = 0.065 * math.exp(-(d_tw * d_tw) / 0.28)
    return (r - notch + bulge) * scale


def stream_center_x(z):
    return 0.24 + 0.04 * math.sin((z - 0.16) * 4.5) - 0.02 * smoothstep(0.55, 0.95, z)


def water_carve_depth(x, z):
    dx = (x - POND_CX) / 0.265
    dz = (z - POND_CZ) / 0.235
    d_pond = math.sqrt(dx * dx + dz * dz)
    pond_c = 1.0 - smoothstep(0.58, 1.06, d_pond)
    if z > 0.12:
        sx = stream_center_x(z)
        half_w = 0.105 + 0.03 * smoothstep(0.75, 0.98, z)
        d_st = abs(x - sx) / half_w
        st_c = (1.0 - smoothstep(0.55, 1.08, d_st)) * smoothstep(0.12, 0.26, z)
    else:
        st_c = 0.0
    return max(pond_c, st_c)


def terrain_y(x, z):
    th = math.atan2(z, x)
    r = math.sqrt(x * x + z * z)
    rmax = island_radius(th, 1.0)
    rn = clamp(r / max(0.001, rmax), 0.0, 1.2)
    y = 0.248 + 0.022 * fbm2(x * 1.9, z * 1.9, seed=65, octaves=3)
    bluff_left = 0.058 * math.exp(-((x + 0.66) ** 2 / 0.16 + (z - 0.12) ** 2 / 0.20))
    bluff_back = 0.068 * math.exp(-((x + 0.12) ** 2 / 0.32 + (z + 0.64) ** 2 / 0.16))
    bluff_right = 0.062 * math.exp(-((x - 0.72) ** 2 / 0.14 + (z - 0.06) ** 2 / 0.20))
    y += bluff_left + bluff_back + bluff_right
    landing = math.exp(-((x + 0.18) ** 2 / 0.10 + (z - 0.56) ** 2 / 0.08))
    y = y * (1.0 - 0.65 * landing) + 0.252 * (0.65 * landing)
    rim_drop = smoothstep(0.86, 1.04, rn)
    y -= 0.048 * rim_drop
    carve = water_carve_depth(x, z)
    y -= 0.105 * carve
    return y


def basis_from_yaw(yaw_rad):
    return (math.cos(yaw_rad), math.sin(yaw_rad)), (-math.sin(yaw_rad), math.cos(yaw_rad))


def local_to_world(origin, fwd, right, f_off, r_off, y_off):
    return [
        origin[0] + fwd[0] * f_off + right[0] * r_off,
        origin[1] + y_off,
        origin[2] + fwd[1] * f_off + right[1] * r_off,
    ]


def yaw_deg_for_fwd(fwd):
    return math.degrees(math.atan2(fwd[0], fwd[1]))


def make_oriented_box(name, origin, fwd, right, f_off, r_off, y_off, size_f_y_r,
                      color, group, bevel=0.0, rot_extra=None):
    pos = local_to_world(origin, fwd, right, f_off, r_off, y_off)
    ry = yaw_deg_for_fwd(fwd)
    rot = [0.0, ry, 0.0] if rot_extra is None else [rot_extra[0], ry + rot_extra[1], rot_extra[2]]
    karv.add_part(
        name=name, kind="box",
        size=[size_f_y_r[2], size_f_y_r[1], size_f_y_r[0]],
        pos=pos, rot=rot, group=group, color=color, flat=True,
    )
    if bevel > 0.0:
        karv.bevel(part=name, width=bevel, segments=1)
    return name


def make_mossy_boulder(name, pos, radii, rot=(0, 0, 0), seed=1, group="nature"):
    karv.add_part(
        name=name, kind="icosphere", radius=1.0, subdiv=2, scale=radii,
        pos=pos, rot=list(rot), group=group, color="#837a6c", flat=True,
    )
    karv.displace_detail(part=name, detail_type="rock", scale=4.2, strength=min(radii) * 0.44, seed=seed)
    # Chisel subtle flat top shelf so boulders read as angular slate rocks, never smooth eggs!
    karv.sculpt(part=name, brush="flatten", pos=[pos[0], pos[1] + radii[1] * 0.85, pos[2]],
                radius=max(radii) * 1.4, strength=0.38)
    karv.paint_fill(part=name, color="#9e9482", color2="#464442", mix_mode="noise",
                    noise_freq=5.0, jitter=0.045, seed=seed)
    karv.paint_fill(part=name, color="#589e3e", color2="#396e2c", mix_mode="normal",
                    normal_dir=[0, 1, 0], min_dot=0.45, max_dot=1.0, strength=0.72, seed=seed + 5)
    karv.paint_wear(part=name, cavity_color="#211e1a", cavity_strength=0.48, edge_color="#c9bfb0", edge_strength=0.22)
    karv.set_material(part=name, preset="stone", bump_type="rock", bump_scale=16.0, bump_strength=0.52, roughness=0.88)


# ---------------------------------------------------------------------------
# Stage 1: Floating Island Core, Seamless Meadow, Terrace, Roots & Crystals
# ---------------------------------------------------------------------------

def make_mini_islet(name, center, rx, rz, depth, seed=10, group="islets"):
    cx, cy, cz = center
    sides = 14
    rings = []
    profile = [
        (0.06, -depth, 0.14),
        (0.28, -depth * 0.72, 0.24),
        (0.62, -depth * 0.36, 0.20),
        (0.92, -depth * 0.10, 0.12),
        (0.98, 0.02, 0.08),
    ]
    for r_s, dy, jitter_s in profile:
        ring = []
        for i in range(sides):
            th = (2.0 * math.pi * i) / sides
            n = 1.0 + jitter_s * fbm2(math.cos(th) * 1.8, math.sin(th) * 1.8 + dy * 2.0, seed=seed)
            ox = cx + 0.025 * (-dy / depth) * math.sin(seed + dy * 5.0)
            oz = cz + 0.025 * (-dy / depth) * math.cos(seed * 1.3 + dy * 4.0)
            ring.append([ox + math.cos(th) * rx * r_s * n, cy + dy, oz + math.sin(th) * rz * r_s * n])
        rings.append(ring)
    karv.loft(name=name, rings=rings, sides=sides, cap_bottom=True, cap_top=True,
              group=group, color="#6d5648", flat=True)
    karv.paint_fill(part=name, color="#92694c", color2="#3d434e", mix_mode="height", jitter=0.04, seed=seed)
    karv.paint_wear(part=name, cavity_color="#1d1a19", cavity_strength=0.45, edge_color="#b0967e", edge_strength=0.22)
    karv.set_material(part=name, preset="stone", bump_type="rock", bump_scale=16.0, bump_strength=0.5, roughness=0.90)

    cap_rings = []
    cap_prof = [
        (0.97, -0.022, 0.09),
        (1.09, 0.004, 0.08),
        (1.04, 0.048, 0.07),
        (0.70, 0.074, 0.05),
        (0.20, 0.082, 0.03),
    ]
    for r_s, dy, js in cap_prof:
        ring = []
        for i in range(sides):
            th = (2.0 * math.pi * i) / sides
            n = 1.0 + js * fbm2(math.cos(th) * 1.8, math.sin(th) * 1.8, seed=seed + 5)
            ring.append([cx + math.cos(th) * rx * r_s * n, cy + dy, cz + math.sin(th) * rz * r_s * n])
        cap_rings.append(ring)
    cap_name = name + "_grass"
    karv.loft(name=cap_name, rings=cap_rings, sides=sides, cap_bottom=True, cap_top=True,
              group=group, color="#4f9642", flat=False)
    karv.paint_fill(part=cap_name, color="#67b547", color2="#2c6930", mix_mode="noise",
                    noise_freq=5.0, jitter=0.02, per_face=False, seed=seed + 9)
    karv.set_material(part=cap_name, preset="matte", roughness=0.92, subsurface=0.14)

    c_name = name + "_crystal"
    karv.add_part(
        name=c_name, kind="gem", radius=min(rx, rz) * 0.28, height=depth * 0.62,
        sides=6, rings=2, pos=[cx + 0.012, cy - depth * 0.94, cz - 0.01],
        rot=[168.0, seed * 23.0, 14.0], group="crystals", color="#36f5e4", flat=True,
    )
    karv.set_material(part=c_name, preset="gem", emissive="#2ae8d8", emissive_strength=2.6,
                      roughness=0.14, clearcoat=0.9, ior=1.56)

    r_name = name + "_root"
    karv.tube(
        name=r_name,
        points=[
            [cx - rx * 0.60, cy - 0.01, cz + rz * 0.22, 0.016],
            [cx - rx * 0.66, cy - depth * 0.35, cz + rz * 0.30, 0.011],
            [cx - rx * 0.50, cy - depth * 0.68, cz + rz * 0.26, 0.006],
            [cx - rx * 0.45, cy - depth * 0.95, cz + rz * 0.34, 0.002],
        ],
        sides=6, samples=10, group="roots", color="#5c3d28", flat=False,
    )
    karv.set_material(part=r_name, preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.4, roughness=0.88)


def build_island_base():
    sides = 40
    strata = [
        (-1.08, 0.04, 0.03, -0.04, 0.22),
        (-0.92, 0.17, 0.04, -0.05, 0.26),
        (-0.74, 0.31, 0.02, -0.03, 0.25),
        (-0.56, 0.47, -0.01, 0.00, 0.24),
        (-0.40, 0.59, -0.01, 0.02, 0.26),
        (-0.26, 0.72, 0.01, 0.01, 0.20),
        (-0.12, 0.85, 0.00, 0.00, 0.17),
        (0.01, 0.96, 0.00, 0.00, 0.11),
        (0.11, 1.00, 0.00, 0.00, 0.07),
        (0.19, 0.95, 0.00, 0.00, 0.05),
    ]
    rings = []
    for y, sc, ox, oz, amp in strata:
        ring = []
        for i in range(sides):
            th = (2.0 * math.pi * i) / sides
            base_r = island_radius(th, sc)
            fin = (
                0.10 * math.cos(th * 5.0 + y * 1.4)
                + 0.08 * math.sin(th * 9.0 - y * 2.8)
                + 0.045 * math.cos(th * 13.0 + y * 4.0)
            )
            noise = fbm2(math.cos(th) * 2.6 + y * 1.4, math.sin(th) * 2.6 - y * 1.2, seed=42, octaves=3)
            r = max(0.025, base_r * (1.0 + amp * (0.48 * noise + 0.52 * fin)))
            d_wf = math.atan2(math.sin(th - WF_THETA), math.cos(th - WF_THETA))
            if y > -0.35:
                r -= 0.065 * math.exp(-(d_wf * d_wf) / 0.04) * ((y + 0.35) / 0.54)
            dy = 0.028 * fbm2(math.cos(th) * 3.0, math.sin(th) * 3.0, seed=77 + int(y * 10)) if -0.95 < y < 0.12 else 0.0
            ring.append([ox + math.cos(th) * r, y + dy, oz + math.sin(th) * r])
        rings.append(ring)

    karv.loft(name="island_rock_main", rings=rings, sides=sides, cap_bottom=True, cap_top=True,
              group="terrain", color="#876348", flat=True)
    karv.displace_detail(part="island_rock_main", detail_type="rock", scale=5.5, strength=0.028, seed=11)
    karv.paint_fill(part="island_rock_main", color="#a3724b", color2="#384050", mix_mode="height",
                    noise_freq=4.0, jitter=0.045, hue_jitter=0.02, sat_jitter=0.06, seed=21)
    karv.paint_fill(part="island_rock_main", color="#506c3f", color2="#7a644b", mix_mode="noise",
                    noise_freq=5.2, jitter=0.04, box_min=[-1.4, 0.02, -1.4], box_max=[1.4, 0.24, 1.4],
                    strength=0.68, seed=33)
    karv.paint_wear(part="island_rock_main", cavity_color="#1b161a", cavity_strength=0.58,
                    edge_color="#c1a282", edge_strength=0.28)
    karv.set_material(part="island_rock_main", preset="stone", bump_type="rock", bump_scale=13.0,
                      bump_strength=0.62, roughness=0.90)

    spur_specs = [
        (0.55, -0.82, 0.08, 0.44, 0.20, 0.22, 101),
        (1.88, -0.78, 0.09, 0.46, 0.21, 0.20, 102),
        (2.65, -0.74, 0.11, 0.50, 0.24, 0.20, 103),
        (-2.45, -0.70, 0.12, 0.50, 0.23, 0.20, 104),
        (-1.45, -0.80, 0.09, 0.46, 0.22, 0.21, 105),
        (-0.55, -0.76, 0.10, 0.48, 0.22, 0.20, 106),
        (0.05, -0.66, 0.12, 0.56, 0.20, 0.19, 107),
        (3.05, -0.62, 0.13, 0.58, 0.21, 0.19, 108),
    ]
    for idx, (th, y_bot, y_top, rf, wr, wz, seed) in enumerate(spur_specs):
        s_sides = 10
        s_rings = []
        base_rad = island_radius(th, rf)
        cx0, cz0 = math.cos(th) * base_rad, math.sin(th) * base_rad
        for frac, s_rad, pull_in in [
            (0.0, 0.06, -0.05), (0.28, 0.42, -0.01), (0.58, 0.88, 0.04),
            (0.84, 1.02, 0.18), (1.00, 0.72, 0.42),
        ]:
            yy = y_bot + (y_top - y_bot) * frac
            cx = cx0 * (1.0 - pull_in)
            cz = cz0 * (1.0 - pull_in)
            ring = []
            for k in range(s_sides):
                ang = (2.0 * math.pi * k) / s_sides
                n = 1.0 + 0.24 * fbm2(math.cos(ang) * 2.0, math.sin(ang) * 2.0 + frac * 3.0, seed=seed)
                ring.append([cx + math.cos(ang) * wr * s_rad * n, yy, cz + math.sin(ang) * wz * s_rad * n])
            s_rings.append(ring)
        pname = f"cliff_rib_{idx:02d}"
        karv.loft(name=pname, rings=s_rings, sides=s_sides, cap_bottom=True, cap_top=True,
                  group="terrain", color="#6d5648", flat=True)
        karv.paint_fill(part=pname, color="#9a6e4b", color2="#353c4a", mix_mode="height", jitter=0.045, seed=seed)
        karv.paint_wear(part=pname, cavity_color="#1b161a", cavity_strength=0.52, edge_color="#b89878", edge_strength=0.22)
        karv.set_material(part=pname, preset="stone", bump_type="rock", bump_scale=15.0, bump_strength=0.55, roughness=0.90)

    # Seamless sculpted overhanging grass meadow — higher mesh density eliminates shadow-terminator facets!
    g_sides = 64
    g_rings = []
    rim_layers = [
        (0.95, 0.115, True), (1.035, 0.150, True), (1.058, 0.188, True), (1.045, 0.212, True),
        (1.01, None, False), (0.95, None, False), (0.87, None, False),
        (0.79, None, False), (0.70, None, False), (0.61, None, False),
        (0.52, None, False), (0.43, None, False), (0.34, None, False),
        (0.25, None, False), (0.16, None, False), (0.08, None, False),
        (0.03, None, False),
    ]
    for sc, fixed_y, is_lip in rim_layers:
        ring = []
        for i in range(g_sides):
            th = (2.0 * math.pi * i) / g_sides
            r = island_radius(th, sc)
            x = math.cos(th) * r
            z = math.sin(th) * r
            if is_lip:
                droop = -0.042 * (0.5 + 0.5 * math.sin(th * 9.0 + 0.4)) - 0.022 * (0.5 + 0.5 * math.cos(th * 14.0))
                d_wf = math.atan2(math.sin(th - WF_THETA), math.cos(th - WF_THETA))
                wf_dip = -0.038 * math.exp(-(d_wf * d_wf) / 0.045)
                y = fixed_y + droop + wf_dip
            else:
                y = terrain_y(x, z)
            ring.append([x, y, z])
        g_rings.append(ring)

    karv.loft(name="grass_meadow", rings=g_rings, sides=g_sides, cap_bottom=True, cap_top=True,
              group="terrain", color="#56ad45", flat=False)
    karv.shade(part="grass_meadow", flat=False)
    karv.paint_fill(part="grass_meadow", color="#6ec445", color2="#2b7530", mix_mode="noise",
                    noise_freq=2.6, jitter=0.015, hue_jitter=0.02, sat_jitter=0.04, per_face=False, seed=51)
    karv.paint_fill(part="grass_meadow", color="#8ed44c", color2="#4aa33c", mix_mode="height",
                    jitter=0.01, strength=0.28, per_face=False, seed=55)
    karv.paint_fill(part="grass_meadow", color="#235754", color2="#2e6b66", mix_mode="noise",
                    noise_freq=6.0, box_min=[0.04, 0.08, -0.06], box_max=[0.44, 0.198, 0.96],
                    strength=0.92, per_face=False, seed=57)
    karv.paint_fill(part="grass_meadow", color="#41632c", color2="#27401d", mix_mode="normal",
                    normal_dir=[0, -1, 0], min_dot=0.25, max_dot=1.0, strength=0.68, per_face=False, seed=52)
    karv.set_material(part="grass_meadow", preset="matte", roughness=0.92, subsurface=0.14)

    # Raised sanctuary stone terrace
    t_sides = 24
    t_rings = []
    for y, r in [(0.19, 0.56), (0.31, 0.53), (0.42, 0.505), (TERRACE_TOP_Y, 0.515)]:
        ring = []
        for i in range(t_sides):
            th = (2.0 * math.pi * i) / t_sides
            n = 1.0 + 0.04 * math.sin(th * 3.0 + 0.5) + 0.025 * math.cos(th * 5.0)
            ring.append([TERRACE_CX + math.cos(th) * r * n, y, TERRACE_CZ + math.sin(th) * r * n])
        t_rings.append(ring)
    karv.loft(name="terrace_wall", rings=t_rings, sides=t_sides, cap_bottom=True, cap_top=True,
              group="sanctuary", color="#a99d8b", flat=True)
    karv.paint_fill(part="terrace_wall", color="#c6b8a2", color2="#6d665a", mix_mode="noise",
                    noise_freq=7.0, jitter=0.04, seed=301)
    karv.paint_wear(part="terrace_wall", cavity_color="#2a2822", cavity_strength=0.48,
                    edge_color="#e0d5c0", edge_strength=0.24)
    karv.set_material(part="terrace_wall", preset="brick", bump_type="brick", bump_scale=18.0, bump_strength=0.50, roughness=0.86)

    for i in range(18):
        th = (2.0 * math.pi * i) / 18.0
        d = math.atan2(math.sin(th - STAIR_DIR), math.cos(th - STAIR_DIR))
        if abs(d) < 0.34:
            continue
        n = 1.0 + 0.04 * math.sin(th * 3.0 + 0.5) + 0.025 * math.cos(th * 5.0)
        bx = TERRACE_CX + math.cos(th) * 0.512 * n
        bz = TERRACE_CZ + math.sin(th) * 0.512 * n
        fwd, right = basis_from_yaw(th)
        bname = make_oriented_box(f"terrace_coping_{i:02d}", [bx, 0.464, bz], fwd, right,
                                  0.0, 0.0, 0.0, [0.11, 0.046, 0.145], "#cbbda8", "sanctuary", bevel=0.007)
        karv.paint_fill(part=bname, color="#d6c8b2", color2="#8e8372", mix_mode="random", jitter=0.035, seed=320 + i)
        karv.set_material(part=bname, preset="stone", bump_type="rock", bump_scale=18.0, bump_strength=0.38, roughness=0.84)

    karv.add_part(
        name="terrace_plaza", kind="cylinder", r_bot=0.46, r_top=0.46, height=0.026, sides=24,
        pos=[TERRACE_CX, TERRACE_TOP_Y + 0.002, TERRACE_CZ], group="sanctuary", color="#c6b9a2", flat=True,
    )
    karv.paint_fill(part="terrace_plaza", color="#d6c9b2", color2="#76855b", mix_mode="noise",
                    noise_freq=5.5, jitter=0.035, seed=340)
    karv.set_material(part="terrace_plaza", preset="stone", bump_type="brick", bump_scale=16.0, bump_strength=0.35, roughness=0.84)

    s_fwd, s_right = basis_from_yaw(STAIR_DIR)
    for s_i in range(6):
        dist = 0.50 + s_i * 0.068
        sy = 0.435 - s_i * 0.032
        sx = TERRACE_CX + s_fwd[0] * dist
        sz = TERRACE_CZ + s_fwd[1] * dist
        sname = make_oriented_box(f"terrace_step_{s_i:02d}", [sx, sy, sz], s_fwd, s_right,
                                  0.0, 0.0, 0.0, [0.095, 0.046, 0.255 - s_i * 0.004], "#c7bba6", "sanctuary", bevel=0.007)
        karv.paint_fill(part=sname, color="#d4c6b0", color2="#8b8071", mix_mode="noise",
                        noise_freq=8.0, jitter=0.03, seed=360 + s_i)
        karv.set_material(part=sname, preset="stone", bump_type="rock", bump_scale=20.0, bump_strength=0.38, roughness=0.84)

    for side_s, tag in [(-1.0, "L"), (1.0, "R")]:
        pts = []
        for k in range(4):
            dist = 0.47 + k * 0.135
            sy = 0.448 - k * 0.056
            px = TERRACE_CX + s_fwd[0] * dist + s_right[0] * side_s * 0.15
            pz = TERRACE_CZ + s_fwd[1] * dist + s_right[1] * side_s * 0.15
            pts.append([px, sy, pz, 0.038, 0.056])
        wname = f"step_wall_{tag}"
        karv.tube(name=wname, points=pts, sides=6, samples=8, profile="circle",
                  group="sanctuary", color="#b4a690", flat=True)
        karv.paint_fill(part=wname, color="#c9bba4", color2="#7a7265", mix_mode="noise", noise_freq=7.0, jitter=0.03, seed=370)
        karv.set_material(part=wname, preset="stone", bump_type="rock", bump_scale=18.0, bump_strength=0.42, roughness=0.85)

    path_stones = [
        (-0.14, 0.62, 0.085, 0.068, 12),
        (-0.02, 0.59, 0.080, 0.062, -14),
        (-0.28, 0.68, 0.076, 0.060, 26),
        (-0.42, 0.66, 0.078, 0.062, -18),
        (-0.55, 0.58, 0.074, 0.058, 35),
        (-0.62, 0.46, 0.068, 0.054, 15),
        (0.49, 0.58, 0.082, 0.064, -8),
        (0.61, 0.53, 0.076, 0.058, 30),
        (0.69, 0.43, 0.074, 0.056, -20),
        (0.70, 0.30, 0.068, 0.052, 18),
        (-0.34, 0.44, 0.074, 0.058, 40),
        (-0.46, 0.33, 0.072, 0.056, -12),
        (-0.54, 0.20, 0.068, 0.054, 22),
    ]
    for i, (px, pz, rx, rz, yaw) in enumerate(path_stones):
        py = terrain_y(px, pz) + 0.014
        pname = f"flagstone_{i:02d}"
        karv.add_part(
            name=pname, kind="cylinder", r_bot=1.0, r_top=0.92, height=0.044, sides=7,
            scale=[rx, 1.0, rz], pos=[px, py, pz], rot=[0.0, yaw, 0.0],
            group="sanctuary", color="#c8bca6", flat=True,
        )
        karv.bevel(part=pname, width=0.006, segments=1)
        karv.paint_fill(part=pname, color="#d8cbb6", color2="#8e8a74", mix_mode="noise",
                        noise_freq=9.0, jitter=0.04, seed=400 + i)
        karv.set_material(part=pname, preset="stone", bump_type="rock", bump_scale=20.0, bump_strength=0.35, roughness=0.84)


def build_islets_roots_crystals():
    make_mini_islet("islet_left", [-1.22, -0.24, -0.06], 0.20, 0.16, 0.44, seed=11)
    make_mini_islet("islet_right", [1.10, -0.32, 0.30], 0.17, 0.14, 0.40, seed=22)
    make_mini_islet("islet_back", [0.70, -0.16, -1.04], 0.15, 0.12, 0.34, seed=33)

    root_paths = [
        [[-0.95, 0.15, 0.36, 0.032], [-1.04, -0.06, 0.42, 0.022], [-0.94, -0.32, 0.36, 0.013], [-0.82, -0.56, 0.28, 0.005]],
        [[-0.86, 0.13, 0.54, 0.028], [-0.92, -0.12, 0.62, 0.019], [-0.79, -0.38, 0.54, 0.010], [-0.68, -0.60, 0.45, 0.003]],
        [[-0.64, 0.12, 0.80, 0.028], [-0.68, -0.16, 0.86, 0.019], [-0.56, -0.44, 0.74, 0.010], [-0.46, -0.70, 0.62, 0.003]],
        [[0.78, 0.13, 0.66, 0.030], [0.87, -0.10, 0.72, 0.020], [0.76, -0.38, 0.62, 0.011], [0.64, -0.64, 0.50, 0.004]],
        [[0.98, 0.14, 0.18, 0.028], [1.06, -0.08, 0.16, 0.018], [0.96, -0.34, 0.12, 0.009], [0.82, -0.60, 0.08, 0.003]],
        [[0.90, 0.13, -0.46, 0.026], [0.96, -0.14, -0.50, 0.017], [0.80, -0.42, -0.44, 0.009], [0.68, -0.68, -0.34, 0.003]],
        [[0.46, 0.12, -0.88, 0.028], [0.50, -0.18, -0.94, 0.018], [0.36, -0.46, -0.82, 0.010], [0.26, -0.74, -0.68, 0.003]],
        [[-0.36, 0.13, -0.92, 0.030], [-0.42, -0.12, -0.98, 0.020], [-0.30, -0.42, -0.84, 0.011], [-0.20, -0.68, -0.70, 0.004]],
        [[-0.98, 0.14, -0.34, 0.028], [-1.06, -0.10, -0.38, 0.018], [-0.90, -0.36, -0.30, 0.010], [-0.74, -0.62, -0.22, 0.003]],
        [[-0.22, -0.56, 0.18, 0.022], [-0.28, -0.82, 0.24, 0.012], [-0.18, -1.08, 0.16, 0.004]],
        [[0.26, -0.62, -0.16, 0.020], [0.32, -0.86, -0.22, 0.011], [0.22, -1.12, -0.14, 0.003]],
        [[-0.08, -0.74, -0.24, 0.018], [-0.02, -0.98, -0.30, 0.010], [-0.10, -1.20, -0.22, 0.003]],
    ]
    for i, pts in enumerate(root_paths):
        rname = f"root_{i:02d}"
        karv.tube(name=rname, points=pts, sides=7, samples=14, group="roots", color="#5e3e28", flat=False)
        karv.paint_fill(part=rname, color="#734d33", color2="#382417", mix_mode="height", jitter=0.04, seed=500 + i)
        karv.set_material(part=rname, preset="wood", bump_type="wood_grain", bump_scale=20.0, bump_strength=0.45, roughness=0.88)

    crystals = [
        ([0.08, -0.98, 0.06], [174, 15, 8], 0.095, 0.40),
        ([-0.08, -0.88, 0.16], [150, -24, -20], 0.072, 0.30),
        ([0.22, -0.84, -0.10], [156, 40, 22], 0.064, 0.27),
        ([0.00, -0.90, -0.16], [164, -10, -26], 0.052, 0.22),
        ([-0.46, -0.58, 0.44], [132, 22, -32], 0.086, 0.34),
        ([-0.34, -0.56, 0.52], [148, -16, -16], 0.058, 0.24),
        ([-0.58, -0.46, 0.32], [128, 48, -36], 0.050, 0.21),
        ([0.48, -0.44, 0.50], [138, -32, 28], 0.082, 0.33),
        ([0.60, -0.38, 0.40], [126, -55, 38], 0.058, 0.24),
        ([0.38, -0.50, 0.58], [148, -12, 22], 0.048, 0.20),
        ([0.58, -0.44, -0.44], [138, 130, 30], 0.078, 0.32),
        ([0.44, -0.54, -0.54], [154, 150, 18], 0.054, 0.22),
        ([-0.54, -0.50, -0.48], [136, -140, -28], 0.076, 0.30),
        ([-0.42, -0.44, -0.58], [126, -110, -38], 0.052, 0.22),
    ]
    for i, (pos, rot, r, h) in enumerate(crystals):
        cname = f"aether_crystal_{i:02d}"
        karv.add_part(name=cname, kind="gem", radius=r, height=h, sides=6, rings=2,
                      pos=pos, rot=rot, group="crystals", color="#36f5e4", flat=True)
        karv.paint_fill(part=cname, color="#8afff5", color2="#0f9cb5", mix_mode="height", jitter=0.02, seed=600 + i)
        karv.set_material(part=cname, preset="gem", emissive="#2bf0e0",
                          emissive_strength=2.8 if i in (0, 4, 7, 10, 12) else 2.1,
                          roughness=0.12, clearcoat=0.95, ior=1.58)


# ---------------------------------------------------------------------------
# Stage 2: Hero Sanctuary Observatory Tower & Arched Footbridge
# ---------------------------------------------------------------------------

def make_hanging_lantern(name, attach_pt, drop_len=0.08, scale=1.0, group="tower"):
    ax, ay, az = attach_pt
    karv.add_part(
        name=name + "_chain", kind="cylinder",
        r_bot=0.005 * scale, r_top=0.005 * scale, height=drop_len, sides=6,
        pos=[ax, ay - drop_len * 0.5, az], group=group, color="#2a282c", flat=False,
    )
    karv.set_material(part=name + "_chain", preset="metal", roughness=0.55, metallic=0.85)
    cy = ay - drop_len - 0.024 * scale
    karv.add_part(
        name=name + "_cap", kind="cone",
        r_bot=0.036 * scale, r_top=0.006 * scale, height=0.024 * scale, sides=6,
        pos=[ax, cy + 0.026 * scale, az], group=group, color="#2d2b30", flat=True,
    )
    karv.set_material(part=name + "_cap", preset="metal", roughness=0.45, metallic=0.88)
    karv.add_part(
        name=name + "_glow", kind="cylinder",
        r_bot=0.022 * scale, r_top=0.024 * scale, height=0.044 * scale, sides=6,
        pos=[ax, cy, az], group=group, color="#ffb545", flat=True,
    )
    karv.set_material(part=name + "_glow", preset="emissive", emissive="#ff9921", emissive_strength=3.0, roughness=0.2)
    karv.add_part(
        name=name + "_base", kind="cylinder",
        r_bot=0.024 * scale, r_top=0.028 * scale, height=0.014 * scale, sides=6,
        pos=[ax, cy - 0.026 * scale, az], group=group, color="#2d2b30", flat=True,
    )
    karv.set_material(part=name + "_base", preset="metal", roughness=0.45, metallic=0.88)


def build_sanctuary_tower():
    cx, cz = TERRACE_CX, TERRACE_CZ
    y0 = TERRACE_TOP_Y + 0.012
    fwd, right = basis_from_yaw(STAIR_DIR)

    karv.lathe(
        name="tower_plinth",
        profile=[[0.315, 0.0], [0.310, 0.045], [0.278, 0.085], [0.268, 0.13], [0.254, 0.145]],
        sides=24, pos=[cx, y0, cz], group="tower", color="#a39886", flat=True,
    )
    karv.paint_fill(part="tower_plinth", color="#b8ac98", color2="#6b6458", mix_mode="noise", noise_freq=8.0, jitter=0.04, seed=701)
    karv.paint_wear(part="tower_plinth", cavity_color="#2a241f", cavity_strength=0.45, edge_color="#ded2be", edge_strength=0.24)
    karv.set_material(part="tower_plinth", preset="stone", bump_type="rock", bump_scale=18.0, bump_strength=0.48, roughness=0.86)

    for i, ang in enumerate([STAIR_DIR + 0.78, STAIR_DIR - 0.78, STAIR_DIR + 2.35, STAIR_DIR - 2.35]):
        bf, _ = basis_from_yaw(ang)
        pts = [
            [cx + bf[0] * 0.34, y0, cz + bf[1] * 0.34, 0.046, 0.056],
            [cx + bf[0] * 0.31, y0 + 0.14, cz + bf[1] * 0.31, 0.042, 0.048],
            [cx + bf[0] * 0.255, y0 + 0.30, cz + bf[1] * 0.255, 0.036, 0.038],
            [cx + bf[0] * 0.23, y0 + 0.38, cz + bf[1] * 0.23, 0.026, 0.026],
        ]
        bname = f"tower_buttress_{i:02d}"
        karv.tube(name=bname, points=pts, sides=6, samples=10, group="tower", color="#b4a792", flat=True)
        karv.paint_fill(part=bname, color="#c8baa4", color2="#766d5e", mix_mode="height", jitter=0.035, seed=705 + i)
        karv.paint_wear(part=bname, cavity_color="#28221e", cavity_strength=0.45, edge_color="#e2d7c4", edge_strength=0.22)
        karv.set_material(part=bname, preset="stone", bump_type="brick", bump_scale=20.0, bump_strength=0.42, roughness=0.85)

    shaft_prof = [
        [0.252, 0.13], [0.246, 0.26], [0.236, 0.40], [0.226, 0.54],
        [0.219, 0.65], [0.238, 0.68], [0.238, 0.705], [0.218, 0.725],
    ]
    karv.lathe(name="tower_shaft", profile=shaft_prof, sides=28, pos=[cx, y0, cz],
               group="tower", color="#ddd0ba", flat=False)
    karv.paint_fill(part="tower_shaft", color="#e6dac4", color2="#9e917d", mix_mode="noise",
                    noise_freq=6.5, jitter=0.025, per_face=False, seed=710)
    karv.paint_fill(part="tower_shaft", color="#7e8867", color2="#9b917c", mix_mode="height",
                    box_min=[-1.0, y0, -1.0], box_max=[1.0, y0 + 0.30, 1.0], strength=0.32, per_face=False, seed=711)
    karv.paint_wear(part="tower_shaft", cavity_color="#332c24", cavity_strength=0.38, edge_color="#f0e7d6", edge_strength=0.20)
    karv.set_material(part="tower_shaft", preset="brick", bump_type="brick", bump_scale=22.0, bump_strength=0.42, roughness=0.84)

    # Smooth torus (sides = major circle segments in Karv!)
    karv.add_part(
        name="tower_belt", kind="torus", major=0.238, minor=0.017, sides=32, segs=12,
        pos=[cx, y0 + 0.38, cz], group="tower", color="#694228", flat=False,
    )
    karv.set_material(part="tower_belt", preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.45, roughness=0.82)

    door_origin = [cx, y0, cz]
    door_r = 0.252
    make_oriented_box("tower_door", door_origin, fwd, right, door_r - 0.008, 0.0, 0.145,
                      [0.055, 0.22, 0.145], "#59341d", "tower", bevel=0.004)
    karv.paint_fill(part="tower_door", color="#6b4024", color2="#3a2011", mix_mode="noise", noise_freq=14.0, jitter=0.04, seed=720)
    karv.set_material(part="tower_door", preset="wood", bump_type="wood_grain", bump_scale=28.0, bump_strength=0.55, roughness=0.78)
    karv.add_part(
        name="tower_door_arch_fill", kind="cylinder", r_bot=0.072, r_top=0.072, height=0.054, sides=16,
        pos=local_to_world(door_origin, fwd, right, door_r - 0.008, 0.0, 0.255),
        rot=[90.0, yaw_deg_for_fwd(fwd), 0.0], group="tower", color="#59341d", flat=True,
    )
    karv.set_material(part="tower_door_arch_fill", preset="wood", bump_type="wood_grain", bump_scale=28.0, bump_strength=0.55, roughness=0.78)
    make_oriented_box("tower_door_seam", door_origin, fwd, right, door_r + 0.022, 0.0, 0.165,
                      [0.010, 0.26, 0.008], "#252329", "tower")
    karv.set_material(part="tower_door_seam", preset="metal", metallic=0.88, roughness=0.4)
    for side_s, tag in [(-1, "L"), (1, "R")]:
        karv.add_part(
            name=f"tower_door_ring_{tag}", kind="torus", major=0.013, minor=0.0035, sides=16, segs=8,
            pos=local_to_world(door_origin, fwd, right, door_r + 0.028, side_s * 0.026, 0.155),
            rot=[90.0, yaw_deg_for_fwd(fwd), 0.0], group="tower", color="#d8a84e", flat=False,
        )
        karv.set_material(part=f"tower_door_ring_{tag}", preset="gold", use_preset_color=True, roughness=0.25, metallic=0.95)
    for side_s, tag in [(-1, "L"), (1, "R")]:
        jm = make_oriented_box(f"door_jamb_{tag}", door_origin, fwd, right, door_r + 0.012, side_s * 0.088, 0.145,
                               [0.068, 0.225, 0.036], "#c4b69e", "tower", bevel=0.005)
        karv.set_material(part=jm, preset="stone", bump_type="rock", bump_scale=22.0, bump_strength=0.4, roughness=0.82)
    for v_i in range(9):
        ang = (math.pi * v_i) / 8.0
        r_off = math.cos(ang) * 0.088
        y_off = 0.255 + math.sin(ang) * 0.088
        vpos = local_to_world(door_origin, fwd, right, door_r + 0.014, r_off, y_off)
        vname = f"door_voussoir_{v_i:02d}"
        karv.add_part(
            name=vname, kind="box", size=[0.036, 0.042, 0.068],
            pos=vpos, rot=[0.0, yaw_deg_for_fwd(fwd), math.degrees(ang) - 90.0],
            group="tower", color="#cabca4", flat=True,
        )
        karv.bevel(part=vname, width=0.004, segments=1)
        karv.paint_fill(part=vname, color="#d8cbb4", color2="#968a76", mix_mode="random", jitter=0.03, seed=730 + v_i)
        karv.set_material(part=vname, preset="stone", bump_type="rock", bump_scale=22.0, bump_strength=0.38, roughness=0.82)
    th = make_oriented_box("door_threshold", door_origin, fwd, right, door_r + 0.048, 0.0, 0.025,
                           [0.095, 0.050, 0.24], "#b8ac98", "tower", bevel=0.006)
    karv.set_material(part=th, preset="stone", bump_type="rock", bump_scale=20.0, bump_strength=0.4, roughness=0.84)

    l_base = local_to_world(door_origin, fwd, right, door_r + 0.02, 0.145, 0.265)
    l_tip = local_to_world(door_origin, fwd, right, door_r + 0.095, 0.165, 0.285)
    karv.tube(name="door_lantern_hook", points=[l_base, l_tip], radius=0.007, sides=6, samples=4,
              group="tower", color="#26242a", flat=False)
    karv.set_material(part="door_lantern_hook", preset="metal", metallic=0.88, roughness=0.45)
    make_hanging_lantern("door_lantern", l_tip, drop_len=0.045, scale=0.82, group="tower")

    window_specs = [
        (STAIR_DIR + 0.18, 0.51, 0.228, 0.088, 0.135),
        (STAIR_DIR - 1.38, 0.50, 0.228, 0.084, 0.13),
        (STAIR_DIR + 1.85, 0.50, 0.228, 0.084, 0.13),
        (STAIR_DIR + 3.05, 0.50, 0.228, 0.082, 0.125),
        (STAIR_DIR + 1.25, 0.27, 0.244, 0.046, 0.095),
        (STAIR_DIR - 1.95, 0.27, 0.244, 0.046, 0.095),
    ]
    for w_i, (wang, wy, wr, ww, wh) in enumerate(window_specs):
        wf, wrt = basis_from_yaw(wang)
        wo = [cx, y0 + wy, cz]
        make_oriented_box(f"win_frame_{w_i:02d}", wo, wf, wrt, wr, 0.0, 0.0,
                          [0.036, wh + 0.022, ww + 0.024], "#4a3222", "tower", bevel=0.004)
        karv.set_material(part=f"win_frame_{w_i:02d}", preset="wood", roughness=0.78)
        make_oriented_box(f"win_glow_{w_i:02d}", wo, wf, wrt, wr + 0.009, 0.0, 0.0,
                          [0.026, wh, ww], "#ffb54a", "tower")
        karv.set_material(part=f"win_glow_{w_i:02d}", preset="emissive", emissive="#ff9821", emissive_strength=2.7, roughness=0.2)
        make_oriented_box(f"win_mull_v_{w_i:02d}", wo, wf, wrt, wr + 0.024, 0.0, 0.0,
                          [0.008, wh, 0.008], "#3a2519", "tower")
        make_oriented_box(f"win_mull_h_{w_i:02d}", wo, wf, wrt, wr + 0.024, 0.0, 0.0,
                          [0.008, 0.008, ww], "#3a2519", "tower")
        sill = make_oriented_box(f"win_sill_{w_i:02d}", wo, wf, wrt, wr + 0.022, 0.0, -wh * 0.56,
                                 [0.056, 0.022, ww + 0.044], "#cfc1aa", "tower", bevel=0.004)
        karv.set_material(part=sill, preset="stone", bump_type="rock", bump_scale=20.0, bump_strength=0.35, roughness=0.82)

    bal_y = y0 + 0.725
    for i in range(8):
        ang = (2.0 * math.pi * i) / 8.0 + 0.2
        cf, _ = basis_from_yaw(ang)
        pts = [
            [cx + cf[0] * 0.20, bal_y - 0.115, cz + cf[1] * 0.20, 0.024, 0.024],
            [cx + cf[0] * 0.27, bal_y - 0.065, cz + cf[1] * 0.27, 0.024, 0.026],
            [cx + cf[0] * 0.345, bal_y - 0.015, cz + cf[1] * 0.345, 0.020, 0.024],
        ]
        bname = f"balcony_corbel_{i:02d}"
        karv.tube(name=bname, points=pts, sides=6, samples=6, group="tower", color="#5e3a22", flat=True)
        karv.set_material(part=bname, preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.45, roughness=0.82)

    karv.add_part(
        name="balcony_deck", kind="cylinder", r_bot=0.345, r_top=0.36, height=0.038, sides=28,
        pos=[cx, bal_y, cz], group="tower", color="#7a4c2d", flat=True,
    )
    karv.bevel(part="balcony_deck", width=0.006, segments=1)
    karv.paint_fill(part="balcony_deck", color="#8c5a37", color2="#58351f", mix_mode="noise", noise_freq=9.0, jitter=0.035, seed=740)
    karv.set_material(part="balcony_deck", preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.48, roughness=0.78)

    for i in range(14):
        ang = (2.0 * math.pi * i) / 14.0
        px = cx + math.cos(ang) * 0.335
        pz = cz + math.sin(ang) * 0.335
        pname = f"balcony_post_{i:02d}"
        karv.add_part(
            name=pname, kind="cylinder", r_bot=0.013, r_top=0.010, height=0.115, sides=6,
            pos=[px, bal_y + 0.072, pz], group="tower", color="#694025", flat=True,
        )
        karv.set_material(part=pname, preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.4, roughness=0.80)
    for r_y, tag, mnr in [(bal_y + 0.130, "top", 0.015), (bal_y + 0.048, "mid", 0.009)]:
        karv.add_part(
            name=f"balcony_rail_{tag}", kind="torus", major=0.335, minor=mnr, sides=36, segs=10,
            pos=[cx, r_y, cz], group="tower", color="#6b4227", flat=False,
        )
        karv.set_material(part=f"balcony_rail_{tag}", preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.4, roughness=0.78)

    tele_ang = STAIR_DIR - 0.62
    tx = cx + math.cos(tele_ang) * 0.275
    tz = cz + math.sin(tele_ang) * 0.275
    ty = bal_y + 0.018
    for leg_i in range(3):
        la = leg_i * 2.0 * math.pi / 3.0
        karv.tube(
            name=f"tele_leg_{leg_i}",
            points=[[tx + math.cos(la) * 0.048, ty, tz + math.sin(la) * 0.048, 0.006],
                    [tx, ty + 0.125, tz, 0.005]],
            sides=6, samples=3, group="tower", color="#50301b", flat=False,
        )
        karv.set_material(part=f"tele_leg_{leg_i}", preset="wood", roughness=0.75)
    karv.tube(
        name="tele_barrel",
        points=[[tx - 0.035, ty + 0.115, tz - 0.025, 0.012],
                [tx + 0.045, ty + 0.165, tz + 0.035, 0.018],
                [tx + 0.115, ty + 0.210, tz + 0.088, 0.025]],
        sides=12, samples=6, group="tower", color="#d8a94c", flat=False,
    )
    karv.set_material(part="tele_barrel", preset="gold", use_preset_color=True, metallic=0.92, roughness=0.22)
    karv.add_part(
        name="tele_lens", kind="cylinder", r_bot=0.020, r_top=0.020, height=0.008, sides=12,
        pos=[tx + 0.117, ty + 0.211, tz + 0.090], rot=[55.0, 50.0, 0.0],
        group="tower", color="#7cf0ff", flat=False,
    )
    karv.set_material(part="tele_lens", preset="glass", emissive="#5ae8ff", emissive_strength=1.5, roughness=0.08)

    drum_y = bal_y + 0.015
    karv.add_part(
        name="tower_drum", kind="cylinder", r_bot=0.205, r_top=0.195, height=0.275, sides=24,
        pos=[cx, drum_y + 0.137, cz], group="tower", color="#e0d3bd", flat=False,
    )
    karv.paint_fill(part="tower_drum", color="#e8dcc6", color2="#aba08b", mix_mode="noise",
                    noise_freq=7.0, jitter=0.02, per_face=False, seed=750)
    karv.set_material(part="tower_drum", preset="stone", bump_type="brick", bump_scale=22.0, bump_strength=0.36, roughness=0.84)

    for i in range(6):
        ang = (2.0 * math.pi * i) / 6.0 + 0.25
        wf, wrt = basis_from_yaw(ang)
        make_oriented_box(f"drum_pilaster_{i:02d}", [cx, drum_y + 0.138, cz], wf, wrt,
                          0.198, 0.0, 0.0, [0.032, 0.28, 0.030], "#5b3820", "tower", bevel=0.003)
        karv.set_material(part=f"drum_pilaster_{i:02d}", preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.45, roughness=0.80)
        wang = ang + math.pi / 6.0
        wf2, wrt2 = basis_from_yaw(wang)
        make_oriented_box(f"drum_win_frame_{i:02d}", [cx, drum_y + 0.145, cz], wf2, wrt2,
                          0.194, 0.0, 0.0, [0.026, 0.155, 0.105], "#4a3120", "tower")
        karv.set_material(part=f"drum_win_frame_{i:02d}", preset="wood", roughness=0.78)
        make_oriented_box(f"drum_win_glow_{i:02d}", [cx, drum_y + 0.145, cz], wf2, wrt2,
                          0.200, 0.0, 0.0, [0.020, 0.132, 0.084], "#ffbe52", "tower")
        karv.set_material(part=f"drum_win_glow_{i:02d}", preset="emissive", emissive="#ffa228", emissive_strength=2.9, roughness=0.18)

    roof_y0 = drum_y + 0.245
    roof_sides = 32
    r_prof = [
        (0.00, 0.455, 0.042), (0.035, 0.395, 0.014), (0.09, 0.315, 0.004),
        (0.16, 0.240, 0.0), (0.24, 0.175, 0.0), (0.32, 0.122, 0.0),
        (0.40, 0.078, 0.0), (0.48, 0.042, 0.0), (0.55, 0.018, 0.0),
    ]
    roof_rings = []
    for dy, rr, curl in r_prof:
        ring = []
        for i in range(roof_sides):
            th = (2.0 * math.pi * i) / roof_sides
            scallop = 0.5 + 0.5 * math.cos(th * 8.0)
            rad = rr * (1.0 + 0.075 * scallop * (1.0 if dy < 0.20 else 0.4))
            up_curl = curl * (0.3 + 0.9 * scallop)
            ring.append([cx + math.cos(th) * rad, roof_y0 + dy + up_curl, cz + math.sin(th) * rad])
        roof_rings.append(ring)

    karv.loft(name="tower_roof", rings=roof_rings, sides=roof_sides, cap_bottom=True, cap_top=True,
              group="tower", color="#205f70", flat=False)
    karv.paint_fill(part="tower_roof", color="#2d8499", color2="#123846", mix_mode="height",
                    noise_freq=6.0, jitter=0.02, per_face=False, seed=760)
    karv.paint_wear(part="tower_roof", cavity_color="#0c2028", cavity_strength=0.38,
                    edge_color="#59b0bf", edge_strength=0.30)
    karv.set_material(part="tower_roof", preset="porcelain", clearcoat=0.72, clearcoat_roughness=0.22,
                      roughness=0.36, bump_type="scales", bump_scale=28.0, bump_strength=0.38)

    for i in range(8):
        th = (2.0 * math.pi * i) / 8.0
        pts = []
        for dy, rr, curl in r_prof:
            rad = rr * (1.075 if dy < 0.20 else 1.03) + 0.008
            up_curl = curl * 1.2 + 0.007
            pts.append([cx + math.cos(th) * rad, roof_y0 + dy + up_curl, cz + math.sin(th) * rad,
                        0.015 if dy < 0.08 else (0.010 if dy < 0.35 else 0.007)])
        rib_name = f"roof_rib_{i:02d}"
        karv.tube(name=rib_name, points=pts, sides=6, samples=12, group="tower", color="#c69546", flat=False)
        karv.set_material(part=rib_name, preset="brass", use_preset_color=True, metallic=0.88, roughness=0.30)
        if i % 2 == 0:
            tip = pts[0]
            make_hanging_lantern(f"eave_lantern_{i}", [tip[0], tip[1] - 0.006, tip[2]],
                                 drop_len=0.065, scale=0.88, group="tower")

    apex_y = roof_y0 + 0.54
    karv.lathe(
        name="spire_finial",
        profile=[[0.056, 0.0], [0.044, 0.028], [0.052, 0.044], [0.024, 0.082],
                 [0.012, 0.24], [0.008, 0.34], [0.003, 0.38]],
        sides=20, pos=[cx, apex_y, cz], group="tower", color="#e0b252", flat=False,
    )
    karv.set_material(part="spire_finial", preset="gold", use_preset_color=True, metallic=0.95, roughness=0.20)

    # Butter-smooth 36-segment golden astrolabe rings!
    astro_y = apex_y + 0.195
    karv.add_part(
        name="astrolabe_ring_a", kind="torus", major=0.094, minor=0.009, sides=36, segs=12,
        pos=[cx, astro_y, cz], rot=[62.0, 22.0, 0.0], group="tower", color="#e5b858", flat=False,
    )
    karv.add_part(
        name="astrolabe_ring_b", kind="torus", major=0.070, minor=0.008, sides=36, segs=12,
        pos=[cx, astro_y, cz], rot=[-58.0, 108.0, 20.0], group="tower", color="#e5b858", flat=False,
    )
    karv.set_material(part="astrolabe_ring_a", preset="gold", use_preset_color=True, metallic=0.96, roughness=0.18)
    karv.set_material(part="astrolabe_ring_b", preset="gold", use_preset_color=True, metallic=0.96, roughness=0.18)

    karv.add_part(
        name="astrolabe_orb", kind="icosphere", radius=0.032, subdiv=2,
        pos=[cx, astro_y, cz], group="crystals", color="#5efff2", flat=False,
    )
    karv.set_material(part="astrolabe_orb", preset="gem", emissive="#3bf5e8", emissive_strength=3.6,
                      roughness=0.10, clearcoat=1.0)
    karv.add_part(
        name="spire_star", kind="gem", radius=0.022, height=0.056, sides=4, rings=1,
        pos=[cx, apex_y + 0.38, cz], group="tower", color="#ffd369", flat=True,
    )
    karv.set_material(part="spire_star", preset="gold", use_preset_color=True, metallic=0.96, roughness=0.16,
                      emissive="#ffca57", emissive_strength=0.9)


def build_footbridge():
    cx, cz = BRIDGE_CX, BRIDGE_CZ
    span = 0.44
    half_w = 0.115
    y_base = 0.258
    arch_h = 0.088

    def arch_y(t):
        return y_base + arch_h * (1.0 - t * t)

    for side_s, tag in [(-1, "B"), (1, "F")]:
        zz = cz + side_s * (half_w - 0.018)
        pts = [[cx + (-1.0 + 2.0 * k / 8.0) * span * 0.52,
                arch_y(-1.0 + 2.0 * k / 8.0) - 0.016, zz, 0.018, 0.022] for k in range(9)]
        sname = f"bridge_stringer_{tag}"
        karv.tube(name=sname, points=pts, sides=6, samples=14, group="bridge", color="#694024", flat=True)
        karv.set_material(part=sname, preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.48, roughness=0.82)

    n_planks = 11
    for i in range(n_planks):
        t = -0.92 + 1.84 * i / (n_planks - 1)
        px = cx + t * span * 0.5
        py = arch_y(t) + 0.004
        slope_deg = math.degrees(math.atan(-2.0 * arch_h * t / (span * 0.5)))
        pname = f"bridge_plank_{i:02d}"
        karv.add_part(
            name=pname, kind="box", size=[0.036, 0.018, half_w * 2.1],
            pos=[px, py, cz], rot=[0.0, 0.0, slope_deg], group="bridge", color="#8c5a37", flat=True,
        )
        karv.bevel(part=pname, width=0.003, segments=1)
        karv.paint_fill(part=pname, color="#a06a41", color2="#633c22", mix_mode="noise",
                        noise_freq=11.0, jitter=0.04, seed=800 + i)
        karv.set_material(part=pname, preset="wood", bump_type="wood_grain", bump_scale=26.0, bump_strength=0.5, roughness=0.82)

    for side_s, tag in [(-1, "B"), (1, "F")]:
        zz = cz + side_s * (half_w + 0.006)
        rail_pts = [[cx + (-1.0 + 2.0 * k / 8.0) * span * 0.51,
                     arch_y(-1.0 + 2.0 * k / 8.0) + 0.105, zz, 0.011] for k in range(9)]
        rname = f"bridge_rail_{tag}"
        karv.tube(name=rname, points=rail_pts, sides=7, samples=14, group="bridge", color="#694024", flat=False)
        karv.set_material(part=rname, preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.45, roughness=0.80)

        for end_s, etag in [(-1, "L"), (1, "R")]:
            px = cx + end_s * span * 0.50
            py = arch_y(end_s)
            pname = f"bridge_post_{tag}_{etag}"
            karv.add_part(
                name=pname, kind="box", size=[0.030, 0.155, 0.030],
                pos=[px, py + 0.062, zz], group="bridge", color="#643b20", flat=True,
            )
            karv.bevel(part=pname, width=0.004, segments=1)
            karv.set_material(part=pname, preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.45, roughness=0.82)
            if side_s == 1:
                karv.add_part(
                    name=f"bridge_lantern_glow_{etag}", kind="cylinder",
                    r_bot=0.018, r_top=0.020, height=0.032, sides=6,
                    pos=[px, py + 0.156, zz], group="bridge", color="#ffb648", flat=True,
                )
                karv.set_material(part=f"bridge_lantern_glow_{etag}", preset="emissive",
                                  emissive="#ff9a24", emissive_strength=2.9, roughness=0.2)
                karv.add_part(
                    name=f"bridge_lantern_cap_{etag}", kind="cone",
                    r_bot=0.030, r_top=0.005, height=0.022, sides=6,
                    pos=[px, py + 0.181, zz], group="bridge", color="#2d2a30", flat=True,
                )
                karv.set_material(part=f"bridge_lantern_cap_{etag}", preset="metal", metallic=0.88, roughness=0.45)
            else:
                karv.add_part(
                    name=f"bridge_post_cap_{etag}", kind="cone",
                    r_bot=0.026, r_top=0.006, height=0.020, sides=4,
                    pos=[px, py + 0.148, zz], rot=[0.0, 45.0, 0.0], group="bridge", color="#7d4f2f", flat=True,
                )
                karv.set_material(part=f"bridge_post_cap_{etag}", preset="wood", roughness=0.80)

        for b_i in range(5):
            t = -0.64 + 1.28 * b_i / 4.0
            px = cx + t * span * 0.50
            py = arch_y(t)
            karv.add_part(
                name=f"bridge_bal_{tag}_{b_i}", kind="cylinder", r_bot=0.007, r_top=0.007, height=0.10, sides=6,
                pos=[px, py + 0.055, zz], group="bridge", color="#734829", flat=True,
            )
            karv.set_material(part=f"bridge_bal_{tag}_{b_i}", preset="wood", roughness=0.82)


# ---------------------------------------------------------------------------
# Stage 3: Spring Grotto, Crystal Pond, Cascading Waterfall, Foam & Mist
# ---------------------------------------------------------------------------

def build_water_feature():
    # Pond water surface (kidney disc nestled INSIDE carved basin!)
    p_sides = 28
    p_rings = []
    for r_s in [0.98, 0.65, 0.30, 0.04]:
        ring = []
        for i in range(p_sides):
            th = (2.0 * math.pi * i) / p_sides
            ring.append([
                POND_CX + math.cos(th) * 0.255 * r_s,
                WATER_LEVEL,
                POND_CZ + math.sin(th) * 0.228 * r_s,
            ])
        p_rings.append(ring)
    karv.loft(name="pond_water", rings=p_rings, sides=p_sides, cap_bottom=False, cap_top=True,
              group="water", color="#27c7d4", flat=False)
    karv.paint_fill(part="pond_water", color="#4fe8ee", color2="#0f7e99", mix_mode="radial",
                    per_face=False, jitter=0.015, seed=901)
    karv.set_material(part="pond_water", preset="water", bump_type="water_ripples",
                      bump_scale=24.0, bump_strength=0.22, opacity=0.72, ior=1.33,
                      roughness=0.05, clearcoat=0.95, double_sided=True)

    # Winding stream ribbon flowing cleanly from pond (z=0.26) to cliff lip (z=0.98) — widened to fill chute cleanly!
    st_pts = []
    for k in range(12):
        z = 0.26 + (0.98 - 0.26) * k / 11.0
        x = stream_center_x(z)
        w = 0.125 + 0.045 * smoothstep(0.68, 0.96, z)
        y = WATER_LEVEL - 0.004 * smoothstep(0.70, 0.98, z)
        st_pts.append([x, y, z, w * 2.0, 0.020])
    karv.ribbon(name="stream_water", points=st_pts, samples=26, up_hint=[0, 1, 0],
                group="water", color="#32d4e0", flat=False)
    karv.paint_fill(part="stream_water", color="#7cf4fa", color2="#1ca6ba", mix_mode="noise",
                    noise_freq=6.0, per_face=False, jitter=0.015, seed=902)
    karv.set_material(part="stream_water", preset="water", bump_type="water_ripples",
                      bump_scale=22.0, bump_strength=0.28, opacity=0.80, ior=1.33,
                      roughness=0.05, double_sided=True)

    # Glowing submerged spring crystal + river pebbles visible through water!
    karv.add_part(name="pond_spring_crystal", kind="gem", radius=0.048, height=0.095, sides=6, rings=2,
                  pos=[0.22, 0.175, 0.06], rot=[18, 22, -15], group="crystals", color="#5afff2", flat=True)
    karv.set_material(part="pond_spring_crystal", preset="gem", emissive="#2ef0e2", emissive_strength=2.2,
                      roughness=0.14, clearcoat=0.9)

    # 3 Lily pads + 2 delicate pink lotus flowers resting on WATER_LEVEL!
    for i, (lx, lz, lr, lrot) in enumerate([(0.34, 0.14, 0.044, 25), (0.16, 0.24, 0.038, 140), (0.31, 0.28, 0.034, -60)]):
        karv.add_part(
            name=f"lily_pad_{i}", kind="cylinder", r_bot=lr, r_top=lr * 1.02, height=0.006, sides=12,
            pos=[lx, WATER_LEVEL + 0.005, lz], rot=[0, lrot, 0], group="nature", color="#489e45", flat=False,
        )
        karv.set_material(part=f"lily_pad_{i}", preset="matte", roughness=0.75, subsurface=0.20)
        if i < 2:
            for p_i in range(6):
                pa = p_i * 60.0 + i * 25.0
                px = lx + math.cos(math.radians(pa)) * 0.012
                pz = lz + math.sin(math.radians(pa)) * 0.012
                karv.add_part(
                    name=f"lotus_{i}_{p_i}", kind="icosphere", radius=0.012, subdiv=1,
                    scale=[0.6, 0.45, 1.15], pos=[px, WATER_LEVEL + 0.014, pz],
                    rot=[28, -pa + 90, 0], group="nature", color="#ffb4cc", flat=False,
                )
                karv.set_material(part=f"lotus_{i}_{p_i}", preset="matte", roughness=0.68, subsurface=0.30)

    # Mossy Rock Spring Grotto Arch + delicate hanging moss vines!
    arch_rocks = [
        ("grotto_rock_L", [0.14, 0.255, -0.02], [0.098, 0.115, 0.098], (10, 20, 8), 910),
        ("grotto_rock_R", [0.39, 0.248, -0.02], [0.105, 0.110, 0.098], (-8, -15, -10), 911),
        ("grotto_rock_top", [0.265, 0.340, -0.03], [0.185, 0.064, 0.098], (4, 6, -2), 912),
        ("grotto_rock_back", [0.26, 0.24, -0.08], [0.17, 0.11, 0.075], (0, 12, 0), 913),
    ]
    for rname, rpos, rrad, rrot, rseed in arch_rocks:
        make_mossy_boulder(rname, rpos, rrad, rrot, seed=rseed, group="nature")
    # Hanging moss vines draping off the spring arch & sanctuary terrace wall!
    vine_specs = [
        ([[0.19, 0.365, 0.055], [0.185, 0.305, 0.068], [0.195, 0.255, 0.062]], 0.009),
        ([[0.32, 0.358, 0.058], [0.33, 0.295, 0.070], [0.322, 0.248, 0.064]], 0.008),
        ([[0.25, 0.372, 0.062], [0.248, 0.328, 0.072]], 0.007),
        # Terrace retaining wall overgrowth drapes
        ([[-0.56, 0.448, 0.14], [-0.58, 0.36, 0.155], [-0.56, 0.29, 0.145]], 0.010),
        ([[-0.44, 0.452, 0.21], [-0.45, 0.37, 0.23], [-0.435, 0.31, 0.22]], 0.009),
        ([[0.06, 0.448, 0.14], [0.08, 0.36, 0.15], [0.065, 0.30, 0.14]], 0.009),
        ([[-0.74, 0.448, -0.10], [-0.76, 0.36, -0.09], [-0.745, 0.29, -0.10]], 0.010),
    ]
    vine_parts = []
    for vi, (vpts, vr) in enumerate(vine_specs):
        vn = f"moss_vine_{vi:02d}"
        pts_r = [[p[0], p[1], p[2], vr * (1.0 - 0.55 * (k / max(1, len(vpts) - 1)))] for k, p in enumerate(vpts)]
        karv.tube(name=vn, points=pts_r, sides=5, samples=8, group="nature", color="#4d943b", flat=False)
        karv.paint_fill(part=vn, color="#67b346", color2="#295e28", mix_mode="height", per_face=False, seed=915 + vi)
        vine_parts.append(vn)
    karv.merge(into="moss_vines", parts=vine_parts, keep=False)
    karv.set_material(part="moss_vines", preset="matte", roughness=0.86, subsurface=0.22)

    # Mini luminous turquoise spring trickle pouring from grotto arch into pond!
    karv.ribbon(
        name="spring_trickle",
        points=[[0.265, 0.275, -0.03, 0.085, 0.014],
                [0.265, 0.252, 0.02, 0.098, 0.014],
                [0.265, 0.230, 0.06, 0.115, 0.012]],
        samples=10, up_hint=[0, 0, 1], group="water", color="#7cf8ff", flat=False,
    )
    karv.set_material(part="spring_trickle", preset="water", emissive="#5aefff", emissive_strength=0.95,
                      opacity=0.84, roughness=0.08, double_sided=True)

    # Dynamic Sweeping Curved Cascading Waterfall! (3 layered ribbons arching over cliff lip)
    wf_x0 = stream_center_x(0.95)
    def wf_curve(t, x_off=0.0, z_lift=0.0, max_drop=0.94):
        y = 0.226 - t * (0.226 + max_drop)
        z = 0.88 + 0.32 * math.sin(t * math.pi * 0.56) + 0.016 * math.sin(t * 9.0) + z_lift
        if t > 0.45:
            z -= 0.08 * ((t - 0.45) / 0.55) ** 2
        x = wf_x0 + x_off * (1.0 + 0.16 * t) + 0.012 * math.sin(t * 7.0 + x_off * 10.0)
        return x, y, z

    wf_specs = [
        ("waterfall_main", 0.00, 0.28, 0.024, 0.94, 0.88),
        ("waterfall_ribbon_L", -0.095, 0.12, 0.016, 1.02, 0.84),
        ("waterfall_ribbon_R", 0.095, 0.12, 0.016, 0.92, 0.84),
    ]
    for wname, x_off, base_w, thick, max_drop, opac in wf_specs:
        pts = []
        steps = 14
        for k in range(steps):
            t = k / (steps - 1)
            x, y, z = wf_curve(t, x_off, 0.0, max_drop)
            w = base_w * (1.0 - 0.34 * t * t)
            pts.append([x, y, z, w, thick * (1.0 - 0.4 * t)])
        karv.ribbon(name=wname, points=pts, samples=28, up_hint=[0, 0, 1],
                    group="water", color="#7cf2fc", flat=False)
        karv.paint_fill(part=wname, color="#d8fbff", color2="#2ecfe6", mix_mode="height",
                        per_face=False, jitter=0.015, seed=920)
        karv.set_material(part=wname, preset="water", bump_type="water_ripples",
                          bump_scale=16.0, bump_strength=0.35, opacity=opac, ior=1.33,
                          emissive="#58e4f7", emissive_strength=0.52, roughness=0.10, double_sided=True)

    # Flowing longitudinal froth-streak ribbons hugging the crest & fall (ZERO abrupt mid-air tips!)
    streak_parts = []
    for si, (sx_off, t_start, t_end, sw) in enumerate([
        (-0.088, 0.00, 0.56, 0.022),
        (-0.048, 0.00, 0.80, 0.026),
        (-0.008, 0.00, 0.44, 0.024),
        (0.028, 0.00, 0.84, 0.028),
        (0.064, 0.00, 0.62, 0.022),
        (0.096, 0.04, 0.50, 0.018),
        (-0.026, 0.36, 0.94, 0.020),
        (0.046, 0.44, 0.96, 0.018),
    ]):
        s_pts = []
        if t_start == 0.0:
            # Start gracefully tucked just beneath stream surface and crest smoothly over the lip
            s_pts.append([wf_x0 + sx_off * 0.78, 0.228, 0.76, sw * 0.25, 0.005])
            s_pts.append([wf_x0 + sx_off * 0.90, 0.232, 0.84, sw * 0.95, 0.007])
        for k in range(8):
            t = t_start + (t_end - t_start) * k / 7.0
            x, y, z = wf_curve(t, sx_off, 0.013, 0.94)
            taper = math.sin(math.pi * (0.08 + 0.84 * (k / 7.0)))
            s_pts.append([x, y, z, sw * (0.30 + 0.78 * taper), 0.007])
        sn = f"wf_streak_{si:02d}"
        karv.ribbon(name=sn, points=s_pts, samples=18, up_hint=[0, 0, 1],
                    group="water", color="#e8fdff", flat=False)
        karv.paint_fill(part=sn, color="#ffffff", color2="#92ecfa", mix_mode="height",
                        per_face=False, jitter=0.01, seed=930 + si)
        streak_parts.append(sn)
    karv.merge(into="wf_foam_streaks", parts=streak_parts, keep=False)
    karv.set_material(part="wf_foam_streaks", preset="matte", emissive="#cefaff",
                      emissive_strength=0.40, opacity=0.66, roughness=0.58, double_sided=True)

    # Subtle hugging crest curl & translucent base mist plumes (zero pointy claws!)
    wisp_parts = []
    for wi in range(6):
        ox = -0.095 + 0.19 * (wi / 5.0)
        bx, by, bz = wf_curve(0.02, ox, 0.008, 0.94)
        mx, my, mz = wf_curve(0.11, ox * 1.05, 0.018, 0.94)
        ex, ey, ez = wf_curve(0.22, ox * 1.12, 0.010, 0.94)
        wn = f"wf_crest_curl_{wi:02d}"
        karv.ribbon(name=wn,
                    points=[[bx, by, bz, 0.016, 0.008], [mx, my, mz, 0.036, 0.012], [ex, ey, ez, 0.010, 0.005]],
                    samples=8, up_hint=[0, 0, 1], group="water", color="#e8feff", flat=False)
        wisp_parts.append(wn)
    for mi, (mx, my, mz, mw, tilt) in enumerate([
        (-0.08, -0.78, 1.12, 0.088, -1),
        (0.06, -0.84, 1.15, 0.098, 1),
        (0.00, -0.68, 1.18, 0.074, 0.2),
    ]):
        mn = f"wf_mist_plume_{mi}"
        karv.ribbon(
            name=mn,
            points=[
                [wf_x0 + mx * 0.3, my + 0.06, mz - 0.04, mw * 0.65, 0.018],
                [wf_x0 + mx + tilt * 0.06, my, mz + 0.03, mw * 1.15, 0.024],
                [wf_x0 + mx + tilt * 0.16, my - 0.05, mz + 0.06, mw * 0.40, 0.012],
            ],
            samples=12, up_hint=[0, 1, 0], group="water", color="#e0fbff", flat=False,
        )
        wisp_parts.append(mn)
    karv.merge(into="wf_spray_wisps", parts=wisp_parts, keep=False)
    karv.set_material(part="wf_spray_wisps", preset="matte", emissive="#bdf8ff",
                      emissive_strength=0.38, opacity=0.56, roughness=0.72, subsurface=0.45, double_sided=True)

    # Fine shimmering falling water droplets & base spray mist beads (28 delicate beads!)
    drop_parts = []
    for i in range(28):
        ang = i * 2.39996  # golden angle distribution
        if i < 12:
            # Falling trail along curtain
            dy = -0.08 - (i * 0.082)
            rad = 0.06 + (i % 4) * 0.028
            dx = wf_x0 + math.sin(ang) * rad
            dz = 1.14 + math.cos(ang) * 0.055
            r = 0.009 + (i % 3) * 0.004
            sc = [0.75, 1.65, 0.75]
        else:
            # Swirling mist spray cloud at bottom
            k = i - 12
            rad = 0.04 + (k % 5) * 0.038
            dx = wf_x0 + math.cos(ang) * rad
            dy = -0.62 - (k % 4) * 0.085 - 0.04 * math.sin(ang)
            dz = 1.12 + math.sin(ang) * rad * 0.68
            r = 0.008 + (k % 3) * 0.0055
            sc = [1.0, 1.0, 1.0]
        dn = f"wf_drop_{i:02d}"
        karv.add_part(name=dn, kind="icosphere", radius=r, subdiv=1, scale=sc,
                      pos=[dx, dy, dz], group="water", color="#e4fcff", flat=False)
        drop_parts.append(dn)
    karv.merge(into="wf_droplets", parts=drop_parts, keep=False)
    karv.set_material(part="wf_droplets", preset="water", emissive="#9cf4ff",
                      emissive_strength=0.62, opacity=0.76, roughness=0.08)


# ---------------------------------------------------------------------------
# Stage 3: 6 Distinct Stylized Trees (Sakura, Pines, Golden Oak)
# ---------------------------------------------------------------------------

def make_pine_tree(name, x, z, height=0.82, tiers=5, lean=(0.0, 0.0), seed=1, group="trees"):
    y0 = terrain_y(x, z) - 0.025
    lx, lz = lean
    # Rooted tapered cedar trunk
    trunk_pts = [
        [x, y0, z, height * 0.062],
        [x + lx * 0.3, y0 + height * 0.25, z + lz * 0.3, height * 0.044],
        [x + lx * 0.7, y0 + height * 0.55, z + lz * 0.7, height * 0.030],
        [x + lx * 0.95, y0 + height * 0.82, z + lz * 0.95, height * 0.014],
    ]
    tname = name + "_trunk"
    karv.tube(name=tname, points=trunk_pts, sides=7, samples=8, group=group, color="#5c3c26", flat=False)
    karv.set_material(part=tname, preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.5, roughness=0.90)

    # Fluted drooping scalloped pine skirts!
    for t_i in range(tiers):
        frac = t_i / max(1, tiers - 1)
        ty = y0 + height * (0.24 + 0.62 * frac)
        tx = x + lx * (0.24 + 0.66 * frac)
        tz = z + lz * (0.24 + 0.66 * frac)
        r_out = height * (0.31 - 0.175 * frac)
        t_h = height * (0.28 - 0.08 * frac)
        p_sides = 16
        t_rings = []
        for rf, dy, droop_s in [(0.88, -0.025 * t_h, 1.0), (1.02, 0.04 * t_h, 1.1),
                                (0.64, 0.52 * t_h, 0.55), (0.26, 0.88 * t_h, 0.18), (0.05, 1.08 * t_h, 0.0)]:
            ring = []
            for k in range(p_sides):
                th = (2.0 * math.pi * k) / p_sides + t_i * 0.35
                # Crisp alternating star-bough flutes!
                flute = 1.0 + 0.24 * math.cos(th * 7.0) + 0.08 * fbm2(math.cos(th), math.sin(th), seed=seed + t_i)
                dd = -0.055 * r_out * droop_s * (0.5 + 0.5 * math.cos(th * 7.0))
                ring.append([tx + math.cos(th) * r_out * rf * flute, ty + dy + dd, tz + math.sin(th) * r_out * rf * flute])
            t_rings.append(ring)
        fname = f"{name}_tier_{t_i}"
        karv.loft(name=fname, rings=t_rings, sides=p_sides, cap_bottom=True, cap_top=True,
                  group=group, color="#2b6b42", flat=False)
        karv.paint_fill(part=fname, color="#499653", color2="#183d2e", mix_mode="height",
                        per_face=False, jitter=0.02, seed=seed + t_i * 7)
        karv.set_material(part=fname, preset="matte", roughness=0.88, subsurface=0.16)


def _make_scalloped_tier(name, center, rx, rz, thick, yaw_deg, col_top, col_mid, col_bot, seed=1, group="trees"):
    cx, cy, cz = center
    sides = 24
    fan_prof = [
        (0.08, -thick * 0.56, 0.00),
        (0.58, -thick * 0.52, 0.04),
        (0.96, -thick * 0.20, 0.16),
        (1.02, 0.04 * thick, 0.18),  # crisp feathery leafy overhang rim
        (0.82, thick * 0.44, 0.10),
        (0.46, thick * 0.80, 0.04),
        (0.10, thick * 0.96, 0.00),
    ]
    ph = seed * 0.73
    rings = []
    yr = math.radians(yaw_deg)
    cyw, syw = math.cos(yr), math.sin(yr)
    for rs, dy, wave_s in fan_prof:
        ring = []
        for i in range(sides):
            th = (2.0 * math.pi * i) / sides
            lobe = (
                1.0
                + 0.22 * math.cos(th * 6.0 + ph)
                + 0.12 * math.sin(th * 11.0 - ph * 1.3)
                + 0.08 * fbm2(math.cos(th) * 2.4, math.sin(th) * 2.4, seed=seed)
            )
            lx = math.cos(th) * rx * rs * lobe
            lz = math.sin(th) * rz * rs * lobe
            wx = cx + lx * cyw + lz * syw
            wz = cz - lx * syw + lz * cyw
            droop = -thick * (0.42 * wave_s * (0.5 + 0.5 * math.cos(th * 6.0 + ph)) + 0.24 * rs * rs)
            lift = 0.012 * math.sin(th * 11.0 + ph) * wave_s
            ring.append([wx, cy + dy + droop + lift, wz])
        rings.append(ring)
    karv.loft(name=name, rings=rings, sides=sides, cap_bottom=True, cap_top=True,
              group=group, color=col_mid, flat=True)
    karv.paint_fill(part=name, color=col_top, color2=col_bot, mix_mode="height",
                    per_face=False, jitter=0.025, seed=seed)
    karv.paint_fill(part=name, color=col_mid, color2=col_bot, mix_mode="normal",
                    normal_dir=[0, -1, 0], min_dot=0.22, max_dot=1.0, strength=0.68,
                    per_face=False, seed=seed + 3)


def make_bonsai_bough_fan(name, center, rx, rz, thick, yaw_deg, col_top, col_mid, col_bot,
                          seed=1, blossom=True, group="trees"):
    """Layered Japanese woodblock / BOTW scalloped bonsai foliage cluster (3 stepped scalloped tiers
    + slender feathered rim leaf/blossom sprays — ZERO spheres AND ZERO fat vertical paddles!)."""
    cx, cy, cz = center
    parts = []
    # Lower broad shadow skirt tier
    n_lo = name + "_lo"
    _make_scalloped_tier(n_lo, [cx, cy - thick * 0.22, cz], rx * 1.02, rz * 1.00, thick * 0.85,
                         yaw_deg, col_mid, col_bot, col_bot, seed=seed, group=group)
    parts.append(n_lo)
    # Mid lush main scalloped tier
    n_md = name + "_md"
    _make_scalloped_tier(n_md, [cx + rx * 0.06, cy + thick * 0.16, cz - rz * 0.04], rx * 0.86, rz * 0.86, thick * 0.82,
                         yaw_deg + 33.0, col_top, col_mid, col_bot, seed=seed + 17, group=group)
    parts.append(n_md)
    # Sunlit crowning top shingle tier
    n_hi = name + "_hi"
    _make_scalloped_tier(n_hi, [cx - rx * 0.05, cy + thick * 0.56, cz + rz * 0.03], rx * 0.56, rz * 0.56, thick * 0.68,
                         yaw_deg - 24.0, col_top, col_top, col_mid, seed=seed + 37, group=group)
    parts.append(n_hi)

    # Slender flat feathered leaf/blossom fringes hugging rim (no thick banana sticks!)
    ph = seed * 0.73
    yr = math.radians(yaw_deg)
    cyw, syw = math.cos(yr), math.sin(yr)
    n_sprigs = 14 if blossom else 12
    for s_i in range(n_sprigs):
        th = (2.0 * math.pi * s_i) / n_sprigs + _hash2(s_i, seed, 1) * 0.22
        lobe = 0.88 + 0.24 * (0.5 + 0.5 * math.cos(th * 6.0 + ph))
        r_f = 0.72 + 0.20 * (s_i % 2)
        lx = math.cos(th) * rx * r_f * lobe
        lz = math.sin(th) * rz * r_f * lobe
        bx = cx + lx * cyw + lz * syw
        bz = cz - lx * syw + lz * cyw
        by = cy + (-thick * 0.18 if s_i % 2 == 0 else thick * 0.18)
        out_dx = math.cos(th) * cyw + math.sin(th) * syw
        out_dz = -math.cos(th) * syw + math.sin(th) * cyw
        length = rx * (0.34 + 0.16 * _hash2(seed, s_i, 9))
        dy_tip = -length * (0.52 if blossom else 0.22)
        tip = [bx + out_dx * length, by + dy_tip, bz + out_dz * length]
        sn = f"{name}_sp_{s_i:02d}"
        karv.spike(
            name=sn, base=[bx, by, bz], tip=tip,
            r_base=rx * 0.095, r_mid=rx * 0.115, r_tip=0.003,
            bend=[out_dx * length * 0.12, 0.008, out_dz * length * 0.12],
            samples=3, sides=4, profile="blade",
            group=group, color=col_top if s_i % 3 == 0 else col_mid, flat=True,
        )
        karv.paint_fill(part=sn, color=col_top if s_i % 3 == 0 else col_mid,
                        color2=col_bot, mix_mode="height", per_face=False, jitter=0.015, seed=seed + s_i)
        parts.append(sn)
    return parts


def make_canopy_tree(name, x, z, height=0.68, lean=(0.08, 0.04), col_top="#ffe2ee",
                     col_mid="#e86891", col_bot="#992f57", seed=10, blossom=True, group="trees"):
    """True Ghibli / BOTW bonsai-branching tree with visible gnarled skeleton & layered leaf fans."""
    y0 = terrain_y(x, z) - 0.028
    lx, lz = lean
    # Dramatic gnarled twisting bark trunk with knotty bends
    pts = [
        [x, y0, z, height * 0.105],
        [x + lx * 0.16, y0 + height * 0.16, z + lz * 0.18, height * 0.072],
        [x + lx * 0.56 + 0.025, y0 + height * 0.34, z + lz * 0.46 - 0.02, height * 0.056],
        [x + lx * 0.88 - 0.015, y0 + height * 0.52, z + lz * 0.78 + 0.015, height * 0.044],
        [x + lx * 1.05, y0 + height * 0.64, z + lz * 0.96, height * 0.032],
    ]
    tname = name + "_trunk"
    karv.tube(name=tname, points=pts, sides=9, samples=14, group=group, color="#523424", flat=False)
    karv.paint_fill(part=tname, color="#6d4732", color2="#2f1c13", mix_mode="height",
                    jitter=0.035, per_face=False, seed=seed)
    karv.paint_wear(part=tname, cavity_color="#1d110c", cavity_strength=0.45,
                    edge_color="#8b634a", edge_strength=0.18)
    karv.set_material(part=tname, preset="wood", bump_type="wood_grain", bump_scale=20.0, bump_strength=0.58, roughness=0.92)

    # 4 gnarled spreading surface buttress roots gripping terrain!
    wood_parts = []
    for r_i in range(4):
        ra = r_i * (math.pi * 0.5) + seed * 0.37
        rx, rz = math.cos(ra), math.sin(ra)
        rpts = [
            [x + rx * 0.028, y0 + 0.085, z + rz * 0.028, 0.030],
            [x + rx * 0.095, terrain_y(x + rx * 0.095, z + rz * 0.095) + 0.018, z + rz * 0.095, 0.019],
            [x + rx * 0.165, terrain_y(x + rx * 0.165, z + rz * 0.165) - 0.014, z + rz * 0.165, 0.008],
        ]
        rn = f"{name}_root_{r_i}"
        karv.tube(name=rn, points=rpts, sides=6, samples=6, group=group, color="#4d3122", flat=False)
        wood_parts.append(rn)

    # Multi-tier branching skeleton (5 primary limbs + 5 crooked secondary twigs — clearly visible under canopy!)
    fork = pts[3]
    top = pts[4]
    sc = height / 0.72
    if blossom:
        # Windswept shidare-zakura silhouette lifted cleanly above arched doorway & buttresses!
        branch_specs = [
            (fork, [0.16 * sc, 0.22 * sc, 0.04 * sc], [0.22 * sc, 0.26 * sc, 0.06 * sc], 0.165 * sc, 0.135 * sc),
            (fork, [-0.22 * sc, 0.13 * sc, -0.04 * sc], [-0.31 * sc, 0.16 * sc, -0.08 * sc], 0.18 * sc, 0.145 * sc),
            (top, [0.15 * sc, 0.17 * sc, -0.14 * sc], [0.22 * sc, 0.22 * sc, -0.20 * sc], 0.17 * sc, 0.135 * sc),
            (top, [-0.12 * sc, 0.18 * sc, 0.14 * sc], [-0.18 * sc, 0.23 * sc, 0.20 * sc], 0.165 * sc, 0.13 * sc),
            (top, [0.00 * sc, 0.24 * sc, -0.02 * sc], [0.02 * sc, 0.30 * sc, 0.01 * sc], 0.19 * sc, 0.155 * sc),
        ]
    else:
        # Broad regal Japanese oak silhouette with open sky windows!
        branch_specs = [
            (fork, [-0.22 * sc, 0.15 * sc, 0.08 * sc], [-0.31 * sc, 0.19 * sc, 0.12 * sc], 0.19 * sc, 0.15 * sc),
            (fork, [0.21 * sc, 0.13 * sc, -0.06 * sc], [0.29 * sc, 0.16 * sc, -0.10 * sc], 0.18 * sc, 0.14 * sc),
            (top, [-0.12 * sc, 0.14 * sc, -0.16 * sc], [-0.18 * sc, 0.18 * sc, -0.22 * sc], 0.17 * sc, 0.14 * sc),
            (top, [0.14 * sc, 0.17 * sc, 0.15 * sc], [0.20 * sc, 0.22 * sc, 0.20 * sc], 0.17 * sc, 0.14 * sc),
            (top, [-0.02 * sc, 0.21 * sc, -0.01 * sc], [0.01 * sc, 0.26 * sc, 0.02 * sc], 0.20 * sc, 0.16 * sc),
        ]

    all_foliage = []
    for b_i, (orig, mid_off, tip_off, brx, brz) in enumerate(branch_specs):
        mp = [orig[0] + mid_off[0] * 0.65, orig[1] + mid_off[1] * 0.55 + 0.02, orig[2] + mid_off[2] * 0.65]
        tp = [orig[0] + tip_off[0], orig[1] + tip_off[1], orig[2] + tip_off[2]]
        bn = f"{name}_branch_{b_i}"
        karv.tube(
            name=bn,
            points=[[orig[0], orig[1] - 0.015, orig[2], 0.028 * sc],
                    [mp[0], mp[1], mp[2], 0.018 * sc],
                    [tp[0], tp[1], tp[2], 0.009 * sc]],
            sides=6, samples=8, group=group, color="#543625", flat=False,
        )
        wood_parts.append(bn)
        # Crooked secondary fork twig visibly reaching under the fan edge!
        tw_end = [mp[0] + (tip_off[0] - mid_off[0]) * 0.8 + 0.05 * sc * (1 if b_i % 2 == 0 else -1),
                  mp[1] + 0.065 * sc,
                  mp[2] - 0.05 * sc * (1 if b_i % 2 == 0 else -1)]
        tn = f"{name}_twig_{b_i}"
        karv.tube(name=tn, points=[[mp[0], mp[1], mp[2], 0.013 * sc], [tw_end[0], tw_end[1], tw_end[2], 0.005 * sc]],
                  sides=5, samples=4, group=group, color="#543625", flat=False)
        wood_parts.append(tn)

        # Tiered scalloped bough fan + blade sprigs cradling EACH limb & twig!
        all_foliage += make_bonsai_bough_fan(
            f"{name}_fan_{b_i}", [tp[0], tp[1] + 0.028 * sc, tp[2]],
            brx, brz, 0.066 * sc, yaw_deg=b_i * 67 + seed * 13,
            col_top=col_top, col_mid=col_mid, col_bot=col_bot,
            seed=seed + b_i * 11, blossom=blossom, group=group,
        )
        all_foliage += make_bonsai_bough_fan(
            f"{name}_subfan_{b_i}", [tw_end[0], tw_end[1] + 0.022 * sc, tw_end[2]],
            brx * 0.72, brz * 0.72, 0.052 * sc, yaw_deg=b_i * 41 + 28 + seed * 7,
            col_top=col_top, col_mid=col_mid, col_bot=col_bot,
            seed=seed + 50 + b_i * 13, blossom=blossom, group=group,
        )

    # Merge branches/roots into one crisp bark mesh and all fans/sprigs into one foliage mesh!
    karv.merge(into=f"{name}_branches", parts=wood_parts, keep=False)
    karv.paint_fill(part=f"{name}_branches", color="#694530", color2="#301d13", mix_mode="height",
                    per_face=False, jitter=0.03, seed=seed + 2)
    karv.set_material(part=f"{name}_branches", preset="wood", bump_type="wood_grain",
                      bump_scale=22.0, bump_strength=0.52, roughness=0.92)

    karv.merge(into=f"{name}_canopy", parts=all_foliage, keep=False)
    karv.set_material(part=f"{name}_canopy", preset="matte", roughness=0.84,
                      subsurface=0.34 if blossom else 0.22, double_sided=True)

    # Drifting blossom petals suspended softly in the air beneath sakura trees!
    if blossom:
        petals = []
        for p_i in range(10):
            pa = p_i * 2.1 + seed
            pr = (0.14 + (p_i % 4) * 0.09) * sc
            ppx = top[0] + math.cos(pa) * pr + 0.08 * sc
            ppy = top[1] - 0.08 * sc + (p_i % 5) * 0.065 * sc
            ppz = top[2] + math.sin(pa) * pr + 0.04 * sc
            pn = f"{name}_drift_{p_i}"
            karv.add_part(name=pn, kind="icosphere", radius=0.013 * sc, subdiv=1,
                          scale=[1.35, 0.22, 0.85], pos=[ppx, ppy, ppz],
                          rot=[28 * (p_i % 3), p_i * 53, 18 * (p_i % 2 - 0.5)],
                          group="nature", color="#ffc0d6", flat=True)
            petals.append(pn)
        karv.merge(into=f"{name}_drifting_petals", parts=petals, keep=False)
        karv.set_material(part=f"{name}_drifting_petals", preset="matte", roughness=0.76,
                          subsurface=0.32, emissive="#ffb0cb", emissive_strength=0.12)


def build_trees():
    # Tree 1: HERO Windswept Bonsai Sakura leaning gracefully toward the sanctuary tower!
    make_canopy_tree("tree_sakura_hero", -0.79, 0.14, height=0.72, lean=(0.16, -0.02),
                     col_top="#ffe5f0", col_mid="#e8628c", col_bot="#942b52", seed=11, blossom=True)
    # Fallen pink cherry petals scattered around sakura & path!
    fp_parts = []
    for i in range(18):
        ang = i * 1.17
        rad = 0.12 + (i % 5) * 0.085
        px = -0.70 + math.cos(ang) * rad
        pz = 0.16 + math.sin(ang) * rad
        py = terrain_y(px, pz) + 0.006
        fn = f"sakura_petal_{i:02d}"
        karv.add_part(name=fn, kind="icosphere", radius=0.014, subdiv=1,
                      scale=[1.3, 0.22, 0.82], pos=[px, py, pz], rot=[0, i * 47, 0],
                      group="nature", color="#ffb2cc" if i % 2 == 0 else "#f27fa6", flat=True)
        fp_parts.append(fn)
    karv.merge(into="sakura_fallen_petals", parts=fp_parts, keep=False)
    karv.set_material(part="sakura_fallen_petals", preset="matte", roughness=0.80, subsurface=0.25)

    # Tree 2: Tall Layered Stylized Pine behind tower left
    make_pine_tree("tree_pine_tall", -0.74, -0.58, height=0.92, tiers=5, lean=(-0.05, -0.02), seed=21)
    # Tree 3: Medium Stylized Pine behind tower right
    make_pine_tree("tree_pine_back_R", 0.48, -0.54, height=0.78, tiers=4, lean=(0.06, -0.02), seed=31)
    # Tree 4: Regal Sunlit Golden-Green Layered Bonsai Oak across bridge right flank!
    make_canopy_tree("tree_oak_gold", 0.72, 0.06, height=0.68, lean=(-0.08, 0.04),
                     col_top="#e5df57", col_mid="#58a33a", col_bot="#234d25", seed=41, blossom=False)
    # Tree 5: Windswept Cliffside Pine leaning out over front-left sky abyss!
    make_pine_tree("tree_pine_cliff", -0.82, 0.44, height=0.60, tiers=4, lean=(-0.10, 0.05), seed=51)
    # Tree 6: Smaller Bonsai Sakura on back-right ledge (360° charm!)
    make_canopy_tree("tree_sakura_back", 0.16, -0.82, height=0.58, lean=(0.04, -0.05),
                     col_top="#ffe8f2", col_mid="#eb6c96", col_bot="#9c3358", seed=61, blossom=True)


# ---------------------------------------------------------------------------
# Stage 3: Storytelling Props, Tōrō Lantern, Dock, Barrels, Mushrooms, Clouds
# ---------------------------------------------------------------------------

def build_props_and_clouds():
    # --- Traditional Stone Lantern (Tōrō) flanking front-left overlook ---
    lx, lz = -0.45, 0.48
    ly = terrain_y(lx, lz)
    karv.lathe(
        name="toro_base",
        profile=[[0.072, 0.0], [0.064, 0.028], [0.030, 0.055], [0.026, 0.125], [0.056, 0.148], [0.054, 0.162]],
        sides=6, pos=[lx, ly, lz], group="props", color="#b8b0a0", flat=True,
    )
    karv.set_material(part="toro_base", preset="stone", bump_type="rock", bump_scale=22.0, bump_strength=0.42, roughness=0.86)
    karv.add_part(name="toro_glow", kind="cylinder", r_bot=0.026, r_top=0.026, height=0.056, sides=6,
                  pos=[lx, ly + 0.19, lz], group="props", color="#ffb648", flat=True)
    karv.set_material(part="toro_glow", preset="emissive", emissive="#ff9922", emissive_strength=3.0, roughness=0.2)
    for k in range(4):
        pa = k * math.pi * 0.5 + 0.4
        karv.add_part(name=f"toro_pillar_{k}", kind="cylinder", r_bot=0.008, r_top=0.008, height=0.060, sides=6,
                      pos=[lx + math.cos(pa) * 0.036, ly + 0.19, lz + math.sin(pa) * 0.036],
                      group="props", color="#b5ac9c", flat=True)
        karv.set_material(part=f"toro_pillar_{k}", preset="stone", roughness=0.86)
    karv.lathe(
        name="toro_roof",
        profile=[[0.095, 0.0], [0.076, 0.022], [0.042, 0.042], [0.018, 0.064], [0.006, 0.078]],
        sides=6, pos=[lx, ly + 0.218, lz], group="props", color="#aba393", flat=True,
    )
    karv.paint_fill(part="toro_roof", color="#769454", color2="#b3aa99", mix_mode="normal",
                    normal_dir=[0, 1, 0], min_dot=0.4, max_dot=1.0, strength=0.42, seed=940)
    karv.set_material(part="toro_roof", preset="stone", bump_type="rock", bump_scale=22.0, bump_strength=0.45, roughness=0.86)

    # --- Miniature Wooden Pond Pier / Dock jutting onto right edge of crystal pond ---
    dx, dz = 0.47, 0.22
    for p_i in range(4):
        px = dx - p_i * 0.038
        karv.add_part(name=f"dock_plank_{p_i}", kind="box", size=[0.032, 0.016, 0.135],
                      pos=[px, WATER_LEVEL + 0.028, dz], group="props", color="#8c5a37", flat=True)
        karv.bevel(part=f"dock_plank_{p_i}", width=0.003, segments=1)
        karv.paint_fill(part=f"dock_plank_{p_i}", color="#9e6940", color2="#633c22", mix_mode="noise",
                        noise_freq=10.0, jitter=0.04, seed=950 + p_i)
        karv.set_material(part=f"dock_plank_{p_i}", preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.48, roughness=0.82)
    for side_s, tag in [(-1, "B"), (1, "F")]:
        karv.add_part(name=f"dock_post_{tag}", kind="cylinder", r_bot=0.016, r_top=0.015, height=0.145, sides=8,
                      pos=[dx - 0.118, WATER_LEVEL + 0.010, dz + side_s * 0.064], group="props", color="#643c22", flat=True)
        karv.set_material(part=f"dock_post_{tag}", preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.45, roughness=0.84)
    karv.add_part(name="dock_rope_coil", kind="torus", major=0.021, minor=0.0055, sides=18, segs=8,
                  pos=[dx - 0.118, WATER_LEVEL + 0.060, dz + 0.064], group="props", color="#c7a976", flat=False)
    karv.set_material(part="dock_rope_coil", preset="fabric", roughness=0.92)
    # Tiny glowing dock lantern on front mooring post!
    karv.add_part(name="dock_lantern_glow", kind="cylinder", r_bot=0.013, r_top=0.014, height=0.024, sides=6,
                  pos=[dx - 0.118, WATER_LEVEL + 0.096, dz + 0.064], group="props", color="#ffb84a", flat=True)
    karv.set_material(part="dock_lantern_glow", preset="emissive", emissive="#ff9c24", emissive_strength=2.9, roughness=0.2)
    karv.add_part(name="dock_lantern_cap", kind="cone", r_bot=0.022, r_top=0.004, height=0.016, sides=6,
                  pos=[dx - 0.118, WATER_LEVEL + 0.115, dz + 0.064], group="props", color="#2d2a30", flat=True)
    karv.set_material(part="dock_lantern_cap", preset="metal", metallic=0.88, roughness=0.45)

    # --- Cozy Wooden Garden Bench on the front-right meadow overlook! ---
    bnx, bnz = 0.72, 0.56
    bny = terrain_y(bnx, bnz)
    bf, br = basis_from_yaw(2.15)  # faces gently toward bridge & waterfall
    make_oriented_box("bench_seat", [bnx, bny + 0.048, bnz], bf, br, 0.0, 0.0, 0.0,
                      [0.065, 0.014, 0.165], "#8c5a37", "props", bevel=0.003)
    karv.set_material(part="bench_seat", preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.48, roughness=0.82)
    make_oriented_box("bench_back", [bnx, bny + 0.095, bnz], bf, br, -0.028, 0.0, 0.0,
                      [0.014, 0.068, 0.165], "#7a4c2d", "props", bevel=0.003, rot_extra=[-12.0, 0.0, 0.0])
    karv.set_material(part="bench_back", preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.48, roughness=0.82)
    for ls, ltag in [(-1, "L"), (1, "R")]:
        make_oriented_box(f"bench_leg_{ltag}", [bnx, bny + 0.024, bnz], bf, br, 0.0, ls * 0.066, 0.0,
                          [0.056, 0.052, 0.018], "#5e3a22", "props", bevel=0.002)
        karv.set_material(part=f"bench_leg_{ltag}", preset="wood", roughness=0.84)

    # --- Hand-Crafted Layered Leafy Fern / Shrub Rosettes (ZERO green ball bushes!) ---
    shrub_spots = [
        (0.84, 0.44, 0.125, 0.095, "#96cf48", "#478f37", "#1e4f24", 1010, "#ffd4e5"),
        (0.76, 0.66, 0.102, 0.078, "#9fd44a", "#4e993b", "#205425", 1011, "#fff29c"),
        (0.56, 0.72, 0.096, 0.072, "#8cc944", "#458d35", "#1f4f24", 1012, "#fff9eb"),
        (-0.68, 0.62, 0.110, 0.084, "#96cf48", "#478f37", "#1e4f24", 1013, "#d6c4ff"),
        (-0.88, 0.28, 0.100, 0.078, "#9fd44a", "#4d963a", "#205425", 1014, "#ffd4e5"),
        # Extra shoreline ferns leaning over pond banks
        (0.03, 0.28, 0.085, 0.080, "#8ad154", "#3d8734", "#1b4a26", 1015, None),
        (0.49, 0.12, 0.088, 0.078, "#8ad154", "#3d8734", "#1b4a26", 1016, None),
    ]
    for s_i, (sx, sz, s_rad, s_h, c_top, c_mid, c_bot, sd, bcol) in enumerate(shrub_spots):
        sy = terrain_y(sx, sz) - 0.012
        blades = []
        # 3 spiral tiers of curved radiating fern/leaf blades!
        tier_cfg = [
            (7, s_rad * 1.05, s_h * 0.56, 0.022, c_bot, c_mid),
            (6, s_rad * 0.76, s_h * 0.92, 0.019, c_mid, c_top),
            (4, s_rad * 0.42, s_h * 1.18, 0.016, c_mid, c_top),
        ]
        bi = 0
        for n_b, reach, lift_y, r_w, cb, ct in tier_cfg:
            for k in range(n_b):
                a = (2.0 * math.pi * k) / n_b + bi * 0.43 + sd * 0.19
                bx = sx + math.cos(a) * 0.014
                bz = sz + math.sin(a) * 0.014
                tip = [sx + math.cos(a) * reach, sy + lift_y, sz + math.sin(a) * reach]
                bn = f"shrub_{s_i}_{bi}"
                karv.spike(
                    name=bn, base=[bx, sy, bz], tip=tip,
                    r_base=r_w * 0.55, r_mid=r_w, r_tip=0.002,
                    bend=[math.cos(a) * reach * 0.12, lift_y * 0.48, math.sin(a) * reach * 0.12],
                    samples=4, sides=4, profile="blade",
                    group="nature", color=ct, flat=True,
                )
                karv.paint_fill(part=bn, color=ct, color2=cb, mix_mode="height",
                                per_face=False, jitter=0.02, seed=sd + bi)
                blades.append(bn)
                bi += 1
        karv.merge(into=f"shrub_fern_{s_i:02d}", parts=blades, keep=False)
        karv.set_material(part=f"shrub_fern_{s_i:02d}", preset="matte", roughness=0.84,
                          subsurface=0.28, double_sided=True)
        # Tiny blossom buds peeking from leafy shrub heart!
        if bcol is not None:
            for fl_i in range(3):
                fa = fl_i * 2.1 + sd
                fx = sx + math.cos(fa) * s_rad * 0.36
                fz = sz + math.sin(fa) * s_rad * 0.36
                fy = sy + s_h * (0.68 + 0.14 * (fl_i % 2))
                karv.add_part(name=f"shrub_bud_{s_i}_{fl_i}", kind="icosphere", radius=0.013, subdiv=1,
                              scale=[1.1, 0.72, 1.1], pos=[fx, fy, fz], group="nature", color=bcol, flat=True)
                karv.set_material(part=f"shrub_bud_{s_i}_{fl_i}", preset="matte", roughness=0.72, subsurface=0.35)

    flower_spots = [
        (0.62, 0.64, "#fff29c"), (0.65, 0.62, "#ffd1e2"), (0.60, 0.67, "#fff9eb"),
        (0.79, 0.36, "#ffd1e2"), (0.81, 0.39, "#fff29c"), (0.76, 0.34, "#d6c4ff"),
        (0.50, 0.44, "#fff29c"), (0.48, 0.47, "#ffd1e2"),
        (-0.48, 0.38, "#fff29c"), (-0.50, 0.41, "#d6c4ff"),
        (-0.32, 0.78, "#ffd1e2"), (-0.28, 0.76, "#fff9eb"),
    ]
    for f_i, (fx, fz, fcol) in enumerate(flower_spots):
        fy = terrain_y(fx, fz)
        karv.add_part(name=f"flower_stem_{f_i:02d}", kind="cylinder", r_bot=0.004, r_top=0.003,
                      height=0.036, sides=5, pos=[fx, fy + 0.016, fz], group="nature", color="#3f8735", flat=False)
        karv.set_material(part=f"flower_stem_{f_i:02d}", preset="matte", roughness=0.85)
        karv.add_part(name=f"flower_bloom_{f_i:02d}", kind="icosphere", radius=0.014, subdiv=1,
                      scale=[1.1, 0.65, 1.1], pos=[fx, fy + 0.036, fz], group="nature", color=fcol, flat=False)
        karv.set_material(part=f"flower_bloom_{f_i:02d}", preset="matte", roughness=0.72, subsurface=0.32)

    # --- Wooden Barrels & Supply Crate beside terrace wall / stairs ---
    for i, (bx, bz, bh, br) in enumerate([(-0.48, 0.16, 0.105, 0.044), (-0.42, 0.09, 0.088, 0.038)]):
        by = terrain_y(bx, bz)
        karv.lathe(name=f"barrel_{i}", profile=[[br * 0.85, 0.0], [br, bh * 0.5], [br * 0.85, bh]],
                   sides=12, pos=[bx, by, bz], group="props", color="#7d4f2e", flat=False)
        karv.set_material(part=f"barrel_{i}", preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.48, roughness=0.82)
        for hf in [0.22, 0.78]:
            karv.add_part(name=f"barrel_hoop_{i}_{int(hf*10)}", kind="torus",
                          major=br * 0.96, minor=0.005, sides=16, segs=6,
                          pos=[bx, by + bh * hf, bz], group="props", color="#323038", flat=False)
            karv.set_material(part=f"barrel_hoop_{i}_{int(hf*10)}", preset="metal", metallic=0.86, roughness=0.45)

    cx0, cz0 = -0.55, 0.12
    cy0 = terrain_y(cx0, cz0) + 0.036
    karv.add_part(name="supply_crate", kind="box", size=[0.082, 0.078, 0.082],
                  pos=[cx0, cy0, cz0], rot=[0, 24, 0], group="props", color="#9c6a42", flat=True)
    karv.bevel(part="supply_crate", width=0.004, segments=1)
    karv.set_material(part="supply_crate", preset="wood", bump_type="wood_grain", bump_scale=22.0, bump_strength=0.48, roughness=0.82)

    # --- Rustic Wooden Cliff Overlook Fence + Sagging Hemp Rope ---
    fence_pts = [(-0.74, 0.56), (-0.58, 0.72), (-0.36, 0.82), (-0.14, 0.86)]
    rope_top = []
    for i, (fx, fz) in enumerate(fence_pts):
        fy = terrain_y(fx, fz) - 0.015
        karv.add_part(name=f"fence_post_{i}", kind="cylinder", r_bot=0.016, r_top=0.013, height=0.135, sides=6,
                      pos=[fx, fy + 0.062, fz], rot=[4 * (i % 2 - 0.5), i * 18, 5 * (i % 2 - 0.5)],
                      group="props", color="#6c452a", flat=True)
        karv.set_material(part=f"fence_post_{i}", preset="wood", bump_type="wood_grain", bump_scale=24.0, bump_strength=0.45, roughness=0.86)
        rope_top.append([fx, fy + 0.105, fz])
        if i < len(fence_pts) - 1:
            nx, nz = fence_pts[i + 1]
            ny = terrain_y(nx, nz) - 0.015
            rope_top.append([(fx + nx) * 0.5, (fy + ny) * 0.5 + 0.080, (fz + nz) * 0.5])
    karv.tube(name="fence_rope", points=rope_top, radius=0.007, sides=6, samples=18,
              group="props", color="#ccb07c", flat=False)
    karv.set_material(part="fence_rope", preset="fabric", roughness=0.92)

    # --- Glowing Fantasy Mushrooms (4 clusters around sakura, pond, lantern, oak!) ---
    mush_clusters = [
        (-0.56, 0.22, True), (0.04, 0.34, True), (-0.34, 0.56, False), (0.58, 0.08, True),
    ]
    m_idx = 0
    for mx0, mz0, is_cyan in mush_clusters:
        for dx, dz, mh, mr in [(0.0, 0.0, 0.056, 0.028), (0.032, 0.022, 0.038, 0.020), (-0.026, 0.026, 0.030, 0.016)]:
            mx, mz = mx0 + dx, mz0 + dz
            my = terrain_y(mx, mz) - 0.005
            karv.add_part(name=f"mush_stem_{m_idx}", kind="cylinder", r_bot=mr * 0.36, r_top=mr * 0.25,
                          height=mh, sides=7, pos=[mx, my + mh * 0.5, mz], group="nature", color="#e8dfd0", flat=False)
            karv.set_material(part=f"mush_stem_{m_idx}", preset="matte", roughness=0.82)
            col = "#54f5e8" if is_cyan else "#ff8e72"
            em = "#2ce8d8" if is_cyan else "#ff7048"
            karv.add_part(name=f"mush_cap_{m_idx}", kind="icosphere", radius=mr, subdiv=2,
                          scale=[1.0, 0.62, 1.0], pos=[mx, my + mh, mz], group="nature", color=col, flat=False)
            karv.set_material(part=f"mush_cap_{m_idx}", preset="emissive", emissive=em, emissive_strength=1.4,
                              roughness=0.35, subsurface=0.4)
            m_idx += 1

    # --- Mossy Shoreline Boulders & Cliff Rim Rocks (12 sculpted boulders!) ---
    boulder_specs = [
        (0.05, 0.44, 0.075, 0.048, 0.062, 961),
        (0.42, 0.42, 0.082, 0.052, 0.065, 962),
        (0.08, 0.72, 0.068, 0.045, 0.058, 963),
        (0.39, 0.76, 0.074, 0.050, 0.062, 964),
        (0.09, 0.87, 0.080, 0.054, 0.072, 965),  # waterfall lip boulder L hugging chute
        (0.38, 0.86, 0.082, 0.056, 0.070, 966),  # waterfall lip boulder R hugging chute
        (0.04, 0.94, 0.052, 0.036, 0.048, 973),  # accent rim stone L
        (0.42, 0.93, 0.054, 0.038, 0.046, 974),  # accent rim stone R
        (-0.84, 0.16, 0.085, 0.055, 0.072, 967),
        (-0.62, -0.34, 0.078, 0.052, 0.068, 968),
        (0.68, -0.22, 0.095, 0.062, 0.080, 969),
        (0.56, -0.74, 0.082, 0.054, 0.068, 970),
        (-0.22, -0.84, 0.088, 0.058, 0.072, 971),
        (0.84, 0.34, 0.072, 0.046, 0.060, 972),
    ]
    for i, (bx, bz, rx, ry, rz, seed) in enumerate(boulder_specs):
        by = terrain_y(bx, bz) + ry * 0.35
        make_mossy_boulder(f"boulder_{i:02d}", [bx, by, bz], [rx, ry, rz],
                           rot=(seed % 15 - 7, seed * 19 % 360, seed % 11 - 5), seed=seed, group="nature")

    # --- Stylized Grass Blade Tufts sprouting around stones, trees & cliff rim! ---
    tuft_spots = [
        (-0.52, 0.36), (-0.72, 0.28), (-0.66, 0.56), (-0.34, 0.76), (-0.08, 0.76),
        (0.54, 0.68), (0.74, 0.54), (0.82, 0.22), (0.64, -0.06), (0.42, -0.34),
        (-0.56, -0.18), (-0.84, -0.24), (-0.42, -0.72), (0.04, -0.74), (0.34, -0.70),
        (0.06, 0.14), (0.48, 0.06), (-0.18, 0.40),
    ]
    g_idx = 0
    for tx, tz in tuft_spots:
        ty = terrain_y(tx, tz) - 0.01
        for k in range(4):
            a = k * 1.58 + g_idx * 0.5
            h = 0.065 + (k % 3) * 0.022
            tip = [tx + math.cos(a) * 0.042, ty + h, tz + math.sin(a) * 0.042]
            karv.spike(
                name=f"grass_blade_{g_idx}_{k}",
                base=[tx + math.cos(a) * 0.012, ty, tz + math.sin(a) * 0.012],
                tip=tip, r_base=0.012, r_tip=0.002,
                bend=[math.cos(a) * 0.015, 0.01, math.sin(a) * 0.015],
                samples=4, sides=4, profile="blade",
                group="nature", color="#68bd44" if k % 2 == 0 else "#439137", flat=False,
            )
            karv.set_material(part=f"grass_blade_{g_idx}_{k}", preset="matte", roughness=0.86, subsurface=0.22)
        g_idx += 1

    # --- 4 Seamless SDF-Clay Sculpted Ghibli Cumulus Clouds (ZERO glued spheres & ZERO UFO tents!) ---
    cloud_specs = [
        ("cloud_left", [-1.22, -0.02, 0.30], 0.96, 16.0, 980),
        ("cloud_right", [1.18, 0.28, -0.24], 0.90, -20.0, 981),
        ("cloud_low", [0.78, -0.66, 0.66], 0.78, 12.0, 982),
        ("cloud_high", [-0.90, 1.18, -0.72], 0.84, -14.0, 983),
    ]
    for cname, (ccx, ccy, ccz), sc, yaw_d, seed in cloud_specs:
        yr = math.radians(yaw_d)
        cw, sw = math.cos(yr), math.sin(yr)
        def cw_pt(lx, ly, lz):
            return [ccx + (lx * cw + lz * sw) * sc, ccy + ly * sc, ccz + (-lx * sw + lz * cw) * sc]
        karv.clay_init(part=cname)
        # Organic asymmetric billowing cloud lobes fused via smooth SDF union (zero creases!)
        lobes = [
            ("main", (0.00, 0.04, 0.00), (0.20, 0.12, 0.13), 0.09),
            ("left_shoulder", (-0.17, 0.02, 0.02), (0.14, 0.09, 0.105), 0.08),
            ("right_shoulder", (0.18, 0.01, -0.02), (0.15, 0.085, 0.105), 0.08),
            ("crest_l", (-0.06, 0.11, -0.01), (0.12, 0.095, 0.10), 0.075),
            ("crest_r", (0.09, 0.08, 0.03), (0.10, 0.08, 0.09), 0.075),
            ("tail_l", (-0.30, -0.005, -0.01), (0.10, 0.048, 0.072), 0.065),
            ("tail_r", (0.31, -0.01, 0.01), (0.095, 0.044, 0.068), 0.065),
        ]
        for lid, (lx, ly, lz), (rx, ry, rz), blend in lobes:
            karv.clay_add(
                part=cname, id=lid, shape="ellipsoid", op="smooth_union",
                center=cw_pt(lx, ly, lz), radii=[rx * sc, ry * sc, rz * sc],
                blend=blend * sc,
            )
        # Slice underside flat cleanly like real wind-sheared Studio Ghibli cumulus!
        karv.clay_add(
            part=cname, id="flat_base", shape="plane", op="keep_above",
            point=[ccx, ccy - 0.026 * sc, ccz], normal=[0, 1, 0], blend=0.028 * sc,
        )
        karv.clay_build(part=cname, res=44, project_iters=2, smooth_iters=1, flat=False)
        karv.shade(part=cname, flat=False)
        karv.paint_fill(part=cname, color="#fff6ec", color2="#98aad1", mix_mode="height",
                        per_face=False, jitter=0.006, seed=seed)
        karv.paint_fill(part=cname, color="#879bc7", color2="#b4c0dc", mix_mode="normal",
                        normal_dir=[0, -1, 0], min_dot=0.25, max_dot=1.0, strength=0.65,
                        per_face=False, seed=seed + 3)
        karv.set_material(part=cname, preset="matte", roughness=0.95, subsurface=0.45,
                          emissive="#ffe2cf", emissive_strength=0.14)

    # --- 12 Floating Glowing Aether Spirit Motes / Fireflies ---
    motes = [
        # Near underside crystals (cyan)
        (-0.32, -0.62, 0.58, True), (0.34, -0.58, 0.62, True), (0.04, -1.16, 0.18, True),
        (0.72, -0.44, 0.16, True), (-0.74, -0.46, 0.22, True),
        # Waterfall mist sparkles (cyan)
        (0.14, -0.20, 1.18, True), (0.34, -0.44, 1.16, True),
        # Cozy fireflies drifting near sakura, bridge & tower balcony (warm gold!)
        (-0.56, 0.78, 0.36, False), (-0.82, 0.96, 0.08, False), (0.14, 0.48, 0.64, False),
        (0.56, 0.62, 0.38, False), (-0.12, 1.42, 0.16, False),
    ]
    for i, (mx, my, mz, is_cyan) in enumerate(motes):
        karv.add_part(
            name=f"mote_{i:02d}", kind="icosphere", radius=0.014 if i % 2 == 0 else 0.010, subdiv=1,
            pos=[mx, my, mz], group="fx", color="#8afff5" if is_cyan else "#ffe28a", flat=False,
        )
        karv.set_material(part=f"mote_{i:02d}", preset="emissive",
                          emissive="#45fff0" if is_cyan else "#ffca57", emissive_strength=4.5, roughness=0.1)


def build_scene():
    karv.new(name="aetheria")
    build_island_base()
    build_islets_roots_crystals()
    build_sanctuary_tower()
    build_footbridge()
    build_water_feature()
    build_trees()
    build_props_and_clouds()
    stats = karv.stats()
    karv.save(path="aetheria.karv.json")
    return stats


build_scene()
