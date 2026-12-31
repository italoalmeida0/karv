import math
import karv

# ==============================================================================
# VALKYRIE MK-IV — Sci-Fi Orbital Pilot Helmet on Illuminated Display Stand
# Pure-Rust Karv 1.0 Flagship Hard-Surface Showcase
# ==============================================================================

CY = 0.635
CZ = -0.038

# Master Palette — Aerospace Pearl + Matte Carbon + Titanium + Burnt Orange + Gold
C_WHITE = "#e9eef3"
C_WHITE_DIM = "#d5dde5"
C_CARBON = "#1a1f27"
C_GUNMETAL = "#2a313d"
C_TITANIUM = "#8b96a5"
C_TITANIUM_DK = "#4f5866"
C_CHROME = "#cfd7e0"
C_GOLD = "#d4a23c"
C_ORANGE = "#d95b26"
C_RUBBER = "#171a20"
C_OBSIDIAN = "#0c0f14"
C_GLASS = "#7dd0e4"
C_CYAN = "#00e8ff"
C_AMBER = "#ff9a1f"
C_RED_LED = "#ff3b30"
C_WARM_LED = "#fff3d6"


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def v_add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def v_sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def v_scale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def v_len(a):
    return math.sqrt(v_dot(a, a))


def v_norm(a):
    l = v_len(a)
    if l < 1e-9:
        return [0.0, 1.0, 0.0]
    return [a[0] / l, a[1] / l, a[2] / l]


def ortho_basis(axis):
    w = v_norm(axis)
    ref = [0.0, 1.0, 0.0] if abs(w[1]) < 0.90 else [1.0, 0.0, 0.0]
    u = v_norm(v_cross(ref, w))
    v = v_norm(v_cross(w, u))
    return u, v, w


# Catmull-Rom spline evaluator for silky hose / antenna / HUD curves
def catmull_rom(pts, samples=32):
    if len(pts) < 2:
        return list(pts)
    ext = [v_sub(v_scale(pts[0], 2.0), pts[1])] + list(pts) + [v_sub(v_scale(pts[-1], 2.0), pts[-2])]
    n_seg = len(pts) - 1
    out = []
    for k in range(samples + 1):
        s = (k / samples) * n_seg
        i = int(s)
        if i >= n_seg:
            i = n_seg - 1
        t = s - i
        t2 = t * t
        t3 = t2 * t
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        p = [
            0.5 * (
                2.0 * p1[c]
                + (-p0[c] + p2[c]) * t
                + (2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c]) * t2
                + (-p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c]) * t3
            )
            for c in range(3)
        ]
        out.append(p)
    return out


# ------------------------------------------------------------------------------
# Oriented Lathe & Bolt Ring Builders (exact vector alignment, zero Euler bugs!)
# profile: list of [radius, axial_offset]
# ------------------------------------------------------------------------------
def lathe_oriented(name, profile, origin, axis, sides=28, color=C_TITANIUM, group="details", cap_start=True, cap_end=True, flat=False):
    u, v, w = ortho_basis(axis)
    rings = []
    for r, h in profile:
        rr = max(r, 0.0005)
        c = v_add(origin, v_scale(w, h))
        ring = []
        for i in range(sides):
            ang = (i / sides) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            pt = v_add(c, v_add(v_scale(u, rr * ca), v_scale(v, rr * sa)))
            ring.append(pt)
        rings.append(ring)
    karv.loft(
        name=name,
        rings=rings,
        cap_bottom=cap_start,
        cap_top=cap_end,
        color=color,
        group=group,
        flat=flat,
    )


# True HOLLOW closed-profile annular ring (zero solid cap across center!)
# profile: closed loop of [r, axial_h] cross-section points (last connects back to first)
def annulus_oriented(name, profile, origin, axis, sides=36, color=C_TITANIUM, group="details", flat=False):
    u, v, w = ortho_basis(axis)
    prof_rings = []
    closed_prof = list(profile) + [profile[0]]
    for r, h in closed_prof:
        rr = max(r, 0.0005)
        c = v_add(origin, v_scale(w, h))
        ring = []
        for i in range(sides):
            ang = (i / sides) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            pt = v_add(c, v_add(v_scale(u, rr * ca), v_scale(v, rr * sa)))
            ring.append(pt)
        prof_rings.append(ring)
    karv.loft(
        name=name,
        rings=prof_rings,
        cap_bottom=False,
        cap_top=False,
        color=color,
        group=group,
        flat=flat,
    )


def bolt_ring_oriented(prefix, origin, axis, ring_r, axial_h, count=8, bolt_r=0.006, bolt_h=0.006, color=C_CHROME, group="details", phase=0.0):
    u, v, w = ortho_basis(axis)
    names = []
    # Merge all bolts in a ring or create crisp individual hex socket bolts
    for k in range(count):
        ang = phase + (k / count) * 2.0 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)
        bp = v_add(origin, v_add(v_scale(w, axial_h), v_add(v_scale(u, ring_r * ca), v_scale(v, ring_r * sa))))
        bname = f"{prefix}_{k}"
        prof = [
            [bolt_r * 1.15, -0.002],
            [bolt_r * 1.15, bolt_h * 0.65],
            [bolt_r * 0.88, bolt_h],
            [bolt_r * 0.50, bolt_h * 0.72],
        ]
        lathe_oriented(bname, prof, bp, w, sides=6, color=color, group=group, flat=True)
        names.append(bname)
    return names


def box_oriented(name, center, x_dir, y_dir, z_dir, sx, sy, sz, color=C_GUNMETAL, group="details", bevel_ratio=0.14):
    # Builds a crisp chamfered rectangular solid oriented along (x_dir, y_dir, z_dir)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    b = min(sx, sy, sz) * bevel_ratio
    u = v_norm(x_dir)
    v = v_norm(y_dir)
    w = v_norm(z_dir)

    def pt(px, py, pz):
        return v_add(center, v_add(v_scale(u, px), v_add(v_scale(v, py), v_scale(w, pz))))

    # 4 rings along w with beveled ends
    rings = []
    layers = [
        (-hz, hx - b, hy - b),
        (-hz + b, hx, hy),
        (hz - b, hx, hy),
        (hz, hx - b, hy - b),
    ]
    for z, rx, ry in layers:
        bx = min(b * 0.7, rx * 0.25)
        by = min(b * 0.7, ry * 0.25)
        rings.append([
            pt(rx - bx, -ry, z),
            pt(rx, -ry + by, z),
            pt(rx, ry - by, z),
            pt(rx - bx, ry, z),
            pt(-rx + bx, ry, z),
            pt(-rx, ry - by, z),
            pt(-rx, -ry + by, z),
            pt(-rx + bx, -ry, z),
        ])
    karv.loft(name=name, rings=rings, cap_bottom=True, cap_top=True, color=color, group=group, flat=True)


# ------------------------------------------------------------------------------
# Parametric Aerospace Cranial Surface (Refined Sleek Fighter-Pilot Silhouette!)
# ------------------------------------------------------------------------------
def helmet_base(theta, phi):
    cp = math.cos(phi)
    sp = math.sin(phi)
    st = math.sin(theta)
    ct = math.cos(theta)

    back_factor = smoothstep(-0.08, 0.85, -ct)
    front_factor = smoothstep(-0.08, 0.85, ct)

    # Broader athletic temples, sleeker dome crown, tapered jawline
    temple_bulge = 0.018 * math.exp(-((phi - 0.14) / 0.36) ** 2) * (st * st)
    jaw_taper = 0.052 * smoothstep(-0.10, -0.88, sp)
    crown_taper = 0.018 * smoothstep(0.45, 0.98, sp)
    rx = 0.240 + temple_bulge - jaw_taper - crown_taper

    # Sleeker lower-profile interceptor dome (not bulbous!)
    ry_up = 0.248 - 0.014 * front_factor * smoothstep(0.18, 0.85, sp)
    ry_dn = 0.258
    ry = ry_up if sp >= 0.0 else ry_dn

    # Swept aerodynamic rear tail peaking slightly higher (phi ~ 0.18)
    rear_tail = 0.080 * back_factor * math.exp(-((phi - 0.18) / 0.56) ** 2)
    rear_nape_in = 0.078 * back_factor * smoothstep(-0.16, -0.78, sp)
    brow_peak = 0.022 * front_factor * math.exp(-((phi - 0.26) / 0.24) ** 2)
    chin_drop_in = 0.026 * front_factor * smoothstep(-0.22, -0.75, sp)
    rz = 0.258 + rear_tail - rear_nape_in + brow_peak - chin_drop_in

    # Subtle squaring of the side-crown shoulder planes for aggressive stealth CAD feel
    shoulder = 0.008 * math.exp(-((abs(abs(theta) - 0.95)) / 0.35) ** 2) * math.exp(-((phi - 0.52) / 0.30) ** 2)

    x = rx * cp * st + (1.0 if st >= 0 else -1.0) * shoulder * 0.65
    y = CY + ry * sp + 0.014 * back_factor * math.exp(-((phi - 0.18) / 0.45) ** 2) + shoulder * 0.6
    z = CZ + rz * cp * ct

    return [x, y, z]


def helmet_normal(theta, phi):
    eps = 0.004
    p_u1 = helmet_base(theta + eps, phi)
    p_u0 = helmet_base(theta - eps, phi)
    p_v1 = helmet_base(theta, clamp(phi + eps, -1.54, 1.54))
    p_v0 = helmet_base(theta, clamp(phi - eps, -1.54, 1.54))
    du = v_sub(p_u1, p_u0)
    dv = v_sub(p_v1, p_v0)
    n = v_cross(du, dv)
    if v_len(n) < 1e-8:
        return [0.0, 1.0 if phi >= 0 else -1.0, 0.0]
    return v_norm(n)


def helmet_pt(theta, phi, dr=0.0):
    p = helmet_base(theta, phi)
    if abs(dr) < 1e-9:
        return p
    return v_add(p, v_scale(helmet_normal(theta, phi), dr))


def brow_phi(theta):
    at = abs(theta)
    dip = -0.092 * math.exp(-(at / 0.35) ** 2)
    arch = 0.088 * math.exp(-((at - 0.68) / 0.35) ** 2)
    corner_drop = -0.075 * smoothstep(0.86, 1.24, at)
    return 0.285 + dip + arch + corner_drop


def visor_bottom_phi(theta):
    at = abs(theta)
    cheek_rise = 0.275 * smoothstep(0.30, 1.18, at)
    nose_dip = -0.036 * math.exp(-(at / 0.26) ** 2)
    return -0.285 + nose_dip + cheek_rise


# Walk cleanly along the top meridian (X=0) using continuous angle s in [0, 1]
def dorsal_spine_pt_n(u, dr=0.014):
    # u=0 -> brow center (theta=0, phi=0.31); u=1 -> rear occipital tail (theta=pi, phi=-0.26)
    alpha_start = 0.30
    alpha_end = math.pi + 0.24
    alpha = alpha_start + (alpha_end - alpha_start) * u
    if alpha <= math.pi * 0.5:
        th, phi = 0.0, alpha
    else:
        th, phi = math.pi, math.pi - alpha
    p = helmet_pt(th, phi, dr)
    n = helmet_normal(th, phi)
    # Keep tangent smooth directly from finite difference in u
    return p, n, th, phi


# Solid double-curved beveled armor panel builder using Karv loft
def curved_panel(
    name,
    theta_fn_lo,
    theta_fn_hi,
    phi_lo,
    phi_hi,
    t_in,
    t_out,
    color,
    group="shell",
    nu=20,
    nv=14,
    phi_lo_fn=None,
    phi_hi_fn=None,
    bevel_s=0.55,
    flat=False,
):
    rings = []
    v_samples = [(0.0, bevel_s)]
    for j in range(nv + 1):
        v = j / nv
        scale = 1.0
        if j == 0:
            v = 0.016
            scale = 0.90
        elif j == nv:
            v = 0.984
            scale = 0.90
        v_samples.append((v, scale))
    v_samples.append((1.0, bevel_s))

    thick = t_out - t_in
    mid = 0.5 * (t_in + t_out)

    for v, s in v_samples:
        ht = 0.5 * thick * s
        lo_t = mid - ht
        hi_t = mid + ht
        ring = []
        th0 = theta_fn_lo(v) if callable(theta_fn_lo) else theta_fn_lo
        th1 = theta_fn_hi(v) if callable(theta_fn_hi) else theta_fn_hi
        for i in range(nu + 1):
            u = i / nu
            es = 1.0
            if i == 0 or i == nu:
                es = bevel_s
            elif i == 1 or i == nu - 1:
                es = 0.92
            dr = mid + (hi_t - mid) * es
            th = th0 + (th1 - th0) * u
            pl = phi_lo_fn(th) if phi_lo_fn is not None else phi_lo
            ph = phi_hi_fn(th) if phi_hi_fn is not None else phi_hi
            ring.append(helmet_pt(th, pl + (ph - pl) * v, dr))
        for i in range(nu, -1, -1):
            u = i / nu
            es = 1.0
            if i == 0 or i == nu:
                es = bevel_s
            elif i == 1 or i == nu - 1:
                es = 0.92
            dr = mid + (lo_t - mid) * es
            th = th0 + (th1 - th0) * u
            pl = phi_lo_fn(th) if phi_lo_fn is not None else phi_lo
            ph = phi_hi_fn(th) if phi_hi_fn is not None else phi_hi
            ring.append(helmet_pt(th, pl + (ph - pl) * v, dr))
        rings.append(ring)

    karv.loft(name=name, rings=rings, cap_bottom=True, cap_top=True, color=color, group=group, flat=flat)


def closed_shell_dome(name, dr, color, group="shell", n_phi=26, n_th=56, recess_visor=False, flat=False):
    rings = []
    phi_min = -1.06
    phi_max = 1.548
    for j in range(n_phi + 1):
        v = j / n_phi
        phi = phi_min + (phi_max - phi_min) * v
        ring = []
        for i in range(n_th):
            th = (i / n_th) * 2.0 * math.pi
            th_w = th - 2.0 * math.pi if th > math.pi else th
            local_dr = dr
            if recess_visor:
                at = abs(th_w)
                if at < 1.24:
                    pb = brow_phi(th_w) + 0.025
                    pl = visor_bottom_phi(th_w) - 0.025
                    if pl < phi < pb:
                        w_th = smoothstep(1.22, 0.88, at)
                        w_ph = smoothstep(pl, pl + 0.14, phi) * smoothstep(pb, pb - 0.14, phi)
                        local_dr -= 0.125 * w_th * w_ph
            ring.append(helmet_pt(th_w, phi, local_dr))
        rings.append(ring)
    karv.loft(name=name, rings=rings, cap_bottom=True, cap_top=True, color=color, group=group, flat=flat)


def corrugated_hose(prefix, ctrl_pts, r_core, r_rib, rib_count, color_hose, color_rib, group="respirator"):
    # Core smooth braided hose
    pts = catmull_rom(ctrl_pts, samples=38)
    karv.tube(name=f"{prefix}_core", points=pts, radius=r_core, sides=16, color=color_hose, group=group, flat=False)
    # 3D corrugated ribs aligned perpendicular to exact curve tangent!
    n_pts = len(pts)
    for k in range(1, rib_count):
        f = (k / rib_count) * (n_pts - 1)
        idx = int(f)
        if idx >= n_pts - 1:
            idx = n_pts - 2
        t = f - idx
        pos = v_add(v_scale(pts[idx], 1.0 - t), v_scale(pts[idx + 1], t))
        tang = v_norm(v_sub(pts[idx + 1], pts[idx]))
        prof = [
            [r_core * 0.96, -0.0046],
            [r_rib, -0.0022],
            [r_rib * 1.03, 0.0],
            [r_rib, 0.0022],
            [r_core * 0.96, 0.0046],
        ]
        lathe_oriented(f"{prefix}_rib_{k}", prof, pos, tang, sides=14, color=color_rib, group=group, flat=False)


# ==============================================================================
# BUILD VALKYRIE MK-IV
# ==============================================================================
def build_helmet():
    karv.new("valkyrie_mk4")

    # ------------------------------------------------------------------
    # 1. SHELL — Smooth Aerospace Dome, Split Armor Panels, Stripes, Crest
    # ------------------------------------------------------------------
    closed_shell_dome("shell_inner_core", dr=-0.011, color=C_OBSIDIAN, group="shell", n_phi=28, n_th=56, recess_visor=True, flat=False)

    # Upper crown pearl armor dome
    curved_panel(
        "shell_crown_top",
        theta_fn_lo=-math.pi + 0.004,
        theta_fn_hi=math.pi - 0.004,
        phi_lo=0.35,
        phi_hi=1.485,
        t_in=-0.004,
        t_out=0.014,
        color=C_WHITE,
        group="shell",
        nu=64,
        nv=22,
        phi_lo_fn=lambda th: brow_phi(th) + 0.012 if abs(th) < 1.24 else 0.222 + 0.025 * math.cos(th * 2.0),
        phi_hi_fn=lambda th: 1.485,
        flat=False,
    )
    apex_rings = [[helmet_pt((i / 36.0) * 2.0 * math.pi, 1.43 + (1.568 - 1.43) * (k / 7.0), 0.014) for i in range(36)] for k in range(8)]
    karv.loft(name="shell_crown_cap", rings=apex_rings, cap_bottom=True, cap_top=True, color=C_WHITE, group="shell", flat=False)

    # Rear occipital pearl armor fairing (precision-milled 3mm split seam below crown!)
    curved_panel(
        "shell_occipital_upper",
        theta_fn_lo=1.20,
        theta_fn_hi=2.0 * math.pi - 1.20,
        phi_lo=-0.34,
        phi_hi=0.21,
        t_in=-0.005,
        t_out=0.0185,
        color=C_WHITE,
        group="shell",
        nu=48,
        nv=16,
        phi_lo_fn=lambda th: -0.34 - 0.14 * smoothstep(1.45, 2.75, abs(th - math.pi)),
        phi_hi_fn=lambda th: 0.208 + 0.025 * math.cos(th * 2.0),
        flat=False,
    )

    # Lower occipital matte carbon nape armor
    curved_panel(
        "shell_occipital_lower",
        theta_fn_lo=1.20,
        theta_fn_hi=2.0 * math.pi - 1.20,
        phi_lo=-0.92,
        phi_hi=-0.34,
        t_in=-0.006,
        t_out=0.012,
        color=C_CARBON,
        group="shell",
        nu=38,
        nv=10,
        phi_lo_fn=lambda th: -0.92,
        phi_hi_fn=lambda th: -0.33 - 0.14 * smoothstep(1.45, 2.75, abs(th - math.pi)) + 0.02,
        flat=False,
    )

    # Sleek tapered brow ridge overhang (tightly integrated into crown!)
    curved_panel(
        "shell_brow_ridge",
        theta_fn_lo=-1.14,
        theta_fn_hi=1.14,
        phi_lo=0.0,
        phi_hi=0.1,
        t_in=0.003,
        t_out=0.023,
        color=C_WHITE,
        group="shell",
        nu=40,
        nv=8,
        phi_lo_fn=lambda th: brow_phi(th) - 0.018,
        phi_hi_fn=lambda th: brow_phi(th) + 0.072 - 0.018 * smoothstep(0.55, 1.15, abs(th)),
        flat=False,
    )

    # Conformal aerospace squadron accent stripes (Burnt Orange + Matte Carbon + Gold pinstripe!)
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        # Upper racing stripe sweeping from front brow shoulder back across temples toward rear tail!
        curved_panel(
            f"stripe_orange_{side}",
            theta_fn_lo=(0.14 if sgn > 0 else -1.85),
            theta_fn_hi=(1.85 if sgn > 0 else -0.14),
            phi_lo=0.0,
            phi_hi=0.1,
            t_in=0.010,
            t_out=0.0168,
            color=C_ORANGE,
            group="shell",
            nu=28,
            nv=5,
            phi_lo_fn=lambda th: 0.44 + 0.10 * math.exp(-((abs(th) - 0.8) / 0.55) ** 2) - 0.14 * smoothstep(0.9, 1.9, abs(th)),
            phi_hi_fn=lambda th: 0.51 + 0.11 * math.exp(-((abs(th) - 0.8) / 0.55) ** 2) - 0.14 * smoothstep(0.9, 1.9, abs(th)),
            bevel_s=0.72,
            flat=False,
        )
        # Thin carbon pinstripe directly below orange stripe
        curved_panel(
            f"stripe_carbon_{side}",
            theta_fn_lo=(0.24 if sgn > 0 else -2.05),
            theta_fn_hi=(2.05 if sgn > 0 else -0.24),
            phi_lo=0.0,
            phi_hi=0.1,
            t_in=0.010,
            t_out=0.0162,
            color=C_CARBON,
            group="shell",
            nu=28,
            nv=4,
            phi_lo_fn=lambda th: 0.405 + 0.098 * math.exp(-((abs(th) - 0.8) / 0.55) ** 2) - 0.14 * smoothstep(0.9, 2.05, abs(th)),
            phi_hi_fn=lambda th: 0.432 + 0.098 * math.exp(-((abs(th) - 0.8) / 0.55) ** 2) - 0.14 * smoothstep(0.9, 2.05, abs(th)),
            bevel_s=0.75,
            flat=False,
        )
        # Tiny gold squadron tick stripe near brow flank
        curved_panel(
            f"stripe_gold_{side}",
            theta_fn_lo=(0.26 if sgn > 0 else -0.78),
            theta_fn_hi=(0.78 if sgn > 0 else -0.26),
            phi_lo=0.0,
            phi_hi=0.1,
            t_in=0.018,
            t_out=0.0246,
            color=C_GOLD,
            group="shell",
            nu=12,
            nv=3,
            phi_lo_fn=lambda th: brow_phi(th) + 0.026,
            phi_hi_fn=lambda th: brow_phi(th) + 0.044,
            bevel_s=0.78,
            flat=False,
        )

        # Rear occipital burnt-orange wing stripe
        curved_panel(
            f"stripe_rear_orange_{side}",
            theta_fn_lo=(2.05 if sgn > 0 else -2.85),
            theta_fn_hi=(2.85 if sgn > 0 else -2.05),
            phi_lo=0.0,
            phi_hi=0.1,
            t_in=0.014,
            t_out=0.0218,
            color=C_ORANGE,
            group="shell",
            nu=14,
            nv=4,
            phi_lo_fn=lambda th: 0.08 + 0.05 * math.cos(th),
            phi_hi_fn=lambda th: 0.145 + 0.05 * math.cos(th),
            bevel_s=0.72,
            flat=False,
        )

        # Sculpted pearl-white side cheek cowls
        curved_panel(
            f"shell_cheek_cowl_{side}",
            theta_fn_lo=(0.35 if sgn > 0 else -1.26),
            theta_fn_hi=(1.26 if sgn > 0 else -0.35),
            phi_lo=0.0,
            phi_hi=0.1,
            t_in=-0.004,
            t_out=0.021,
            color=C_WHITE,
            group="shell",
            nu=24,
            nv=12,
            phi_lo_fn=lambda th: -0.78 + 0.16 * smoothstep(0.6, 1.25, abs(th)),
            phi_hi_fn=lambda th: visor_bottom_phi(th) - 0.016,
            flat=False,
        )

    # Dorsal Central Aero Crest / Fin Spine (36 smooth rings, zero kink!)
    crest_rings = []
    inlay_rings = []
    n_sp = 36
    for j in range(n_sp + 1):
        u = j / n_sp
        p, n, _, _ = dorsal_spine_pt_n(u, 0.013)
        fin_h = 0.028 * smoothstep(0.0, 0.16, u) * smoothstep(1.0, 0.84, u) + 0.011 * math.sin(math.pi * u)
        w_base = 0.046 * (0.68 + 0.34 * smoothstep(0.0, 0.22, u) * smoothstep(1.0, 0.72, u))
        w_top = w_base * 0.62
        crest_rings.append([
            [p[0] - w_base, p[1] - n[1] * 0.008, p[2] - n[2] * 0.008],
            [p[0] - w_base * 0.90, p[1] + n[1] * fin_h * 0.60, p[2] + n[2] * fin_h * 0.60],
            [p[0] - w_top, p[1] + n[1] * fin_h, p[2] + n[2] * fin_h],
            [p[0] + w_top, p[1] + n[1] * fin_h, p[2] + n[2] * fin_h],
            [p[0] + w_base * 0.90, p[1] + n[1] * fin_h * 0.60, p[2] + n[2] * fin_h * 0.60],
            [p[0] + w_base, p[1] - n[1] * 0.008, p[2] - n[2] * 0.008],
        ])
        if 0.05 <= u <= 0.90:
            iw = w_top * 0.68
            inlay_rings.append([
                [p[0] - iw, p[1] + n[1] * (fin_h - 0.009), p[2] + n[2] * (fin_h - 0.009)],
                [p[0] - iw * 0.88, p[1] + n[1] * (fin_h + 0.002), p[2] + n[2] * (fin_h + 0.002)],
                [p[0] + iw * 0.88, p[1] + n[1] * (fin_h + 0.002), p[2] + n[2] * (fin_h + 0.002)],
                [p[0] + iw, p[1] + n[1] * (fin_h - 0.009), p[2] + n[2] * (fin_h - 0.009)],
            ])
    karv.loft(name="shell_dorsal_crest", rings=crest_rings, cap_bottom=True, cap_top=True, color=C_WHITE, group="shell", flat=False)
    karv.loft(name="shell_dorsal_inlay", rings=inlay_rings, cap_bottom=True, cap_top=True, color=C_CARBON, group="shell", flat=False)

    # Dorsal brow sleek optical rangefinder bar (low-profile, dual cyan micro-lenses!)
    p_br, n_br, _, _ = dorsal_spine_pt_n(0.025, 0.018)
    t_br = v_norm(v_cross([1.0, 0.0, 0.0], n_br))
    box_oriented("brow_sensor_pod", v_add(p_br, v_scale(n_br, 0.011)), [1.0, 0.0, 0.0], t_br, n_br, 0.072, 0.024, 0.014, color=C_GUNMETAL, group="details", bevel_ratio=0.22)
    for si_x in (-0.016, 0.016):
        box_oriented(f"brow_sensor_lens_{si_x:+.2f}", v_add(v_add(p_br, v_scale(n_br, 0.012)), v_add([si_x, 0.0, 0.0], v_scale(t_br, -0.011))), [1.0, 0.0, 0.0], n_br, v_scale(t_br, -1.0), 0.011, 0.005, 0.005, color=C_CYAN, group="hud", bevel_ratio=0.15)
    box_oriented("brow_accent_bar", v_add(p_br, v_scale(n_br, 0.019)), [1.0, 0.0, 0.0], t_br, n_br, 0.012, 0.036, 0.004, color=C_ORANGE, group="details", bevel_ratio=0.20)

    # Dorsal Recessed Cooling Louver Slats (9 proud angled titanium vanes!)
    for idx in range(9):
        u = 0.20 + idx * 0.068
        p, n, _, _ = dorsal_spine_pt_n(u, 0.016)
        fin_h = 0.028 * smoothstep(0.0, 0.16, u) * smoothstep(1.0, 0.84, u) + 0.011 * math.sin(math.pi * u) + 0.0035
        tang = v_norm(v_cross([1.0, 0.0, 0.0], n))
        louver_n = v_norm(v_add(v_scale(n, 0.80), v_scale(tang, -0.60)))
        louver_t = v_norm(v_cross([1.0, 0.0, 0.0], louver_n))
        pos = v_add(p, v_scale(n, fin_h))
        box_oriented(f"dorsal_slat_{idx}", pos, [1.0, 0.0, 0.0], louver_t, louver_n, 0.038, 0.025, 0.006, color=C_TITANIUM, group="details", bevel_ratio=0.18)

    # Twin Sleek Integrated Aerodynamic Stabilizer Strakes flanking the occipital crest!
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        wing_pts = [
            [sgn * 0.052, 0.800, -0.220],
            [sgn * 0.070, 0.810, -0.268],
            [sgn * 0.086, 0.816, -0.312],
        ]
        wrings = []
        for idx, (wx, wy, wz) in enumerate(wing_pts):
            clen = 0.095 - idx * 0.028
            thick = 0.0085 - idx * 0.0022
            wrings.append([
                [wx - sgn * thick, wy + 0.002, wz + clen * 0.50],
                [wx, wy + 0.009, wz + clen * 0.22],
                [wx + sgn * thick, wy + 0.001, wz - clen * 0.45],
                [wx, wy - 0.007, wz - clen * 0.48],
                [wx - sgn * thick, wy - 0.005, wz + clen * 0.12],
            ])
        karv.loft(name=f"rear_winglet_{side}", rings=wrings, cap_bottom=True, cap_top=True, color=C_WHITE, group="shell", flat=False)

    # Rear Occipital Telemetry / Battery Pack & Coolant Exhaust Ports
    p_pack = helmet_pt(math.pi, -0.02, 0.012)
    n_pack = helmet_normal(math.pi, -0.02)
    t_pack = v_norm(v_cross([1.0, 0.0, 0.0], n_pack))
    box_oriented("rear_pack_housing", v_add(p_pack, v_scale(n_pack, 0.012)), [1.0, 0.0, 0.0], t_pack, n_pack, 0.180, 0.108, 0.044, color=C_GUNMETAL, group="details", bevel_ratio=0.18)
    box_oriented("rear_pack_cap", v_add(p_pack, v_scale(n_pack, 0.032)), [1.0, 0.0, 0.0], t_pack, n_pack, 0.146, 0.078, 0.014, color=C_CARBON, group="details", bevel_ratio=0.16)
    # 4 corner bolts on rear pack
    for bi, (bx, by) in enumerate(((-0.074, -0.040), (0.074, -0.040), (-0.074, 0.040), (0.074, 0.040))):
        bp = v_add(p_pack, v_add(v_scale(n_pack, 0.035), v_add([bx, 0.0, 0.0], v_scale(t_pack, by))))
        lathe_oriented(f"rear_pack_bolt_{bi}", [[0.007, -0.003], [0.007, 0.005], [0.005, 0.007]], bp, n_pack, sides=6, color=C_CHROME, group="details", flat=True)
    # Twin recessed radiator fins on rear pack
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        for fi in range(5):
            fx = sgn * (0.024 + fi * 0.0105)
            fp = v_add(p_pack, v_add(v_scale(n_pack, 0.038), [fx, 0.0, 0.0]))
            box_oriented(f"rear_fin_{side}_{fi}", fp, [1.0, 0.0, 0.0], t_pack, n_pack, 0.0045, 0.048, 0.010, color=C_TITANIUM, group="details", bevel_ratio=0.15)
        # Gold coolant quick-disconnect coupling underneath pack corners
        cp_pos = helmet_pt(math.pi - sgn * 0.34, -0.22, 0.015)
        cn = helmet_normal(math.pi - sgn * 0.34, -0.22)
        lathe_oriented(
            f"rear_coupler_{side}",
            [[0.019, -0.012], [0.019, 0.006], [0.015, 0.012], [0.017, 0.018], [0.013, 0.024], [0.009, 0.024]],
            cp_pos,
            cn,
            sides=16,
            color=C_GOLD,
            group="details",
            flat=False,
        )
    # Glowing cyan battery telemetry bar LEDs + crisp top amber beacon strip
    for li in range(4):
        ly = -0.022 + li * 0.0145
        lp = v_add(p_pack, v_add(v_scale(n_pack, 0.041), v_scale(t_pack, ly)))
        box_oriented(f"rear_led_cyan_{li}", lp, [1.0, 0.0, 0.0], t_pack, n_pack, 0.022, 0.0062, 0.0045, color=C_CYAN, group="details", bevel_ratio=0.1)
    box_oriented("rear_led_amber", v_add(p_pack, v_add(v_scale(n_pack, 0.043), v_scale(t_pack, 0.044))), [1.0, 0.0, 0.0], t_pack, n_pack, 0.084, 0.0068, 0.006, color=C_AMBER, group="details", bevel_ratio=0.1)

    # Padded Neck Seal Collar (smooth ribbed rubber seating cleanly onto stand cradle!)
    neck_rings = [
        [0.358, 0.168, 0.184, 0.0, -0.028],
        [0.370, 0.190, 0.208, 0.0, -0.026],
        [0.386, 0.180, 0.198, 0.0, -0.026],
        [0.402, 0.194, 0.212, 0.0, -0.024],
        [0.418, 0.185, 0.204, 0.0, -0.024],
        [0.432, 0.166, 0.186, 0.0, -0.024],
    ]
    karv.loft(name="shell_neck_seal", rings=neck_rings, sides=44, cap_bottom=True, cap_top=True, color=C_RUBBER, group="shell", flat=False)

    # ------------------------------------------------------------------
    # 2. VISOR — Heavy Titanium Frame, Lock Latches, Crystal Glass & HUD
    # ------------------------------------------------------------------
    curved_panel(
        "visor_frame_upper",
        theta_fn_lo=-1.18,
        theta_fn_hi=1.18,
        phi_lo=0.0,
        phi_hi=0.1,
        t_in=-0.020,
        t_out=0.015,
        color=C_GUNMETAL,
        group="visor",
        nu=42,
        nv=6,
        phi_lo_fn=lambda th: brow_phi(th) - 0.052,
        phi_hi_fn=lambda th: brow_phi(th) - 0.004,
        flat=False,
    )
    curved_panel(
        "visor_frame_lower",
        theta_fn_lo=-1.18,
        theta_fn_hi=1.18,
        phi_lo=0.0,
        phi_hi=0.1,
        t_in=-0.020,
        t_out=0.013,
        color=C_GUNMETAL,
        group="visor",
        nu=42,
        nv=6,
        phi_lo_fn=lambda th: visor_bottom_phi(th) - 0.026,
        phi_hi_fn=lambda th: visor_bottom_phi(th) + 0.022,
        flat=False,
    )
    # High-tessellation double-curved panoramic CRYSTAL GLASS visor (thin real wall!)
    curved_panel(
        "visor_crystal_glass",
        theta_fn_lo=-1.16,
        theta_fn_hi=1.16,
        phi_lo=0.0,
        phi_hi=0.1,
        t_in=-0.012,
        t_out=-0.002,
        color=C_GLASS,
        group="visor",
        nu=64,
        nv=24,
        phi_lo_fn=lambda th: visor_bottom_phi(th) + 0.005,
        phi_hi_fn=lambda th: brow_phi(th) - 0.022,
        flat=False,
    )
    # Corner titanium & gold visor lock hinge latches (cleanly bridges brow/cheek/ear junction!)
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        lp = helmet_pt(sgn * 1.18, 0.09, 0.010)
        ln = helmet_normal(sgn * 1.18, 0.09)
        lt = v_norm(v_cross([0.0, 1.0, 0.0], ln))
        lu = v_norm(v_cross(ln, lt))
        box_oriented(f"visor_lock_housing_{side}", v_add(lp, v_scale(ln, 0.008)), lt, lu, ln, 0.056, 0.072, 0.026, color=C_TITANIUM_DK, group="visor", bevel_ratio=0.18)
        lathe_oriented(f"visor_lock_dial_{side}", [[0.017, 0.0], [0.017, 0.012], [0.013, 0.017], [0.008, 0.017]], v_add(lp, v_scale(ln, 0.014)), ln, sides=18, color=C_GOLD, group="visor", flat=False)
        lathe_oriented(f"visor_lock_bolt_{side}", [[0.006, 0.012], [0.006, 0.021]], v_add(lp, v_scale(ln, 0.014)), ln, sides=6, color=C_CHROME, group="visor", flat=True)

    # Visible Cockpit Interior — silky dark concave backing + holographic cyan HUD!
    curved_panel(
        "hud_inner_backing",
        theta_fn_lo=-1.08,
        theta_fn_hi=1.08,
        phi_lo=0.0,
        phi_hi=0.1,
        t_in=-0.105,
        t_out=-0.088,
        color=C_OBSIDIAN,
        group="hud",
        nu=32,
        nv=14,
        phi_lo_fn=lambda th: visor_bottom_phi(th) - 0.06,
        phi_hi_fn=lambda th: brow_phi(th) + 0.06,
        flat=False,
    )
    # Dual sleek internal optical HUD projector barrels tucked under brow
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        op = helmet_pt(sgn * 0.42, 0.175, -0.064)
        lathe_oriented(
            f"hud_proj_{side}",
            [[0.012, -0.026], [0.012, 0.008], [0.010, 0.013], [0.008, 0.013]],
            op,
            [sgn * -0.15, -0.35, 0.92],
            sides=18,
            color=C_OBSIDIAN,
            group="hud",
            flat=False,
        )
        lathe_oriented(
            f"hud_proj_lens_{side}",
            [[0.0068, 0.010], [0.0068, 0.015]],
            op,
            [sgn * -0.15, -0.35, 0.92],
            sides=16,
            color=C_CYAN,
            group="hud",
            flat=False,
        )
    # Glowing cyan holographic HUD arcs floating just inside the crystal visor!
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        arc_outer = [helmet_pt(sgn * (0.36 + 0.34 * math.sin((k / 16.0) * math.pi)), -0.17 + 0.30 * (k / 16.0), -0.036) for k in range(17)]
        karv.tube(name=f"hud_arc_outer_{side}", points=arc_outer, radius=0.0028, sides=8, color=C_CYAN, group="hud", flat=False)
        arc_inner = [helmet_pt(sgn * (0.28 + 0.18 * math.sin((k / 12.0) * math.pi)), -0.11 + 0.19 * (k / 12.0), -0.038) for k in range(13)]
        karv.tube(name=f"hud_arc_inner_{side}", points=arc_inner, radius=0.0020, sides=8, color=C_CYAN, group="hud", flat=False)
        # Subtle amber tactical status pips flanking outer arcs
        for pi_idx, phi_pip in enumerate((-0.07, 0.02, 0.09)):
            pp = helmet_pt(sgn * 0.78, phi_pip, -0.035)
            karv.add_part(name=f"hud_pip_{side}_{pi_idx}", kind="box", pos=pp, size=[0.016, 0.0045, 0.003], color=(C_AMBER if pi_idx == 1 else C_CYAN), group="hud", flat=True)
    # Central targeting reticle ring + precision dot + horizon dashes
    ret_center = helmet_pt(0.0, -0.01, -0.034)
    ret_norm = helmet_normal(0.0, -0.01)
    ru, rv, _ = ortho_basis(ret_norm)
    ret_pts = [v_add(ret_center, v_add(v_scale(ru, 0.036 * math.cos(k / 28.0 * 2.0 * math.pi)), v_scale(rv, 0.036 * math.sin(k / 28.0 * 2.0 * math.pi)))) for k in range(29)]
    karv.tube(name="hud_reticle_ring", points=ret_pts, radius=0.0022, sides=8, closed=True, color=C_CYAN, group="hud", flat=False)
    karv.add_part(name="hud_reticle_dot", kind="icosphere", pos=ret_center, radius=0.0042, subdiv=1, color=C_CYAN, group="hud", flat=False)
    for dx in (-0.09, -0.056, 0.056, 0.09):
        hp = helmet_pt(dx * 2.2, -0.01, -0.035)
        karv.add_part(name=f"hud_tick_{dx:+.2f}", kind="box", pos=hp, size=[0.020, 0.0032, 0.003], color=C_CYAN, group="hud", flat=True)
    # Vertical reticle hairline ticks
    for dy in (-0.050, 0.050):
        vp = v_add(ret_center, v_scale(rv, dy))
        karv.add_part(name=f"hud_vtick_{dy:+.2f}", kind="box", pos=vp, size=[0.0032, 0.016, 0.003], color=C_CYAN, group="hud", flat=True)

    # ------------------------------------------------------------------
    # 3. RESPIRATOR / MANDIBLE CHIN MODULE, FILTERS & BRAIDED HOSES
    # ------------------------------------------------------------------
    # Sculpted angular forward-jutting chin mandible core
    mandible_stations = [
        # (z, y_bot, y_top, w_bot, w_mid, w_top)
        (0.110, 0.405, 0.548, 0.072, 0.125, 0.104),
        (0.165, 0.408, 0.544, 0.068, 0.116, 0.094),
        (0.225, 0.415, 0.535, 0.062, 0.100, 0.082),
        (0.275, 0.426, 0.522, 0.054, 0.082, 0.068),
        (0.312, 0.438, 0.506, 0.046, 0.066, 0.054),
        (0.324, 0.448, 0.498, 0.038, 0.056, 0.044),
    ]
    mand_rings = []
    for z, yb, yt, wb, wm, wt in mandible_stations:
        ym = 0.52 * yb + 0.48 * yt
        mand_rings.append([
            [-wb, yb, z],
            [wb, yb, z],
            [wm, ym - 0.010, z],
            [wt, yt, z],
            [0.0, yt + 0.006, z + 0.004],
            [-wt, yt, z],
            [-wm, ym - 0.010, z],
        ])
    karv.loft(name="chin_core_mandible", rings=mand_rings, cap_bottom=True, cap_top=True, color=C_GUNMETAL, group="respirator", flat=False)

    # Pearl-white sculpted upper chin bridge tying both cheek cowls together under visor!
    curved_panel(
        "chin_upper_bridge",
        theta_fn_lo=-0.42,
        theta_fn_hi=0.42,
        phi_lo=0.0,
        phi_hi=0.1,
        t_in=0.004,
        t_out=0.040,
        color=C_WHITE,
        group="respirator",
        nu=20,
        nv=7,
        phi_lo_fn=lambda th: visor_bottom_phi(th) - 0.125,
        phi_hi_fn=lambda th: visor_bottom_phi(th) - 0.014,
        flat=False,
    )

    # Angled pearl-white chin armor cheek blades flanking the front breather muzzle
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        c_rings = [
            [[sgn * 0.125, 0.450, 0.150], [sgn * 0.146, 0.460, 0.155], [sgn * 0.142, 0.525, 0.158], [sgn * 0.118, 0.540, 0.155]],
            [[sgn * 0.104, 0.440, 0.215], [sgn * 0.126, 0.452, 0.218], [sgn * 0.122, 0.514, 0.220], [sgn * 0.098, 0.530, 0.215]],
            [[sgn * 0.072, 0.436, 0.285], [sgn * 0.092, 0.446, 0.286], [sgn * 0.088, 0.502, 0.286], [sgn * 0.068, 0.516, 0.282]],
        ]
        karv.loft(name=f"chin_side_blade_{side}", rings=c_rings, cap_bottom=True, cap_top=True, color=C_WHITE, group="respirator", flat=False)

        # Recessed side ram-air intake ducts with dark louvers + burnt-orange trim tab!
        d_pos = [sgn * 0.096, 0.476, 0.246]
        d_norm = v_norm([sgn * 0.85, 0.06, 0.52])
        d_tan = v_norm(v_cross([0.0, 1.0, 0.0], d_norm))
        d_up = v_norm(v_cross(d_norm, d_tan))
        box_oriented(f"chin_duct_frame_{side}", d_pos, d_tan, d_up, d_norm, 0.068, 0.042, 0.024, color=C_TITANIUM_DK, group="respirator", bevel_ratio=0.16)
        box_oriented(f"chin_duct_void_{side}", v_add(d_pos, v_scale(d_norm, 0.008)), d_tan, d_up, d_norm, 0.052, 0.028, 0.012, color=C_OBSIDIAN, group="respirator", bevel_ratio=0.10)
        for li in range(3):
            lp = v_add(d_pos, v_add(v_scale(d_norm, 0.012), v_scale(d_up, -0.008 + li * 0.008)))
            box_oriented(f"chin_duct_slat_{side}_{li}", lp, d_tan, d_up, d_norm, 0.048, 0.0038, 0.006, color=C_TITANIUM, group="respirator", bevel_ratio=0.12)
        box_oriented(f"chin_duct_orange_{side}", v_add(d_pos, v_add(v_scale(d_norm, 0.011), v_scale(d_up, 0.022))), d_tan, d_up, d_norm, 0.042, 0.007, 0.008, color=C_ORANGE, group="respirator", bevel_ratio=0.15)

    # Front Precision Slatted Breather Grille Housing (tilted sleekly downward!)
    gr_pos = [0.0, 0.472, 0.318]
    gr_norm = v_norm([0.0, -0.16, 0.99])
    gr_x = [1.0, 0.0, 0.0]
    gr_y = v_norm(v_cross(gr_norm, gr_x))
    karv.hollow_frame(name="chin_grille_bezel", width=0.118, height=0.068, thickness=0.011, depth=0.026, sides=8, pos=gr_pos, rot=[9.2, 0.0, 0.0], color=C_TITANIUM, group="respirator", flat=True)
    box_oriented("chin_grille_backing", v_add(gr_pos, v_scale(gr_norm, -0.008)), gr_x, gr_y, gr_norm, 0.098, 0.050, 0.010, color=C_OBSIDIAN, group="respirator", bevel_ratio=0.10)
    # Crisp glowing cyan vent core gleaming cleanly between the breather slats!
    box_oriented("chin_grille_glow", v_add(gr_pos, v_add(v_scale(gr_y, 0.004), v_scale(gr_norm, 0.0045))), gr_x, gr_y, gr_norm, 0.084, 0.015, 0.005, color=C_CYAN, group="respirator", bevel_ratio=0.10)
    # 6 angled horizontal machined titanium louver slats + central spine bar!
    for si in range(6):
        sy = -0.019 + si * 0.0076
        sp = v_add(gr_pos, v_add(v_scale(gr_y, sy), v_scale(gr_norm, 0.009)))
        box_oriented(f"chin_grille_slat_{si}", sp, gr_x, v_norm(v_add(v_scale(gr_y, 0.78), v_scale(gr_norm, 0.62))), v_norm(v_add(v_scale(gr_norm, 0.78), v_scale(gr_y, -0.62))), 0.094, 0.0046, 0.008, color=C_TITANIUM, group="respirator", bevel_ratio=0.15)
    box_oriented("chin_grille_spine", v_add(gr_pos, v_scale(gr_norm, 0.012)), gr_x, gr_y, gr_norm, 0.010, 0.052, 0.009, color=C_CHROME, group="respirator", bevel_ratio=0.18)

    # Twin Cylindrical HEPA Filter Canisters (lathed, ribbed, hollow gold collars, proud radial hex bolts!)
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        f_orig = helmet_pt(sgn * 0.80, -0.44, 0.014)
        f_axis = v_norm([sgn * 0.78, -0.22, 0.58])
        f_prof = [
            [0.056, -0.024],
            [0.056, 0.008],
            [0.051, 0.014],
            [0.053, 0.022],
            [0.048, 0.026],
            [0.051, 0.032],
            [0.046, 0.038],
            [0.049, 0.048],
            [0.044, 0.056],
            [0.036, 0.060],
            [0.032, 0.054],
            [0.018, 0.054],
            [0.001, 0.056],
        ]
        lathe_oriented(f"filter_canister_{side}", f_prof, f_orig, f_axis, sides=32, color=C_GUNMETAL, group="respirator", flat=False)
        # True HOLLOW gold anodized bayonet locking collar
        annulus_oriented(
            f"filter_gold_collar_{side}",
            [[0.0515, 0.012], [0.0575, 0.014], [0.0575, 0.022], [0.0515, 0.024]],
            f_orig, f_axis, sides=32, color=C_GOLD, group="respirator", flat=False,
        )
        # True HOLLOW front brushed titanium intake bezel ring
        annulus_oriented(
            f"filter_front_ring_{side}",
            [[0.033, 0.054], [0.049, 0.054], [0.047, 0.061], [0.036, 0.062]],
            f_orig, f_axis, sides=32, color=C_TITANIUM, group="respirator", flat=False,
        )
        # Central dark carbon cap plug
        lathe_oriented(f"filter_core_cap_{side}", [[0.033, 0.052], [0.033, 0.0575], [0.015, 0.0585]], f_orig, f_axis, sides=24, color=C_CARBON, group="respirator", flat=False)
        # True HOLLOW glowing cyan status LED ring tick
        annulus_oriented(
            f"filter_led_ring_{side}",
            [[0.0475, 0.043], [0.0515, 0.043], [0.0515, 0.0462], [0.0475, 0.0462]],
            f_orig, f_axis, sides=28, color=C_CYAN, group="respirator", flat=False,
        )
        # 8 proud radial stainless socket-head bolts on the front titanium bezel!
        bolt_ring_oriented(f"filter_bolt_{side}", f_orig, f_axis, ring_r=0.0415, axial_h=0.059, count=8, bolt_r=0.0040, bolt_h=0.0048, color=C_CHROME, group="respirator")

        # Twin Braided Corrugated Oxygen Hoses curving smoothly from lower filter/cheek to rear manifold!
        pf = v_add(f_orig, v_add(v_scale(f_axis, 0.018), [sgn * 0.022, -0.042, -0.022]))
        pr = helmet_pt(math.pi - sgn * 0.56, -0.46, 0.016)
        pr_n = helmet_normal(math.pi - sgn * 0.56, -0.46)
        # Gold anodized front & rear elbow compression fittings
        lathe_oriented(
            f"hose_port_front_{side}",
            [[0.022, -0.016], [0.024, 0.004], [0.020, 0.016], [0.022, 0.022], [0.017, 0.028]],
            pf,
            [sgn * 0.40, -0.35, -0.84],
            sides=14,
            color=C_GOLD,
            group="respirator",
            flat=False,
        )
        lathe_oriented(
            f"hose_port_rear_{side}",
            [[0.024, -0.018], [0.024, 0.008], [0.020, 0.016], [0.022, 0.024], [0.017, 0.030]],
            pr,
            v_norm(v_add(pr_n, [sgn * 0.25, -0.20, 0.20])),
            sides=14,
            color=C_GOLD,
            group="respirator",
            flat=False,
        )
        # Carefully cleared hose path sweeping OUTSIDE neck collar & stand cradle!
        hose_ctrl = [
            v_add(pf, [sgn * 0.010, -0.012, -0.024]),
            [sgn * 0.252, 0.422, 0.055],
            [sgn * 0.256, 0.412, -0.085],
            [sgn * 0.214, 0.432, -0.215],
            v_add(pr, v_scale(pr_n, 0.026)),
        ]
        corrugated_hose(f"hose_{side}", hose_ctrl, r_core=0.0155, r_rib=0.0195, rib_count=26, color_hose=C_RUBBER, color_rib=C_GUNMETAL, group="respirator")

    # ------------------------------------------------------------------
    # 4. EAR AUDIO PODS, COMMS BOOM ANTENNA & TACTICAL SIDE RAIL
    # ------------------------------------------------------------------
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        e_orig = helmet_pt(sgn * 1.56, -0.03, -0.010)
        e_axis = v_norm([sgn * 1.0, 0.04, -0.08])
        # Pearl outer mounting shroud fairing
        lathe_oriented(
            f"ear_shroud_{side}",
            [[0.098, -0.026], [0.094, 0.004], [0.088, 0.016], [0.080, 0.018]],
            e_orig,
            e_axis,
            sides=36,
            color=C_WHITE,
            group="earpods",
            flat=False,
        )
        # Dark gunmetal main drum
        lathe_oriented(
            f"ear_drum_{side}",
            [[0.084, 0.006], [0.082, 0.028], [0.078, 0.038], [0.068, 0.042], [0.052, 0.036]],
            e_orig,
            e_axis,
            sides=36,
            color=C_GUNMETAL,
            group="earpods",
            flat=False,
        )
        # True HOLLOW brushed titanium chamfered outer bezel ring
        annulus_oriented(
            f"ear_bezel_{side}",
            [[0.060, 0.036], [0.078, 0.036], [0.078, 0.043], [0.071, 0.0465], [0.061, 0.045]],
            e_orig,
            e_axis,
            sides=36,
            color=C_TITANIUM,
            group="earpods",
            flat=False,
        )
        # True HOLLOW gold anodized center locking ring
        annulus_oriented(
            f"ear_gold_ring_{side}",
            [[0.040, 0.038], [0.049, 0.038], [0.048, 0.0455], [0.041, 0.0465]],
            e_orig,
            e_axis,
            sides=32,
            color=C_GOLD,
            group="earpods",
            flat=False,
        )
        # Recessed dark carbon acoustic center hub
        lathe_oriented(
            f"ear_center_{side}",
            [[0.040, 0.036], [0.038, 0.042], [0.022, 0.044], [0.001, 0.045]],
            e_orig,
            e_axis,
            sides=28,
            color=C_CARBON,
            group="earpods",
            flat=False,
        )
        # True HOLLOW glowing cyan status LED ring around ear center cap!
        annulus_oriented(
            f"ear_led_ring_{side}",
            [[0.050, 0.040], [0.0545, 0.040], [0.0545, 0.0448], [0.050, 0.0448]],
            e_orig,
            e_axis,
            sides=32,
            color=C_CYAN,
            group="earpods",
            flat=False,
        )
        # 8 proud radial stainless hex bolts around ear bezel
        bolt_ring_oriented(f"ear_bolt_{side}", e_orig, e_axis, ring_r=0.069, axial_h=0.0445, count=8, bolt_r=0.0044, bolt_h=0.0052, color=C_CHROME, group="earpods", phase=0.20)

    # PILOT RIGHT / VIEWER LEFT (-X): Articulated Comms Boom & Dual Whip Antenna!
    e_l = helmet_pt(-1.56, -0.03, -0.010)
    hinge_l = v_add(e_l, [-0.042, 0.026, -0.062])
    box_oriented("comms_hinge_block", hinge_l, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.034, 0.054, 0.042, color=C_TITANIUM_DK, group="earpods", bevel_ratio=0.18)
    ant_axis = v_norm([-0.14, 0.88, -0.45])
    # Gold RF base collar + spring segments
    lathe_oriented("comms_rf_base", [[0.016, -0.006], [0.016, 0.016], [0.012, 0.024], [0.014, 0.032], [0.010, 0.038]], v_add(hinge_l, [0.0, 0.022, -0.006]), ant_axis, sides=20, color=C_GOLD, group="earpods", flat=False)
    # Primary swept carbon comms whip mast
    mast_pts = catmull_rom([
        v_add(hinge_l, [-0.002, 0.042, -0.016]),
        v_add(hinge_l, [-0.022, 0.165, -0.088]),
        v_add(hinge_l, [-0.028, 0.295, -0.172]),
        v_add(hinge_l, [-0.026, 0.425, -0.258]),
    ], samples=24)
    mast_radii = [p + [0.0095 - 0.0062 * (i / (len(mast_pts) - 1))] for i, p in enumerate(mast_pts)]
    karv.tube(name="comms_antenna_mast", points=mast_radii, sides=14, color=C_CARBON, group="earpods", flat=False)
    # Brushed titanium lower strengthening sleeve
    karv.tube(name="comms_antenna_sleeve", points=[mast_pts[0] + [0.0125], mast_pts[6] + [0.0105]], sides=14, color=C_TITANIUM, group="earpods", flat=False)
    # Tiny glowing amber anti-collision beacon tip
    karv.add_part(name="comms_beacon_tip", kind="icosphere", pos=mast_pts[-1], radius=0.0085, subdiv=2, color=C_AMBER, group="earpods", flat=False)
    # Secondary shorter telemetry stub aerial
    stub_p0 = v_add(hinge_l, [0.004, 0.012, -0.020])
    stub_p1 = v_add(hinge_l, [-0.022, 0.092, -0.105])
    karv.tube(name="comms_stub_aerial", points=[stub_p0 + [0.0068], stub_p1 + [0.0036]], sides=12, color=C_TITANIUM, group="earpods", flat=False)
    # Coiled mini patch cable looping from rear of ear hub into occipital shell!
    patch_pts = catmull_rom([
        v_add(e_l, [-0.036, -0.032, -0.048]),
        v_add(e_l, [-0.044, -0.056, -0.096]),
        v_add(e_l, [-0.008, -0.048, -0.148]),
        helmet_pt(-2.08, -0.18, 0.012),
    ], samples=20)
    karv.tube(name="comms_patch_cable", points=patch_pts, radius=0.0068, sides=10, color=C_RUBBER, group="earpods", flat=False)

    # PILOT LEFT / VIEWER RIGHT (+X): Tactical Side Rail & Mini Sensor / Flashlight Pod!
    r_pos = helmet_pt(1.42, 0.25, 0.015)
    r_norm = helmet_normal(1.42, 0.25)
    r_fwd = v_norm(v_sub([0.0, 0.0, 1.0], v_scale(r_norm, v_dot([0.0, 0.0, 1.0], r_norm))))
    r_up = v_norm(v_cross(r_norm, r_fwd))
    box_oriented("tac_rail_base", v_add(r_pos, v_scale(r_norm, 0.008)), r_fwd, r_up, r_norm, 0.132, 0.026, 0.016, color=C_GUNMETAL, group="earpods", bevel_ratio=0.14)
    # 6 beveled Picatinny cross-lugs
    for li in range(6):
        lx = -0.048 + li * 0.019
        lp = v_add(r_pos, v_add(v_scale(r_fwd, lx), v_scale(r_norm, 0.017)))
        box_oriented(f"tac_rail_lug_{li}", lp, r_fwd, r_up, r_norm, 0.009, 0.024, 0.007, color=C_TITANIUM, group="earpods", bevel_ratio=0.14)
    # Sleek Cylindrical Tactical Flashlight / LIDAR Sensor Pod pointing straight forward!
    fl_center = v_add(r_pos, v_add(v_scale(r_norm, 0.032), v_scale(r_fwd, 0.016)))
    fl_axis = [0.0, 0.0, 1.0]
    lathe_oriented(
        "tac_light_body",
        [[0.018, -0.072], [0.020, -0.060], [0.019, -0.012], [0.022, 0.016], [0.023, 0.048], [0.020, 0.054]],
        fl_center,
        fl_axis,
        sides=28,
        color=C_TITANIUM_DK,
        group="earpods",
        flat=False,
    )
    # Twin hollow mounting clamp rings
    for ci, cz_off in enumerate((-0.036, 0.010)):
        cp = v_add(fl_center, [0.0, 0.0, cz_off])
        annulus_oriented(f"tac_light_clamp_{ci}", [[0.019, -0.007], [0.0245, -0.007], [0.0245, 0.007], [0.019, 0.007]], cp, fl_axis, sides=24, color=C_GUNMETAL, group="earpods", flat=False)
        box_oriented(f"tac_clamp_foot_{ci}", v_add(cp, v_scale(r_norm, -0.016)), r_fwd, r_up, r_norm, 0.016, 0.024, 0.018, color=C_GUNMETAL, group="earpods", bevel_ratio=0.14)
    # True HOLLOW gold front anodized bezel ring revealing glowing optical LED emitter lens!
    annulus_oriented("tac_light_gold_bezel", [[0.0175, 0.042], [0.0252, 0.044], [0.0252, 0.056], [0.018, 0.057]], fl_center, fl_axis, sides=28, color=C_GOLD, group="earpods", flat=False)
    lathe_oriented("tac_light_emitter", [[0.017, 0.048], [0.017, 0.0545], [0.001, 0.0558]], fl_center, fl_axis, sides=24, color=C_WARM_LED, group="earpods", flat=False)
    lathe_oriented("tac_laser_diode", [[0.0052, 0.046], [0.0052, 0.058]], v_add(fl_center, [0.018, -0.009, 0.0]), fl_axis, sides=12, color=C_RED_LED, group="earpods", flat=False)

    # ------------------------------------------------------------------
    # 5. ILLUMINATED MUSEUM DISPLAY STAND (Grounded strictly at Y = 0.000!)
    # ------------------------------------------------------------------
    # 8 anti-slip rubber feet pads resting solidly on y = 0
    for fi in range(8):
        ang = (fi / 8.0) * 2.0 * math.pi + math.pi / 8.0
        fx, fz = 0.305 * math.cos(ang), 0.305 * math.sin(ang)
        karv.add_part(name=f"stand_foot_{fi}", kind="cylinder", pos=[fx, 0.005, fz], radius=0.028, height=0.010, sides=12, color=C_RUBBER, group="stand", flat=True)

    # Heavy chamfered dark gunmetal octagonal plinth
    lathe_oriented(
        "stand_base_lower",
        [[0.342, 0.006], [0.358, 0.016], [0.358, 0.036], [0.338, 0.058], [0.290, 0.060]],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        sides=8,
        color=C_GUNMETAL,
        group="stand",
        flat=True,
    )
    # Rotate base slightly by 22.5 deg so flat face faces +Z front cleanly!
    karv.transform(part="stand_base_lower", rotate_deg=[0.0, 22.5, 0.0])

    # Upper stepped octagonal deck
    lathe_oriented(
        "stand_base_upper",
        [[0.298, 0.056], [0.298, 0.072], [0.282, 0.084], [0.001, 0.084]],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        sides=8,
        color=C_CARBON,
        group="stand",
        flat=True,
    )
    karv.transform(part="stand_base_upper", rotate_deg=[0.0, 22.5, 0.0])

    # 4 heavy diagonal corner deck clamps with hex bolts
    for ci, ang_deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        ang = math.radians(ang_deg)
        rad_dir = [math.cos(ang), 0.0, math.sin(ang)]
        tan_dir = [-math.sin(ang), 0.0, math.cos(ang)]
        cp = [0.285 * rad_dir[0], 0.064, 0.285 * rad_dir[2]]
        box_oriented(f"stand_clamp_{ci}", cp, tan_dir, [0.0, 1.0, 0.0], rad_dir, 0.064, 0.036, 0.052, color=C_TITANIUM_DK, group="stand", bevel_ratio=0.16)
        lathe_oriented(f"stand_clamp_bolt_{ci}", [[0.0085, 0.0], [0.0085, 0.009], [0.006, 0.011]], v_add(cp, [0.0, 0.018, 0.0]), [0.0, 1.0, 0.0], sides=6, color=C_CHROME, group="stand", flat=True)

    # True HOLLOW recessed glowing CYAN halo LED inlay ring + flanking titanium trim bezels!
    annulus_oriented(
        "stand_ring_outer_trim",
        [[0.240, 0.082], [0.252, 0.082], [0.252, 0.091], [0.240, 0.091]],
        [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], sides=60, color=C_TITANIUM, group="stand", flat=False,
    )
    annulus_oriented(
        "stand_ring_cyan",
        [[0.222, 0.0825], [0.239, 0.0825], [0.239, 0.0905], [0.222, 0.0905]],
        [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], sides=60, color=C_CYAN, group="stand", flat=False,
    )
    annulus_oriented(
        "stand_ring_inner_trim",
        [[0.209, 0.082], [0.221, 0.082], [0.221, 0.091], [0.209, 0.091]],
        [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], sides=60, color=C_TITANIUM, group="stand", flat=False,
    )

    # Side glowing amber micro status bars on left/right base bevels
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        box_oriented(f"stand_side_led_{side}", [sgn * 0.324, 0.036, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [sgn, 0.0, 0.0], 0.118, 0.007, 0.012, color=C_AMBER, group="stand", bevel_ratio=0.1)

    # Front brushed-titanium museum display plaque on +Z octagon face!
    pl_pos = [0.0, 0.034, 0.330]
    pl_n = v_norm([0.0, 0.30, 0.95])
    pl_y = v_norm(v_cross(pl_n, [1.0, 0.0, 0.0]))
    box_oriented("stand_plaque_frame", pl_pos, [1.0, 0.0, 0.0], pl_y, pl_n, 0.148, 0.038, 0.012, color=C_GOLD, group="stand", bevel_ratio=0.16)
    box_oriented("stand_plaque_face", v_add(pl_pos, v_scale(pl_n, 0.004)), [1.0, 0.0, 0.0], pl_y, pl_n, 0.136, 0.028, 0.008, color=C_GUNMETAL, group="stand", bevel_ratio=0.12)
    box_oriented("stand_plaque_bar", v_add(pl_pos, v_scale(pl_n, 0.009)), [1.0, 0.0, 0.0], pl_y, pl_n, 0.072, 0.0045, 0.004, color=C_CYAN, group="stand", bevel_ratio=0.1)
    for bi, bx in enumerate((-0.058, 0.058)):
        lathe_oriented(f"stand_plaque_rivet_{bi}", [[0.0038, 0.0], [0.0038, 0.006]], v_add(pl_pos, v_add([bx, 0.0, 0.0], v_scale(pl_n, 0.007))), pl_n, sides=6, color=C_CHROME, group="stand", flat=True)

    # Multi-stepped machined titanium pedestal turret collar
    lathe_oriented(
        "stand_collar",
        [
            [0.142, 0.080],
            [0.142, 0.098],
            [0.128, 0.112],
            [0.118, 0.112],
            [0.118, 0.132],
            [0.104, 0.146],
            [0.082, 0.148],
        ],
        [0.0, 0.0, -0.024],
        [0.0, 1.0, 0.0],
        sides=36,
        color=C_TITANIUM,
        group="stand",
        flat=False,
    )
    annulus_oriented(
        "stand_collar_gold",
        [[0.116, 0.118], [0.1235, 0.119], [0.1235, 0.127], [0.116, 0.128]],
        [0.0, 0.0, -0.024], [0.0, 1.0, 0.0], sides=36, color=C_GOLD, group="stand", flat=False,
    )
    bolt_ring_oriented("stand_collar_bolt", [0.0, 0.0, -0.024], [0.0, 1.0, 0.0], ring_r=0.130, axial_h=0.103, count=8, bolt_r=0.0062, bolt_h=0.008, color=C_CHROME, group="stand")

    # Swept sculpted aerodynamic neck pillar rising cleanly into helmet cradle!
    pylon_rings = []
    for k in range(9):
        t = k / 8.0
        y = 0.140 + (0.348 - 0.140) * t
        zc = -0.024 - 0.016 * math.sin(math.pi * t)
        rx = 0.068 - 0.016 * math.sin(math.pi * t) + 0.014 * t
        rz = 0.072 - 0.012 * math.sin(math.pi * t) + 0.010 * t
        pylon_rings.append([
            [-rx * 0.72, y, zc - rz],
            [rx * 0.72, y, zc - rz],
            [rx, y, zc - rz * 0.42],
            [rx, y, zc + rz * 0.48],
            [rx * 0.56, y, zc + rz],
            [-rx * 0.56, y, zc + rz],
            [-rx, y, zc + rz * 0.48],
            [-rx, y, zc - rz * 0.42],
        ])
    karv.loft(name="stand_neck_pylon", rings=pylon_rings, cap_bottom=True, cap_top=True, color=C_GUNMETAL, group="stand", flat=False)
    # Clean recessed housing frame + vertical glowing cyan slit accent on stand pylon (zero z-fight!)
    box_oriented("stand_pylon_led_bezel", [0.0, 0.244, 0.041], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.022, 0.146, 0.014, color=C_TITANIUM_DK, group="stand", bevel_ratio=0.16)
    box_oriented("stand_pylon_led", [0.0, 0.244, 0.049], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.0085, 0.128, 0.007, color=C_CYAN, group="stand", bevel_ratio=0.1)
    # Twin side brushed-titanium structural pylon ribs
    for side, sgn in (("R", 1.0), ("L", -1.0)):
        box_oriented(f"stand_pylon_rib_{side}", [sgn * 0.066, 0.244, -0.030], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.014, 0.190, 0.066, color=C_TITANIUM, group="stand", bevel_ratio=0.22)

    # Machined Cradle Yoke supporting the helmet neck seal solidly!
    lathe_oriented(
        "stand_cradle_yoke",
        [
            [0.088, 0.332],
            [0.146, 0.342],
            [0.172, 0.358],
            [0.168, 0.372],
            [0.146, 0.368],
            [0.118, 0.360],
        ],
        [0.0, 0.0, -0.026],
        [0.0, 1.0, 0.0],
        sides=40,
        color=C_TITANIUM_DK,
        group="stand",
        flat=False,
    )
    annulus_oriented(
        "stand_cradle_gold",
        [[0.160, 0.352], [0.1755, 0.356], [0.1755, 0.363], [0.160, 0.366]],
        [0.0, 0.0, -0.026], [0.0, 1.0, 0.0], sides=40, color=C_GOLD, group="stand", flat=False,
    )

    # ------------------------------------------------------------------
    # 6. AAA PBR MATERIALS, BUMP MAPS & EDGE WEAR
    # ------------------------------------------------------------------
    white_parts = [
        "shell_crown_top", "shell_crown_cap", "shell_occipital_upper", "shell_brow_ridge",
        "shell_cheek_cowl_L", "shell_cheek_cowl_R", "shell_dorsal_crest",
        "rear_winglet_L", "rear_winglet_R", "chin_upper_bridge",
        "chin_side_blade_L", "chin_side_blade_R", "ear_shroud_L", "ear_shroud_R",
    ]
    karv.set_material(parts=white_parts, preset="car_paint", color=C_WHITE, roughness=0.11, clearcoat=1.0, clearcoat_roughness=0.05)

    orange_parts = ["stripe_orange_L", "stripe_orange_R", "stripe_rear_orange_L", "stripe_rear_orange_R", "brow_accent_bar", "chin_duct_orange_L", "chin_duct_orange_R"]
    karv.set_material(parts=orange_parts, preset="car_paint", color=C_ORANGE, roughness=0.14, clearcoat=0.95)

    carbon_parts = [
        "shell_dorsal_inlay", "stripe_carbon_L", "stripe_carbon_R",
        "rear_pack_cap", "filter_core_cap_L", "filter_core_cap_R", "ear_center_L", "ear_center_R",
        "comms_antenna_mast", "stand_base_upper",
    ]
    karv.set_material(parts=carbon_parts, preset="carbon_fiber", color=C_CARBON, bump_type="carbon_fiber", bump_scale=68.0, bump_strength=0.14, roughness=0.34, clearcoat=0.35)
    # Matte dry-weave carbon on lower occipital nape (silky contrast vs glossy pearl shell & avoids cyan underside speckle!)
    karv.set_material(part="shell_occipital_lower", preset="carbon_fiber", color=C_CARBON, bump_type="carbon_fiber", bump_scale=72.0, bump_strength=0.12, roughness=0.60, clearcoat=0.0)

    rubber_parts = ["shell_neck_seal", "hose_L_core", "hose_R_core", "comms_patch_cable"] + [f"stand_foot_{i}" for i in range(8)]
    karv.set_material(parts=rubber_parts, preset="rubber", color=C_RUBBER, roughness=0.72)

    obsidian_parts = ["shell_inner_core", "hud_inner_backing", "chin_grille_backing", "chin_duct_void_L", "chin_duct_void_R"]
    karv.set_material(parts=obsidian_parts, preset="matte", color=C_OBSIDIAN, roughness=0.88)

    gunmetal_parts = [
        "visor_frame_upper", "visor_frame_lower", "brow_sensor_pod", "rear_pack_housing",
        "chin_core_mandible", "filter_canister_L", "filter_canister_R",
        "ear_drum_L", "ear_drum_R", "tac_rail_base", "tac_light_clamp_0", "tac_light_clamp_1",
        "tac_clamp_foot_0", "tac_clamp_foot_1", "stand_base_lower", "stand_plaque_face", "stand_neck_pylon",
        "stand_pylon_led_bezel",
    ] + [f"hose_L_rib_{k}" for k in range(1, 26)] + [f"hose_R_rib_{k}" for k in range(1, 26)]
    karv.set_material(parts=gunmetal_parts, preset="brushed_metal", color=C_GUNMETAL, metallic=0.86, roughness=0.34, bump_type="brushed_metal", bump_scale=42.0, bump_strength=0.10)

    titanium_parts = [
        "visor_lock_housing_L", "visor_lock_housing_R", "hud_proj_L", "hud_proj_R",
        "chin_grille_bezel", "chin_duct_frame_L", "chin_duct_frame_R",
        "filter_front_ring_L", "filter_front_ring_R", "ear_bezel_L", "ear_bezel_R",
        "comms_hinge_block", "comms_antenna_sleeve", "comms_stub_aerial",
        "tac_light_body", "stand_ring_outer_trim", "stand_ring_inner_trim",
        "stand_collar", "stand_pylon_rib_L", "stand_pylon_rib_R", "stand_cradle_yoke",
    ] + [f"dorsal_slat_{i}" for i in range(9)] \
      + [f"rear_fin_L_{i}" for i in range(5)] + [f"rear_fin_R_{i}" for i in range(5)] \
      + [f"chin_grille_slat_{i}" for i in range(6)] \
      + [f"chin_duct_slat_L_{i}" for i in range(3)] + [f"chin_duct_slat_R_{i}" for i in range(3)] \
      + [f"tac_rail_lug_{i}" for i in range(6)] \
      + [f"stand_clamp_{i}" for i in range(4)]
    karv.set_material(parts=titanium_parts, preset="brushed_metal", color=C_TITANIUM, metallic=0.92, roughness=0.22, bump_type="brushed_metal", bump_scale=52.0, bump_strength=0.08)

    chrome_parts = [
        "chin_grille_spine", "visor_lock_bolt_L", "visor_lock_bolt_R",
        "stand_plaque_rivet_0", "stand_plaque_rivet_1",
    ] + [f"rear_pack_bolt_{i}" for i in range(4)] \
      + [f"filter_bolt_L_{i}" for i in range(8)] + [f"filter_bolt_R_{i}" for i in range(8)] \
      + [f"ear_bolt_L_{i}" for i in range(8)] + [f"ear_bolt_R_{i}" for i in range(8)] \
      + [f"stand_collar_bolt_{i}" for i in range(8)] \
      + [f"stand_clamp_bolt_{i}" for i in range(4)]
    karv.set_material(parts=chrome_parts, preset="chrome", color=C_CHROME, metallic=0.98, roughness=0.10)

    gold_parts = [
        "stripe_gold_L", "stripe_gold_R", "rear_coupler_L", "rear_coupler_R",
        "visor_lock_dial_L", "visor_lock_dial_R", "filter_gold_collar_L", "filter_gold_collar_R",
        "hose_port_front_L", "hose_port_front_R", "hose_port_rear_L", "hose_port_rear_R",
        "ear_gold_ring_L", "ear_gold_ring_R", "comms_rf_base", "tac_light_gold_bezel",
        "stand_plaque_frame", "stand_collar_gold", "stand_cradle_gold",
    ]
    karv.set_material(parts=gold_parts, preset="gold", color=C_GOLD, metallic=0.96, roughness=0.18)

    # Crystal Optical Glass Visor (refractive, real clear specular highlights, transparent to reveal HUD!)
    karv.set_material(part="visor_crystal_glass", preset="glass", color=C_GLASS, opacity=0.28, roughness=0.025, ior=1.52, clearcoat=1.0, clearcoat_roughness=0.02)

    # Emissive Cyan HUD, Telemetry Rings & Stand Underglow
    cyan_emissive = [
        "brow_sensor_lens_-0.02", "brow_sensor_lens_+0.02", "hud_proj_lens_L", "hud_proj_lens_R",
        "hud_arc_outer_L", "hud_arc_outer_R", "hud_arc_inner_L", "hud_arc_inner_R",
        "hud_reticle_ring", "hud_reticle_dot", "hud_pip_L_0", "hud_pip_L_2", "hud_pip_R_0", "hud_pip_R_2",
        "hud_tick_-0.09", "hud_tick_-0.06", "hud_tick_+0.06", "hud_tick_+0.09",
        "hud_vtick_-0.05", "hud_vtick_+0.05",
        "chin_grille_glow", "filter_led_ring_L", "filter_led_ring_R",
        "ear_led_ring_L", "ear_led_ring_R",
        "stand_ring_cyan", "stand_plaque_bar", "stand_pylon_led",
    ] + [f"rear_led_cyan_{i}" for i in range(4)]
    karv.set_material(parts=cyan_emissive, preset="emissive", color=C_CYAN, emissive=C_CYAN, emissive_strength=5.8)

    amber_emissive = ["rear_led_amber", "hud_pip_L_1", "hud_pip_R_1", "comms_beacon_tip", "stand_side_led_L", "stand_side_led_R"]
    karv.set_material(parts=amber_emissive, preset="emissive", color=C_AMBER, emissive=C_AMBER, emissive_strength=4.6)
    karv.set_material(part="tac_light_emitter", preset="emissive", color=C_WARM_LED, emissive=C_WARM_LED, emissive_strength=6.5)
    karv.set_material(part="tac_laser_diode", preset="emissive", color=C_RED_LED, emissive=C_RED_LED, emissive_strength=5.5)

    # Subtle edge wear & crevice grime on machined metals & stand!
    for p in ["stand_base_lower", "stand_neck_pylon", "stand_collar", "chin_core_mandible", "rear_pack_housing", "filter_canister_L", "filter_canister_R", "ear_drum_L", "ear_drum_R"]:
        karv.paint_wear(part=p, cavity_color="#0a0c10", cavity_strength=0.45, edge_color="#b8c4d4", edge_strength=0.22)

    karv.save("orbital_helmet.karv.json")
    stats = karv.stats()
    return stats


build_helmet()
