//! Fast Multi-Threaded BVH Ray-Traced AAA PBR Studio & Cinematic Renderer.
//! Supports:
//! - Cook-Torrance GGX specular + Dual-Lobe Clearcoat + Dielectric/Conductor Schlick Fresnel
//! - Real 1-bounce BVH specular reflections (chrome, car paint, water, lenses)
//! - Real 1-bounce BVH glass/water refraction (Snell's law + IOR + Fresnel + Beer-Lambert tint)
//! - Real-time 3D triplanar procedural bump/micro-normals & roughness breakup (zero polygon bloat!)
//! - Cross-part Hammersley Ambient Occlusion + subtle real GI bounce + soft area shadows
//! - Subsurface wrap lighting (skin/foliage/fur), velvet sheen (fabric/cloth), and emissive glow
//! - 5 Cinematic Lighting Presets (`studio`, `daylight`/`miami`, `sunset`, `night_neon`, `dramatic`)
//! - Unlimited diorama scale (adaptive ray distance & clamped AO radius) + ACES filmic tone mapping!

use crate::math::{Aabb, Vec3};
use crate::modeling::eval_procedural_height_filtered;
use crate::scene::{EmbeddedTexture, Material, SceneData};
use std::sync::OnceLock;

/// Pre-Integrated Solid Subsurface Diffusion LUT (Penner / d'Eon GPU Gems 3, 6 radial Gaussians).
/// Stores signed delta from Lambert `[delta_broad, delta_mid, delta_tight]` indexed by `(ndl in -1..1, curv in 0..1.5)`.
/// Computed once in <0.5 ms and shared by both `raytrace` (Studio) and `pathtrace` (Monte Carlo GI)!
const SSS_LUT_W: usize = 129;
const SSS_LUT_H: usize = 33;
static SOLID_SSS_LUT: OnceLock<Box<[[[f32; 3]; SSS_LUT_W]; SSS_LUT_H]>> = OnceLock::new();

fn init_solid_sss_lut() -> Box<[[[f32; 3]; SSS_LUT_W]; SSS_LUT_H]> {
    // d'Eon et al. six-Gaussian skin/solid diffusion profile (sigma, R_w, G_w, B_w)
    const PROFILE: [(f32, f32, f32, f32); 6] = [
        (0.080, 0.233, 0.455, 0.649),
        (0.220, 0.100, 0.336, 0.344),
        (0.432, 0.118, 0.198, 0.000),
        (0.753, 0.113, 0.007, 0.007),
        (1.411, 0.358, 0.004, 0.000),
        (2.722, 0.078, 0.000, 0.000),
    ];
    let mut lut = Box::new([[[0.0f32; 3]; SSS_LUT_W]; SSS_LUT_H]);
    let mut samples: Vec<(f32, f32, f32, f32, f32, f32)> = Vec::with_capacity(6 * 65);
    for j in 0..SSS_LUT_H {
        let t_c = j as f32 / (SSS_LUT_H - 1) as f32;
        let curv = 1.15 * t_c;
        samples.clear();
        for &(sigma, a, c, d) in &PROFILE {
            for i in -32..=32 {
                let t = i as f32 * 0.125;
                let angle = curv * sigma * t;
                if angle.abs() > std::f32::consts::PI {
                    continue;
                }
                let w = (-0.5 * t * t).exp();
                samples.push((angle.cos(), angle.sin(), w, a, c, d));
            }
        }
        for i in 0..SSS_LUT_W {
            let cosine = (i as f32 * 2.0) / (SSS_LUT_W - 1) as f32 - 1.0;
            let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
            let lambert = cosine.max(0.0);
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            let (mut rw, mut gw, mut bw) = (0.0f32, 0.0f32, 0.0f32);
            for &(cx, sx, w, a, c, d) in &samples {
                let diff = (cx * cosine + sx * sine).max(0.0) - lambert;
                let irr = w * diff;
                r += irr * a;
                g += irr * c;
                b += irr * d;
                rw += w * a;
                gw += w * c;
                bw += w * d;
            }
            lut[j][i] = [
                if rw > 1e-6 { r / rw } else { 0.0 },
                if gw > 1e-6 { g / gw } else { 0.0 },
                if bw > 1e-6 { b / bw } else { 0.0 },
            ];
        }
    }
    lut
}

/// Evaluate pre-integrated Solid SSS diffuse irradiance multiplier `[r, g, b]` for a light at `ndl_raw = N·L`.
/// Maps broad vs tight diffusion via `sss_color` so skin (warm red), jade (green), wax (amber), and marble all look rich!
#[inline(always)]
pub(crate) fn eval_solid_sss_irradiance(ndl_raw: f32, subsurface: f32, sss_color: [f32; 3]) -> [f32; 3] {
    let lut = SOLID_SSS_LUT.get_or_init(init_solid_sss_lut);
    let u = ((ndl_raw.clamp(-1.0, 1.0) + 1.0) * 0.5) * (SSS_LUT_W - 1) as f32;
    let v = subsurface.clamp(0.0, 1.0) * (SSS_LUT_H - 1) as f32;
    let x0 = (u.floor() as usize).min(SSS_LUT_W - 2);
    let y0 = (v.floor() as usize).min(SSS_LUT_H - 2);
    let tx = u - x0 as f32;
    let ty = v - y0 as f32;
    let c00 = lut[y0][x0];
    let c10 = lut[y0][x0 + 1];
    let c01 = lut[y0 + 1][x0];
    let c11 = lut[y0 + 1][x0 + 1];
    // Only broad (ch 0) and tight (ch 2) diffusion profiles are blended via sss_color
    let top0 = c00[0] + (c10[0] - c00[0]) * tx;
    let bot0 = c01[0] + (c11[0] - c01[0]) * tx;
    let broad = top0 + (bot0 - top0) * ty;
    let top2 = c00[2] + (c10[2] - c00[2]) * tx;
    let bot2 = c01[2] + (c11[2] - c01[2]) * tx;
    let tight = top2 + (bot2 - top2) * ty;
    let lambert = ndl_raw.max(0.0);
    let span = broad - tight;
    // C1 smooth back-hemisphere fade (-0.65..-0.35) eliminates deep-back light bleed & matches pathtrace NEE cutoff seamlessly!
    let back_fade = if ndl_raw < -0.35 {
        let t = ((ndl_raw + 0.65) / 0.30).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    } else {
        1.0
    };
    [
        (lambert + (tight + span * sss_color[0].clamp(0.0, 1.0)) * back_fade).max(0.0),
        (lambert + (tight + span * sss_color[1].clamp(0.0, 1.0)) * back_fade).max(0.0),
        (lambert + (tight + span * sss_color[2].clamp(0.0, 1.0)) * back_fade).max(0.0),
    ]
}

/// Burley/Heitz anisotropic roughness parameterization `(ax, ay)` from scalar roughness + anisotropy `[-0.95..0.95]`.
#[inline(always)]
pub(crate) fn aniso_alphas(roughness: f32, anisotropy: f32) -> (f32, f32) {
    let alpha = (roughness * roughness).clamp(0.0025, 1.0);
    if anisotropy.abs() <= 0.01 {
        return (alpha, alpha);
    }
    let a = anisotropy.clamp(-0.95, 0.95);
    let aspect = (1.0 - 0.9 * a.abs()).sqrt().max(0.15);
    if a >= 0.0 {
        ((alpha / aspect).clamp(0.0025, 1.0), (alpha * aspect).clamp(0.0025, 1.0))
    } else {
        ((alpha * aspect).clamp(0.0025, 1.0), (alpha / aspect).clamp(0.0025, 1.0))
    }
}

/// Rotate an orthogonal tangent basis `(t1, t2)` around normal `n` by `rot_deg` respecting UV `tangent_sign`
/// (matches glTF `KHR_materials_anisotropy` convention and preserves `mirror_x` symmetry!).
#[inline(always)]
pub(crate) fn build_aniso_frame(n: Vec3, hit_tangent: Vec3, tangent_sign: f32, has_tangent: bool, rot_deg: f32) -> (Vec3, Vec3) {
    let (mut t1, mut t2) = if has_tangent {
        let orth = hit_tangent - n * n.dot(hit_tangent);
        if orth.len_sq() > 1e-6 {
            let t = orth.norm();
            (t, n.cross(t).norm_or(Vec3::Z))
        } else {
            crate::math::basis_from_tangent(n)
        }
    } else {
        crate::math::basis_from_tangent(n)
    };
    if rot_deg.abs() > 1e-3 {
        let rad = rot_deg.to_radians();
        let (s, c) = rad.sin_cos();
        let sgn = if has_tangent && tangent_sign < 0.0 { -1.0 } else { 1.0 };
        let nt1 = (t1 * c + (t2 * sgn) * s).norm_or(t1);
        let nt2 = n.cross(nt1).norm_or(t2);
        t1 = nt1;
        t2 = nt2;
    }
    (t1, t2)
}

#[derive(Clone, Debug)]
pub(crate) struct RtMat {
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    pub(crate) emissive: [f32; 3],
    pub(crate) emissive_strength: f32,
    pub(crate) opacity: f32,
    pub(crate) ior: f32,
    pub(crate) clearcoat: f32,
    pub(crate) clearcoat_roughness: f32,
    pub(crate) subsurface: f32,
    pub(crate) subsurface_color: [f32; 3],
    pub(crate) solid_sss: bool,
    pub(crate) sheen: f32,
    pub(crate) anisotropy: f32,
    pub(crate) anisotropy_rotation: f32,
    pub(crate) bump_type: String,
    pub(crate) bump_scale: f32,
    pub(crate) bump_strength: f32,
    pub(crate) roughness_var: f32,
    pub(crate) double_sided: bool,
    pub(crate) albedo_tex: Option<u16>,
    pub(crate) mr_tex: Option<u16>,
    pub(crate) normal_tex: Option<u16>,
    pub(crate) normal_scale: f32,
    pub(crate) emissive_tex: Option<u16>,
    /// 0 = OPAQUE, 1 = MASK, 2 = BLEND
    pub(crate) alpha_mode: u8,
    pub(crate) alpha_cutoff: f32,
}

impl RtMat {
    fn from_mat(m: &Material, tex_lookup: &mut dyn FnMut(&str) -> Option<u16>) -> Self {
        let alpha_mode = match m.alpha_mode.as_str() {
            "MASK" => 1,
            "BLEND" => 2,
            _ => 0,
        };
        let solid_sss = m.uses_solid_sss();
        Self {
            metallic: m.metallic.clamp(0.0, 1.0),
            roughness: m.roughness.clamp(0.03, 1.0),
            emissive: m.emissive,
            emissive_strength: m.emissive_strength.max(0.0),
            opacity: m.opacity.clamp(0.02, 1.0),
            ior: m.ior.clamp(1.0, 2.6),
            clearcoat: m.clearcoat.clamp(0.0, 1.0),
            clearcoat_roughness: m.clearcoat_roughness.clamp(0.02, 0.8),
            subsurface: m.subsurface.clamp(0.0, 1.0),
            subsurface_color: m.subsurface_color,
            solid_sss,
            sheen: m.sheen.clamp(0.0, 1.0),
            anisotropy: m.anisotropy.clamp(-0.95, 0.95),
            anisotropy_rotation: m.anisotropy_rotation,
            bump_type: m.bump_type.clone(),
            bump_scale: m.bump_scale.max(0.1),
            bump_strength: m.bump_strength.clamp(0.0, 1.5),
            roughness_var: m.roughness_var.clamp(0.0, 0.5),
            double_sided: m.double_sided,
            albedo_tex: m.albedo_tex.as_deref().and_then(|k| tex_lookup(k)),
            mr_tex: m.mr_tex.as_deref().and_then(|k| tex_lookup(k)),
            normal_tex: m.normal_tex.as_deref().and_then(|k| tex_lookup(k)),
            normal_scale: m.normal_scale.clamp(0.0, 4.0),
            emissive_tex: m.emissive_tex.as_deref().and_then(|k| tex_lookup(k)),
            alpha_mode,
            alpha_cutoff: m.alpha_cutoff.clamp(0.0, 1.0),
        }
    }
}

/// Hot triangle geometry (40 bytes) — ONLY struct touched in the BVH inner loop!
#[repr(C)]
#[derive(Clone, Copy)]
struct TriGeom {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    mat_idx: u16,
    /// bit 0: has alpha mask/blend texture, bit 1: shadow-transparent glass
    flags: u16,
}

/// Cold shading attributes — ONLY loaded ONCE for the single winning closest hit!
#[derive(Clone, Copy)]
struct TriShade {
    normal: Vec3,
    na: Vec3,
    nb: Vec3,
    nc: Vec3,
    smooth: bool,
    ca: [f32; 3],
    cb: [f32; 3],
    cc: [f32; 3],
    uva: [f32; 2],
    uvb: [f32; 2],
    uvc: [f32; 2],
    tangent: Vec3,
    tangent_sign: f32,
    has_uv: bool,
    has_tangent: bool,
}

#[derive(Clone, Copy)]
struct BuildTri {
    geom: TriGeom,
    shade: TriShade,
    center: Vec3,
    bbox: Aabb,
}

#[derive(Clone, Copy)]
pub struct RtHit {
    pub dist: f32,
    pub hp: Vec3,
    pub gn: Vec3,
    pub sn: Vec3,
    pub tangent: Vec3,
    pub tangent_sign: f32,
    pub has_tangent: bool,
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub opacity: f32,
    pub mat_idx: u16,
    pub front_face: bool,
    pub edge_world_dist: f32,
}

/// 32-byte cache-line-aligned flat BVH node (2 nodes per 64B L1 cache line!).
/// Interior nodes (`count == 0`) store sibling children contiguously at `left_or_first` and `left_or_first + 1`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct FlatBvhNode {
    bmin: [f32; 3],
    left_or_first: u32,
    bmax: [f32; 3],
    count: u32,
}

impl FlatBvhNode {
    #[inline(always)]
    fn from_aabb(bb: Aabb, left_or_first: u32, count: u32) -> Self {
        Self {
            bmin: [bb.min.x, bb.min.y, bb.min.z],
            left_or_first,
            bmax: [bb.max.x, bb.max.y, bb.max.z],
            count,
        }
    }
}

pub struct SceneBvh {
    geoms: Vec<TriGeom>,
    shades: Vec<TriShade>,
    nodes: Vec<FlatBvhNode>,
    pub(crate) mats: Vec<RtMat>,
    textures: Vec<EmbeddedTexture>,
}

impl SceneBvh {
    pub fn build(scene: &SceneData, only_part: Option<&str>, filter_parts: Option<&[String]>) -> Self {
        let mut build_tris: Vec<BuildTri> = Vec::new();
        let mut mats: Vec<RtMat> = Vec::new();
        let mut mat_map: std::collections::HashMap<String, u16> = std::collections::HashMap::new();
        let mut textures: Vec<EmbeddedTexture> = Vec::new();
        let mut tex_map: std::collections::HashMap<String, u16> = std::collections::HashMap::new();

        for (name, part) in &scene.parts {
            if !part.visible { continue; }
            if let Some(o) = only_part { if name != o { continue; } }
            if let Some(fl) = filter_parts { if !fl.iter().any(|x| x == name) { continue; } }
            let m = &part.mesh;
            if m.is_empty() { continue; }
            let key = part.material.signature_key();
            let mat_idx = if let Some(&idx) = mat_map.get(&key) {
                idx
            } else {
                let idx = mats.len().min(u16::MAX as usize) as u16;
                if (idx as usize) == mats.len() {
                    let mut lookup = |tk: &str| -> Option<u16> {
                        if let Some(&ti) = tex_map.get(tk) {
                            return Some(ti);
                        }
                        let mut t = scene.textures.get(tk)?.clone();
                        t.ensure_decoded();
                        if t.rgba.is_empty() {
                            return None;
                        }
                        let ti = textures.len().min(u16::MAX as usize) as u16;
                        if (ti as usize) == textures.len() {
                            textures.push(t);
                        }
                        tex_map.insert(tk.to_string(), ti);
                        Some(ti)
                    };
                    mats.push(RtMat::from_mat(&part.material, &mut lookup));
                }
                mat_map.insert(key, idx);
                idx
            };

            let mat_ref = &mats[mat_idx as usize];
            let has_alpha_test = (mat_ref.alpha_mode == 1 || mat_ref.alpha_mode == 2) && mat_ref.albedo_tex.is_some();
            // Align shadow transparency with pathtrace dielectric glass threshold (opacity < 0.88 for OPAQUE/refract)
            // so built-in glass (0.40), water (0.36), and gem (0.74) presets do not cast pitch-black opaque shadows.
            let is_shadow_trans = (mat_ref.alpha_mode == 0 && mat_ref.opacity < 0.88)
                || (mat_ref.alpha_mode == 2 && mat_ref.albedo_tex.is_none() && mat_ref.opacity < 0.50);
            let tri_flags: u16 = (if has_alpha_test { 1 } else { 0 }) | (if is_shadow_trans { 2 } else { 0 });

            let has_fc = m.face_colors.len() == m.indices.len();
            let has_vn = m.normals.len() == m.positions.len();
            let has_uv = m.uvs.len() == m.positions.len();
            let smooth = !m.flat_shading && has_vn;
            build_tris.reserve(m.indices.len());
            for (ti, &[ia, ib, ic]) in m.indices.iter().enumerate() {
                let a = m.positions[ia as usize];
                let b = m.positions[ib as usize];
                let c = m.positions[ic as usize];
                if !a.is_finite() || !b.is_finite() || !c.is_finite() { continue; }
                let e1 = b - a;
                let e2 = c - a;
                let cr = e1.cross(e2);
                if !cr.is_finite() || cr.len_sq() < 1e-24 { continue; }
                let normal = cr.norm();
                let (na, nb, nc) = if smooth {
                    (
                        m.normals[ia as usize].norm_or(normal),
                        m.normals[ib as usize].norm_or(normal),
                        m.normals[ic as usize].norm_or(normal),
                    )
                } else {
                    (normal, normal, normal)
                };
                let mut bb = Aabb::empty();
                bb.expand(a); bb.expand(b); bb.expand(c);
                let (ca, cb, cc) = if has_fc {
                    let fc = m.face_colors[ti];
                    (fc, fc, fc)
                } else if smooth {
                    (m.colors[ia as usize], m.colors[ib as usize], m.colors[ic as usize])
                } else {
                    let c0 = m.colors[ia as usize];
                    let c1 = m.colors[ib as usize];
                    let c2 = m.colors[ic as usize];
                    let avg = [(c0[0] + c1[0] + c2[0]) / 3.0, (c0[1] + c1[1] + c2[1]) / 3.0, (c0[2] + c1[2] + c2[2]) / 3.0];
                    (avg, avg, avg)
                };
                let (uva, uvb, uvc, tangent, tangent_sign, has_tangent) = if has_uv {
                    let [ua, ub, uc] = m.tri_uvs(ia, ib, ic);
                    let du1 = ub[0] - ua[0];
                    let dv1 = ub[1] - ua[1];
                    let du2 = uc[0] - ua[0];
                    let dv2 = uc[1] - ua[1];
                    let det = du1 * dv2 - du2 * dv1;
                    if det.abs() > 1e-14 {
                        let inv_det = 1.0 / det;
                        let tan = Vec3::new(
                            (e1.x * dv2 - e2.x * dv1) * inv_det,
                            (e1.y * dv2 - e2.y * dv1) * inv_det,
                            (e1.z * dv2 - e2.z * dv1) * inv_det,
                        );
                        let bitan = Vec3::new(
                            (e2.x * du1 - e1.x * du2) * inv_det,
                            (e2.y * du1 - e1.y * du2) * inv_det,
                            (e2.z * du1 - e1.z * du2) * inv_det,
                        );
                        let tn = tan.norm_or(Vec3::X);
                        let sign = if normal.cross(tn).dot(bitan) < 0.0 { -1.0 } else { 1.0 };
                        (ua, ub, uc, tn, sign, true)
                    } else {
                        (ua, ub, uc, Vec3::X, 1.0, false)
                    }
                } else {
                    ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], Vec3::X, 1.0, false)
                };
                let flags = if has_uv { tri_flags } else { tri_flags & !1 };
                build_tris.push(BuildTri {
                    geom: TriGeom { a, e1, e2, mat_idx, flags },
                    shade: TriShade {
                        normal, na, nb, nc, smooth, ca, cb, cc,
                        uva, uvb, uvc, tangent, tangent_sign, has_uv, has_tangent,
                    },
                    center: (a + b + c) * (1.0 / 3.0),
                    bbox: bb,
                });
            }
        }
        if mats.is_empty() {
            let mut none_lookup = |_: &str| None;
            mats.push(RtMat::from_mat(&Material::default(), &mut none_lookup));
        }
        let n = build_tris.len();
        let mut nodes = Vec::with_capacity(n.max(1) * 2);
        if n > 0 {
            let mut root_bb = Aabb::empty();
            for t in &build_tris {
                root_bb = root_bb.union(&t.bbox);
            }
            nodes.push(FlatBvhNode::from_aabb(root_bb, 0, n as u32));
            Self::subdivide_sah(&mut build_tris, &mut nodes, 0, 0, n, 0);
        }
        let mut geoms = Vec::with_capacity(n);
        let mut shades = Vec::with_capacity(n);
        for bt in build_tris {
            geoms.push(bt.geom);
            shades.push(bt.shade);
        }
        Self { geoms, shades, nodes, mats, textures }
    }

    #[inline(always)]
    fn aabb_half_area(bb: &Aabb) -> f32 {
        if !bb.is_valid() { return 0.0; }
        let s = bb.size();
        s.x * s.y + s.y * s.z + s.z * s.x
    }

    /// Binned Surface Area Heuristic (8 bins × 3 axes) producing tight 32-byte nodes with contiguous sibling children!
    /// Depth-capped (`<= 56`) with forced median split after depth 44 so traversal stack `[_; 64]` NEVER overflows.
    fn subdivide_sah(tris: &mut [BuildTri], nodes: &mut Vec<FlatBvhNode>, node_idx: usize, start: usize, count: usize, depth: usize) {
        if count <= 4 || depth >= 56 {
            return;
        }
        let mut cbb = Aabb::empty();
        for t in &tris[start..start + count] {
            cbb.expand(t.center);
        }
        let csz = cbb.size();
        let parent_area = Self::aabb_half_area(&Aabb {
            min: Vec3::from_arr(nodes[node_idx].bmin),
            max: Vec3::from_arr(nodes[node_idx].bmax),
        }).max(1e-12);

        const BINS: usize = 8;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;

        if depth < 44 {
            for axis in 0..3 {
                let extent = match axis { 0 => csz.x, 1 => csz.y, _ => csz.z };
                if extent < 1e-7 { continue; }
                let cmin = match axis { 0 => cbb.min.x, 1 => cbb.min.y, _ => cbb.min.z };
                let scale = BINS as f32 / extent;

                let mut bin_bb = [Aabb::empty(); BINS];
                let mut bin_cnt = [0u32; BINS];
                for t in &tris[start..start + count] {
                    let cv = match axis { 0 => t.center.x, 1 => t.center.y, _ => t.center.z };
                    let bi = (((cv - cmin) * scale) as usize).min(BINS - 1);
                    bin_cnt[bi] += 1;
                    bin_bb[bi] = bin_bb[bi].union(&t.bbox);
                }

                let mut left_area = [0.0f32; BINS - 1];
                let mut left_cnt = [0u32; BINS - 1];
                let mut lb = Aabb::empty();
                let mut lc = 0u32;
                for i in 0..(BINS - 1) {
                    lc += bin_cnt[i];
                    lb = lb.union(&bin_bb[i]);
                    left_cnt[i] = lc;
                    left_area[i] = Self::aabb_half_area(&lb);
                }

                let mut rb = Aabb::empty();
                let mut rc = 0u32;
                for i in (0..(BINS - 1)).rev() {
                    rc += bin_cnt[i + 1];
                    rb = rb.union(&bin_bb[i + 1]);
                    if left_cnt[i] == 0 || rc == 0 { continue; }
                    let cost = 1.0 + (left_cnt[i] as f32 * left_area[i] + rc as f32 * Self::aabb_half_area(&rb)) / parent_area;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split_pos = cmin + (i + 1) as f32 * (extent / BINS as f32);
                    }
                }
            }
        }

        let slice = &mut tris[start..start + count];
        let mid = if best_cost.is_finite() {
            let mut i = 0usize;
            let mut j = count;
            while i < j {
                let cv = match best_axis { 0 => slice[i].center.x, 1 => slice[i].center.y, _ => slice[i].center.z };
                if cv < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    slice.swap(i, j);
                }
            }
            if i == 0 || i == count { count / 2 } else { i }
        } else {
            let axis = if csz.x >= csz.y && csz.x >= csz.z { 0 } else if csz.y >= csz.z { 1 } else { 2 };
            let m = count / 2;
            slice.select_nth_unstable_by(m, |a, b| {
                let av = match axis { 0 => a.center.x, 1 => a.center.y, _ => a.center.z };
                let bv = match axis { 0 => b.center.x, 1 => b.center.y, _ => b.center.z };
                av.partial_cmp(&bv).unwrap_or(std::cmp::Ordering::Equal)
            });
            m
        };

        if count <= 8 && best_cost >= count as f32 {
            return;
        }

        let mut lbb = Aabb::empty();
        for t in &tris[start..start + mid] { lbb = lbb.union(&t.bbox); }
        let mut rbb = Aabb::empty();
        for t in &tris[start + mid..start + count] { rbb = rbb.union(&t.bbox); }

        let left_idx = nodes.len();
        nodes.push(FlatBvhNode::from_aabb(lbb, start as u32, mid as u32));
        nodes.push(FlatBvhNode::from_aabb(rbb, (start + mid) as u32, (count - mid) as u32));
        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].count = 0;

        Self::subdivide_sah(tris, nodes, left_idx, start, mid, depth + 1);
        Self::subdivide_sah(tris, nodes, left_idx + 1, start + mid, count - mid, depth + 1);
    }

    /// True IEEE-754 reciprocal direction (preserves `±inf` when `dir[a] == ±0.0` so axis-aligned rays
    /// lying on an AABB face never collapse `0 * finite = 0` and drop subtrees).
    #[inline(always)]
    fn safe_inv_dir(dir: Vec3) -> Vec3 {
        Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z)
    }

    #[inline(always)]
    fn slab_axis(o: f32, inv: f32, bmin: f32, bmax: f32) -> (f32, f32) {
        let t1 = (bmin - o) * inv;
        let t2 = (bmax - o) * inv;
        if t1.is_nan() || t2.is_nan() {
            // Occurs only when inv == ±inf (dir == 0) AND ray origin lies exactly on bmin or bmax
            // (including flat coplanar AABBs): ray is on/inside this slab for all t!
            (f32::NEG_INFINITY, f32::INFINITY)
        } else {
            (t1.min(t2), t1.max(t2))
        }
    }

    #[inline(always)]
    fn ray_aabb_dist<const EXACT_ZERO: bool>(bmin: &[f32; 3], bmax: &[f32; 3], orig: Vec3, inv_dir: Vec3, t_max: f32) -> f32 {
        let (tmin, tmax) = if EXACT_ZERO {
            let (x0, x1) = Self::slab_axis(orig.x, inv_dir.x, bmin[0], bmax[0]);
            let (y0, y1) = Self::slab_axis(orig.y, inv_dir.y, bmin[1], bmax[1]);
            let (z0, z1) = Self::slab_axis(orig.z, inv_dir.z, bmin[2], bmax[2]);
            (x0.max(y0).max(z0), x1.min(y1).min(z1))
        } else {
            // Hot path (99.999% of rays, finite inv_dir): 100% branchless ARM64 fminnm/fmaxnm!
            let tx1 = (bmin[0] - orig.x) * inv_dir.x;
            let tx2 = (bmax[0] - orig.x) * inv_dir.x;
            let ty1 = (bmin[1] - orig.y) * inv_dir.y;
            let ty2 = (bmax[1] - orig.y) * inv_dir.y;
            let tz1 = (bmin[2] - orig.z) * inv_dir.z;
            let tz2 = (bmax[2] - orig.z) * inv_dir.z;
            (
                tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2)),
                tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2)),
            )
        };

        // Ize 2013 robust slab multiplier prevents missed edge hits on IEEE-754 rounding boundaries
        if tmax * 1.00000024 >= tmin.max(0.0) && tmin <= t_max { tmin.max(0.0) } else { f32::INFINITY }
    }

    /// Fast early-exit scalar Möller-Trumbore on hot 40-byte `TriGeom` (rejects ~90% of tris in 6 flops!).
    #[inline(always)]
    fn ray_tri(g: &TriGeom, orig: Vec3, dir: Vec3, t_max: f32) -> Option<(f32, f32, f32)> {
        let h = dir.cross(g.e2);
        let a = g.e1.dot(h);
        if a.abs() < 1e-18 { return None; }
        let f = 1.0 / a;
        let s = orig - g.a;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) { return None; }
        let q = s.cross(g.e1);
        let v = f * dir.dot(q);
        if v < 0.0 || u + v > 1.0 { return None; }
        let dist = f * g.e2.dot(q);
        if dist > 1e-7 && dist < t_max { Some((dist, u, v)) } else { None }
    }

    #[inline(always)]
    pub(crate) fn mat(&self, idx: u16) -> &RtMat {
        &self.mats[idx as usize]
    }

    #[inline(always)]
    pub(crate) fn apply_hit_bump(&self, hit: &RtHit, px_world: f32) -> (Vec3, f32) {
        let mat = &self.mats[hit.mat_idx as usize];
        if mat.bump_strength <= 1e-4 && mat.roughness_var <= 1e-4 {
            return (hit.sn, hit.roughness);
        }
        apply_procedural_bump(hit.hp, hit.sn, mat, hit.roughness, px_world)
    }

    /// Ultra-fast path-tracer closest-hit query: identical to `trace()` but skips wire-overlay `edge_world_dist` (saves 4 sqrts/hit!).
    #[inline]
    pub(crate) fn trace_pt(&self, orig: Vec3, dir: Vec3, t_max: f32) -> Option<RtHit> {
        self.trace_internal(orig, dir, t_max, false)
    }

    /// Zero-allocation stack-based any-hit shadow occlusion query (skips transparent glass!).
    pub fn occluded(&self, orig: Vec3, dir: Vec3, t_max: f32) -> bool {
        if self.nodes.is_empty() { return false; }
        let inv = Self::safe_inv_dir(dir);
        if inv.x.is_finite() && inv.y.is_finite() && inv.z.is_finite() {
            self.occluded_impl::<false>(orig, dir, inv, t_max)
        } else {
            self.occluded_impl::<true>(orig, dir, inv, t_max)
        }
    }

    #[inline(always)]
    fn occluded_impl<const EXACT_ZERO: bool>(&self, orig: Vec3, dir: Vec3, inv: Vec3, t_max: f32) -> bool {
        let root = &self.nodes[0];
        if Self::ray_aabb_dist::<EXACT_ZERO>(&root.bmin, &root.bmax, orig, inv, t_max).is_infinite() {
            return false;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut cur = 0usize;
        loop {
            let n = &self.nodes[cur];
            if n.count > 0 {
                let first = n.left_or_first as usize;
                let end = first + n.count as usize;
                for ti in first..end {
                    let g = &self.geoms[ti];
                    if (g.flags & 2) != 0 {
                        continue;
                    }
                    if let Some((_, u, v)) = Self::ray_tri(g, orig, dir, t_max) {
                        if (g.flags & 1) != 0 {
                            let mat = &self.mats[g.mat_idx as usize];
                            if let Some(tex_i) = mat.albedo_tex {
                                let sh = &self.shades[ti];
                                let w = (1.0 - u - v).max(0.0);
                                let uv0 = sh.uva[0] * w + sh.uvb[0] * u + sh.uvc[0] * v;
                                let uv1 = sh.uva[1] * w + sh.uvb[1] * u + sh.uvc[1] * v;
                                let a = self.textures[tex_i as usize].sample_bilinear(uv0, uv1)[3];
                                if mat.alpha_mode == 1 && a < mat.alpha_cutoff { continue; }
                                if mat.alpha_mode == 2 && (mat.opacity * a) < 0.35 { continue; }
                            }
                        }
                        return true;
                    }
                }
                if sp == 0 { return false; }
                sp -= 1;
                cur = stack[sp] as usize;
            } else {
                let l_idx = n.left_or_first as usize;
                let r_idx = l_idx + 1;
                let tl = Self::ray_aabb_dist::<EXACT_ZERO>(&self.nodes[l_idx].bmin, &self.nodes[l_idx].bmax, orig, inv, t_max);
                let tr = Self::ray_aabb_dist::<EXACT_ZERO>(&self.nodes[r_idx].bmin, &self.nodes[r_idx].bmax, orig, inv, t_max);
                let hl = tl.is_finite();
                let hr = tr.is_finite();
                if hl && hr {
                    if tl <= tr {
                        if sp < 64 { stack[sp] = r_idx as u32; sp += 1; }
                        cur = l_idx;
                    } else {
                        if sp < 64 { stack[sp] = l_idx as u32; sp += 1; }
                        cur = r_idx;
                    }
                } else if hl {
                    cur = l_idx;
                } else if hr {
                    cur = r_idx;
                } else {
                    if sp == 0 { return false; }
                    sp -= 1;
                    cur = stack[sp] as usize;
                }
            }
        }
    }

    /// Zero-allocation front-to-back ordered closest-hit ray query.
    /// Touches ONLY hot 32B nodes + 40B `TriGeom` during traversal; unpacks cold `TriShade` + textures ONCE on winning hit!
    pub fn trace(&self, orig: Vec3, dir: Vec3, t_max: f32) -> Option<RtHit> {
        self.trace_internal(orig, dir, t_max, true)
    }

    #[inline(always)]
    fn trace_internal(&self, orig: Vec3, dir: Vec3, t_max: f32, compute_edge_dist: bool) -> Option<RtHit> {
        if self.nodes.is_empty() { return None; }
        let inv = Self::safe_inv_dir(dir);
        if inv.x.is_finite() && inv.y.is_finite() && inv.z.is_finite() {
            self.trace_impl::<false>(orig, dir, inv, t_max, compute_edge_dist)
        } else {
            self.trace_impl::<true>(orig, dir, inv, t_max, compute_edge_dist)
        }
    }

    #[inline(always)]
    fn trace_impl<const EXACT_ZERO: bool>(&self, orig: Vec3, dir: Vec3, inv: Vec3, t_max: f32, compute_edge_dist: bool) -> Option<RtHit> {
        let root = &self.nodes[0];
        if Self::ray_aabb_dist::<EXACT_ZERO>(&root.bmin, &root.bmax, orig, inv, t_max).is_infinite() {
            return None;
        }
        let mut best_t = t_max;
        let mut best_ti: u32 = u32::MAX;
        let mut best_u = 0.0f32;
        let mut best_v = 0.0f32;
        let mut best_alpha_rgba: [f32; 4] = [1.0; 4];
        let mut best_has_albedo_sample = false;

        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 0usize;
        let mut cur = 0usize;
        loop {
            let n = &self.nodes[cur];
            if n.count > 0 {
                let first = n.left_or_first as usize;
                let end = first + n.count as usize;
                for ti in first..end {
                    let g = &self.geoms[ti];
                    if let Some((d, u, v)) = Self::ray_tri(g, orig, dir, best_t) {
                        if (g.flags & 1) != 0 {
                            let mat = &self.mats[g.mat_idx as usize];
                            if let Some(tex_i) = mat.albedo_tex {
                                let sh = &self.shades[ti];
                                let w = (1.0 - u - v).max(0.0);
                                let uv0 = sh.uva[0] * w + sh.uvb[0] * u + sh.uvc[0] * v;
                                let uv1 = sh.uva[1] * w + sh.uvb[1] * u + sh.uvc[1] * v;
                                let s = self.textures[tex_i as usize].sample_bilinear(uv0, uv1);
                                if mat.alpha_mode == 1 && s[3] < mat.alpha_cutoff { continue; }
                                if mat.alpha_mode == 2 && (mat.opacity * s[3]) < 0.01 { continue; }
                                best_t = d;
                                best_ti = ti as u32;
                                best_u = u;
                                best_v = v;
                                best_alpha_rgba = s;
                                best_has_albedo_sample = true;
                                continue;
                            }
                        }
                        best_t = d;
                        best_ti = ti as u32;
                        best_u = u;
                        best_v = v;
                        best_has_albedo_sample = false;
                    }
                }
                loop {
                    if sp == 0 {
                        if best_ti == u32::MAX { return None; }
                        return Some(self.unpack_hit(best_ti as usize, best_t, best_u, best_v, best_has_albedo_sample, best_alpha_rgba, orig, dir, compute_edge_dist));
                    }
                    sp -= 1;
                    let (ni, t_near) = stack[sp];
                    if t_near < best_t {
                        cur = ni as usize;
                        break;
                    }
                }
            } else {
                let l_idx = n.left_or_first as usize;
                let r_idx = l_idx + 1;
                let tl = Self::ray_aabb_dist::<EXACT_ZERO>(&self.nodes[l_idx].bmin, &self.nodes[l_idx].bmax, orig, inv, best_t);
                let tr = Self::ray_aabb_dist::<EXACT_ZERO>(&self.nodes[r_idx].bmin, &self.nodes[r_idx].bmax, orig, inv, best_t);
                let hl = tl < best_t;
                let hr = tr < best_t;
                if hl && hr {
                    if tl <= tr {
                        if sp < 64 { stack[sp] = (r_idx as u32, tr); sp += 1; }
                        cur = l_idx;
                    } else {
                        if sp < 64 { stack[sp] = (l_idx as u32, tl); sp += 1; }
                        cur = r_idx;
                    }
                } else if hl {
                    cur = l_idx;
                } else if hr {
                    cur = r_idx;
                } else {
                    loop {
                        if sp == 0 {
                            if best_ti == u32::MAX { return None; }
                            return Some(self.unpack_hit(best_ti as usize, best_t, best_u, best_v, best_has_albedo_sample, best_alpha_rgba, orig, dir, compute_edge_dist));
                        }
                        sp -= 1;
                        let (ni, t_near) = stack[sp];
                        if t_near < best_t {
                            cur = ni as usize;
                            break;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn unpack_hit(
        &self,
        ti: usize,
        d: f32,
        u: f32,
        v: f32,
        has_albedo_sample: bool,
        albedo_sample: [f32; 4],
        orig: Vec3,
        dir: Vec3,
        compute_edge_dist: bool,
    ) -> RtHit {
        let g = &self.geoms[ti];
        let t = &self.shades[ti];
        let mat = &self.mats[g.mat_idx as usize];
        let w = (1.0 - u - v).max(0.0);
        let uv = if t.has_uv {
            [
                t.uva[0] * w + t.uvb[0] * u + t.uvc[0] * v,
                t.uva[1] * w + t.uvb[1] * u + t.uvc[1] * v,
            ]
        } else {
            [0.0, 0.0]
        };
        let mut color = [
            t.ca[0] * w + t.cb[0] * u + t.cc[0] * v,
            t.ca[1] * w + t.cb[1] * u + t.cc[1] * v,
            t.ca[2] * w + t.cb[2] * u + t.cc[2] * v,
        ];
        let mut opacity = mat.opacity;
        if t.has_uv {
            if let Some(tex_i) = mat.albedo_tex {
                let s = if has_albedo_sample {
                    albedo_sample
                } else {
                    self.textures[tex_i as usize].sample_bilinear(uv[0], uv[1])
                };
                color[0] *= s[0];
                color[1] *= s[1];
                color[2] *= s[2];
                if mat.alpha_mode == 2 {
                    opacity = (opacity * s[3]).clamp(0.0, 1.0);
                }
            }
        }
        let mut metallic = mat.metallic;
        let mut roughness = mat.roughness;
        let mut emissive = if mat.emissive_tex.is_some() {
            [0.0, 0.0, 0.0]
        } else {
            [
                mat.emissive[0] * mat.emissive_strength,
                mat.emissive[1] * mat.emissive_strength,
                mat.emissive[2] * mat.emissive_strength,
            ]
        };
        if t.has_uv {
            if let Some(tex_i) = mat.mr_tex {
                let s = self.textures[tex_i as usize].sample_bilinear(uv[0], uv[1]);
                roughness = (roughness * s[1]).clamp(0.03, 1.0);
                metallic = (metallic * s[2]).clamp(0.0, 1.0);
            }
            if let Some(tex_i) = mat.emissive_tex {
                let s = self.textures[tex_i as usize].sample_bilinear(uv[0], uv[1]);
                emissive = [
                    mat.emissive[0] * s[0] * mat.emissive_strength,
                    mat.emissive[1] * s[1] * mat.emissive_strength,
                    mat.emissive[2] * s[2] * mat.emissive_strength,
                ];
            }
        }
        let edge_world_dist = if compute_edge_dist {
            let a2 = g.e1.cross(g.e2).len();
            let d_ab = v * a2 / g.e1.len().max(1e-6);
            let d_ca = u * a2 / g.e2.len().max(1e-6);
            let d_bc = w * a2 / (g.e2 - g.e1).len().max(1e-6);
            d_ab.min(d_ca).min(d_bc)
        } else {
            1.0
        };
        let flipped = t.normal.dot(dir) > 0.0;
        let gn = if flipped { -t.normal } else { t.normal };
        let mut sn = if t.smooth {
            let interp = (t.na * w + t.nb * u + t.nc * v).norm_or(t.normal);
            let mut s = if flipped { -interp } else { interp };
            if s.dot(gn) < 0.05 { s = gn; }
            s
        } else {
            gn
        };
        if t.has_uv && t.has_tangent {
            if let Some(tex_i) = mat.normal_tex {
                let s = self.textures[tex_i as usize].sample_bilinear(uv[0], uv[1]);
                let nx = (s[0] * 2.0 - 1.0) * mat.normal_scale;
                let ny = (s[1] * 2.0 - 1.0) * mat.normal_scale;
                let nz = (s[2] * 2.0 - 1.0).max(0.05);
                let fb_t = if sn.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
                let t_orth = (t.tangent - sn * sn.dot(t.tangent)).norm_or(fb_t);
                let sign = if flipped { -t.tangent_sign } else { t.tangent_sign };
                let b_orth = sn.cross(t_orth) * sign;
                let mapped = (t_orth * nx - b_orth * ny + sn * nz).norm_or(sn);
                if mapped.dot(gn) >= 0.05 {
                    sn = mapped;
                }
            }
        }
        let t_sign = if flipped { -t.tangent_sign } else { t.tangent_sign };
        RtHit {
            dist: d,
            hp: orig + dir * d,
            gn,
            sn,
            tangent: t.tangent,
            tangent_sign: t_sign,
            has_tangent: t.has_tangent,
            color,
            metallic,
            roughness,
            emissive,
            opacity,
            mat_idx: g.mat_idx,
            front_face: !flipped,
            edge_world_dist,
        }
    }
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    (x as f32) / 4294967296.0
}

#[inline]
fn cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.sqrt();
    let phi = u2 * std::f32::consts::TAU;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u1).max(0.0).sqrt();
    let (t1, t2) = crate::math::basis_from_tangent(n);
    (t1 * x + t2 * y + n * z).norm()
}

#[derive(Clone, Copy)]
struct LightingRig {
    bg_top: [f32; 3],
    bg_bot: [f32; 3],
    key_dir: Vec3,
    key_col: [f32; 3],
    key_softness: f32,
    fill_dir: Vec3,
    fill_col: [f32; 3],
    rim_dir: Vec3,
    rim_col: [f32; 3],
    sky_top: [f32; 3],
    sky_hor: [f32; 3],
    ground_col: [f32; 3],
    ambient_boost: f32,
    studio_floor_catcher: bool,
}

fn make_lighting(preset: &str) -> LightingRig {
    match preset.trim().to_ascii_lowercase().as_str() {
        "daylight" | "sun" | "outdoor" => LightingRig {
            bg_top: [0.36, 0.66, 0.96],
            bg_bot: [0.80, 0.91, 0.99],
            key_dir: Vec3::new(0.54, 0.78, 0.42).norm(),
            key_col: [1.38, 1.28, 1.08],
            key_softness: 0.08,
            fill_dir: Vec3::new(-0.62, 0.45, -0.35).norm(),
            fill_col: [0.32, 0.48, 0.68],
            rim_dir: Vec3::new(-0.25, 0.35, -0.88).norm(),
            rim_col: [0.42, 0.54, 0.66],
            sky_top: [0.30, 0.62, 0.98],
            sky_hor: [0.82, 0.92, 0.98],
            ground_col: [0.48, 0.44, 0.38],
            ambient_boost: 0.76,
            studio_floor_catcher: true,
        },
        "miami" => LightingRig {
            bg_top: [0.22, 0.72, 0.96],
            bg_bot: [0.98, 0.82, 0.78],
            key_dir: Vec3::new(0.68, 0.58, 0.45).norm(),
            key_col: [1.46, 1.18, 0.92],
            key_softness: 0.11,
            fill_dir: Vec3::new(-0.68, 0.36, -0.38).norm(),
            fill_col: [0.26, 0.62, 0.78],
            rim_dir: Vec3::new(-0.35, 0.38, -0.85).norm(),
            rim_col: [0.86, 0.44, 0.66],
            sky_top: [0.20, 0.68, 0.96],
            sky_hor: [0.98, 0.80, 0.76],
            ground_col: [0.58, 0.46, 0.42],
            ambient_boost: 0.78,
            studio_floor_catcher: true,
        },
        "sunset" | "golden" | "vice" => LightingRig {
            bg_top: [0.24, 0.22, 0.48],
            bg_bot: [0.96, 0.58, 0.38],
            key_dir: Vec3::new(0.82, 0.24, 0.52).norm(),
            key_col: [1.55, 0.86, 0.44],
            key_softness: 0.14,
            fill_dir: Vec3::new(-0.65, 0.52, -0.45).norm(),
            fill_col: [0.42, 0.36, 0.66],
            rim_dir: Vec3::new(-0.48, 0.32, -0.82).norm(),
            rim_col: [0.95, 0.46, 0.68],
            sky_top: [0.22, 0.20, 0.48],
            sky_hor: [1.05, 0.62, 0.36],
            ground_col: [0.36, 0.24, 0.22],
            ambient_boost: 0.68,
            studio_floor_catcher: true,
        },
        "night_neon" | "neon" | "cyber" | "night" => LightingRig {
            bg_top: [0.03, 0.04, 0.10],
            bg_bot: [0.09, 0.06, 0.18],
            key_dir: Vec3::new(0.66, 0.55, 0.52).norm(),
            key_col: [0.36, 0.92, 1.25], // Cyan neon key
            key_softness: 0.22,
            fill_dir: Vec3::new(-0.78, 0.28, 0.34).norm(),
            fill_col: [1.05, 0.22, 0.72], // Magenta neon fill
            rim_dir: Vec3::new(-0.15, 0.48, -0.86).norm(),
            rim_col: [0.55, 0.88, 1.20],
            sky_top: [0.04, 0.06, 0.16],
            sky_hor: [0.16, 0.08, 0.24],
            ground_col: [0.07, 0.06, 0.12],
            ambient_boost: 0.42,
            studio_floor_catcher: false,
        },
        "dramatic" | "hero" | "dark" => LightingRig {
            bg_top: [0.08, 0.10, 0.14],
            bg_bot: [0.16, 0.18, 0.24],
            key_dir: Vec3::new(0.58, 0.70, 0.42).norm(),
            key_col: [1.35, 1.26, 1.15],
            key_softness: 0.15,
            fill_dir: Vec3::new(-0.70, 0.22, 0.28).norm(),
            fill_col: [0.22, 0.30, 0.44],
            rim_dir: Vec3::new(-0.35, 0.46, -0.82).norm(),
            rim_col: [0.95, 1.05, 1.25],
            sky_top: [0.22, 0.28, 0.38],
            sky_hor: [0.36, 0.40, 0.48],
            ground_col: [0.12, 0.13, 0.16],
            ambient_boost: 0.48,
            studio_floor_catcher: false,
        },
        _ => LightingRig {
            // Bright clean Cycles Studio softbox rig
            bg_top: [0.88, 0.92, 0.96],
            bg_bot: [0.83, 0.88, 0.93],
            key_dir: Vec3::new(0.46, 0.80, 0.56).norm(),
            key_col: [1.04, 1.00, 0.94],
            key_softness: 0.22,
            fill_dir: Vec3::new(-0.68, 0.36, 0.40).norm(),
            fill_col: [0.28, 0.33, 0.40],
            rim_dir: Vec3::new(-0.24, 0.42, -0.88).norm(),
            rim_col: [0.46, 0.50, 0.58],
            sky_top: [0.92, 0.96, 1.04],
            sky_hor: [0.86, 0.90, 0.95],
            ground_col: [0.64, 0.60, 0.56],
            ambient_boost: 0.88,
            studio_floor_catcher: true,
        },
    }
}

/// Evaluate analytical Studio/Outdoor HDR environment dome (gives crisp chrome & car paint softbox reflections!).
#[inline]
fn sample_env(dir: Vec3, rig: &LightingRig) -> [f32; 3] {
    let y = dir.y;
    let base = if y >= 0.0 {
        let t = y.powf(0.65);
        [
            rig.sky_hor[0] + (rig.sky_top[0] - rig.sky_hor[0]) * t,
            rig.sky_hor[1] + (rig.sky_top[1] - rig.sky_hor[1]) * t,
            rig.sky_hor[2] + (rig.sky_top[2] - rig.sky_hor[2]) * t,
        ]
    } else {
        let t = (-y).powf(0.55);
        [
            rig.sky_hor[0] + (rig.ground_col[0] - rig.sky_hor[0]) * t,
            rig.sky_hor[1] + (rig.ground_col[1] - rig.sky_hor[1]) * t,
            rig.sky_hor[2] + (rig.ground_col[2] - rig.sky_hor[2]) * t,
        ]
    };
    // Overhead softbox / sun disc + side strip reflector for realistic glossy highlights!
    let sun_dot = dir.dot(rig.key_dir).max(0.0);
    let sun_glow = sun_dot.powf(32.0) * 2.4 + sun_dot.powf(6.0) * 0.35;
    let strip = (dir.dot(rig.rim_dir).max(0.0)).powf(18.0) * 1.1;
    let overhead = (dir.y.max(0.0)).powf(10.0) * 0.55;
    [
        base[0] + rig.key_col[0] * sun_glow + rig.rim_col[0] * strip + overhead,
        base[1] + rig.key_col[1] * sun_glow + rig.rim_col[1] * strip + overhead,
        base[2] + rig.key_col[2] * sun_glow + rig.rim_col[2] * strip + overhead,
    ]
}

/// Perturb shading normal + roughness using footprint-filtered procedural 3D micro-detail.
/// Automatically band-limits high-frequency patterns (like brick mortar) at far/grazing angles to prevent moiré!
#[inline]
fn apply_procedural_bump(hp: Vec3, n: Vec3, mat: &RtMat, base_rough: f32, px_world: f32) -> (Vec3, f32) {
    let mut rough = base_rough;
    if mat.bump_strength <= 1e-4 && mat.roughness_var <= 1e-4 {
        return (n, rough);
    }
    let kind = if mat.bump_type.is_empty() || mat.bump_type == "none" {
        if mat.roughness_var > 1e-4 { "concrete" } else { return (n, rough); }
    } else {
        mat.bump_type.as_str()
    };
    let h0 = eval_procedural_height_filtered(kind, hp, mat.bump_scale, px_world);
    if mat.roughness_var > 1e-4 {
        rough = (rough + (h0 - 0.5) * 2.0 * mat.roughness_var).clamp(0.03, 0.99);
    }
    if mat.bump_strength <= 1e-4 || mat.bump_type.is_empty() || mat.bump_type == "none" {
        return (n, rough);
    }
    let cycles_per_px = px_world * mat.bump_scale;
    // Smooth Nyquist roll-off prevents swirling moiré when features become sub-pixel
    let nyq_fade = if kind == "brick" {
        (1.0 - ((cycles_per_px - 0.14) / 0.42).clamp(0.0, 1.0)).powi(2)
    } else {
        (1.0 - ((cycles_per_px - 0.20) / 0.60).clamp(0.0, 1.0)).powi(2)
    };
    if nyq_fade <= 1e-3 {
        return (n, rough);
    }
    let base_eps = (0.08 / mat.bump_scale.max(0.5)).clamp(1e-4, 0.05);
    let eps = base_eps.max(px_world * 0.45);
    let (t1, t2) = crate::math::basis_from_tangent(n);
    let hx = eval_procedural_height_filtered(kind, hp + t1 * eps, mat.bump_scale, px_world);
    let hy = eval_procedural_height_filtered(kind, hp + t2 * eps, mat.bump_scale, px_world);
    // Scale-invariant slope attenuated cleanly by Nyquist factor
    let gain = 2.2 * mat.bump_strength * nyq_fade;
    let gx = (hx - h0) * gain;
    let gy = (hy - h0) * gain;
    let perturbed = (n - t1 * gx - t2 * gy).norm_or(n);
    (perturbed, rough)
}

#[inline]
fn ggx_d(ndh: f32, a2: f32) -> f32 {
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * d * d).max(1e-6)
}

#[inline]
fn smith_g(ndv: f32, ndl: f32, r: f32) -> f32 {
    let k = (r + 1.0).powi(2) * 0.125;
    let gv = ndv / (ndv * (1.0 - k) + k).max(1e-5);
    let gl = ndl / (ndl * (1.0 - k) + k).max(1e-5);
    gv * gl
}

#[inline]
fn fresnel_schlick(cos_t: f32, f0: [f32; 3]) -> [f32; 3] {
    let f = (1.0 - cos_t.clamp(0.0, 1.0)).powi(5);
    [
        f0[0] + (1.0 - f0[0]) * f,
        f0[1] + (1.0 - f0[1]) * f,
        f0[2] + (1.0 - f0[2]) * f,
    ]
}

#[inline]
fn ggx_d_aniso(hd_t: f32, hd_b: f32, ndh: f32, ax: f32, ay: f32) -> f32 {
    let x = hd_t / ax;
    let y = hd_b / ay;
    let d = x * x + y * y + ndh * ndh;
    1.0 / (std::f32::consts::PI * ax * ay * d * d).max(1e-6)
}

#[inline]
fn smith_g_aniso(vt: f32, vb: f32, vn: f32, lt: f32, lb: f32, ln: f32, ax: f32, ay: f32) -> f32 {
    let lv = 0.5 * (((ax * vt) * (ax * vt) + (ay * vb) * (ay * vb) + vn * vn).sqrt() / vn.max(1e-5) - 1.0);
    let ll = 0.5 * (((ax * lt) * (ax * lt) + (ay * lb) * (ay * lb) + ln * ln).sqrt() / ln.max(1e-5) - 1.0);
    1.0 / (1.0 + lv.max(0.0) + ll.max(0.0))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_pbr_direct(
    n: Vec3,
    t1: Vec3,
    t2: Vec3,
    v: Vec3,
    l: Vec3,
    lcol: [f32; 3],
    albedo: [f32; 3],
    mat: &RtMat,
    metallic: f32,
    rough: f32,
    f0: [f32; 3],
    skip_back_trans: bool,
) -> [f32; 3] {
    let ndl_raw = n.dot(l);
    let ndl = ndl_raw.max(0.0);
    let ndv = n.dot(v).max(1e-4);

    // Diffuse: Pre-Integrated Solid SSS (skin/wax/jade/marble) OR thin-walled wrap lighting!
    let kd = 1.0 - metallic;
    let mut out = if mat.solid_sss && mat.subsurface > 0.01 && kd > 0.01 {
        let sss_i = eval_solid_sss_irradiance(ndl_raw, mat.subsurface, mat.subsurface_color);
        [
            albedo[0] * kd * sss_i[0] * lcol[0] * 0.62,
            albedo[1] * kd * sss_i[1] * lcol[1] * 0.62,
            albedo[2] * kd * sss_i[2] * lcol[2] * 0.62,
        ]
    } else if mat.subsurface > 0.01 {
        let wrap = ((ndl_raw + mat.subsurface * 0.65) / (1.0 + mat.subsurface * 0.65)).max(0.0);
        let back = if skip_back_trans { 0.0 } else { (-ndl_raw).max(0.0) * mat.subsurface * 0.25 };
        let dt = wrap + back;
        [
            albedo[0] * kd * dt * lcol[0] * 0.62,
            albedo[1] * kd * dt * lcol[1] * 0.62,
            albedo[2] * kd * dt * lcol[2] * 0.62,
        ]
    } else {
        [
            albedo[0] * kd * ndl * lcol[0] * 0.62,
            albedo[1] * kd * ndl * lcol[1] * 0.62,
            albedo[2] * kd * ndl * lcol[2] * 0.62,
        ]
    };

    if ndl > 1e-4 {
        let h = (l + v).norm_or(n);
        let ndh = n.dot(h).max(0.0);
        let vdh = v.dot(h).max(0.0);
        let f = fresnel_schlick(vdh, f0);
        let denom = (4.0 * ndv * ndl).max(0.02);
        let spec_s = if mat.anisotropy.abs() > 0.01 {
            let (ax, ay) = aniso_alphas(rough, mat.anisotropy);
            let d = ggx_d_aniso(h.dot(t1), h.dot(t2), ndh, ax, ay);
            let g = smith_g_aniso(v.dot(t1), v.dot(t2), ndv, l.dot(t1), l.dot(t2), ndl, ax, ay);
            (d * g / denom).min(8.0) * ndl
        } else {
            let a = (rough * rough).max(0.002);
            let d = ggx_d(ndh, a * a);
            let g = smith_g(ndv, ndl, rough);
            (d * g / denom).min(8.0) * ndl
        };
        for c in 0..3 {
            out[c] += f[c] * spec_s * lcol[c] * 0.55;
        }
        // Subtle tinted secondary anisotropic hair/silk reflection band (Marschner/Kajiya-Kay inspired!)
        if mat.anisotropy.abs() > 0.35 && metallic < 0.25 {
            let (ax2, ay2) = aniso_alphas((rough * 1.35).min(0.95), mat.anisotropy);
            let shift_axis = if mat.anisotropy >= 0.0 { t2 } else { t1 };
            let h_shift = (h + shift_axis * 0.14).norm_or(h);
            let d2 = ggx_d_aniso(h_shift.dot(t1), h_shift.dot(t2), n.dot(h_shift).max(0.0), ax2, ay2);
            let sec_s = (d2 * 0.12 / denom.max(0.08)).min(2.5) * ndl * mat.anisotropy.abs();
            for c in 0..3 {
                out[c] += (albedo[c] * 0.85 + 0.15) * sec_s * lcol[c] * 0.30;
            }
        }
        // Dual-lobe clearcoat highlight (car paint, eyes, lacquered surfaces)
        if mat.clearcoat > 0.01 {
            let ca = (mat.clearcoat_roughness * mat.clearcoat_roughness).max(0.001);
            let cd = ggx_d(ndh, ca * ca);
            let cg = smith_g(ndv, ndl, mat.clearcoat_roughness);
            let cf = 0.04 + 0.96 * (1.0 - vdh).powi(5);
            let cs = (cd * cg / denom).min(12.0) * cf * mat.clearcoat * ndl * 0.65;
            for c in 0..3 {
                out[c] += cs * lcol[c];
            }
        }
        // Velvet / fabric grazing sheen
        if mat.sheen > 0.01 {
            let sh = (1.0 - ndv).powi(3) * ndl * mat.sheen * 0.42;
            for c in 0..3 {
                let tint = albedo[c] * 0.55 + 0.45;
                out[c] += tint * sh * lcol[c];
            }
        }
    }
    out
}

/// Fast single-bounce shading helper for reflections & glass refractions (no recursive explosion!).
fn shade_secondary_hit(
    bvh: &SceneBvh,
    dir: Vec3,
    hit: &RtHit,
    mat: &RtMat,
    rig: &LightingRig,
    shadow_max: f32,
    px_world: f32,
    ray_eps: f32,
) -> [f32; 3] {
    let (n, rough) = apply_procedural_bump(hit.hp, hit.sn, mat, hit.roughness, px_world);
    let v = -dir;
    let orig = hit.hp + hit.gn * ray_eps;
    let sh = if bvh.occluded(orig, rig.key_dir, shadow_max) { 0.45 } else { 1.0 };
    let die_f0 = ((mat.ior - 1.0) / (mat.ior + 1.0)).powi(2).clamp(0.02, 0.25);
    let albedo = hit.color;
    let f0 = [
        die_f0 + (albedo[0] - die_f0) * hit.metallic,
        die_f0 + (albedo[1] - die_f0) * hit.metallic,
        die_f0 + (albedo[2] - die_f0) * hit.metallic,
    ];
    let key_c = [rig.key_col[0] * sh, rig.key_col[1] * sh, rig.key_col[2] * sh];
    let (st1, st2) = if mat.anisotropy.abs() > 0.01 {
        build_aniso_frame(n, hit.tangent, hit.tangent_sign, hit.has_tangent, mat.anisotropy_rotation)
    } else {
        (Vec3::X, Vec3::Z)
    };
    let direct = eval_pbr_direct(n, st1, st2, v, rig.key_dir, key_c, albedo, mat, hit.metallic, rough, f0, false);
    let d_fill = eval_pbr_direct(n, st1, st2, v, rig.fill_dir, rig.fill_col, albedo, mat, hit.metallic, rough, f0, false);
    let d_rim = eval_pbr_direct(n, st1, st2, v, rig.rim_dir, rig.rim_col, albedo, mat, hit.metallic, rough, f0, false);
    let env_amb = sample_env(n, rig);
    let refl = (dir - n * (2.0 * dir.dot(n))).norm_or(n);
    let env_ref = sample_env(refl, rig);
    let fres = fresnel_schlick(n.dot(v).max(0.0), f0);
    let kd = 1.0 - hit.metallic;
    let spec_vis = (1.0 - rough * 0.85).max(0.08);
    let mut c = [0.0f32; 3];
    for ch in 0..3 {
        c[ch] = direct[ch]
            + d_fill[ch]
            + d_rim[ch]
            + albedo[ch] * kd * env_amb[ch] * 0.54 * rig.ambient_boost
            + env_ref[ch] * fres[ch] * spec_vis * 0.72
            + hit.emissive[ch];
    }
    // Transparent/gem surfaces hit by secondary reflection/refraction rays should transmit sky tint
    // (skip for straight alphaMode=BLEND cards which composite over real geometry behind them!)
    if mat.alpha_mode != 2 && hit.opacity < 0.98 {
        let cos_i = n.dot(v).clamp(0.0, 1.0);
        let fres_g = (0.04 + 0.96 * (1.0 - cos_i).powi(5)).clamp(0.04, 0.92);
        let glass_alpha = (hit.opacity * 0.45 + fres_g * 0.65).clamp(0.08, 0.94);
        let behind = sample_env(dir, rig);
        for ch in 0..3 {
            let tinted = behind[ch] * (0.65 + 0.35 * albedo[ch]);
            c[ch] = c[ch] * glass_alpha + tinted * (1.0 - glass_alpha);
        }
    }
    c
}

#[inline]
pub(crate) fn aces_tonemap(x: f32) -> f32 {
    let v = x.max(0.0);
    ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Multi-threaded AAA PBR Studio / Cinematic Raytracer (full frame or optional `[x0, y0, cw, ch]` region).
#[allow(clippy::too_many_arguments)]
pub fn render_studio_raytraced_region(
    scene: &SceneData,
    bounds: Aabb,
    eye: Vec3,
    target: Vec3,
    fov_y_deg: f32,
    w: u32,
    h: u32,
    crop_rect: Option<[u32; 4]>,
    ao_rays: u32,
    lighting_preset: &str,
    only_part: Option<&str>,
    filter_parts: Option<&[String]>,
    show_wire: bool,
    ssaa: bool,
    transparent_bg: bool,
) -> Vec<u8> {
    let bvh = SceneBvh::build(scene, only_part, filter_parts);
    render_studio_with_bvh_region(&bvh, bounds, eye, target, fov_y_deg, w, h, crop_rect, ao_rays, lighting_preset, only_part.is_some(), show_wire, ssaa, transparent_bg)
}

/// Render a PBR Studio frame reusing an already-built `SceneBvh` (used by 6-panel PBR `sheet=true`!).
#[allow(clippy::too_many_arguments)]
pub fn render_studio_with_bvh(
    bvh: &SceneBvh,
    bounds: Aabb,
    eye: Vec3,
    target: Vec3,
    fov_y_deg: f32,
    w: u32,
    h: u32,
    ao_rays: u32,
    lighting_preset: &str,
    isolated_part: bool,
    show_wire: bool,
    ssaa: bool,
) -> Vec<u8> {
    render_studio_with_bvh_region(bvh, bounds, eye, target, fov_y_deg, w, h, None, ao_rays, lighting_preset, isolated_part, show_wire, ssaa, false)
}

#[allow(clippy::too_many_arguments)]
pub fn render_studio_with_bvh_region(
    bvh: &SceneBvh,
    bounds: Aabb,
    eye: Vec3,
    target: Vec3,
    fov_y_deg: f32,
    full_w: u32,
    full_h: u32,
    crop_rect: Option<[u32; 4]>,
    ao_rays: u32,
    lighting_preset: &str,
    isolated_part: bool,
    show_wire: bool,
    ssaa: bool,
    transparent_bg: bool,
) -> Vec<u8> {
    let fw = full_w.max(1);
    let fh = full_h.max(1);
    let (cx0, cy0, w, h) = match crop_rect {
        Some([rx, ry, rw, rh]) => {
            let x0 = rx.min(fw.saturating_sub(1));
            let y0 = ry.min(fh.saturating_sub(1));
            let cw = rw.max(1).min(fw - x0);
            let ch = rh.max(1).min(fh - y0);
            (x0 as usize, y0 as usize, cw, ch)
        }
        None => (0usize, 0usize, fw, fh),
    };
    let rig = make_lighting(lighting_preset);
    let forward = (target - eye).norm_or(Vec3::new(0.0, 0.0, -1.0));
    let right = forward.cross(Vec3::Y).norm_or(Vec3::X);
    let up = right.cross(forward).norm_or(Vec3::Y);
    let aspect = fw as f32 / fh as f32;
    let half_h = (fov_y_deg.to_radians() * 0.5).tan();
    let half_w = half_h * aspect;
    let floor_y = bounds.min.y;
    let diag = bounds.size().len().max(1e-4);
    // Diorama-safe unlimited ray bounds + scale-invariant AO/eps down to millimeter objects!
    let max_t = diag * 20.0 + (diag * 4.0).max(1.0);
    let shadow_max = diag * 4.0 + (diag * 2.0).max(0.5);
    let ao_dist = (diag * 0.14).clamp((diag * 0.05).min(0.06), 2.5);
    let (lt1, lt2) = crate::math::basis_from_tangent(rig.key_dir);
    let base_samples = ao_rays.clamp(4, 32);
    let is_studio = lighting_preset.is_empty() || lighting_preset.eq_ignore_ascii_case("studio");

    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let threads = crate::math::worker_threads().min(h.max(1) as usize);
    let rows_per = ((h as usize) + threads - 1) / threads;
    let row_bytes = (w * 4) as usize;

    const RGSS_OFFSETS: [(f32, f32); 4] = [
        (0.25, 0.125),
        (0.875, 0.25),
        (0.75, 0.875),
        (0.125, 0.75),
    ];

    std::thread::scope(|sc| {
        let mut rest = rgba.as_mut_slice();
        for t in 0..threads {
            let y0 = t * rows_per;
            if y0 >= h as usize { break; }
            let y1 = (y0 + rows_per).min(h as usize);
            let slice_len = (y1 - y0) * row_bytes;
            let (chunk, tail) = rest.split_at_mut(slice_len);
            rest = tail;
            let bvh_ref = bvh;
            sc.spawn(move || {
                let shade_sample = |dir: Vec3, seed_base: u32, bg_r: f32, bg_g: f32, bg_b: f32, samples: u32| -> ([f32; 3], f32) {
                    if let Some(hit) = bvh_ref.trace(eye, dir, max_t) {
                        let mat = &bvh_ref.mats[hit.mat_idx as usize];
                        let (hit_d, hp, gn, sn, base_col, front_face, edge_world_dist) =
                            (hit.dist, hit.hp, hit.gn, hit.sn, hit.color, hit.front_face, hit.edge_world_dist);
                        let view_d = -dir;
                        let ndv_fp = gn.dot(view_d).abs().max(0.18);
                        let px_world = (2.0 * hit_d * half_h) / (fh as f32 * ndv_fp);
                        let (hn, rough) = apply_procedural_bump(hp, sn, mat, hit.roughness, px_world);
                        let ray_eps = (diag * 0.0005).clamp(1e-6, 0.002);
                        let orig = hp + gn * ray_eps;

                        // 1) Cross-part Hammersley cosine-hemisphere AO + subtle GI bounce
                        let mut open = 0.0f32;
                        let mut bounce = [0.0f32; 3];
                        let cp1 = hash_u32(seed_base.wrapping_add(17));
                        let cp2 = hash_u32(seed_base.wrapping_add(59));
                        let inv_s = 1.0 / samples as f32;
                        for s in 0..samples {
                            let u1 = (s as f32 * inv_s + cp1).fract();
                            let u2 = (s.reverse_bits() as f32 * 2.3283064e-10 + cp2).fract();
                            let ao_d = cosine_hemisphere(hn, u1, u2);
                            if let Some(hh) = bvh_ref.trace(orig, ao_d, ao_dist) {
                                let fall = (hh.dist / ao_dist).clamp(0.0, 1.0);
                                let occ_w = hh.opacity.clamp(0.0, 1.0);
                                open += 1.0 - (1.0 - fall * fall) * occ_w;
                                let bw = (1.0 - fall) * 0.24 * occ_w;
                                bounce[0] += (hh.color[0] + hh.emissive[0] * 0.8) * bw;
                                bounce[1] += (hh.color[1] + hh.emissive[1] * 0.8) * bw;
                                bounce[2] += (hh.color[2] + hh.emissive[2] * 0.8) * bw;
                            } else {
                                open += 1.0;
                            }
                        }
                        let ao = (open * inv_s).clamp(0.32, 1.0);
                        let br = bounce[0] * inv_s * 1.15;
                        let bgc = bounce[1] * inv_s * 1.10;
                        let bb = bounce[2] * inv_s * 1.05;

                        // 2) Soft area-light sun shadow
                        let mut lit = 0.0f32;
                        let sh_samples = (samples / 3).clamp(2, 8);
                        for s in 0..sh_samples {
                            let su1 = hash_u32(seed_base.wrapping_add(s * 53 + 101)) - 0.5;
                            let su2 = hash_u32(seed_base.wrapping_add(s * 71 + 211)) - 0.5;
                            let ld = (rig.key_dir + lt1 * (su1 * rig.key_softness) + lt2 * (su2 * rig.key_softness)).norm();
                            if !bvh_ref.occluded(orig, ld, shadow_max) {
                                lit += 1.0;
                            }
                        }
                        let shadow = 0.42 + 0.58 * (lit / sh_samples as f32);

                        // 3) Full Cook-Torrance PBR Direct (Key + Fill + Rim) + Environment IBL
                        let die_f0 = ((mat.ior - 1.0) / (mat.ior + 1.0)).powi(2).clamp(0.02, 0.25);
                        let f0 = [
                            die_f0 + (base_col[0] - die_f0) * hit.metallic,
                            die_f0 + (base_col[1] - die_f0) * hit.metallic,
                            die_f0 + (base_col[2] - die_f0) * hit.metallic,
                        ];
                        let (ht1, ht2) = if mat.anisotropy.abs() > 0.01 {
                            build_aniso_frame(hn, hit.tangent, hit.tangent_sign, hit.has_tangent, mat.anisotropy_rotation)
                        } else {
                            (Vec3::X, Vec3::Z)
                        };
                        let key_l = [rig.key_col[0] * shadow, rig.key_col[1] * shadow, rig.key_col[2] * shadow];
                        let use_thin_trans = mat.double_sided && !mat.solid_sss && mat.subsurface > 0.01 && hit.metallic < 0.99;
                        let mut d_key = eval_pbr_direct(hn, ht1, ht2, view_d, rig.key_dir, key_l, base_col, mat, hit.metallic, rough, f0, use_thin_trans);
                        // Thin-walled backlit foliage sun transmission (gated on geometric back-side so zero self-occlusion or wall light leak!)
                        if use_thin_trans && gn.dot(rig.key_dir) < -1e-4 {
                            let back_ndl = (-hn.dot(rig.key_dir)).max(0.0);
                            if back_ndl > 1e-4 {
                                let back_orig = hp - gn * ray_eps;
                                let mut lit_back = 0.0f32;
                                let b_samples = sh_samples.min(4);
                                for s in 0..b_samples {
                                    let su1 = hash_u32(seed_base.wrapping_add(s * 59 + 307)) - 0.5;
                                    let su2 = hash_u32(seed_base.wrapping_add(s * 79 + 409)) - 0.5;
                                    let ld = (rig.key_dir + lt1 * (su1 * rig.key_softness) + lt2 * (su2 * rig.key_softness)).norm();
                                    if !bvh_ref.occluded(back_orig, ld, shadow_max) {
                                        lit_back += 1.0;
                                    }
                                }
                                let b_shad = lit_back / b_samples as f32;
                                let kd_b = 1.0 - hit.metallic;
                                let tr = [
                                    (base_col[0] * 1.06 + base_col[1] * 0.10).clamp(0.0, 0.92),
                                    (base_col[1] * 1.10).clamp(0.0, 0.92),
                                    (base_col[2] * 0.58).clamp(0.0, 0.92),
                                ];
                                let gain = kd_b * kd_b * mat.subsurface * 0.58 * back_ndl * b_shad;
                                d_key[0] += tr[0] * rig.key_col[0] * gain;
                                d_key[1] += tr[1] * rig.key_col[1] * gain;
                                d_key[2] += tr[2] * rig.key_col[2] * gain;
                            }
                        }
                        let d_fill = eval_pbr_direct(hn, ht1, ht2, view_d, rig.fill_dir, rig.fill_col, base_col, mat, hit.metallic, rough, f0, false);
                        let d_rim = eval_pbr_direct(hn, ht1, ht2, view_d, rig.rim_dir, rig.rim_col, base_col, mat, hit.metallic, rough, f0, false);

                        let ndv = hn.dot(view_d).max(0.0);
                        let fres = fresnel_schlick(ndv, f0);
                        let kd = 1.0 - hit.metallic;
                        let env_diff = sample_env(hn, &rig);

                        // 4) Real 1-bounce BVH Specular Reflection for metallic / glossy / clearcoat surfaces!
                        let refl_dir = (dir - hn * (2.0 * dir.dot(hn))).norm_or(hn);
                        let spec_strength = (1.0 - rough * 0.85).clamp(0.05, 1.0);
                        let need_bvh_refl = hit.metallic > 0.30 || mat.clearcoat > 0.22 || rough < 0.30 || (mat.alpha_mode != 2 && hit.opacity < 0.98);
                        let refl_col = if need_bvh_refl {
                            let j_r = rough * rough * 0.22;
                            let rdir = if j_r > 0.004 {
                                let ju1 = hash_u32(seed_base.wrapping_add(313)) - 0.5;
                                let ju2 = hash_u32(seed_base.wrapping_add(419)) - 0.5;
                                let (rt1, rt2) = crate::math::basis_from_tangent(refl_dir);
                                (refl_dir + rt1 * (ju1 * j_r) + rt2 * (ju2 * j_r)).norm_or(refl_dir)
                            } else {
                                refl_dir
                            };
                            if let Some(rh) = bvh_ref.trace(orig, rdir, max_t * 0.5) {
                                // Skip micro-distance back-face crease self-hits on folded flat-shaded meshes
                                if !rh.front_face && rh.dist < ray_eps * 8.0 {
                                    sample_env(rdir, &rig)
                                } else {
                                    let rmat = &bvh_ref.mats[rh.mat_idx as usize];
                                    let r_px = (2.0 * (hit_d + rh.dist) * half_h) / fh as f32;
                                    shade_secondary_hit(bvh_ref, rdir, &rh, rmat, &rig, shadow_max, r_px, ray_eps)
                                }
                            } else {
                                sample_env(rdir, &rig)
                            }
                        } else {
                            sample_env(refl_dir, &rig)
                        };

                        let cc_fres = if mat.clearcoat > 0.01 {
                            (0.04 + 0.96 * (1.0 - ndv).powi(5)) * mat.clearcoat * (1.0 - mat.clearcoat_roughness * 0.7)
                        } else {
                            0.0
                        };

                        let mut col = [0.0f32; 3];
                        for c in 0..3 {
                            let amb = base_col[c] * kd * env_diff[c] * 0.54 * rig.ambient_boost * ao;
                            let gi = base_col[c] * kd * [br, bgc, bb][c];
                            let spec_env = refl_col[c] * fres[c] * spec_strength * (0.45 + 0.55 * ao);
                            let cc_env = refl_col[c] * cc_fres * 0.90;
                            col[c] = amb + gi + d_key[c] + d_fill[c] * ao + d_rim[c] * ao + spec_env + cc_env + hit.emissive[c];
                        }

                        // 5) Transparency:
                        //    A) Straight glTF alphaMode="BLEND" (decals, foliage cards, soft fades) -> unrefracted straight-through alpha compositing!
                        //    B) Refractive dielectric glass / water / gems / KHR_materials_transmission -> multi-interface Snell refraction + pure Fresnel specular!
                        let mut sample_alpha = 1.0f32;
                        if mat.alpha_mode == 2 && hit.opacity < 0.99 {
                            let pass_eps = (diag * 0.0012).clamp(2e-6, 0.003);
                            let mut cur_orig = hp + dir * pass_eps;
                            let mut acc_col = [col[0] * hit.opacity, col[1] * hit.opacity, col[2] * hit.opacity];
                            let mut rem_trans = 1.0 - hit.opacity;
                            let mut hit_bg = true;
                            let mut total_d = hit_d;
                            for _step in 0..16 {
                                if rem_trans < 0.01 {
                                    hit_bg = false;
                                    break;
                                }
                                if let Some(th) = bvh_ref.trace(cur_orig, dir, max_t * 0.6) {
                                    total_d += th.dist;
                                    let tmat = &bvh_ref.mats[th.mat_idx as usize];
                                    let r_px = (2.0 * total_d * half_h) / fh as f32;
                                    let layer = shade_secondary_hit(bvh_ref, dir, &th, tmat, &rig, shadow_max, r_px, ray_eps);
                                    if tmat.alpha_mode == 2 && th.opacity < 0.99 {
                                        let a = th.opacity.clamp(0.0, 1.0);
                                        for c in 0..3 { acc_col[c] += layer[c] * a * rem_trans; }
                                        rem_trans *= 1.0 - a;
                                        cur_orig = th.hp + dir * pass_eps;
                                        continue;
                                    }
                                    for c in 0..3 { acc_col[c] += layer[c] * rem_trans; }
                                    rem_trans = 0.0;
                                    hit_bg = false;
                                    break;
                                } else {
                                    break;
                                }
                            }
                            if hit_bg && rem_trans > 0.005 {
                                if transparent_bg {
                                    let cov = (1.0 - rem_trans).clamp(0.0, 1.0);
                                    if cov > 1e-4 {
                                        let inv_cov = 1.0 / cov;
                                        for c in 0..3 { acc_col[c] *= inv_cov; }
                                    } else {
                                        acc_col = [0.0, 0.0, 0.0];
                                    }
                                    sample_alpha = cov;
                                } else {
                                    for c in 0..3 { acc_col[c] += [bg_r, bg_g, bg_b][c] * rem_trans; }
                                }
                            }
                            col = acc_col;
                        } else if hit.opacity < 0.98 {
                            let hn_refr = sn.lerp(hn, 0.25).norm_or(sn);
                            let cos_i = (-dir.dot(hn_refr)).clamp(0.0, 1.0);
                            let refr_eps = (diag * 0.0018).clamp(3e-6, 0.004);
                            let mut cur_ior = 1.0f32;
                            let mut refr_dir = if !front_face && mat.double_sided {
                                dir
                            } else {
                                let eta = if front_face { 1.0 / mat.ior } else { mat.ior };
                                let k_ref = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
                                if k_ref >= 0.0 {
                                    if front_face { cur_ior = mat.ior; }
                                    (dir * eta + hn_refr * (eta * cos_i - k_ref.sqrt())).norm_or(dir)
                                } else {
                                    dir
                                }
                            };
                            let frost_j = rough * rough * 0.28;
                            if frost_j > 0.0004 {
                                let fu1 = hash_u32(seed_base.wrapping_add(521)) - 0.5;
                                let fu2 = hash_u32(seed_base.wrapping_add(631)) - 0.5;
                                let (ft1, ft2) = crate::math::basis_from_tangent(refr_dir);
                                refr_dir = (refr_dir + ft1 * (fu1 * frost_j) + ft2 * (fu2 * frost_j)).norm_or(refr_dir);
                            }
                            let mut refr_orig = hp + refr_dir * refr_eps;
                            let mut behind = [bg_r, bg_g, bg_b];
                            let mut blend_acc = [0.0f32; 3];
                            let mut blend_rem = 1.0f32;
                            let mut hit_opaque = false;
                            let mut total_refr_d = hit_d;
                            for _step in 0..16 {
                                if let Some(th) = bvh_ref.trace(refr_orig, refr_dir, max_t * 0.6) {
                                    total_refr_d += th.dist;
                                    let tmat = &bvh_ref.mats[th.mat_idx as usize];
                                    if tmat.alpha_mode == 2 && th.opacity < 0.99 {
                                        // Straight-alpha BLEND card behind glass: composite without bending ray!
                                        let r_px = (2.0 * total_refr_d * half_h) / fh as f32;
                                        let layer = shade_secondary_hit(bvh_ref, refr_dir, &th, tmat, &rig, shadow_max, r_px, ray_eps);
                                        let a = th.opacity.clamp(0.0, 1.0);
                                        for c in 0..3 { blend_acc[c] += layer[c] * a * blend_rem; }
                                        blend_rem *= 1.0 - a;
                                        if blend_rem < 0.01 {
                                            behind = blend_acc;
                                            hit_opaque = true;
                                            break;
                                        }
                                        refr_orig = th.hp + refr_dir * refr_eps;
                                        continue;
                                    }
                                    if th.opacity < 0.95 {
                                        let next_ior = if th.front_face { tmat.ior } else { 1.0 };
                                        let eta2 = cur_ior / next_ior.max(1e-3);
                                        let ci2 = (-refr_dir.dot(th.sn)).clamp(0.0, 1.0);
                                        let k2 = 1.0 - eta2 * eta2 * (1.0 - ci2 * ci2);
                                        if k2 >= 0.0 {
                                            refr_dir = (refr_dir * eta2 + th.sn * (eta2 * ci2 - k2.sqrt())).norm_or(refr_dir);
                                            cur_ior = next_ior;
                                            refr_orig = th.hp + refr_dir * refr_eps;
                                        } else {
                                            refr_dir = (refr_dir - th.sn * (2.0 * refr_dir.dot(th.sn))).norm_or(refr_dir);
                                            refr_orig = th.hp + refr_dir * refr_eps;
                                        }
                                        continue;
                                    }
                                    let r_px = (2.0 * total_refr_d * half_h) / fh as f32;
                                    let b_col = shade_secondary_hit(bvh_ref, refr_dir, &th, tmat, &rig, shadow_max, r_px, ray_eps);
                                    for c in 0..3 { behind[c] = blend_acc[c] + b_col[c] * blend_rem; }
                                    hit_opaque = true;
                                } else {
                                    let env_dir = if _step == 0 && mat.double_sided && cur_ior > 1.01 { dir } else { refr_dir };
                                    let e_col = sample_env(env_dir, &rig);
                                    for c in 0..3 { behind[c] = blend_acc[c] + e_col[c] * blend_rem; }
                                    hit_opaque = true;
                                }
                                break;
                            }
                            if !hit_opaque {
                                let env_in = sample_env(refr_dir, &rig);
                                for c in 0..3 { behind[c] = blend_acc[c] + env_in[c] * 0.85 * blend_rem; }
                            }
                            // Pure specular GGX glint on glass surface (never leaks diffuse washout onto clear glass!)
                            let ga = (rough * rough).max(0.003);
                            let ga2 = ga * ga;
                            let ndv_c = ndv.max(1e-4);
                            let key_ndl = hn.dot(rig.key_dir).max(0.0);
                            let key_spec = if key_ndl > 1e-4 {
                                let kh = (rig.key_dir + view_d).norm_or(hn);
                                let d = ggx_d(hn.dot(kh).max(0.0), ga2);
                                let g = smith_g(ndv_c, key_ndl, rough);
                                let f = die_f0 + (1.0 - die_f0) * (1.0 - view_d.dot(kh).max(0.0)).powi(5);
                                (d * g / (4.0 * ndv_c * key_ndl).max(0.02)).min(8.0) * f * key_ndl * shadow * 0.55
                            } else { 0.0 };
                            let rim_ndl = hn.dot(rig.rim_dir).max(0.0);
                            let rim_spec = if rim_ndl > 1e-4 {
                                let rh = (rig.rim_dir + view_d).norm_or(hn);
                                let d = ggx_d(hn.dot(rh).max(0.0), ga2);
                                let g = smith_g(ndv_c, rim_ndl, rough);
                                let f = die_f0 + (1.0 - die_f0) * (1.0 - view_d.dot(rh).max(0.0)).powi(5);
                                (d * g / (4.0 * ndv_c * rim_ndl).max(0.02)).min(6.0) * f * rim_ndl * 0.40
                            } else { 0.0 };
                            let fres_g = (die_f0 + (1.0 - die_f0) * (1.0 - cos_i).powi(5)).clamp(0.03, 0.94);
                            let body_opa = (hit.opacity * (0.16 + 0.68 * rough)).clamp(0.0, 0.88);
                            let trans_w = (1.0 - fres_g) * (1.0 - body_opa);
                            let tint_str = (0.12 + 0.56 * hit.opacity).clamp(0.12, 0.78);
                            let spec_add_k = (1.0 - rough * 0.72).clamp(0.12, 1.0);
                            for c in 0..3 {
                                let tint = 1.0 - (1.0 - base_col[c]) * tint_str;
                                let transmitted = behind[c] * tint;
                                let spec_surf = refl_col[c] * fres_g * spec_add_k + rig.key_col[c] * key_spec + rig.rim_col[c] * rim_spec;
                                col[c] = transmitted * trans_w + col[c] * body_opa + spec_surf * (1.0 - body_opa);
                            }
                        }

                        // Optional constant ~1px screen-space occluded wireframe overlay (grazing-angle compensated!)
                        if show_wire {
                            let ndv_g = gn.dot(view_d).abs().max(0.22);
                            let px_world = (2.0 * hit_d * half_h) / (fh as f32 * ndv_g);
                            if edge_world_dist < px_world * 0.90 {
                                col[0] *= 0.22;
                                col[1] *= 0.24;
                                col[2] *= 0.28;
                            }
                        }

                        // Clean ACES filmic tone mapping (match studio curve on semi-transparent BLEND cards so low-alpha borders stay seamless!)
                        let em_max = hit.emissive[0].max(hit.emissive[1]).max(hit.emissive[2]);
                        let use_studio_curve = is_studio && ((mat.alpha_mode == 2 && hit.opacity < 0.65) || (hit.metallic < 0.3 && em_max < 0.1 && mat.clearcoat < 0.4));
                        let out_rgb = if use_studio_curve {
                            [
                                (col[0] / (0.84 + col[0] * 0.24)).clamp(0.0, 1.0) * 255.0,
                                (col[1] / (0.84 + col[1] * 0.24)).clamp(0.0, 1.0) * 255.0,
                                (col[2] / (0.84 + col[2] * 0.24)).clamp(0.0, 1.0) * 255.0,
                            ]
                        } else {
                            [
                                aces_tonemap(col[0] * 1.05) * 255.0,
                                aces_tonemap(col[1] * 1.05) * 255.0,
                                aces_tonemap(col[2] * 1.05) * 255.0,
                            ]
                        };
                        (out_rgb, sample_alpha)
                    } else {
                        if transparent_bg {
                            return ([0.0, 0.0, 0.0], 0.0);
                        }
                        // Soft ground shadow catcher plane under grounded models
                        let mut r = bg_r;
                        let mut g = bg_g;
                        let mut b = bg_b;
                        if rig.studio_floor_catcher && !isolated_part && floor_y <= 0.05 && dir.y < -0.01 {
                            let t_fl = (floor_y - eye.y) / dir.y;
                            if t_fl > 0.0 && t_fl < diag * 6.0 {
                                let fp = eye + dir * t_fl;
                                let dist_c = ((fp.x - target.x).powi(2) + (fp.z - target.z).powi(2)).sqrt();
                                if dist_c < diag * 0.85 {
                                    let fl_eps = (diag * 0.0005).clamp(1e-6, 0.002);
                                    let mut occ = 0.0f32;
                                    let fl_samples = if ssaa { 3u32 } else { 6u32 };
                                    for s in 0..fl_samples {
                                        let u1 = hash_u32(seed_base.wrapping_add(s * 19 + 41));
                                        let u2 = hash_u32(seed_base.wrapping_add(s * 29 + 83));
                                        let sd = cosine_hemisphere(Vec3::Y, u1 * 0.7, u2);
                                        if bvh_ref.occluded(fp + Vec3::Y * fl_eps, sd, ao_dist * 1.4) {
                                            occ += 1.0;
                                        }
                                    }
                                    let fade = (1.0 - (dist_c / (diag * 0.85)).powi(2)).max(0.0);
                                    let sh_dark = (occ / fl_samples as f32) * 0.24 * fade;
                                    r *= 1.0 - sh_dark;
                                    g *= 1.0 - sh_dark * 0.96;
                                    b *= 1.0 - sh_dark * 0.88;
                                }
                            }
                        }
                        ([r.clamp(0.0, 1.0) * 255.0, g.clamp(0.0, 1.0) * 255.0, b.clamp(0.0, 1.0) * 255.0], 0.0)
                    }
                };

                for y in y0..y1 {
                    let fy = cy0 + y;
                    let bt = fy as f32 / (fh.max(2) - 1) as f32;
                    let bg_r = rig.bg_top[0] + (rig.bg_bot[0] - rig.bg_top[0]) * bt;
                    let bg_g = rig.bg_top[1] + (rig.bg_bot[1] - rig.bg_top[1]) * bt;
                    let bg_b = rig.bg_top[2] + (rig.bg_bot[2] - rig.bg_top[2]) * bt;

                    for x in 0..w as usize {
                        let fx = cx0 + x;
                        let out_p = ((y - y0) * w as usize + x) * 4;
                        let seed_base = (fy as u32).wrapping_mul(73856093) ^ (fx as u32).wrapping_mul(19349663);
                        let (rgb, alpha_u8) = if ssaa {
                            let sub_ao = (base_samples / 2).max(2);
                            let mut acc = [0.0f32; 3];
                            let mut hit_acc = [0.0f32; 3];
                            let mut alpha_sum = 0.0f32;
                            for (si, &(ox, oy)) in RGSS_OFFSETS.iter().enumerate() {
                                let nx = ((fx as f32 + ox) / fw as f32) * 2.0 - 1.0;
                                let ny = 1.0 - ((fy as f32 + oy) / fh as f32) * 2.0;
                                let dir = (forward + right * (nx * half_w) + up * (ny * half_h)).norm();
                                let (srgb, sa) = shade_sample(dir, seed_base.wrapping_add((si as u32).wrapping_mul(2654435761)), bg_r, bg_g, bg_b, sub_ao);
                                acc[0] += srgb[0];
                                acc[1] += srgb[1];
                                acc[2] += srgb[2];
                                if sa > 1e-4 {
                                    hit_acc[0] += srgb[0] * sa;
                                    hit_acc[1] += srgb[1] * sa;
                                    hit_acc[2] += srgb[2] * sa;
                                    alpha_sum += sa;
                                }
                            }
                            if transparent_bg {
                                if alpha_sum <= 1e-4 {
                                    ([0.0, 0.0, 0.0], 0u8)
                                } else {
                                    let inv = 1.0 / alpha_sum;
                                    ([hit_acc[0] * inv, hit_acc[1] * inv, hit_acc[2] * inv], ((alpha_sum * 0.25).clamp(0.0, 1.0) * 255.0).round() as u8)
                                }
                            } else {
                                ([acc[0] * 0.25, acc[1] * 0.25, acc[2] * 0.25], 255u8)
                            }
                        } else {
                            let nx = ((fx as f32 + 0.5) / fw as f32) * 2.0 - 1.0;
                            let ny = 1.0 - ((fy as f32 + 0.5) / fh as f32) * 2.0;
                            let dir = (forward + right * (nx * half_w) + up * (ny * half_h)).norm();
                            let (srgb, sa) = shade_sample(dir, seed_base, bg_r, bg_g, bg_b, base_samples);
                            if transparent_bg {
                                if sa > 1e-4 { (srgb, (sa.clamp(0.0, 1.0) * 255.0).round() as u8) } else { ([0.0, 0.0, 0.0], 0u8) }
                            } else {
                                (srgb, 255u8)
                            }
                        };
                        chunk[out_p] = rgb[0].clamp(0.0, 255.0) as u8;
                        chunk[out_p + 1] = rgb[1].clamp(0.0, 255.0) as u8;
                        chunk[out_p + 2] = rgb[2].clamp(0.0, 255.0) as u8;
                        chunk[out_p + 3] = alpha_u8;
                    }
                }
            });
        }
    });
    rgba
}
