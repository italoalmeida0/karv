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

#[derive(Clone, Debug)]
struct RtMat {
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
    emissive_strength: f32,
    opacity: f32,
    ior: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    subsurface: f32,
    sheen: f32,
    bump_type: String,
    bump_scale: f32,
    bump_strength: f32,
    roughness_var: f32,
    double_sided: bool,
    albedo_tex: Option<u16>,
    mr_tex: Option<u16>,
    normal_tex: Option<u16>,
    emissive_tex: Option<u16>,
    /// 0 = OPAQUE, 1 = MASK, 2 = BLEND
    alpha_mode: u8,
    alpha_cutoff: f32,
}

impl RtMat {
    fn from_mat(m: &Material, tex_lookup: &mut dyn FnMut(&str) -> Option<u16>) -> Self {
        let alpha_mode = match m.alpha_mode.as_str() {
            "MASK" => 1,
            "BLEND" => 2,
            _ => 0,
        };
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
            sheen: m.sheen.clamp(0.0, 1.0),
            bump_type: m.bump_type.clone(),
            bump_scale: m.bump_scale.max(0.1),
            bump_strength: m.bump_strength.clamp(0.0, 1.5),
            roughness_var: m.roughness_var.clamp(0.0, 0.5),
            double_sided: m.double_sided,
            albedo_tex: m.albedo_tex.as_deref().and_then(|k| tex_lookup(k)),
            mr_tex: m.mr_tex.as_deref().and_then(|k| tex_lookup(k)),
            normal_tex: m.normal_tex.as_deref().and_then(|k| tex_lookup(k)),
            emissive_tex: m.emissive_tex.as_deref().and_then(|k| tex_lookup(k)),
            alpha_mode,
            alpha_cutoff: m.alpha_cutoff.clamp(0.0, 1.0),
        }
    }
}

#[derive(Clone, Copy)]
struct RtTri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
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
    mat_idx: u16,
    center: Vec3,
    bbox: Aabb,
}

#[derive(Clone, Copy)]
pub struct RtHit {
    pub dist: f32,
    pub hp: Vec3,
    pub gn: Vec3,
    pub sn: Vec3,
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub opacity: f32,
    pub mat_idx: u16,
    pub front_face: bool,
    pub edge_world_dist: f32,
}

struct BvhNode {
    bbox: Aabb,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

pub struct SceneBvh {
    tris: Vec<RtTri>,
    nodes: Vec<BvhNode>,
    mats: Vec<RtMat>,
    textures: Vec<EmbeddedTexture>,
}

impl SceneBvh {
    pub fn build(scene: &SceneData, only_part: Option<&str>, filter_parts: Option<&[String]>) -> Self {
        let mut tris = Vec::new();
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

            let has_fc = m.face_colors.len() == m.indices.len();
            let has_vn = m.normals.len() == m.positions.len();
            let has_uv = m.uvs.len() == m.positions.len();
            let smooth = !m.flat_shading && has_vn;
            for (ti, &[ia, ib, ic]) in m.indices.iter().enumerate() {
                let a = m.positions[ia as usize];
                let b = m.positions[ib as usize];
                let c = m.positions[ic as usize];
                let e1 = b - a;
                let e2 = c - a;
                let cr = e1.cross(e2);
                if cr.len_sq() < 1e-24 { continue; }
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
                    let ua = m.uvs[ia as usize];
                    let ub = m.uvs[ib as usize];
                    let uc = m.uvs[ic as usize];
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
                tris.push(RtTri {
                    a, e1, e2, normal, na, nb, nc, smooth, ca, cb, cc,
                    uva, uvb, uvc, tangent, tangent_sign, has_uv, has_tangent,
                    mat_idx,
                    center: (a + b + c) * (1.0 / 3.0),
                    bbox: bb,
                });
            }
        }
        if mats.is_empty() {
            let mut none_lookup = |_: &str| None;
            mats.push(RtMat::from_mat(&Material::default(), &mut none_lookup));
        }
        let mut nodes = Vec::with_capacity(tris.len().max(1) * 2);
        if !tris.is_empty() {
            let n = tris.len();
            Self::build_node(&mut tris, &mut nodes, 0, n);
        }
        Self { tris, nodes, mats, textures }
    }

    fn build_node(tris: &mut [RtTri], nodes: &mut Vec<BvhNode>, start: usize, count: usize) -> usize {
        let mut bbox = Aabb::empty();
        for t in &tris[start..start + count] {
            bbox = bbox.union(&t.bbox);
        }
        let node_idx = nodes.len();
        nodes.push(BvhNode { bbox, left: 0, right: 0, start, count });
        if count <= 6 {
            return node_idx;
        }
        let sz = bbox.size();
        let axis = if sz.x >= sz.y && sz.x >= sz.z { 0 } else if sz.y >= sz.z { 1 } else { 2 };
        let mid = count / 2;
        tris[start..start + count].select_nth_unstable_by(mid, |a, b| {
            let av = if axis == 0 { a.center.x } else if axis == 1 { a.center.y } else { a.center.z };
            let bv = if axis == 0 { b.center.x } else if axis == 1 { b.center.y } else { b.center.z };
            av.partial_cmp(&bv).unwrap_or(std::cmp::Ordering::Equal)
        });
        let left = Self::build_node(tris, nodes, start, mid);
        let right = Self::build_node(tris, nodes, start + mid, count - mid);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        nodes[node_idx].count = 0;
        node_idx
    }

    #[inline]
    fn ray_aabb(bb: &Aabb, orig: Vec3, inv_dir: Vec3, t_max: f32) -> bool {
        let tx1 = (bb.min.x - orig.x) * inv_dir.x;
        let tx2 = (bb.max.x - orig.x) * inv_dir.x;
        let mut tmin = tx1.min(tx2);
        let mut tmax = tx1.max(tx2);
        let ty1 = (bb.min.y - orig.y) * inv_dir.y;
        let ty2 = (bb.max.y - orig.y) * inv_dir.y;
        tmin = tmin.max(ty1.min(ty2));
        tmax = tmax.min(ty1.max(ty2));
        let tz1 = (bb.min.z - orig.z) * inv_dir.z;
        let tz2 = (bb.max.z - orig.z) * inv_dir.z;
        tmin = tmin.max(tz1.min(tz2));
        tmax = tmax.min(tz1.max(tz2));
        tmax >= tmin.max(0.0) && tmin <= t_max
    }

    #[inline]
    fn ray_tri(t: &RtTri, orig: Vec3, dir: Vec3, t_max: f32) -> Option<(f32, f32, f32)> {
        let h = dir.cross(t.e2);
        let a = t.e1.dot(h);
        if a.abs() < 1e-18 { return None; }
        let f = 1.0 / a;
        let s = orig - t.a;
        let u = f * s.dot(h);
        if u < 0.0 || u > 1.0 { return None; }
        let q = s.cross(t.e1);
        let v = f * dir.dot(q);
        if v < 0.0 || u + v > 1.0 { return None; }
        let dist = f * t.e2.dot(q);
        if dist > 1e-7 && dist < t_max { Some((dist, u, v)) } else { None }
    }

    /// Any-hit occlusion query (skips highly transparent glass so shadows pass cleanly through windows!).
    pub fn occluded(&self, orig: Vec3, dir: Vec3, t_max: f32) -> bool {
        if self.nodes.is_empty() { return false; }
        let inv = Vec3::new(
            if dir.x.abs() > 1e-8 { 1.0 / dir.x } else if dir.x < 0.0 { -1e9 } else { 1e9 },
            if dir.y.abs() > 1e-8 { 1.0 / dir.y } else if dir.y < 0.0 { -1e9 } else { 1e9 },
            if dir.z.abs() > 1e-8 { 1.0 / dir.z } else if dir.z < 0.0 { -1e9 } else { 1e9 },
        );
        let mut stack: Vec<usize> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let n = &self.nodes[ni];
            if !Self::ray_aabb(&n.bbox, orig, inv, t_max) { continue; }
            if n.count > 0 {
                for t in &self.tris[n.start..n.start + n.count] {
                    let mat = &self.mats[t.mat_idx as usize];
                    if mat.opacity < 0.35 && mat.alpha_mode == 0 {
                        continue;
                    }
                    if let Some((_, u, v)) = Self::ray_tri(t, orig, dir, t_max) {
                        if (mat.alpha_mode == 1 || mat.alpha_mode == 2) && t.has_uv {
                            if let Some(ti) = mat.albedo_tex {
                                let w = (1.0 - u - v).max(0.0);
                                let uv0 = t.uva[0] * w + t.uvb[0] * u + t.uvc[0] * v;
                                let uv1 = t.uva[1] * w + t.uvb[1] * u + t.uvc[1] * v;
                                let a = self.textures[ti as usize].sample_bilinear(uv0, uv1)[3];
                                if mat.alpha_mode == 1 && a < mat.alpha_cutoff {
                                    continue;
                                }
                                if mat.alpha_mode == 2 && (mat.opacity * a) < 0.35 {
                                    continue;
                                }
                            }
                        } else if mat.alpha_mode == 2 && mat.opacity < 0.35 {
                            continue;
                        }
                        return true;
                    }
                }
            } else {
                stack.push(n.left);
                stack.push(n.right);
            }
        }
        false
    }

    /// Closest-hit ray query returning full PBR-sampled `RtHit` (including albedo/MR/normal/emissive textures & alpha cutout).
    pub fn trace(&self, orig: Vec3, dir: Vec3, t_max: f32) -> Option<RtHit> {
        if self.nodes.is_empty() { return None; }
        let inv = Vec3::new(
            if dir.x.abs() > 1e-8 { 1.0 / dir.x } else if dir.x < 0.0 { -1e9 } else { 1e9 },
            if dir.y.abs() > 1e-8 { 1.0 / dir.y } else if dir.y < 0.0 { -1e9 } else { 1e9 },
            if dir.z.abs() > 1e-8 { 1.0 / dir.z } else if dir.z < 0.0 { -1e9 } else { 1e9 },
        );
        let mut best_t = t_max;
        let mut hit: Option<RtHit> = None;
        let mut stack: Vec<usize> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let n = &self.nodes[ni];
            if !Self::ray_aabb(&n.bbox, orig, inv, best_t) { continue; }
            if n.count > 0 {
                for t in &self.tris[n.start..n.start + n.count] {
                    if let Some((d, u, v)) = Self::ray_tri(t, orig, dir, best_t) {
                        let mat = &self.mats[t.mat_idx as usize];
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
                            if let Some(ti) = mat.albedo_tex {
                                let s = self.textures[ti as usize].sample_bilinear(uv[0], uv[1]);
                                if mat.alpha_mode == 1 && s[3] < mat.alpha_cutoff {
                                    continue;
                                }
                                color[0] *= s[0];
                                color[1] *= s[1];
                                color[2] *= s[2];
                                if mat.alpha_mode == 2 {
                                    let eff = (opacity * s[3]).clamp(0.0, 1.0);
                                    if eff < 0.01 {
                                        continue;
                                    }
                                    opacity = eff;
                                }
                            }
                        }
                        best_t = d;
                        let mut metallic = mat.metallic;
                        let mut roughness = mat.roughness;
                        let mut emissive = if mat.emissive_tex.is_some() {
                            // Never flood unmapped white emissive if UVs were stripped while emissive_tex remained set
                            [0.0, 0.0, 0.0]
                        } else {
                            [
                                mat.emissive[0] * mat.emissive_strength,
                                mat.emissive[1] * mat.emissive_strength,
                                mat.emissive[2] * mat.emissive_strength,
                            ]
                        };
                        if t.has_uv {
                            if let Some(ti) = mat.mr_tex {
                                let s = self.textures[ti as usize].sample_bilinear(uv[0], uv[1]);
                                roughness = (roughness * s[1]).clamp(0.03, 1.0);
                                metallic = (metallic * s[2]).clamp(0.0, 1.0);
                            }
                            if let Some(ti) = mat.emissive_tex {
                                let s = self.textures[ti as usize].sample_bilinear(uv[0], uv[1]);
                                emissive = [
                                    mat.emissive[0] * s[0] * mat.emissive_strength,
                                    mat.emissive[1] * s[1] * mat.emissive_strength,
                                    mat.emissive[2] * s[2] * mat.emissive_strength,
                                ];
                            }
                        }
                        // Exact perpendicular world-space distance from hit point to nearest triangle edge
                        let a2 = t.e1.cross(t.e2).len();
                        let d_ab = v * a2 / t.e1.len().max(1e-6);
                        let d_ca = u * a2 / t.e2.len().max(1e-6);
                        let d_bc = w * a2 / (t.e2 - t.e1).len().max(1e-6);
                        let edge_world_dist = d_ab.min(d_ca).min(d_bc);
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
                            if let Some(ti) = mat.normal_tex {
                                let s = self.textures[ti as usize].sample_bilinear(uv[0], uv[1]);
                                let nx = s[0] * 2.0 - 1.0;
                                let ny = s[1] * 2.0 - 1.0;
                                let nz = (s[2] * 2.0 - 1.0).max(0.05);
                                let t_orth = (t.tangent - sn * sn.dot(t.tangent)).norm_or(Vec3::X);
                                let sign = if flipped { -t.tangent_sign } else { t.tangent_sign };
                                let b_orth = sn.cross(t_orth) * sign;
                                // glTF 2.0 OpenGL normal map: +Y (green) points toward -V (-b_orth)
                                let mapped = (t_orth * nx - b_orth * ny + sn * nz).norm_or(sn);
                                if mapped.dot(gn) >= 0.05 {
                                    sn = mapped;
                                }
                            }
                        }
                        hit = Some(RtHit {
                            dist: d,
                            hp: orig + dir * d,
                            gn,
                            sn,
                            color,
                            metallic,
                            roughness,
                            emissive,
                            opacity,
                            mat_idx: t.mat_idx,
                            front_face: !flipped,
                            edge_world_dist,
                        });
                    }
                }
            } else {
                stack.push(n.left);
                stack.push(n.right);
            }
        }
        hit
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
fn eval_pbr_direct(
    n: Vec3,
    v: Vec3,
    l: Vec3,
    lcol: [f32; 3],
    albedo: [f32; 3],
    mat: &RtMat,
    metallic: f32,
    rough: f32,
    f0: [f32; 3],
) -> [f32; 3] {
    let ndl_raw = n.dot(l);
    let ndl = ndl_raw.max(0.0);
    let ndv = n.dot(v).max(1e-4);

    // Diffuse with optional subsurface wrap lighting for skin/foliage/fur
    let diff_term = if mat.subsurface > 0.01 {
        let wrap = ((ndl_raw + mat.subsurface * 0.65) / (1.0 + mat.subsurface * 0.65)).max(0.0);
        let back = (-ndl_raw).max(0.0) * mat.subsurface * 0.25;
        wrap + back
    } else {
        ndl
    };
    let kd = 1.0 - metallic;
    let mut out = [
        albedo[0] * kd * diff_term * lcol[0] * 0.62,
        albedo[1] * kd * diff_term * lcol[1] * 0.62,
        albedo[2] * kd * diff_term * lcol[2] * 0.62,
    ];

    if ndl > 1e-4 {
        let h = (l + v).norm_or(n);
        let ndh = n.dot(h).max(0.0);
        let vdh = v.dot(h).max(0.0);
        let a = (rough * rough).max(0.002);
        let a2 = a * a;
        let d = ggx_d(ndh, a2);
        let g = smith_g(ndv, ndl, rough);
        let f = fresnel_schlick(vdh, f0);
        let denom = (4.0 * ndv * ndl).max(0.02);
        let spec_s = (d * g / denom).min(8.0) * ndl;
        for c in 0..3 {
            out[c] += f[c] * spec_s * lcol[c] * 0.55;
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
    let direct = eval_pbr_direct(n, v, rig.key_dir, key_c, albedo, mat, hit.metallic, rough, f0);
    let d_fill = eval_pbr_direct(n, v, rig.fill_dir, rig.fill_col, albedo, mat, hit.metallic, rough, f0);
    let d_rim = eval_pbr_direct(n, v, rig.rim_dir, rig.rim_col, albedo, mat, hit.metallic, rough, f0);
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
fn aces_tonemap(x: f32) -> f32 {
    let v = x.max(0.0);
    ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Multi-threaded AAA PBR Studio / Cinematic Raytracer (single view).
pub fn render_studio_raytraced(
    scene: &SceneData,
    bounds: Aabb,
    eye: Vec3,
    target: Vec3,
    fov_y_deg: f32,
    w: u32,
    h: u32,
    ao_rays: u32,
    lighting_preset: &str,
    only_part: Option<&str>,
    filter_parts: Option<&[String]>,
    show_wire: bool,
    ssaa: bool,
) -> Vec<u8> {
    let bvh = SceneBvh::build(scene, only_part, filter_parts);
    render_studio_with_bvh(&bvh, bounds, eye, target, fov_y_deg, w, h, ao_rays, lighting_preset, only_part.is_some(), show_wire, ssaa)
}

/// Render a PBR Studio frame reusing an already-built `SceneBvh` (used by 6-panel PBR `sheet=true`!).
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
    let rig = make_lighting(lighting_preset);
    let forward = (target - eye).norm_or(Vec3::new(0.0, 0.0, -1.0));
    let right = forward.cross(Vec3::Y).norm_or(Vec3::X);
    let up = right.cross(forward).norm_or(Vec3::Y);
    let aspect = w as f32 / h.max(1) as f32;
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
                let shade_sample = |dir: Vec3, seed_base: u32, bg_r: f32, bg_g: f32, bg_b: f32, samples: u32| -> [f32; 3] {
                    if let Some(hit) = bvh_ref.trace(eye, dir, max_t) {
                        let mat = &bvh_ref.mats[hit.mat_idx as usize];
                        let (hit_d, hp, gn, sn, base_col, front_face, edge_world_dist) =
                            (hit.dist, hit.hp, hit.gn, hit.sn, hit.color, hit.front_face, hit.edge_world_dist);
                        let view_d = -dir;
                        let ndv_fp = gn.dot(view_d).abs().max(0.18);
                        let px_world = (2.0 * hit_d * half_h) / (h.max(1) as f32 * ndv_fp);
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
                        let key_l = [rig.key_col[0] * shadow, rig.key_col[1] * shadow, rig.key_col[2] * shadow];
                        let d_key = eval_pbr_direct(hn, view_d, rig.key_dir, key_l, base_col, mat, hit.metallic, rough, f0);
                        let d_fill = eval_pbr_direct(hn, view_d, rig.fill_dir, rig.fill_col, base_col, mat, hit.metallic, rough, f0);
                        let d_rim = eval_pbr_direct(hn, view_d, rig.rim_dir, rig.rim_col, base_col, mat, hit.metallic, rough, f0);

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
                                    let r_px = (2.0 * (hit_d + rh.dist) * half_h) / h.max(1) as f32;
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
                        if mat.alpha_mode == 2 && hit.opacity < 0.99 {
                            let pass_eps = (diag * 0.0012).clamp(2e-6, 0.003);
                            let mut cur_orig = hp + dir * pass_eps;
                            let mut acc_col = [col[0] * hit.opacity, col[1] * hit.opacity, col[2] * hit.opacity];
                            let mut rem_trans = 1.0 - hit.opacity;
                            let mut hit_bg = true;
                            let mut total_d = hit_d;
                            for _step in 0..4 {
                                if rem_trans < 0.01 {
                                    hit_bg = false;
                                    break;
                                }
                                if let Some(th) = bvh_ref.trace(cur_orig, dir, max_t * 0.6) {
                                    total_d += th.dist;
                                    let tmat = &bvh_ref.mats[th.mat_idx as usize];
                                    let r_px = (2.0 * total_d * half_h) / h.max(1) as f32;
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
                                for c in 0..3 { acc_col[c] += [bg_r, bg_g, bg_b][c] * rem_trans; }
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
                            let mut hit_opaque = false;
                            let mut total_refr_d = hit_d;
                            for _step in 0..4 {
                                if let Some(th) = bvh_ref.trace(refr_orig, refr_dir, max_t * 0.6) {
                                    total_refr_d += th.dist;
                                    let tmat = &bvh_ref.mats[th.mat_idx as usize];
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
                                    let r_px = (2.0 * total_refr_d * half_h) / h.max(1) as f32;
                                    behind = shade_secondary_hit(bvh_ref, refr_dir, &th, tmat, &rig, shadow_max, r_px, ray_eps);
                                    hit_opaque = true;
                                } else {
                                    let env_dir = if _step == 0 && mat.double_sided && cur_ior > 1.01 { dir } else { refr_dir };
                                    behind = sample_env(env_dir, &rig);
                                    hit_opaque = true;
                                }
                                break;
                            }
                            if !hit_opaque {
                                let env_in = sample_env(refr_dir, &rig);
                                behind = [env_in[0] * 0.85, env_in[1] * 0.85, env_in[2] * 0.85];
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
                            let px_world = (2.0 * hit_d * half_h) / (h.max(1) as f32 * ndv_g);
                            if edge_world_dist < px_world * 0.90 {
                                col[0] *= 0.22;
                                col[1] *= 0.24;
                                col[2] *= 0.28;
                            }
                        }

                        // Clean ACES filmic tone mapping (match studio curve on semi-transparent BLEND cards so low-alpha borders stay seamless!)
                        let em_max = hit.emissive[0].max(hit.emissive[1]).max(hit.emissive[2]);
                        let use_studio_curve = is_studio && ((mat.alpha_mode == 2 && hit.opacity < 0.65) || (hit.metallic < 0.3 && em_max < 0.1 && mat.clearcoat < 0.4));
                        if use_studio_curve {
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
                        }
                    } else {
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
                        [r.clamp(0.0, 1.0) * 255.0, g.clamp(0.0, 1.0) * 255.0, b.clamp(0.0, 1.0) * 255.0]
                    }
                };

                for y in y0..y1 {
                    let bt = y as f32 / (h.max(2) - 1) as f32;
                    let bg_r = rig.bg_top[0] + (rig.bg_bot[0] - rig.bg_top[0]) * bt;
                    let bg_g = rig.bg_top[1] + (rig.bg_bot[1] - rig.bg_top[1]) * bt;
                    let bg_b = rig.bg_top[2] + (rig.bg_bot[2] - rig.bg_top[2]) * bt;

                    for x in 0..w as usize {
                        let out_p = ((y - y0) * w as usize + x) * 4;
                        let seed_base = (y as u32).wrapping_mul(73856093) ^ (x as u32).wrapping_mul(19349663);
                        let rgb = if ssaa {
                            let sub_ao = (base_samples / 2).max(2);
                            let mut acc = [0.0f32; 3];
                            for (si, &(ox, oy)) in RGSS_OFFSETS.iter().enumerate() {
                                let nx = ((x as f32 + ox) / w as f32) * 2.0 - 1.0;
                                let ny = 1.0 - ((y as f32 + oy) / h as f32) * 2.0;
                                let dir = (forward + right * (nx * half_w) + up * (ny * half_h)).norm();
                                let srgb = shade_sample(dir, seed_base.wrapping_add((si as u32).wrapping_mul(2654435761)), bg_r, bg_g, bg_b, sub_ao);
                                acc[0] += srgb[0];
                                acc[1] += srgb[1];
                                acc[2] += srgb[2];
                            }
                            [acc[0] * 0.25, acc[1] * 0.25, acc[2] * 0.25]
                        } else {
                            let nx = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                            let ny = 1.0 - ((y as f32 + 0.5) / h as f32) * 2.0;
                            let dir = (forward + right * (nx * half_w) + up * (ny * half_h)).norm();
                            shade_sample(dir, seed_base, bg_r, bg_g, bg_b, base_samples)
                        };
                        chunk[out_p] = rgb[0].clamp(0.0, 255.0) as u8;
                        chunk[out_p + 1] = rgb[1].clamp(0.0, 255.0) as u8;
                        chunk[out_p + 2] = rgb[2].clamp(0.0, 255.0) as u8;
                        chunk[out_p + 3] = 255;
                    }
                }
            });
        }
    });
    rgba
}
