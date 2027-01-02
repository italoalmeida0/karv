//! AAA Character, Creature, Garment & 2D→3D Modeling Engine (Roadmap Pillars 2, 3 & 4).
//!
//! Pure-Rust, zero-`unsafe`, high-performance geometric algorithms designed for AI workflows:
//! - Semantic vertex zones (`zone_set`, `zone_from_bones`, `zone_list`, `build_zone_weight_mask`)
//! - Surgical anatomical curve sculpting (`sculpt_curve`: `crease_clean`, `tuck_inward`, `muscle_ridge`, `flatten_plane`)
//! - Volume-preserving As-Rigid-As-Possible deformation (`deform_arap` — Sorkine & Alexa 2007)
//! - Crack-free Red-Green local subdivision (`subdivide_zone` — zero T-junctions!)
//! - 2D Front+Side landmark & silhouette RBF fitting (`fit_2d`)
//! - Real 2D→3D mesh displacement with adaptive subdivision (`tex_displace`)
//! - 2D mask/polygon inflation via exact O(N) Felzenszwalb-Huttenlocher EDT (`inflate_2d_shape`)
//! - Guide-driven multi-layer hair/fur/feather grooming (`hair_groom`)
//! - Zero-clipping PBD garment fitting & gravity draping (`cloth_fit`)

use crate::math::{Vec3, basis_from_tangent, catmull_rom_vec3, closest_on_segment, smoothstep};
use crate::mesh::Mesh;
use crate::modeling::MeshBvh;
use crate::rig::Quat;
use crate::scene::RigData;
use crate::tex2d::TexCanvas;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

// ============================================================================
// 1. WELDED TOPOLOGY GRAPH & SEMANTIC VERTEX ZONES
// ============================================================================

/// Position-welded vertex graph so UV-split seams & faceted corners share full topological neighbors.
pub struct WeldedGraph {
    pub vert_gid: Vec<usize>,
    pub gid_pos: Vec<Vec3>,
    #[allow(dead_code)]
    pub gid_verts: Vec<Vec<usize>>,
    pub adj: Vec<Vec<usize>>,
}

impl WeldedGraph {
    pub fn build(mesh: &Mesh) -> Self {
        let nv = mesh.positions.len();
        if nv == 0 {
            return Self { vert_gid: Vec::new(), gid_pos: Vec::new(), gid_verts: Vec::new(), adj: Vec::new() };
        }
        let bb = mesh.bbox();
        let eps = (bb.size().len() * 1e-5).clamp(1e-6, 1e-4);
        let inv_eps = 1.0f64 / eps as f64;
        let mut map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(nv);
        let mut vert_gid = vec![0usize; nv];
        let mut gid_pos: Vec<Vec3> = Vec::with_capacity(nv);
        let mut gid_verts: Vec<Vec<usize>> = Vec::with_capacity(nv);
        for (i, &p) in mesh.positions.iter().enumerate() {
            let k = (
                (p.x as f64 * inv_eps).round() as i64,
                (p.y as f64 * inv_eps).round() as i64,
                (p.z as f64 * inv_eps).round() as i64,
            );
            let gid = *map.entry(k).or_insert_with(|| {
                let id = gid_pos.len();
                gid_pos.push(Vec3::ZERO);
                gid_verts.push(Vec::new());
                id
            });
            vert_gid[i] = gid;
            gid_pos[gid] += p;
            gid_verts[gid].push(i);
        }
        let ng = gid_pos.len();
        for g in 0..ng {
            let c = gid_verts[g].len().max(1) as f32;
            gid_pos[g] = gid_pos[g] * (1.0 / c);
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); ng];
        for &[a, b, c] in &mesh.indices {
            let ga = vert_gid[a as usize];
            let gb = vert_gid[b as usize];
            let gc = vert_gid[c as usize];
            for (u, v) in [(ga, gb), (gb, gc), (gc, ga)] {
                if u != v {
                    if !adj[u].contains(&v) { adj[u].push(v); }
                    if !adj[v].contains(&u) { adj[v].push(u); }
                }
            }
        }
        Self { vert_gid, gid_pos, gid_verts, adj }
    }
}

/// Build a smooth `[0.0, 1.0]` per-vertex weight mask from semantic zone spec(s).
/// Supports:
/// - Single zone: `"eyelid_upper"`
/// - Union of zones: `"lips_upper,lips_lower"`
/// - Negated protection mask: `"!head"` or `"not:hand_L"` (protects listed zones, edits everything else!)
/// Smoothly feathers across `feather_hops` topological rings so zone boundaries never crease!
pub fn build_zone_weight_mask(mesh: &Mesh, zone_spec: &str, feather_hops: u32) -> Result<Vec<f32>, String> {
    let nv = mesh.positions.len();
    if nv == 0 {
        return Ok(Vec::new());
    }
    let raw = zone_spec.trim();
    if raw.is_empty() {
        return Ok(vec![1.0; nv]);
    }
    let (invert, body) = if let Some(rest) = raw.strip_prefix('!') {
        (true, rest.trim())
    } else if let Some(rest) = raw.strip_prefix("not:") {
        (true, rest.trim())
    } else {
        (false, raw)
    };
    let names: Vec<&str> = body.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if names.is_empty() {
        return Err("empty mask_zone specification".into());
    }
    let mut seed_verts = vec![false; nv];
    let mut missing: Vec<&str> = Vec::new();
    for &zn in &names {
        if let Some(vs) = mesh.zones.get(zn) {
            for &v in vs {
                if (v as usize) < nv {
                    seed_verts[v as usize] = true;
                }
            }
        } else {
            missing.push(zn);
        }
    }
    if !missing.is_empty() {
        let avail: Vec<&String> = mesh.zones.keys().collect();
        return Err(format!(
            "mask_zone {:?} not found on mesh (available zones: {:?}; define with zone_set or zone_from_bones)",
            missing, avail
        ));
    }
    if feather_hops == 0 {
        return Ok(seed_verts.into_iter().map(|b| if b ^ invert { 1.0 } else { 0.0 }).collect());
    }

    let wg = WeldedGraph::build(mesh);
    let ng = wg.gid_pos.len();
    let max_h = feather_hops.min(16) as i32;
    let mut dist = vec![-1i32; ng];
    let mut q: VecDeque<usize> = VecDeque::new();
    for (vi, &is_seed) in seed_verts.iter().enumerate() {
        if is_seed {
            let g = wg.vert_gid[vi];
            if dist[g] != 0 {
                dist[g] = 0;
                q.push_back(g);
            }
        }
    }
    while let Some(u) = q.pop_front() {
        let du = dist[u];
        if du >= max_h {
            continue;
        }
        for &nb in &wg.adj[u] {
            if dist[nb] < 0 {
                dist[nb] = du + 1;
                q.push_back(nb);
            }
        }
    }
    let mut weights = vec![0.0f32; nv];
    let denom = (max_h + 1) as f32;
    for vi in 0..nv {
        let d = dist[wg.vert_gid[vi]];
        let w = if d == 0 {
            1.0
        } else if d > 0 && d <= max_h {
            let t = 1.0 - (d as f32 / denom);
            t * t * (3.0 - 2.0 * t)
        } else {
            0.0
        };
        weights[vi] = if invert { 1.0 - w } else { w };
    }
    Ok(weights)
}

/// Auto-populate semantic vertex zones from a skinned mesh's bone weights (`skin_joints`/`skin_weights`).
pub fn populate_zones_from_bones(mesh: &mut Mesh, rig: &RigData, min_weight: f32, clear_existing: bool) -> Result<BTreeMap<String, usize>, String> {
    let nv = mesh.positions.len();
    if mesh.skin_joints.len() != nv || mesh.skin_weights.len() != nv {
        return Err("mesh has no per-vertex skin weights (call rig_auto_bind or rig_skin_part first)".into());
    }
    if clear_existing {
        mesh.zones.clear();
    }
    let mw = min_weight.clamp(0.01, 1.0);
    let mut added: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for vi in 0..nv {
        for slot in 0..4 {
            let w = mesh.skin_weights[vi][slot];
            let bi = mesh.skin_joints[vi][slot] as usize;
            if w >= mw && bi < rig.bones.len() {
                let bname = &rig.bones[bi].name;
                added.entry(bname.clone()).or_default().push(vi as u32);
            }
        }
    }
    let mut summary = BTreeMap::new();
    for (zname, mut verts) in added {
        verts.sort_unstable();
        verts.dedup();
        summary.insert(zname.clone(), verts.len());
        mesh.zones.insert(zname, verts);
    }
    Ok(summary)
}

// ============================================================================
// 2. PILLAR 3A: SURGICAL ANATOMICAL CURVE SCULPTING (`sculpt_curve`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CurveSculptMode {
    CreaseClean,
    TuckInward,
    MuscleRidge,
    FlattenPlane,
}

impl CurveSculptMode {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "crease_clean" | "crease" | "groove" => Ok(Self::CreaseClean),
            "tuck_inward" | "tuck" | "eyelid_tuck" | "fold" => Ok(Self::TuckInward),
            "muscle_ridge" | "ridge" | "muscle" | "raise" => Ok(Self::MuscleRidge),
            "flatten_plane" | "flatten" | "plane" => Ok(Self::FlattenPlane),
            other => Err(format!(
                "unknown sculpt_curve mode '{other}'; valid: crease_clean, tuck_inward, muscle_ridge, flatten_plane"
            )),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sculpt_curve_mesh(
    mesh: &mut Mesh,
    raw_points: &[Vec3],
    mode: CurveSculptMode,
    width_m: f32,
    depth_m: f32,
    snap_to_surface: bool,
    taper_ends: bool,
    samples: usize,
    pinch: f32,
    sym: Option<char>,
    zone_weights: Option<&[f32]>,
) -> Result<usize, String> {
    if raw_points.len() < 2 {
        return Err("sculpt_curve requires at least 2 points".into());
    }
    if width_m <= 1e-6 || !width_m.is_finite() {
        return Err("sculpt_curve width_m must be positive finite".into());
    }
    if !depth_m.is_finite() {
        return Err("sculpt_curve depth_m must be finite".into());
    }
    mesh.ensure_normals();
    let n_samp = samples.clamp(8, 256);

    // 1) Densify input polyline via Catmull-Rom (or linear for 2 pts)
    let mut curve: Vec<Vec3> = Vec::with_capacity(n_samp);
    let m = raw_points.len();
    for i in 0..n_samp {
        let u = i as f32 / (n_samp - 1) as f32;
        if m == 2 {
            curve.push(raw_points[0].lerp(raw_points[1], u));
        } else {
            let scaled = u * (m - 1) as f32;
            let seg = (scaled.floor() as usize).min(m - 2);
            let lt = scaled - seg as f32;
            let p0 = raw_points[seg.saturating_sub(1)];
            let p1 = raw_points[seg];
            let p2 = raw_points[seg + 1];
            let p3 = raw_points[(seg + 2).min(m - 1)];
            curve.push(catmull_rom_vec3(p0, p1, p2, p3, lt));
        }
    }

    // 2) Optionally snap every curve sample onto the mesh surface & extract smooth local frames (T, N, B)
    let mut curve_n: Vec<Vec3> = vec![Vec3::Z; n_samp];
    if snap_to_surface && !mesh.indices.is_empty() {
        let bvh = MeshBvh::build(mesh);
        for i in 0..n_samp {
            if let Some((_, cp, cn, _)) = bvh.closest(curve[i]) {
                curve[i] = cp;
                curve_n[i] = cn.norm_or(Vec3::Y);
            }
        }
    } else {
        // Estimate normal from nearest vertex normal
        for i in 0..n_samp {
            let mut best_d = f32::INFINITY;
            let mut best_n = Vec3::Y;
            for (vi, &vp) in mesh.positions.iter().enumerate() {
                let d = vp.dist_sq(curve[i]);
                if d < best_d {
                    best_d = d;
                    best_n = mesh.normals.get(vi).copied().unwrap_or(Vec3::Y);
                }
            }
            curve_n[i] = best_n.norm_or(Vec3::Y);
        }
    }
    // Smooth curve normals along the stroke so creases never jitter across faceted triangles!
    for _ in 0..3 {
        let prev = curve_n.clone();
        for i in 1..(n_samp - 1) {
            curve_n[i] = (prev[i - 1] * 0.25 + prev[i] * 0.5 + prev[i + 1] * 0.25).norm_or(prev[i]);
        }
    }

    // Build curve tangent & binormal (side vector perpendicular to stroke in tangent plane)
    let build_frames = |pts: &[Vec3], norms: &[Vec3]| -> (Vec<Vec3>, Vec<Vec3>) {
        let n = pts.len();
        let mut tangs = vec![Vec3::X; n];
        let mut bins = vec![Vec3::Y; n];
        for i in 0..n {
            let t = if i == 0 {
                pts[1] - pts[0]
            } else if i + 1 == n {
                pts[n - 1] - pts[n - 2]
            } else {
                pts[i + 1] - pts[i - 1]
            };
            let tn = t.norm_or(Vec3::X);
            let b = tn.cross(norms[i]).norm_or(Vec3::Y);
            tangs[i] = tn;
            bins[i] = b;
        }
        (tangs, bins)
    };

    let (tangs_main, bins_main) = build_frames(&curve, &curve_n);
    let mut strokes: Vec<(Vec<Vec3>, Vec<Vec3>, Vec<Vec3>, Vec<Vec3>)> = Vec::with_capacity(2);
    if let Some(ax) = sym {
        let mc: Vec<Vec3> = curve.iter().map(|p| p.mirror_axis(ax)).collect();
        let mn: Vec<Vec3> = curve_n.iter().map(|n| n.mirror_axis(ax).norm_or(Vec3::Y)).collect();
        // Mirror tangents & binormals directly instead of recomputing cross product (det(M) = -1 would flip binormal!)
        let mt: Vec<Vec3> = tangs_main.iter().map(|t| t.mirror_axis(ax).norm_or(Vec3::X)).collect();
        let mb: Vec<Vec3> = bins_main.iter().map(|b| b.mirror_axis(ax).norm_or(Vec3::Y)).collect();
        let diff_sum: f32 = curve.iter().zip(mc.iter()).map(|(a, b)| a.dist(*b)).sum();
        strokes.push((curve.clone(), curve_n.clone(), tangs_main, bins_main));
        if diff_sum > 1e-4 * n_samp as f32 {
            strokes.push((mc, mn, mt, mb));
        }
    } else {
        strokes.push((curve.clone(), curve_n.clone(), tangs_main, bins_main));
    }

    let orig_pos = mesh.positions.clone();
    let mut changed = 0usize;
    let pinch_c = pinch.clamp(0.0, 0.55);

    for (vi, p_out) in mesh.positions.iter_mut().enumerate() {
        let zw = zone_weights.and_then(|z| z.get(vi).copied()).unwrap_or(1.0);
        if zw <= 1e-5 {
            continue;
        }
        let p = orig_pos[vi];
        let mut best_d = width_m;
        let mut best_cp = Vec3::ZERO;
        let mut best_cn = Vec3::Y;
        let mut best_cb = Vec3::X;
        let mut best_u_along = 0.5f32;
        let mut hit = false;

        for (sc, sn, _, sb) in &strokes {
            for k in 0..(sc.len() - 1) {
                let (cp, seg_t) = closest_on_segment(p, sc[k], sc[k + 1]);
                let d = p.dist(cp);
                if d < best_d {
                    best_d = d;
                    best_cp = cp;
                    best_cn = sn[k].lerp(sn[k + 1], seg_t).norm_or(sn[k]);
                    best_cb = sb[k].lerp(sb[k + 1], seg_t).norm_or(sb[k]);
                    best_u_along = (k as f32 + seg_t) / (sc.len() - 1) as f32;
                    hit = true;
                }
            }
        }
        if !hit {
            continue;
        }
        let u = (best_d / width_m).clamp(0.0, 1.0);
        let end_w = if taper_ends {
            let e0 = smoothstep(0.0, 0.14, best_u_along);
            let e1 = smoothstep(0.0, 0.14, 1.0 - best_u_along);
            e0 * e1
        } else {
            1.0
        };
        let w_mask = zw * end_w;
        if w_mask <= 1e-5 {
            continue;
        }
        let dp = match mode {
            CurveSculptMode::CreaseClean => {
                // Strictly negative cosine-squared profile: ZERO raised side mountain!
                let c = (u * std::f32::consts::FRAC_PI_2).cos();
                let bell = c * c;
                // Orthogonal vector toward centerline in tangent plane (never pulls outward along normal!)
                let to_c = best_cp - p;
                let to_c_tangent = to_c - best_cn * to_c.dot(best_cn);
                let w_pinch = (1.0 - u * u).max(0.0) * pinch_c;
                -best_cn * (depth_m * bell * w_mask) + to_c_tangent * (w_pinch * w_mask)
            }
            CurveSculptMode::TuckInward => {
                // Asymmetric lip/eyelid tuck: folds vertices smoothly inward & slightly under the crease edge!
                let c = (u * std::f32::consts::FRAC_PI_2).cos();
                let bell = c * c;
                let side_s = (p - best_cp).dot(best_cb) / width_m.max(1e-5);
                let asym = smoothstep(-0.35, 0.45, side_s);
                let inward = -best_cn * (depth_m * bell * (0.35 + 0.65 * asym));
                let under = -best_cb * (depth_m * 0.45 * bell * asym);
                (inward + under) * w_mask
            }
            CurveSculptMode::MuscleRidge => {
                // Smooth C² organic ridge (clavicle, brow, muscle belly, tendon)
                let t = (1.0 - u * u).max(0.0);
                let bell = t * t;
                best_cn * (depth_m * bell * w_mask)
            }
            CurveSculptMode::FlattenPlane => {
                // Crisp sculptural plane aligned to local curve tangent frame
                let t = (1.0 - u * u).max(0.0);
                let bell = t * t;
                let plane_pt = best_cp - best_cn * depth_m;
                let signed_h = (p - plane_pt).dot(best_cn);
                -best_cn * (signed_h * bell * w_mask)
            }
        };
        *p_out = p + dp;
        changed += 1;
    }
    mesh.compute_normals();
    Ok(changed)
}

// ============================================================================
// 3. PILLAR 3C: AS-RIGID-AS-POSSIBLE DEFORMATION (`deform_arap`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ArapHandle {
    pub pos: Vec3,
    pub target: Vec3,
    pub rot_deg: Vec3,
    pub radius: f32,
    pub fixed: bool,
}

/// Exact geodesic slerp from `Quat::IDENTITY` to `q` at factor `t` (stays strictly on SO(3), zero volume shrinkage!).
#[inline]
fn quat_scale_from_id(q: Quat, t: f32) -> Quat {
    let qn = q.norm();
    let sgn = if qn.0[3] < 0.0 { -1.0 } else { 1.0 };
    let v = Vec3::new(qn.0[0] * sgn, qn.0[1] * sgn, qn.0[2] * sgn);
    let w = (qn.0[3] * sgn).clamp(-1.0, 1.0);
    let vl = v.len();
    if vl < 1e-6 { return Quat::IDENTITY; }
    let ang = 2.0 * vl.atan2(w);
    Quat::from_axis_angle(v * (1.0 / vl), ang * t)
}

/// Fast, exact closest SO(3) rotation extraction from 3×3 covariance matrix `M`
/// via Müller et al. (2016) warm-started quaternion polar decomposition (stable across 120° and 180°!).
fn polar_rot_from_cov(m: [[f32; 3]; 3], init_q: Quat) -> Quat {
    let mut q = init_q.norm();
    for _ in 0..10 {
        let r = quat_to_mat3(q);
        let c0 = Vec3::new(r[0][0], r[1][0], r[2][0]).cross(Vec3::new(m[0][0], m[1][0], m[2][0]));
        let c1 = Vec3::new(r[0][1], r[1][1], r[2][1]).cross(Vec3::new(m[0][1], m[1][1], m[2][1]));
        let c2 = Vec3::new(r[0][2], r[1][2], r[2][2]).cross(Vec3::new(m[0][2], m[1][2], m[2][2]));
        let num = c0 + c1 + c2;
        let tr = r[0][0] * m[0][0] + r[1][0] * m[1][0] + r[2][0] * m[2][0]
            + r[0][1] * m[0][1] + r[1][1] * m[1][1] + r[2][1] * m[2][1]
            + r[0][2] * m[0][2] + r[1][2] * m[1][2] + r[2][2] * m[2][2];
        let nlen = num.len();
        if nlen < 1e-6 {
            if tr < -1e-6 {
                // Near 180° local minimum: flip 180° around dominant column of (R^T M + I)
                let mut best_ax = Vec3::Y;
                let mut best_n = 0.0f32;
                for col in 0..3 {
                    let mc = Vec3::new(m[0][col], m[1][col], m[2][col]);
                    let mut v = Vec3::new(
                        r[0][0] * mc.x + r[1][0] * mc.y + r[2][0] * mc.z,
                        r[0][1] * mc.x + r[1][1] * mc.y + r[2][1] * mc.z,
                        r[0][2] * mc.x + r[1][2] * mc.y + r[2][2] * mc.z,
                    );
                    if col == 0 { v.x += 1.0; } else if col == 1 { v.y += 1.0; } else { v.z += 1.0; }
                    let l = v.len();
                    if l > best_n {
                        best_n = l;
                        best_ax = v * (1.0 / l);
                    }
                }
                q = Quat::from_axis_angle(best_ax, std::f32::consts::PI).mul(q).norm();
                continue;
            }
            break;
        }
        // Bounded angular step avoids overshoot when tr ≈ 0 (e.g. 120° 3D rotation)
        let ang = if tr > 1e-5 {
            (nlen / (tr + 1e-6)).min(std::f32::consts::FRAC_PI_2)
        } else {
            nlen.atan2(tr.max(0.0)).min(std::f32::consts::FRAC_PI_2)
        };
        if ang < 1e-6 { break; }
        let dq = Quat::from_axis_angle(num * (1.0 / nlen), ang);
        q = dq.mul(q).norm();
    }
    q
}

#[inline]
fn quat_to_mat3(q: Quat) -> [[f32; 3]; 3] {
    let [x, y, z, w] = q.0;
    let xx = x * x; let yy = y * y; let zz = z * z;
    let xy = x * y; let xz = x * z; let yz = y * z;
    let wx = w * x; let wy = w * y; let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

#[inline]
fn mat3_mul_vec(r: &[[f32; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )
}

/// As-Rigid-As-Possible handle deformation preserving local shape & volume across limbs/necks/tails!
pub fn deform_arap_mesh(
    mesh: &mut Mesh,
    raw_handles: &[ArapHandle],
    iterations: usize,
    rigidity: f32,
    sym: Option<char>,
    zone_weights: Option<&[f32]>,
) -> Result<usize, String> {
    if raw_handles.is_empty() {
        return Err("deform_arap requires at least 1 handle".into());
    }
    let wg = WeldedGraph::build(mesh);
    let ng = wg.gid_pos.len();
    if ng == 0 {
        return Ok(0);
    }

    // Expand symmetric handles if sym='x'|'y'|'z'
    let mut handles: Vec<ArapHandle> = raw_handles.to_vec();
    if let Some(ax) = sym {
        for h in raw_handles {
            let mp = h.pos.mirror_axis(ax);
            if mp.dist(h.pos) > 1e-4 {
                let mt = h.target.mirror_axis(ax);
                let mr = match ax {
                    'y' => Vec3::new(-h.rot_deg.x, h.rot_deg.y, -h.rot_deg.z),
                    'z' => Vec3::new(-h.rot_deg.x, -h.rot_deg.y, h.rot_deg.z),
                    _ => Vec3::new(h.rot_deg.x, -h.rot_deg.y, -h.rot_deg.z),
                };
                handles.push(ArapHandle { pos: mp, target: mt, rot_deg: mr, radius: h.radius, fixed: h.fixed });
            }
        }
    }

    // Per-welded-vertex zone mask (0 = locked, 1 = free to deform)
    let mut g_zw = vec![1.0f32; ng];
    if let Some(zw) = zone_weights {
        g_zw.fill(0.0);
        for (vi, &g) in wg.vert_gid.iter().enumerate() {
            g_zw[g] = g_zw[g].max(zw.get(vi).copied().unwrap_or(0.0));
        }
    }

    // Compute per-handle pin weights & target positions + smooth IDW initialization
    let mut pin_w = vec![0.0f32; ng];
    let mut pin_pos = wg.gid_pos.clone();
    let mut cur = wg.gid_pos.clone();

    for g in 0..ng {
        let p0 = wg.gid_pos[g];
        if g_zw[g] <= 1e-5 {
            pin_w[g] = 1e4;
            pin_pos[g] = p0;
            continue;
        }
        let mut best_pw = 0.0f32;
        let mut best_tp = p0;
        let mut idw_num = Vec3::ZERO;
        let mut idw_den = 0.0f32;
        for h in &handles {
            let d = p0.dist(h.pos);
            let r = h.radius.max(1e-3);
            let h_tp = if h.fixed {
                p0
            } else {
                (p0 - h.pos).rotate_euler_deg(h.rot_deg) + h.target
            };
            if d < r {
                let u = d / r;
                let w_local = (1.0 - u * u).max(0.0);
                let pw = (if h.fixed { 40.0 } else { 25.0 }) * w_local * w_local;
                if pw > best_pw {
                    best_pw = pw;
                    best_tp = h_tp;
                }
            }
            let w_idw = 1.0 / (d * d + (r * 0.65) * (r * 0.65));
            idw_num += (h_tp - p0) * w_idw;
            idw_den += w_idw;
        }
        pin_w[g] = best_pw;
        pin_pos[g] = best_tp;
        if idw_den > 1e-8 && best_pw < 10.0 {
            cur[g] = p0 + (idw_num * (1.0 / idw_den)) * g_zw[g];
        } else if best_pw >= 10.0 {
            cur[g] = p0.lerp(best_tp, g_zw[g]);
        }
        // Softly anchor vertices with partial zone feathering so zone borders stay smooth
        if g_zw[g] < 0.999 && best_pw < 1e-4 {
            pin_w[g] = (1.0 - g_zw[g]) * 18.0;
            pin_pos[g] = p0;
        }
    }

    let iters = iterations.clamp(1, 20);
    let rig_k = rigidity.clamp(0.1, 1.0);
    let mut rot_q = vec![Quat::IDENTITY; ng];
    let mut rots = vec![[[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; ng];
    let rest = &wg.gid_pos;

    for _ in 0..iters {
        // Local step: optimal SO(3) rotation per vertex (warm-started & geodesic slerp -> zero volume shrinkage!)
        for g in 0..ng {
            let nbs = &wg.adj[g];
            if nbs.is_empty() { continue; }
            let mut s = [[0.0f32; 3]; 3];
            let p_i = rest[g];
            let q_i = cur[g];
            for &nb in nbs {
                let dp = rest[nb] - p_i;
                let dq = cur[nb] - q_i;
                s[0][0] += dp.x * dq.x; s[0][1] += dp.x * dq.y; s[0][2] += dp.x * dq.z;
                s[1][0] += dp.y * dq.x; s[1][1] += dp.y * dq.y; s[1][2] += dp.y * dq.z;
                s[2][0] += dp.z * dq.x; s[2][1] += dp.z * dq.y; s[2][2] += dp.z * dq.z;
            }
            let m_t = [
                [s[0][0], s[1][0], s[2][0]],
                [s[0][1], s[1][1], s[2][1]],
                [s[0][2], s[1][2], s[2][2]],
            ];
            let q_raw = polar_rot_from_cov(m_t, rot_q[g]);
            rot_q[g] = q_raw;
            let q_use = if rig_k < 0.999 { quat_scale_from_id(q_raw, rig_k) } else { q_raw };
            rots[g] = quat_to_mat3(q_use);
        }
        // Global step: 6 Gauss-Seidel sweeps of ARAP Laplacian system
        for _ in 0..6 {
            for g in 0..ng {
                if g_zw[g] <= 1e-5 { continue; }
                let nbs = &wg.adj[g];
                let deg = nbs.len() as f32;
                let pw = pin_w[g];
                let denom = deg + pw;
                if denom < 1e-6 { continue; }
                let mut rhs = pin_pos[g] * pw;
                let p_i = rest[g];
                let r_i = &rots[g];
                for &nb in nbs {
                    let e_ij = p_i - rest[nb];
                    let r_avg_e = (mat3_mul_vec(r_i, e_ij) + mat3_mul_vec(&rots[nb], e_ij)) * 0.5;
                    rhs += cur[nb] + r_avg_e;
                }
                let next_p = rhs * (1.0 / denom);
                cur[g] = rest[g].lerp(next_p, g_zw[g]);
            }
        }
    }

    let mut changed = 0usize;
    for vi in 0..mesh.positions.len() {
        let np = cur[wg.vert_gid[vi]];
        if np.dist_sq(mesh.positions[vi]) > 1e-10 {
            mesh.positions[vi] = np;
            changed += 1;
        }
    }
    mesh.compute_normals();
    Ok(changed)
}

// ============================================================================
// 4. PILLAR 3D: CRACK-FREE RED-GREEN LOCAL SUBDIVISION (`subdivide_zone`)
// ============================================================================

/// Subdivide ONLY `selected_tris` 1-to-4, and stitch adjacent unselected triangles 1-to-2 / 1-to-3
/// so there are ZERO T-junctions and ZERO cracks! Preserves UVs, vertex colors, skinning, and zones!
pub fn subdivide_selected_tris(mesh: &mut Mesh, selected_tris: &[bool], smooth: bool) -> Result<usize, String> {
    let nt = mesh.indices.len();
    if nt == 0 || selected_tris.len() != nt {
        return Ok(0);
    }
    let sel_cnt = selected_tris.iter().filter(|&&b| b).count();
    if sel_cnt == 0 {
        return Ok(0);
    }
    const MAX_LOCAL_TRIS: usize = 450_000;
    if nt + sel_cnt * 3 > MAX_LOCAL_TRIS {
        return Err(format!(
            "local subdivision would exceed safety limit ({MAX_LOCAL_TRIS} tris; current {nt}, selected {sel_cnt})"
        ));
    }

    // Resolve periodic UVs FIRST so nv, has_uv, has_skin, and vert_zones all match post-split length!
    if mesh.uv_periodic_u || mesh.uv_periodic_v {
        mesh.resolve_periodic_uvs();
    }
    let nv = mesh.positions.len();
    let has_uv = mesh.uvs.len() == nv;
    let has_fc = mesh.face_colors.len() == nt;
    let has_skin = mesh.skin_joints.len() == nv && mesh.skin_weights.len() == nv;
    let morph_keys: Vec<String> = mesh.morph_targets.iter()
        .filter(|(_, d)| d.len() == nv)
        .map(|(k, _)| k.clone())
        .collect();
    let mut new_morphs: Vec<Vec<[f32; 3]>> = morph_keys.iter()
        .map(|k| mesh.morph_targets[k].clone())
        .collect();

    // Track which zones each original vertex belongs to (for clean propagation to edge midpoints)
    let mut vert_zones: Vec<Vec<String>> = vec![Vec::new(); nv];
    for (zname, vs) in &mesh.zones {
        for &v in vs {
            if (v as usize) < nv {
                vert_zones[v as usize].push(zname.clone());
            }
        }
    }

    // Welded topology graph prevents UV-seam T-junctions & cracks: if an edge splits on one side of a UV seam,
    // its coincident twin on the other side MUST also split at the exact same welded 3D midpoint!
    let wg = WeldedGraph::build(mesh);
    let mut welded_edge_opps: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    if smooth {
        for &[a, b, c] in &mesh.indices {
            let ga = wg.vert_gid[a as usize];
            let gb = wg.vert_gid[b as usize];
            let gc = wg.vert_gid[c as usize];
            for (gu, gv, gopp) in [(ga, gb, gc), (gb, gc, ga), (gc, ga, gb)] {
                if gu == gv { continue; }
                let wk = if gu < gv { (gu, gv) } else { (gv, gu) };
                let entry = welded_edge_opps.entry(wk).or_default();
                if !entry.contains(&gopp) { entry.push(gopp); }
            }
        }
    }

    let mut split_welded_edges: HashSet<(usize, usize)> = HashSet::with_capacity(sel_cnt * 2);
    let old_tris = mesh.indices.clone();
    let old_fc = mesh.face_colors.clone();
    // Pass 1: record every welded edge touched by a selected triangle
    for (ti, &[a, b, c]) in old_tris.iter().enumerate() {
        if selected_tris[ti] {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let gu = wg.vert_gid[u as usize];
                let gv = wg.vert_gid[v as usize];
                if gu != gv {
                    split_welded_edges.insert(if gu < gv { (gu, gv) } else { (gv, gu) });
                }
            }
        }
    }

    // Create per-(u,v) midpoint vertices on demand for any edge whose welded pair is in split_welded_edges!
    let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::with_capacity(split_welded_edges.len() * 2);
    let mut get_or_split = |u: u32, v: u32, m: &mut Mesh, morphs: &mut Vec<Vec<[f32; 3]>>| -> Option<u32> {
        let gu = wg.vert_gid[u as usize];
        let gv = wg.vert_gid[v as usize];
        if gu == gv { return None; }
        let wk = if gu < gv { (gu, gv) } else { (gv, gu) };
        if !split_welded_edges.contains(&wk) {
            return None;
        }
        let k = if u < v { (u, v) } else { (v, u) };
        if let Some(&mid_id) = edge_mid.get(&k) {
            return Some(mid_id);
        }
        let pu = wg.gid_pos[gu];
        let pv = wg.gid_pos[gv];
        let mut pmid = (pu + pv) * 0.5;
        if smooth {
            if let Some(opps) = welded_edge_opps.get(&wk) {
                if opps.len() == 2 {
                    let o0 = wg.gid_pos[opps[0]];
                    let o1 = wg.gid_pos[opps[1]];
                    pmid = (pu + pv) * 0.375 + (o0 + o1) * 0.125;
                }
            }
        }
        let cu = m.colors[u as usize];
        let cv = m.colors[v as usize];
        let cmid = [(cu[0] + cv[0]) * 0.5, (cu[1] + cv[1]) * 0.5, (cu[2] + cv[2]) * 0.5];
        let id = m.positions.len() as u32;
        m.positions.push(pmid);
        m.colors.push(cmid);
        if has_uv {
            let uu = m.uvs[u as usize];
            let uv = m.uvs[v as usize];
            m.uvs.push([(uu[0] + uv[0]) * 0.5, (uu[1] + uv[1]) * 0.5]);
        }
        if has_skin {
            let mut acc: Vec<(u16, f32)> = Vec::with_capacity(8);
            for src in [u as usize, v as usize] {
                for slot in 0..4 {
                    let w = m.skin_weights[src][slot];
                    let j = m.skin_joints[src][slot];
                    if w > 1e-6 {
                        if let Some(e) = acc.iter_mut().find(|(ej, _)| *ej == j) {
                            e.1 += w * 0.5;
                        } else {
                            acc.push((j, w * 0.5));
                        }
                    }
                }
            }
            acc.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut nj = [0u16; 4];
            let mut nw = [0.0f32; 4];
            let mut wsum = 0.0f32;
            for (s, &(j, w)) in acc.iter().take(4).enumerate() {
                nj[s] = j;
                nw[s] = w;
                wsum += w;
            }
            if wsum > 1e-6 {
                for w in &mut nw { *w /= wsum; }
            } else {
                nw[0] = 1.0;
            }
            m.skin_joints.push(nj);
            m.skin_weights.push(nw);
        }
        for md in morphs.iter_mut() {
            let du = md[u as usize];
            let dv = md[v as usize];
            md.push([0.5 * (du[0] + dv[0]), 0.5 * (du[1] + dv[1]), 0.5 * (du[2] + dv[2])]);
        }
        // Propagate zone membership when both endpoints belong to zone Z
        let zu = &vert_zones[u as usize];
        let zv = &vert_zones[v as usize];
        for zn in zu {
            if zv.contains(zn) {
                m.zones.entry(zn.clone()).or_default().push(id);
            }
        }
        edge_mid.insert(k, id);
        Some(id)
    };

    // Pass 2: emit Red (1-to-4) and Green (1-to-2 / 1-to-3) triangles with zero T-junctions & zero UV-seam cracks!
    let mut new_tris: Vec<[u32; 3]> = Vec::with_capacity(nt + sel_cnt * 3);
    let mut new_fc: Vec<[f32; 3]> = if has_fc { Vec::with_capacity(nt + sel_cnt * 3) } else { Vec::new() };

    for (ti, &[a, b, c]) in old_tris.iter().enumerate() {
        let mab = get_or_split(a, b, mesh, &mut new_morphs);
        let mbc = get_or_split(b, c, mesh, &mut new_morphs);
        let mca = get_or_split(c, a, mesh, &mut new_morphs);
        let fc = if has_fc { old_fc[ti] } else { [0.8; 3] };
        let mut emit = |t: [u32; 3]| {
            new_tris.push(t);
            if has_fc { new_fc.push(fc); }
        };
        match (mab, mbc, mca) {
            (Some(ab), Some(bc), Some(ca)) => {
                emit([a, ab, ca]);
                emit([ab, b, bc]);
                emit([ca, bc, c]);
                emit([ab, bc, ca]);
            }
            (Some(ab), Some(bc), None) => {
                emit([ab, b, bc]);
                emit([a, ab, bc]);
                emit([a, bc, c]);
            }
            (None, Some(bc), Some(ca)) => {
                emit([ca, bc, c]);
                emit([a, b, bc]);
                emit([a, bc, ca]);
            }
            (Some(ab), None, Some(ca)) => {
                emit([a, ab, ca]);
                emit([ab, b, c]);
                emit([ab, c, ca]);
            }
            (Some(ab), None, None) => {
                emit([a, ab, c]);
                emit([ab, b, c]);
            }
            (None, Some(bc), None) => {
                emit([a, b, bc]);
                emit([a, bc, c]);
            }
            (None, None, Some(ca)) => {
                emit([a, b, ca]);
                emit([ca, b, c]);
            }
            (None, None, None) => {
                emit([a, b, c]);
            }
        }
    }

    mesh.indices = new_tris;
    mesh.face_colors = new_fc;
    mesh.morph_targets.clear();
    for (k, md) in morph_keys.into_iter().zip(new_morphs.into_iter()) {
        mesh.morph_targets.insert(k, md);
    }
    mesh.morph_weights.retain(|k, _| mesh.morph_targets.contains_key(k));
    for vs in mesh.zones.values_mut() {
        vs.sort_unstable();
        vs.dedup();
    }
    mesh.compute_normals();
    Ok(sel_cnt)
}

// ============================================================================
// 5. PILLAR 2A: 2D FRONT + SIDE LANDMARK & SILHOUETTE RBF FITTING (`fit_2d`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct Landmark2D {
    pub name: String,
    pub src_hint: Option<Vec3>,
    pub front_xy: Option<[f32; 2]>,
    pub side_zy: Option<[f32; 2]>,
}

/// Solve `A x = b` in-place via Gaussian elimination with partial pivoting (`f64`).
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, String> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if !max_v.is_finite() || max_v < 1e-12 {
            return Err("RBF system is singular (duplicate or collinear constraints)".into());
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            if factor.abs() < 1e-15 { continue; }
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Ok(x)
}

/// Sample horizontal min/max bounds of a 2D silhouette polyline at target height `y`.
fn silhouette_bounds_at_y(poly: &[[f32; 2]], y: f32) -> Option<(f32, f32)> {
    if poly.len() < 2 { return None; }
    let mut xs: Vec<f32> = Vec::new();
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let (y0, y1) = (a[1], b[1]);
        if (y0 <= y && y1 >= y) || (y1 <= y && y0 >= y) {
            let dy = y1 - y0;
            if dy.abs() > 1e-6 {
                let t = ((y - y0) / dy).clamp(0.0, 1.0);
                xs.push(a[0] + (b[0] - a[0]) * t);
            }
        }
    }
    if xs.is_empty() {
        return None;
    }
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for x in xs {
        mn = mn.min(x);
        mx = mx.max(x);
    }
    Some((mn, mx))
}

/// Smoothly deform a 3D mesh to match 2D Front (XY) & Side (ZY) landmarks and/or silhouettes via
/// Multi-Quadric RBF + affine polynomial, preserving local surface details!
#[allow(clippy::too_many_arguments)]
pub fn fit_2d_mesh(
    mesh: &mut Mesh,
    landmarks: &[Landmark2D],
    front_sil: Option<&[[f32; 2]]>,
    side_sil: Option<&[[f32; 2]]>,
    preserve_details: f32,
    strength: f32,
    sym: Option<char>,
    zone_weights: Option<&[f32]>,
) -> Result<Value, String> {
    if mesh.positions.is_empty() {
        return Err("fit_2d target mesh has no vertices".into());
    }
    let bb = mesh.bbox();
    let diag = bb.size().len().max(1e-3);
    let mut anchors: Vec<(Vec3, Vec3)> = Vec::new(); // (src_3d, delta_3d)

    // 1) Resolve named 2D landmarks to 3D source positions + deltas
    for lm in landmarks {
        if lm.front_xy.is_none() && lm.side_zy.is_none() {
            continue;
        }
        let src = if let Some(h) = lm.src_hint {
            h
        } else if let Some(zverts) = mesh.zones.get(&lm.name) {
            // Use centroid of matching semantic zone!
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            for &vi in zverts {
                if let Some(&vp) = mesh.positions.get(vi as usize) {
                    sum += vp;
                    cnt += 1;
                }
            }
            if cnt > 0 { sum * (1.0 / cnt as f32) } else { bb.center() }
        } else {
            // Find closest mesh vertex to the 2D constraint ray(s)!
            let mut best_v = bb.center();
            let mut best_d = f32::INFINITY;
            for (vi, &vp) in mesh.positions.iter().enumerate() {
                if zone_weights.map(|z| z.get(vi).copied().unwrap_or(1.0) <= 1e-4).unwrap_or(false) {
                    continue;
                }
                let mut d2 = 0.0f32;
                if let Some([tx, ty]) = lm.front_xy {
                    d2 += (vp.x - tx).powi(2) + (vp.y - ty).powi(2);
                }
                if let Some([tz, ty]) = lm.side_zy {
                    d2 += (vp.z - tz).powi(2) + (vp.y - ty).powi(2);
                }
                if d2 < best_d {
                    best_d = d2;
                    best_v = vp;
                }
            }
            best_v
        };
        let mut dst = src;
        if let Some([tx, ty]) = lm.front_xy {
            dst.x = tx;
            dst.y = ty;
        }
        if let Some([tz, ty]) = lm.side_zy {
            dst.z = tz;
            dst.y = if let Some([_, fy]) = lm.front_xy { 0.5 * (fy + ty) } else { ty };
        }
        anchors.push((src, dst - src));
    }

    // 2) Extract vertical slice silhouette constraints from front_silhouette (XY) and/or side_silhouette (ZY)
    let bands = 14usize;
    let y_lo = bb.min.y + bb.size().y * 0.04;
    let y_hi = bb.max.y - bb.size().y * 0.04;
    let band_half = (bb.size().y / bands as f32) * 0.6;
    if let Some(fsil) = front_sil {
        for bi in 0..bands {
            let y = y_lo + (y_hi - y_lo) * (bi as f32 / (bands - 1) as f32);
            let Some((tgt_min_x, tgt_max_x)) = silhouette_bounds_at_y(fsil, y) else { continue };
            let mut min_v: Option<Vec3> = None;
            let mut max_v: Option<Vec3> = None;
            for (vi, &vp) in mesh.positions.iter().enumerate() {
                if zone_weights.map(|z| z.get(vi).copied().unwrap_or(1.0) <= 1e-4).unwrap_or(false) { continue; }
                if (vp.y - y).abs() <= band_half {
                    if min_v.map(|m| vp.x < m.x).unwrap_or(true) { min_v = Some(vp); }
                    if max_v.map(|m| vp.x > m.x).unwrap_or(true) { max_v = Some(vp); }
                }
            }
            if let Some(lv) = min_v {
                anchors.push((lv, Vec3::new(tgt_min_x - lv.x, 0.0, 0.0)));
            }
            if let Some(rv) = max_v {
                anchors.push((rv, Vec3::new(tgt_max_x - rv.x, 0.0, 0.0)));
            }
        }
    }
    if let Some(ssil) = side_sil {
        for bi in 0..bands {
            let y = y_lo + (y_hi - y_lo) * (bi as f32 / (bands - 1) as f32);
            let Some((tgt_min_z, tgt_max_z)) = silhouette_bounds_at_y(ssil, y) else { continue };
            let mut min_v: Option<Vec3> = None;
            let mut max_v: Option<Vec3> = None;
            for (vi, &vp) in mesh.positions.iter().enumerate() {
                if zone_weights.map(|z| z.get(vi).copied().unwrap_or(1.0) <= 1e-4).unwrap_or(false) { continue; }
                if (vp.y - y).abs() <= band_half {
                    if min_v.map(|m| vp.z < m.z).unwrap_or(true) { min_v = Some(vp); }
                    if max_v.map(|m| vp.z > m.z).unwrap_or(true) { max_v = Some(vp); }
                }
            }
            if let Some(bv) = min_v {
                anchors.push((bv, Vec3::new(0.0, 0.0, tgt_min_z - bv.z)));
            }
            if let Some(fv) = max_v {
                anchors.push((fv, Vec3::new(0.0, 0.0, tgt_max_z - fv.z)));
            }
        }
    }

    // 3) Mirror anchors when sym='x'|'y'|'z'
    if let Some(ax) = sym {
        let orig_len = anchors.len();
        for i in 0..orig_len {
            let (s, d) = anchors[i];
            let ms = s.mirror_axis(ax);
            if ms.dist(s) > diag * 0.015 {
                let md = d.mirror_axis(ax);
                let dup = anchors.iter().any(|(es, _)| es.dist(ms) < diag * 0.015);
                if !dup {
                    anchors.push((ms, md));
                }
            }
        }
    }

    // Deduplicate near-identical anchor positions so linear system stays well-conditioned
    let mut dedup: Vec<(Vec3, Vec3)> = Vec::new();
    let min_sep = diag * 0.008;
    for (s, d) in anchors {
        if let Some(existing) = dedup.iter_mut().find(|(es, _)| es.dist(s) < min_sep) {
            existing.1 = (existing.1 + d) * 0.5;
        } else if dedup.len() < 140 {
            dedup.push((s, d));
        }
    }
    if dedup.is_empty() {
        return Err("fit_2d produced 0 valid anchor constraints (check landmarks / silhouette Y range)".into());
    }

    // 4) Solve Conditionally-Positive-Definite Multi-Quadric RBF + affine polynomial:
    //    phi(r) = -sqrt(r^2 + eps^2) is CPD of order 1, so `+reg` strictly increases positive eigenvalues (never induces singularities!)
    let m = dedup.len();
    let pd = preserve_details.clamp(0.0, 1.0) as f64;
    let eps = (diag as f64) * (0.08 + 0.22 * pd);
    let reg = (diag as f64) * (0.0005 + 0.015 * pd * pd);
    let phi = |p: Vec3, q: Vec3| -> f64 {
        let d2 = ((p.x - q.x) as f64).powi(2) + ((p.y - q.y) as f64).powi(2) + ((p.z - q.z) as f64).powi(2);
        -(d2 + eps * eps).sqrt()
    };

    let dim = m + 4;
    let mut mat = vec![vec![0.0f64; dim]; dim];
    for i in 0..m {
        for j in 0..m {
            mat[i][j] = phi(dedup[i].0, dedup[j].0);
            if i == j {
                mat[i][j] += reg;
            }
        }
        let p = dedup[i].0;
        mat[i][m] = 1.0;
        mat[i][m + 1] = p.x as f64;
        mat[i][m + 2] = p.y as f64;
        mat[i][m + 3] = p.z as f64;
        mat[m][i] = 1.0;
        mat[m + 1][i] = p.x as f64;
        mat[m + 2][i] = p.y as f64;
        mat[m + 3][i] = p.z as f64;
    }
    // Small negative ridge on saddle-point polynomial block keeps degenerate <4 anchor cases strictly non-singular!
    for k in m..dim {
        mat[k][k] -= 1e-6;
    }

    let mut rhs_x = vec![0.0f64; dim];
    let mut rhs_y = vec![0.0f64; dim];
    let mut rhs_z = vec![0.0f64; dim];
    for i in 0..m {
        rhs_x[i] = dedup[i].1.x as f64;
        rhs_y[i] = dedup[i].1.y as f64;
        rhs_z[i] = dedup[i].1.z as f64;
    }
    let wx = solve_linear_system(mat.clone(), rhs_x)?;
    let wy = solve_linear_system(mat.clone(), rhs_y)?;
    let wz = solve_linear_system(mat, rhs_z)?;

    let str_c = strength.clamp(0.0, 2.0) as f64;
    let mut max_disp = 0.0f32;
    let mut moved = 0usize;
    for (vi, vp) in mesh.positions.iter_mut().enumerate() {
        let zw = zone_weights.and_then(|z| z.get(vi).copied()).unwrap_or(1.0) as f64;
        if zw <= 1e-5 { continue; }
        let p = *vp;
        let mut dx = wx[m] + wx[m + 1] * p.x as f64 + wx[m + 2] * p.y as f64 + wx[m + 3] * p.z as f64;
        let mut dy = wy[m] + wy[m + 1] * p.x as f64 + wy[m + 2] * p.y as f64 + wy[m + 3] * p.z as f64;
        let mut dz = wz[m] + wz[m + 1] * p.x as f64 + wz[m + 2] * p.y as f64 + wz[m + 3] * p.z as f64;
        for i in 0..m {
            let k = phi(p, dedup[i].0);
            dx += wx[i] * k;
            dy += wy[i] * k;
            dz += wz[i] * k;
        }
        let d = Vec3::new((dx * str_c * zw) as f32, (dy * str_c * zw) as f32, (dz * str_c * zw) as f32);
        if !d.x.is_finite() || !d.y.is_finite() || !d.z.is_finite() { continue; }
        let dl = d.len();
        if dl > 1e-6 {
            *vp = p + d;
            max_disp = max_disp.max(dl);
            moved += 1;
        }
    }
    mesh.compute_normals();
    Ok(json!({
        "anchors_used": m,
        "verts_moved": moved,
        "max_disp_m": (max_disp * 10000.0).round() / 10000.0,
    }))
}

// ============================================================================
// 6. PILLAR 2B: REAL 2D → 3D TEXTURE DISPLACEMENT (`tex_displace`)
// ============================================================================

fn sample_f32_bilinear(buf: &[f32], w: usize, h: usize, u: f32, v: f32, tile: bool) -> f32 {
    if w == 0 || h == 0 || buf.len() < w * h || !u.is_finite() || !v.is_finite() { return 0.5; }
    let uu = if tile { u.rem_euclid(1.0) } else { u.clamp(0.0, 1.0) };
    let vv = if tile { v.rem_euclid(1.0) } else { v.clamp(0.0, 1.0) };
    let fx = uu * (w - 1) as f32;
    let fy = vv * (h - 1) as f32;
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = if tile { (x0 + 1) % w } else { (x0 + 1).min(w - 1) };
    let y1 = if tile { (y0 + 1) % h } else { (y0 + 1).min(h - 1) };
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let v00 = buf[y0 * w + x0];
    let v10 = buf[y0 * w + x1];
    let v01 = buf[y1 * w + x0];
    let v11 = buf[y1 * w + x1];
    (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
}

fn sample_rgba_bilinear(buf: &[u8], w: usize, h: usize, u: f32, v: f32, tile: bool) -> [f32; 4] {
    if w == 0 || h == 0 || buf.len() < w * h * 4 || !u.is_finite() || !v.is_finite() { return [0.5, 0.5, 0.5, 1.0]; }
    let uu = if tile { u.rem_euclid(1.0) } else { u.clamp(0.0, 1.0) };
    let vv = if tile { v.rem_euclid(1.0) } else { v.clamp(0.0, 1.0) };
    let fx = uu * (w - 1) as f32;
    let fy = vv * (h - 1) as f32;
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = if tile { (x0 + 1) % w } else { (x0 + 1).min(w - 1) };
    let y1 = if tile { (y0 + 1) % h } else { (y0 + 1).min(h - 1) };
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let px = |x: usize, y: usize| -> [f32; 4] {
        let o = (y * w + x) * 4;
        let a = buf[o + 3] as f32 / 255.0;
        if a > 1e-4 && a < 0.999 {
            // Unpremultiply tiny-skia premultiplied RGBA
            let inv_a = 1.0 / a;
            [(buf[o] as f32 / 255.0 * inv_a).clamp(0.0, 1.0), (buf[o + 1] as f32 / 255.0 * inv_a).clamp(0.0, 1.0), (buf[o + 2] as f32 / 255.0 * inv_a).clamp(0.0, 1.0), a]
        } else {
            [buf[o] as f32 / 255.0, buf[o + 1] as f32 / 255.0, buf[o + 2] as f32 / 255.0, a]
        }
    };
    let c00 = px(x0, y0);
    let c10 = px(x1, y0);
    let c01 = px(x0, y1);
    let c11 = px(x1, y1);
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        out[k] = (c00[k] * (1.0 - tx) + c10[k] * tx) * (1.0 - ty) + (c01[k] * (1.0 - tx) + c11[k] * tx) * ty;
    }
    out
}

/// Displace 3D mesh vertices using a 2D `TexCanvas` (`height` or tangent-space RGB `vector_disp`),
/// with optional gradient-guided adaptive local subdivision (zero T-junctions)!
#[allow(clippy::too_many_arguments)]
pub fn tex_displace_mesh(
    mesh: &mut Mesh,
    canvas: &TexCanvas,
    channel: &str,
    strength_m: f32,
    mid_level: f32,
    adaptive_subdiv: bool,
    max_levels: u32,
    grad_threshold: f32,
    mask_zone: Option<&str>,
    mask_feather: u32,
) -> Result<Value, String> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Err("tex_displace target mesh has no geometry".into());
    }
    if mesh.uvs.len() != mesh.positions.len() {
        return Err("tex_displace requires UVs on target part (call uv_unwrap first)".into());
    }
    let ch = channel.trim().to_ascii_lowercase();
    let is_vec = matches!(ch.as_str(), "vector_disp" | "vector" | "vdm" | "albedo");
    if !is_vec && !matches!(ch.as_str(), "height" | "disp" | "displacement" | "") {
        return Err(format!("unknown tex_displace channel '{channel}'; valid: height, vector_disp"));
    }

    let cw = canvas.width as usize;
    let ch_h = canvas.height as usize;
    let h_buf = &canvas.base.height;
    let tile = canvas.tile;
    let mut subdiv_tris_split = 0usize;

    // Optional adaptive local subdivision ONLY where height gradient exceeds grad_threshold!
    if adaptive_subdiv {
        let levels = max_levels.clamp(1, 2);
        let thr = grad_threshold.clamp(0.01, 0.9);
        for _ in 0..levels {
            let z_w = if let Some(zs) = mask_zone {
                Some(build_zone_weight_mask(mesh, zs, mask_feather)?)
            } else {
                None
            };
            let mut sel = vec![false; mesh.indices.len()];
            let mut any = false;
            for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
                if let Some(ref zw) = z_w {
                    if zw[a as usize] < 0.05 && zw[b as usize] < 0.05 && zw[c as usize] < 0.05 {
                        continue;
                    }
                }
                let [ua, ub, uc] = mesh.tri_uvs(a, b, c);
                let u_cen = [(ua[0] + ub[0] + uc[0]) / 3.0, (ua[1] + ub[1] + uc[1]) / 3.0];
                let grad = if is_vec {
                    let alb = canvas.base.albedo.data();
                    let s = |uv: [f32; 2]| {
                        let c = sample_rgba_bilinear(alb, cw, ch_h, uv[0], uv[1], tile);
                        Vec3::new(c[0], c[1], c[2])
                    };
                    let va = s(ua); let vb = s(ub); let vc = s(uc); let vm = s(u_cen);
                    va.dist(vb).max(vb.dist(vc)).max(vc.dist(va)).max(va.dist(vm)).max(vb.dist(vm)).max(vc.dist(vm))
                } else {
                    let ha = sample_f32_bilinear(h_buf, cw, ch_h, ua[0], ua[1], tile);
                    let hb = sample_f32_bilinear(h_buf, cw, ch_h, ub[0], ub[1], tile);
                    let hc = sample_f32_bilinear(h_buf, cw, ch_h, uc[0], uc[1], tile);
                    let hm = sample_f32_bilinear(h_buf, cw, ch_h, u_cen[0], u_cen[1], tile);
                    ha.max(hb).max(hc).max(hm) - ha.min(hb).min(hc).min(hm)
                };
                if grad >= thr {
                    sel[ti] = true;
                    any = true;
                }
            }
            if !any { break; }
            subdiv_tris_split += subdivide_selected_tris(mesh, &sel, true)?;
        }
    }

    let z_weights = if let Some(zs) = mask_zone {
        Some(build_zone_weight_mask(mesh, zs, mask_feather)?)
    } else {
        None
    };

    // Use welded smooth normals so UV seams never split open during displacement!
    let wg = WeldedGraph::build(mesh);
    mesh.ensure_normals();
    let ng = wg.gid_pos.len();
    let mut g_norm = vec![Vec3::ZERO; ng];
    let mut g_tan = vec![Vec3::ZERO; ng];
    for &[a, b, c] in &mesh.indices {
        let pa = mesh.positions[a as usize];
        let pb = mesh.positions[b as usize];
        let pc = mesh.positions[c as usize];
        let n_tri = (pb - pa).cross(pc - pa);
        let [ua, ub, uc] = mesh.tri_uvs(a, b, c);
        let du1 = ub[0] - ua[0]; let dv1 = ub[1] - ua[1];
        let du2 = uc[0] - ua[0]; let dv2 = uc[1] - ua[1];
        let det = du1 * dv2 - du2 * dv1;
        let area_w = n_tri.len();
        let t_tri = if det.abs() > 1e-8 && area_w > 1e-10 {
            (((pb - pa) * dv2 - (pc - pa) * dv1) * det.signum()).norm_or(Vec3::X) * area_w
        } else {
            Vec3::ZERO
        };
        for vi in [a as usize, b as usize, c as usize] {
            let g = wg.vert_gid[vi];
            g_norm[g] += n_tri;
            g_tan[g] += t_tri;
        }
    }
    for g in 0..ng {
        g_norm[g] = g_norm[g].norm_or(Vec3::Y);
        let t = g_tan[g] - g_norm[g] * g_tan[g].dot(g_norm[g]);
        g_tan[g] = t.norm_or(basis_from_tangent(g_norm[g]).0);
    }

    // Average displacement per welded group so seam vertices stay 100% watertight!
    let mut g_disp = vec![Vec3::ZERO; ng];
    let mut g_cnt = vec![0u32; ng];
    let alb_data = canvas.base.albedo.data();
    for vi in 0..mesh.positions.len() {
        let zw = z_weights.as_ref().and_then(|z| z.get(vi).copied()).unwrap_or(1.0);
        if zw <= 1e-5 { continue; }
        let uv = mesh.uvs[vi];
        let g = wg.vert_gid[vi];
        let n = g_norm[g];
        let dp = if is_vec {
            let rgba = sample_rgba_bilinear(alb_data, cw, ch_h, uv[0], uv[1], tile);
            let t = g_tan[g];
            let b = n.cross(t).norm_or(Vec3::Z);
            (t * (rgba[0] - mid_level) + b * (rgba[1] - mid_level) + n * (rgba[2] - mid_level)) * (strength_m * zw)
        } else {
            let hv = sample_f32_bilinear(h_buf, cw, ch_h, uv[0], uv[1], tile);
            n * ((hv - mid_level) * strength_m * zw)
        };
        g_disp[g] += dp;
        g_cnt[g] += 1;
    }

    let mut max_disp = 0.0f32;
    let mut moved = 0usize;
    for vi in 0..mesh.positions.len() {
        let g = wg.vert_gid[vi];
        if g_cnt[g] > 0 {
            let d = g_disp[g] * (1.0 / g_cnt[g] as f32);
            let dl = d.len();
            if dl > 1e-7 {
                mesh.positions[vi] += d;
                max_disp = max_disp.max(dl);
                moved += 1;
            }
        }
    }
    mesh.compute_normals();
    Ok(json!({
        "verts_displaced": moved,
        "adaptive_tris_split": subdiv_tris_split,
        "verts": mesh.positions.len(),
        "tris": mesh.indices.len(),
        "max_disp_m": (max_disp * 10000.0).round() / 10000.0,
    }))
}

// ============================================================================
// 7. PILLAR 2C: 2D MASK / POLYGON INFLATION TO 3D MESH (`inflate_2d_shape`)
// ============================================================================

/// 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012) in exact O(n)!
fn edt_1d(f: &[f32], out: &mut [f32]) {
    let n = f.len();
    if n == 0 { return; }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let r = v[k];
            let num = (f[q] + (q * q) as f32) - (f[r] + (r * r) as f32);
            let den = (2 * (q as isize - r as isize)) as f32;
            s = num / den;
            if s <= z[k] {
                if k == 0 { break; }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    let mut j = 0usize;
    for q in 0..n {
        while z[j + 1] < q as f32 {
            j += 1;
        }
        let d = q as f32 - v[j] as f32;
        out[q] = d * d + f[v[j]];
    }
}

/// Exact O(W*H) 2D Euclidean Distance Transform returning distance in grid cells from outside (`!inside`).
fn edt_2d(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let inf = 1e12f32;
    let mut g = vec![0.0f32; w * h];
    let mut col_in = vec![0.0f32; h];
    let mut col_out = vec![0.0f32; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = if inside[y * w + x] { inf } else { 0.0 };
        }
        edt_1d(&col_in, &mut col_out);
        for y in 0..h {
            g[y * w + x] = col_out[y];
        }
    }
    let mut row_out = vec![0.0f32; w];
    let mut dist = vec![0.0f32; w * h];
    for y in 0..h {
        edt_1d(&g[y * w..(y + 1) * w], &mut row_out);
        for x in 0..w {
            dist[y * w + x] = row_out[x].max(0.0).sqrt();
        }
    }
    dist
}

fn point_in_poly_2d(px: f32, py: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Inflate a 2D `TexCanvas` silhouette mask (plus optional painted height relief!) OR a 2D polygon
/// into a smooth watertight 3D mesh with planar `[0..1]` UVs and optional 3D `bend_curve`!
#[allow(clippy::too_many_arguments)]
pub fn inflate_2d_shape_mesh(
    mask_canvas: Option<&TexCanvas>,
    poly_points: Option<&[[f32; 2]]>,
    size_xy: [f32; 2],
    thickness_m: f32,
    profile: &str,
    res: usize,
    relief_m: f32,
    bend_curve: Option<&[Vec3]>,
    color: [f32; 3],
) -> Result<Mesh, String> {
    let r = res.clamp(16, 128);
    let prof = profile.trim().to_ascii_lowercase();
    if !matches!(prof.as_str(), "pillow" | "lenticular" | "flat_bevel" | "flat") {
        return Err(format!("unknown inflate_2d_shape profile '{profile}'; valid: pillow, lenticular, flat_bevel"));
    }
    let half_t = (thickness_m * 0.5).max(1e-4);
    let (w_m, h_m) = (size_xy[0].max(1e-3), size_xy[1].max(1e-3));

    // 1) Rasterize silhouette into r x r grid (with 1-cell border guaranteed outside for clean watertight rim!)
    let mut inside = vec![false; r * r];
    let mut relief = vec![0.0f32; r * r];
    let mut cell_col = vec![color; r * r];

    if let Some(canvas) = mask_canvas {
        let cw = canvas.width as usize;
        let ch = canvas.height as usize;
        let alb = canvas.base.albedo.data();
        let hbuf = &canvas.base.height;
        // Detect whether canvas uses alpha cutout OR luminance silhouette
        let any_transparent = (0..cw * ch).any(|i| alb[i * 4 + 3] < 245);
        for gy in 1..(r - 1) {
            let v = (gy as f32 + 0.5) / r as f32;
            for gx in 1..(r - 1) {
                let u = (gx as f32 + 0.5) / r as f32;
                let px = sample_rgba_bilinear(alb, cw, ch, u, v, false);
                let is_in = if any_transparent {
                    px[3] > 0.35
                } else {
                    (0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]) > 0.15
                };
                if is_in {
                    let idx = gy * r + gx;
                    inside[idx] = true;
                    let hv = sample_f32_bilinear(hbuf, cw, ch, u, v, false);
                    relief[idx] = (hv - 0.5) * relief_m;
                    if px[3] > 0.1 {
                        // Unpremultiply tiny-skia RGBA
                        let inv_a = 1.0 / px[3].max(0.05);
                        cell_col[idx] = [
                            (px[0] * inv_a).clamp(0.0, 1.0),
                            (px[1] * inv_a).clamp(0.0, 1.0),
                            (px[2] * inv_a).clamp(0.0, 1.0),
                        ];
                    }
                }
            }
        }
    } else if let Some(poly) = poly_points {
        if poly.len() < 3 {
            return Err("inflate_2d_shape polygon requires at least 3 points".into());
        }
        let mut mn_x = f32::INFINITY; let mut mx_x = f32::NEG_INFINITY;
        let mut mn_y = f32::INFINITY; let mut mx_y = f32::NEG_INFINITY;
        for &[x, y] in poly {
            mn_x = mn_x.min(x); mx_x = mx_x.max(x);
            mn_y = mn_y.min(y); mx_y = mx_y.max(y);
        }
        let span_x = (mx_x - mn_x).max(1e-5);
        let span_y = (mx_y - mn_y).max(1e-5);
        let pad = 0.05;
        for gy in 1..(r - 1) {
            let v = (gy as f32 + 0.5) / r as f32;
            let py = mx_y - ((v - pad) / (1.0 - 2.0 * pad)) * span_y;
            for gx in 1..(r - 1) {
                let u = (gx as f32 + 0.5) / r as f32;
                let px = mn_x + ((u - pad) / (1.0 - 2.0 * pad)) * span_x;
                if point_in_poly_2d(px, py, poly) {
                    inside[gy * r + gx] = true;
                }
            }
        }
    } else {
        return Err("inflate_2d_shape requires either 'mask_canvas' or 'points' polygon".into());
    }

    if !inside.iter().any(|&b| b) {
        return Err("inflate_2d_shape mask/polygon produced 0 interior pixels".into());
    }

    // 2) Exact O(R²) Euclidean Distance Transform
    let dist = edt_2d(&inside, r, r);
    let max_d = dist.iter().copied().fold(0.0f32, f32::max).max(1.0);

    // 3) Evaluate profile thickness z(x, y) at grid corners (r+1 x r+1)
    let gw = r + 1;
    let mut corner_in = vec![false; gw * gw];
    let mut corner_z = vec![0.0f32; gw * gw];
    let mut corner_col = vec![color; gw * gw];
    for cy in 0..gw {
        for cx in 0..gw {
            let mut sum_d = 0.0f32;
            let mut sum_rel = 0.0f32;
            let mut sum_c = [0.0f32; 3];
            let mut cnt_in = 0u32;
            for dy in [0isize, -1] {
                for dx in [0isize, -1] {
                    let gx = cx as isize + dx;
                    let gy = cy as isize + dy;
                    if gx >= 0 && gx < r as isize && gy >= 0 && gy < r as isize {
                        let idx = gy as usize * r + gx as usize;
                        if inside[idx] {
                            cnt_in += 1;
                            sum_d += dist[idx];
                            sum_rel += relief[idx];
                            sum_c[0] += cell_col[idx][0];
                            sum_c[1] += cell_col[idx][1];
                            sum_c[2] += cell_col[idx][2];
                        }
                    }
                }
            }
            if cnt_in > 0 {
                let ci = cy * gw + cx;
                corner_in[ci] = true;
                let inv = 1.0 / cnt_in as f32;
                corner_col[ci] = [sum_c[0] * inv, sum_c[1] * inv, sum_c[2] * inv];
                // Boundary corners (cnt_in < 4) pinch smoothly toward 0 so front & back join seamlessly!
                if cnt_in < 4 {
                    corner_z[ci] = 0.0;
                } else {
                    let dn = ((sum_d * inv) / max_d).clamp(0.0, 1.0);
                    let prof_w = match prof.as_str() {
                        "lenticular" => (dn * std::f32::consts::FRAC_PI_2).sin().powf(0.75),
                        "flat_bevel" | "flat" => smoothstep(0.0, 0.25, dn),
                        _ => (1.0 - (1.0 - dn) * (1.0 - dn)).max(0.0).sqrt(), // pillow dome
                    };
                    corner_z[ci] = (half_t * prof_w + sum_rel * inv).max(1e-4);
                }
            }
        }
    }

    // 4) Build watertight mesh: front vertices, back vertices (shared on zero-thickness perimeter!)
    let mut mesh = Mesh::new();
    mesh.flat_shading = false;
    let mut front_vid: Vec<Option<u32>> = vec![None; gw * gw];
    let mut back_vid: Vec<Option<u32>> = vec![None; gw * gw];

    for cy in 0..gw {
        let v = cy as f32 / r as f32;
        let wy = (0.5 - v) * h_m;
        for cx in 0..gw {
            let ci = cy * gw + cx;
            if !corner_in[ci] { continue; }
            let u = cx as f32 / r as f32;
            let wx = (u - 0.5) * w_m;
            let z = corner_z[ci];
            let col = corner_col[ci];
            let fid = mesh.add_vert(Vec3::new(wx, wy, z), col);
            mesh.uvs.push([u, v]);
            front_vid[ci] = Some(fid);
            if z > 1e-6 {
                let bid = mesh.add_vert(Vec3::new(wx, wy, -z), col);
                mesh.uvs.push([u, v]);
                back_vid[ci] = Some(bid);
            } else {
                // Perimeter vertex shared by front & back -> 100% watertight zero-gap edge!
                back_vid[ci] = Some(fid);
            }
        }
    }

    for gy in 0..r {
        for gx in 0..r {
            if !inside[gy * r + gx] { continue; }
            let c00 = gy * gw + gx;
            let c10 = gy * gw + (gx + 1);
            let c11 = (gy + 1) * gw + (gx + 1);
            let c01 = (gy + 1) * gw + gx;
            if let (Some(f00), Some(f10), Some(f11), Some(f01)) = (front_vid[c00], front_vid[c10], front_vid[c11], front_vid[c01]) {
                // Front (+Z) CCW
                mesh.add_quad(f00, f01, f11, f10);
                if let (Some(b00), Some(b10), Some(b11), Some(b01)) = (back_vid[c00], back_vid[c10], back_vid[c11], back_vid[c01]) {
                    // Skip coplanar reversed double-face on zero-thickness 1-cell tips where all 4 corners share front==back!
                    if !(b00 == f00 && b10 == f10 && b11 == f11 && b01 == f01) {
                        mesh.add_quad(b00, b10, b11, b01);
                    }
                }
            }
        }
    }

    // Gentle 2-pass perimeter smoothing to soften pixel stair-stepping on curves
    let wg = WeldedGraph::build(&mesh);
    let mut cur = wg.gid_pos.clone();
    for _ in 0..2 {
        let prev = cur.clone();
        for g in 0..wg.gid_pos.len() {
            if wg.adj[g].is_empty() { continue; }
            let mut avg = Vec3::ZERO;
            for &nb in &wg.adj[g] { avg += prev[nb]; }
            avg = avg * (1.0 / wg.adj[g].len() as f32);
            // Smooth XY slightly on silhouette boundary (z == 0) and Z softly inside
            let is_rim = prev[g].z.abs() < 1e-5;
            if is_rim {
                cur[g] = Vec3::new(prev[g].x * 0.55 + avg.x * 0.45, prev[g].y * 0.55 + avg.y * 0.45, 0.0);
            } else {
                cur[g] = Vec3::new(prev[g].x, prev[g].y, prev[g].z * 0.7 + avg.z * 0.3);
            }
        }
    }
    for vi in 0..mesh.positions.len() {
        mesh.positions[vi] = cur[wg.vert_gid[vi]];
    }

    // 5) Optional 3D bend_curve spine warp!
    if let Some(curve) = bend_curve {
        if curve.len() >= 2 {
            let m = curve.len();
            let eval_curve = |t: f32| -> (Vec3, Vec3) {
                let u = t.clamp(0.0, 1.0);
                let pos = if m == 2 {
                    curve[0].lerp(curve[1], u)
                } else {
                    let sc = u * (m - 1) as f32;
                    let seg = (sc.floor() as usize).min(m - 2);
                    let lt = sc - seg as f32;
                    catmull_rom_vec3(curve[seg.saturating_sub(1)], curve[seg], curve[seg + 1], curve[(seg + 2).min(m - 1)], lt)
                };
                let eps = 0.01;
                let u0 = (u - eps).max(0.0);
                let u1 = (u + eps).min(1.0);
                let p0 = if m == 2 {
                    curve[0].lerp(curve[1], u0)
                } else {
                    let sc = u0 * (m - 1) as f32;
                    let seg = (sc.floor() as usize).min(m - 2);
                    catmull_rom_vec3(curve[seg.saturating_sub(1)], curve[seg], curve[seg + 1], curve[(seg + 2).min(m - 1)], sc - seg as f32)
                };
                let p1 = if m == 2 {
                    curve[0].lerp(curve[1], u1)
                } else {
                    let sc = u1 * (m - 1) as f32;
                    let seg = (sc.floor() as usize).min(m - 2);
                    catmull_rom_vec3(curve[seg.saturating_sub(1)], curve[seg], curve[seg + 1], curve[(seg + 2).min(m - 1)], sc - seg as f32)
                };
                (pos, (p1 - p0).norm_or(Vec3::X))
            };
            // Build twist-free parallel-transport Bishop frames along bend_curve (no 90° vertical-tangent flip!)
            let n_frames = 64usize;
            let mut f_pos = Vec::with_capacity(n_frames + 1);
            let mut f_tan = Vec::with_capacity(n_frames + 1);
            let mut f_y = Vec::with_capacity(n_frames + 1);
            let mut f_z = Vec::with_capacity(n_frames + 1);
            let (p0, t0) = eval_curve(0.0);
            let up0 = if t0.y.abs() > 0.92 { Vec3::Z } else { Vec3::Y };
            let mut cur_z = t0.cross(up0).norm_or(Vec3::Z);
            let mut cur_y = cur_z.cross(t0).norm_or(Vec3::Y);
            let mut prev_t = t0;
            f_pos.push(p0); f_tan.push(t0); f_y.push(cur_y); f_z.push(cur_z);
            for fi in 1..=n_frames {
                let (cp, tang) = eval_curve(fi as f32 / n_frames as f32);
                let q = Quat::from_to_rotation(prev_t, tang);
                cur_y = q.rot_vec(cur_y);
                cur_y = (cur_y - tang * cur_y.dot(tang)).norm_or(cur_y);
                cur_z = tang.cross(cur_y).norm_or(cur_z);
                prev_t = tang;
                f_pos.push(cp); f_tan.push(tang); f_y.push(cur_y); f_z.push(cur_z);
            }
            for vp in &mut mesh.positions {
                let t = (vp.x / w_m + 0.5).clamp(0.0, 1.0);
                let sc = t * n_frames as f32;
                let idx = (sc.floor() as usize).min(n_frames - 1);
                let frac = sc - idx as f32;
                let cp = f_pos[idx].lerp(f_pos[idx + 1], frac);
                let bitan_y = f_y[idx].lerp(f_y[idx + 1], frac).norm_or(f_y[idx]);
                let normal_z = f_z[idx].lerp(f_z[idx + 1], frac).norm_or(f_z[idx]);
                *vp = cp + bitan_y * vp.y + normal_z * vp.z;
            }
        }
    }

    mesh.compute_normals();
    Ok(mesh)
}

// ============================================================================
// 8. PILLAR 4A: GUIDE-DRIVEN LAYERED HAIR & FUR GROOM (`hair_groom`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct HairGuide {
    pub points: Vec<Vec3>,
    pub width: f32,
    pub clump: f32,
    pub layers: u32,
    pub curl: f32,
}

#[inline]
fn det_rand(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 33) as u32) as f32 / (u32::MAX as f32)
}

/// Generate layered, scalp-rooted hair cards or tapered tubes interpolated from guide curves!
#[allow(clippy::too_many_arguments)]
pub fn build_hair_groom_mesh(
    scalp_mesh: &Mesh,
    scalp_zone: Option<&str>,
    guides: &[HairGuide],
    card_count: usize,
    use_tubes: bool,
    segments: usize,
    gravity: f32,
    flyaways: f32,
    seed: u64,
    root_color: [f32; 3],
    tip_color: [f32; 3],
) -> Result<(Mesh, usize), String> {
    if guides.is_empty() {
        return Err("hair_groom requires at least 1 guide curve".into());
    }
    if scalp_mesh.indices.is_empty() {
        return Err("hair_groom scalp_part has no geometry".into());
    }
    let bvh = MeshBvh::build(scalp_mesh);
    let scalp_center = scalp_mesh.bbox().center();
    let count = card_count.clamp(4, 1200);
    let segs = segments.clamp(3, 24);
    let grav = gravity.clamp(0.0, 2.0);
    let fly_ratio = flyaways.clamp(0.0, 0.5);

    // Pre-resample every guide into `segs + 1` points anchored to scalp surface, storing offsets relative to guide root!
    struct ResampledGuide {
        root: Vec3,
        root_n: Vec3,
        offsets: Vec<Vec3>, // offset[k] = pt[k] - root
        width: f32,
        clump: f32,
        layers: u32,
        curl: f32,
    }
    let mut rguides: Vec<ResampledGuide> = Vec::with_capacity(guides.len());
    for g in guides {
        if g.points.len() < 2 {
            return Err("each hair_groom guide requires at least 2 points".into());
        }
        let mut pts = Vec::with_capacity(segs + 1);
        let m = g.points.len();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let p = if m == 2 {
                g.points[0].lerp(g.points[1], u)
            } else {
                let sc = u * (m - 1) as f32;
                let seg = (sc.floor() as usize).min(m - 2);
                catmull_rom_vec3(
                    g.points[seg.saturating_sub(1)],
                    g.points[seg],
                    g.points[seg + 1],
                    g.points[(seg + 2).min(m - 1)],
                    sc - seg as f32,
                )
            };
            pts.push(p);
        }
        let (root_p, root_n) = bvh.closest(pts[0])
            .map(|(_, cp, cn, _)| (cp, cn.norm_or(Vec3::Y)))
            .unwrap_or((pts[0], Vec3::Y));
        let root_shift = root_p - pts[0];
        let offsets: Vec<Vec3> = pts.iter().enumerate().map(|(k, &p)| {
            let w_shift = 1.0 - (k as f32 / segs as f32) * 0.4;
            (p + root_shift * w_shift) - root_p
        }).collect();
        rguides.push(ResampledGuide {
            root: root_p,
            root_n,
            offsets,
            width: g.width.max(0.002),
            clump: g.clump.clamp(0.0, 1.0),
            layers: g.layers.clamp(1, 5),
            curl: g.curl.clamp(0.0, 0.25),
        });
    }

    // Collect candidate scalp vertices if scalp_zone is set
    let zone_pts: Vec<Vec3> = if let Some(zn) = scalp_zone {
        if let Some(vs) = scalp_mesh.zones.get(zn) {
            vs.iter().filter_map(|&vi| scalp_mesh.positions.get(vi as usize).copied()).collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let mut mesh = Mesh::new();
    mesh.flat_shading = false;
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut strands_built = 0usize;

    for si in 0..count {
        let is_flyaway = det_rand(&mut rng) < fly_ratio;
        // Pick primary guide (round-robin + random jitter so every guide gets coverage)
        let primary_gi = si % rguides.len();
        let pg = &rguides[primary_gi];

        // Pick scalp root position either from scalp_zone or jittered around guide root (snapped to scalp BVH!)
        let raw_root = if !zone_pts.is_empty() && det_rand(&mut rng) < 0.65 {
            let idx = (det_rand(&mut rng) * zone_pts.len() as f32) as usize % zone_pts.len();
            zone_pts[idx]
        } else {
            let spread = (pg.width * 1.65).max(0.015);
            let (t1, t2) = basis_from_tangent(pg.root_n);
            let r_ang = det_rand(&mut rng) * std::f32::consts::TAU;
            let r_rad = det_rand(&mut rng).sqrt() * spread;
            pg.root + (t1 * r_ang.cos() + t2 * r_ang.sin()) * r_rad
        };
        let (root_p, root_n) = bvh.closest(raw_root)
            .map(|(_, cp, cn, _)| (cp, cn.norm_or(Vec3::Y)))
            .unwrap_or((pg.root, pg.root_n));

        // IDW blend offsets from nearest guides (clamped to closest 3 guides for sharp directional flow)
        let mut weights: Vec<(usize, f32)> = rguides.iter().enumerate().map(|(gi, g)| {
            let d = root_p.dist(g.root);
            (gi, 1.0 / (d * d + 0.0015))
        }).collect();
        weights.sort_by(|a, b| b.1.total_cmp(&a.1));
        weights.truncate(3);
        let wsum: f32 = weights.iter().map(|(_, w)| *w).sum::<f32>().max(1e-8);
        let nearest_gi = weights[0].0;
        let ng = &rguides[nearest_gi];

        // Layer depth offset (0 = base hugging scalp, 1..layers-1 = lifted outer volume layers)
        let layer_idx = if is_flyaway { ng.layers } else { (si / rguides.len()) as u32 % ng.layers };
        let layer_lift = (layer_idx as f32) * (ng.width * 0.22).clamp(0.0015, 0.012);
        let strand_w = if is_flyaway {
            ng.width * (0.28 + 0.22 * det_rand(&mut rng))
        } else {
            ng.width * (0.72 + 0.56 * det_rand(&mut rng))
        };
        let len_scale = 0.85 + 0.30 * det_rand(&mut rng);
        let curl_phase = det_rand(&mut rng) * std::f32::consts::TAU;
        let fly_jitter = if is_flyaway {
            Vec3::new((det_rand(&mut rng) - 0.5) * 0.03, (det_rand(&mut rng) - 0.5) * 0.015, (det_rand(&mut rng) - 0.5) * 0.03)
        } else {
            Vec3::ZERO
        };

        // Build centerline spine points (strictly rooted at root_p - tiny 1mm embed so zero floating roots!)
        let mut spine: Vec<Vec3> = Vec::with_capacity(segs + 1);
        for k in 0..=segs {
            let v = k as f32 / segs as f32;
            let mut off = Vec3::ZERO;
            for &(gi, w) in &weights {
                off += rguides[gi].offsets[k] * (w / wsum);
            }
            // Apply clumping toward nearest guide tip
            let clump_t = ng.clump * v * v * (if is_flyaway { 0.2 } else { 0.85 });
            let nearest_pt = ng.root + ng.offsets[k];
            let mut pt = root_p + off * len_scale;
            pt = pt.lerp(nearest_pt, clump_t);
            // Layer volume lift (fades at root so root stays buried cleanly in scalp!)
            let lift_w = (v * 3.0).min(1.0);
            pt += root_n * (layer_lift * lift_w - 0.0015 * (1.0 - lift_w));
            // Gravity droop
            let approx_len = off.len();
            pt.y -= grav * 0.14 * approx_len * v * v;
            // Optional curl / wave + flyaway stray offset
            if ng.curl > 1e-4 {
                let (c1, c2) = basis_from_tangent(root_n);
                let ang = v * std::f32::consts::TAU * 2.5 + curl_phase;
                pt += (c1 * ang.cos() + c2 * ang.sin()) * (ng.curl * v);
            }
            pt += fly_jitter * v;
            // Keep non-root segments from penetrating deep inside scalp head (MeshBvh::closest returns linear distance!)
            if k > 0 {
                if let Some((d, cp, cn, _)) = bvh.closest(pt) {
                    if (pt - cp).dot(cn) < 0.001 && d < 0.02 {
                        pt = cp + cn * (0.002 + layer_lift * 0.5);
                    }
                }
            }
            spine.push(pt);
        }

        // Emit either oriented Hair Card ribbon OR tapered 4-sided tube!
        let base_v = mesh.positions.len() as u32;
        if !use_tubes {
            for k in 0..=segs {
                let v = k as f32 / segs as f32;
                let tang = if k == 0 {
                    (spine[1] - spine[0]).norm_or(Vec3::new(0.0, -1.0, 0.0))
                } else if k == segs {
                    (spine[segs] - spine[segs - 1]).norm_or(Vec3::new(0.0, -1.0, 0.0))
                } else {
                    (spine[k + 1] - spine[k - 1]).norm_or(Vec3::new(0.0, -1.0, 0.0))
                };
                // Card normal faces outward away from scalp center!
                let out_dir = (spine[k] - scalp_center).norm_or(root_n);
                let side = tang.cross(out_dir).norm_or(basis_from_tangent(tang).0);
                // Smooth root-to-tip width taper (full near mid, pointed tip)
                let taper = (1.0 - v.powf(1.8)).max(0.06) * (0.65 + 0.35 * (v * 4.0).min(1.0));
                let hw = strand_w * 0.5 * taper;
                let col = [
                    root_color[0] + (tip_color[0] - root_color[0]) * v,
                    root_color[1] + (tip_color[1] - root_color[1]) * v,
                    root_color[2] + (tip_color[2] - root_color[2]) * v,
                ];
                // 3-vertex cross section with subtle V-arch curvature so cards read volumetric from side angles!
                let arch = out_dir * (hw * 0.22);
                mesh.add_vert(spine[k] - side * hw, col);
                mesh.uvs.push([0.0, v]);
                mesh.add_vert(spine[k] + arch, col);
                mesh.uvs.push([0.5, v]);
                mesh.add_vert(spine[k] + side * hw, col);
                mesh.uvs.push([1.0, v]);
            }
            for k in 0..segs {
                let r0 = base_v + (k * 3) as u32;
                let r1 = base_v + ((k + 1) * 3) as u32;
                mesh.add_quad(r0, r0 + 1, r1 + 1, r1);
                mesh.add_quad(r0 + 1, r0 + 2, r1 + 2, r1 + 1);
            }
        } else {
            let sides = 4usize;
            let mut prev_t = (spine[1] - spine[0]).norm_or(Vec3::new(0.0, -1.0, 0.0));
            let (mut b1, mut b2) = basis_from_tangent(prev_t);
            for k in 0..=segs {
                let v = k as f32 / segs as f32;
                let tang = if k == 0 {
                    (spine[1] - spine[0]).norm_or(Vec3::new(0.0, -1.0, 0.0))
                } else if k == segs {
                    (spine[segs] - spine[segs - 1]).norm_or(Vec3::new(0.0, -1.0, 0.0))
                } else {
                    (spine[k + 1] - spine[k - 1]).norm_or(Vec3::new(0.0, -1.0, 0.0))
                };
                if k > 0 {
                    let q = Quat::from_to_rotation(prev_t, tang);
                    b1 = q.rot_vec(b1);
                    b1 = (b1 - tang * b1.dot(tang)).norm_or(b1);
                    b2 = tang.cross(b1).norm_or(b2);
                    prev_t = tang;
                }
                let taper = (1.0 - v.powf(1.6)).max(0.04);
                let rad = strand_w * 0.32 * taper;
                let col = [
                    root_color[0] + (tip_color[0] - root_color[0]) * v,
                    root_color[1] + (tip_color[1] - root_color[1]) * v,
                    root_color[2] + (tip_color[2] - root_color[2]) * v,
                ];
                for s in 0..=sides {
                    let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
                    let off = (b1 * ang.cos() + b2 * ang.sin()) * rad;
                    mesh.add_vert(spine[k] + off, col);
                    mesh.uvs.push([s as f32 / sides as f32, v]);
                }
            }
            let ring_n = (sides + 1) as u32;
            for k in 0..segs {
                let r0 = base_v + (k as u32) * ring_n;
                let r1 = base_v + ((k + 1) as u32) * ring_n;
                for s in 0..sides as u32 {
                    mesh.add_quad(r0 + s, r0 + s + 1, r1 + s + 1, r1 + s);
                }
            }
        }
        strands_built += 1;
    }

    mesh.compute_normals();
    Ok((mesh, strands_built))
}

// ============================================================================
// 9. PILLAR 4B: ZERO-CLIPPING GARMENT FITTING & PBD DRAPING (`cloth_fit`)
// ============================================================================

/// Fit a garment/armor mesh onto one or more target body meshes with zero clipping,
/// configurable clearance (`offset_mm`), PBD gravity+spring draping (`drape_steps`), and pinning!
#[allow(clippy::too_many_arguments)]
pub fn cloth_fit_mesh(
    garment: &mut Mesh,
    target_merged: &Mesh,
    offset_mm: f32,
    stiffness: f32,
    drape_steps: usize,
    gravity: f32,
    pin_zone: Option<&str>,
    pin_top_pct: f32,
) -> Result<Value, String> {
    if garment.positions.is_empty() || garment.indices.is_empty() {
        return Err("cloth_fit garment mesh has no geometry".into());
    }
    if target_merged.indices.is_empty() {
        return Err("cloth_fit target mesh has no geometry".into());
    }
    let offset_m = (offset_mm * 0.001).clamp(0.0002, 0.15);
    let stiff = stiffness.clamp(0.05, 0.99);
    let steps = drape_steps.min(120);
    let bvh = MeshBvh::build(target_merged);

    let wg = WeldedGraph::build(garment);
    let ng = wg.gid_pos.len();
    let mut pos = wg.gid_pos.clone();
    let mut prev_pos = pos.clone();

    // Determine pinned vertices (explicit pin_zone OR top % band of garment so clothes don't fall off!)
    let mut pinned = vec![false; ng];
    if let Some(pz) = pin_zone {
        let zw = build_zone_weight_mask(garment, pz, 0)?;
        for (vi, &w) in zw.iter().enumerate() {
            if w > 0.5 { pinned[wg.vert_gid[vi]] = true; }
        }
    } else if steps > 0 && pin_top_pct > 1e-4 {
        let gbb = garment.bbox();
        let y_cut = gbb.max.y - gbb.size().y * pin_top_pct.clamp(0.0, 0.5);
        for g in 0..ng {
            if pos[g].y >= y_cut {
                pinned[g] = true;
            }
        }
    }

    // Build structural edges + bending (2-hop opposite) springs with rest lengths
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    let mut struct_edges: Vec<(usize, usize, f32)> = Vec::new();
    let mut edge_opps: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for &[a, b, c] in &garment.indices {
        let ga = wg.vert_gid[a as usize];
        let gb = wg.vert_gid[b as usize];
        let gc = wg.vert_gid[c as usize];
        for (u, v, opp) in [(ga, gb, gc), (gb, gc, ga), (gc, ga, gb)] {
            if u == v { continue; }
            let k = if u < v { (u, v) } else { (v, u) };
            if edge_set.insert(k) {
                struct_edges.push((k.0, k.1, pos[k.0].dist(pos[k.1])));
            }
            edge_opps.entry(k).or_default().push(opp);
        }
    }
    let mut bend_edges: Vec<(usize, usize, f32)> = Vec::new();
    for opps in edge_opps.values() {
        if opps.len() == 2 && opps[0] != opps[1] {
            let (u, v) = (opps[0], opps[1]);
            bend_edges.push((u, v, pos[u].dist(pos[v])));
        }
    }

    // Helper: resolve penetration against target BVH so signed_distance >= offset_m
    // Uses exact distance gradient (*p - cp) when outside to avoid convex-corner normal flips!
    let push_out = |p: &mut Vec3| -> bool {
        let (sd, _) = bvh.signed_distance(*p);
        if sd < offset_m {
            if let Some((_, cp, cn, _)) = bvh.closest(*p) {
                let cn_u = cn.norm_or(Vec3::Y);
                let out_dir = if sd >= 0.0 {
                    let d = *p - cp;
                    if d.len_sq() > 1e-12 { d.norm() } else { cn_u }
                } else {
                    let d = cp - *p;
                    if d.len_sq() > 1e-12 && d.dot(cn_u) > 0.1 {
                        d.norm()
                    } else {
                        cn_u
                    }
                };
                *p = cp + out_dir * offset_m;
                return true;
            }
        }
        false
    };

    // Pass 1: Initial collision projection
    let mut initial_clips = 0usize;
    for g in 0..ng {
        if push_out(&mut pos[g]) {
            initial_clips += 1;
        }
    }
    prev_pos.copy_from_slice(&pos);

    // Pass 2: PBD gravity + stretch/bend stiffness + collision draping
    let g_step = Vec3::new(0.0, -gravity.clamp(0.0, 0.25), 0.0);
    let damp = 0.86f32;
    let bend_k = (stiff * 0.55).clamp(0.02, 0.8);
    for _ in 0..steps {
        for g in 0..ng {
            if pinned[g] { continue; }
            let vel = (pos[g] - prev_pos[g]) * damp;
            prev_pos[g] = pos[g];
            pos[g] = pos[g] + vel + g_step;
        }
        // Constraint solver (3 sub-iterations)
        for _ in 0..3 {
            for &(u, v, rest_l) in &struct_edges {
                let d = pos[v] - pos[u];
                let len = d.len();
                if len < 1e-7 { continue; }
                let diff = (len - rest_l) / len;
                let corr = d * (diff * stiff);
                match (pinned[u], pinned[v]) {
                    (false, false) => { pos[u] += corr * 0.5; pos[v] -= corr * 0.5; }
                    (true, false) => { pos[v] -= corr; }
                    (false, true) => { pos[u] += corr; }
                    (true, true) => {}
                }
            }
            for &(u, v, rest_l) in &bend_edges {
                let d = pos[v] - pos[u];
                let len = d.len();
                if len < 1e-7 { continue; }
                let diff = (len - rest_l) / len;
                let corr = d * (diff * bend_k);
                match (pinned[u], pinned[v]) {
                    (false, false) => { pos[u] += corr * 0.5; pos[v] -= corr * 0.5; }
                    (true, false) => { pos[v] -= corr; }
                    (false, true) => { pos[u] += corr; }
                    (true, true) => {}
                }
            }
            for g in 0..ng {
                push_out(&mut pos[g]);
            }
        }
    }

    // Pass 3: Guaranteed final zero-clipping safety projection
    let mut final_pushes = 0usize;
    let mut min_clearance_m = f32::INFINITY;
    for g in 0..ng {
        if push_out(&mut pos[g]) { final_pushes += 1; }
        let (sd, _) = bvh.signed_distance(pos[g]);
        min_clearance_m = min_clearance_m.min(sd);
    }

    for vi in 0..garment.positions.len() {
        garment.positions[vi] = pos[wg.vert_gid[vi]];
    }
    garment.compute_normals();
    Ok(json!({
        "initial_clipped_verts": initial_clips,
        "drape_steps": steps,
        "pinned_verts": pinned.iter().filter(|&&b| b).count(),
        "final_safety_pushes": final_pushes,
        "min_clearance_mm": (min_clearance_m * 1000.0 * 100.0).round() / 100.0,
    }))
}
