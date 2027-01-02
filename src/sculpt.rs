use crate::math::{Aabb, Vec3, closest_on_segment, fbm3, lerp_color, smoothstep};
use crate::mesh::Mesh;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Falloff {
    Smooth,
    Gaussian,
    Linear,
    Sharp,
    Sphere,
    Constant,
}

impl Falloff {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "gauss" | "gaussian" => Self::Gaussian,
            "linear" | "lin" => Self::Linear,
            "sharp" | "pinch" => Self::Sharp,
            "sphere" | "round" => Self::Sphere,
            "const" | "constant" | "flat" => Self::Constant,
            _ => Self::Smooth,
        }
    }
    #[inline]
    pub fn eval(self, dist: f32, radius: f32) -> f32 {
        if radius <= 1e-6 || dist >= radius {
            return 0.0;
        }
        let u = (dist / radius).clamp(0.0, 1.0);
        match self {
            Falloff::Smooth => {
                let t = 1.0 - u;
                t * t * (3.0 - 2.0 * t)
            }
            Falloff::Gaussian => (-3.5 * u * u).exp() * (1.0 - u * u).max(0.0),
            Falloff::Linear => 1.0 - u,
            Falloff::Sharp => (1.0 - u).powi(3),
            Falloff::Sphere => (1.0 - u * u).max(0.0).sqrt(),
            Falloff::Constant => 1.0,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BrushMask {
    /// Optional Y height window [min, max]
    pub y_range: Option<[f32; 2]>,
    /// Optional X window [min, max]
    pub x_range: Option<[f32; 2]>,
    /// Optional Z window [min, max]
    pub z_range: Option<[f32; 2]>,
    /// Optional axis symmetry mirror ('x', 'y', 'z')
    pub sym: Option<char>,
    /// Optional per-vertex semantic zone weight mask in `[0.0, 1.0]` (feathered at zone boundaries)
    #[serde(skip)]
    pub vert_weights: Option<Vec<f32>>,
}

impl BrushMask {
    fn allowed(&self, p: Vec3) -> bool {
        if let Some([lo, hi]) = self.y_range {
            if p.y < lo || p.y > hi {
                return false;
            }
        }
        if let Some([lo, hi]) = self.x_range {
            if p.x < lo || p.x > hi {
                return false;
            }
        }
        if let Some([lo, hi]) = self.z_range {
            if p.z < lo || p.z > hi {
                return false;
            }
        }
        true
    }
    #[inline]
    pub fn vert_weight(&self, vi: usize, p: Vec3) -> f32 {
        if !self.allowed(p) {
            return 0.0;
        }
        if let Some(ref vw) = self.vert_weights {
            vw.get(vi).copied().unwrap_or(0.0).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
    fn sym_centers(&self, pos: Vec3) -> Vec<Vec3> {
        if let Some(ax) = self.sym {
            let m = pos.mirror_axis(ax);
            if m.dist(pos) > 1e-4 {
                return vec![pos, m];
            }
        }
        vec![pos]
    }
}

/// Grab/pull brush with smooth falloff (like Blender Grab brush)
pub fn brush_grab(mesh: &mut Mesh, pos: Vec3, radius: f32, delta: Vec3, falloff: Falloff, mask: &BrushMask) -> usize {
    let mut changed = 0;
    let centers = mask.sym_centers(pos);
    let deltas: Vec<Vec3> = centers
        .iter()
        .enumerate()
        .map(|(i, _)| if i == 1 { delta.mirror_axis(mask.sym.unwrap_or('x')) } else { delta })
        .collect();
    for (vi, p) in mesh.positions.iter_mut().enumerate() {
        let zw = mask.vert_weight(vi, *p);
        if zw <= 1e-5 {
            continue;
        }
        let mut total_d = Vec3::ZERO;
        let mut max_w = 0.0f32;
        for (i, &c) in centers.iter().enumerate() {
            let w = falloff.eval(p.dist(c), radius);
            if w > max_w {
                max_w = w;
                total_d = deltas[i] * (w * zw);
            }
        }
        if max_w * zw > 1e-5 {
            *p += total_d;
            changed += 1;
        }
    }
    mesh.compute_normals();
    changed
}

/// Inflate / deflate along vertex normals (positive = puff out, negative = push in)
pub fn brush_inflate(mesh: &mut Mesh, pos: Vec3, radius: f32, amount: f32, falloff: Falloff, mask: &BrushMask) -> usize {
    mesh.ensure_normals();
    let mut changed = 0;
    let centers = mask.sym_centers(pos);
    let normals = mesh.normals.clone();
    for (i, p) in mesh.positions.iter_mut().enumerate() {
        let zw = mask.vert_weight(i, *p);
        if zw <= 1e-5 {
            continue;
        }
        let mut w = 0.0f32;
        for &c in &centers {
            w = w.max(falloff.eval(p.dist(c), radius));
        }
        w *= zw;
        if w > 1e-5 {
            *p += normals[i] * (amount * w);
            changed += 1;
        }
    }
    mesh.compute_normals();
    changed
}

/// Laplacian (or optional Taubin) smoothing inside brush radius (or entire mesh if radius <= 0).
/// Uses position-welded topological adjacency so flat-shaded / split-vertex meshes smooth cleanly without
/// seam splitting or stuck corners, and genuinely shrinks spikes proportionally to `lambda` & `iters`.
pub fn brush_smooth(
    mesh: &mut Mesh,
    pos: Vec3,
    radius: f32,
    iters: u32,
    lambda: f32,
    taubin: bool,
    falloff: Falloff,
    mask: &BrushMask,
) -> usize {
    let nv = mesh.positions.len();
    if nv == 0 {
        return 0;
    }
    // Build welded-position groups so split corners/UV seams share full 1-ring neighborhood and never crack apart!
    let bb = mesh.bbox();
    let eps = (bb.size().len() * 1e-5).clamp(1e-6, 1e-4);
    let inv_eps = 1.0 / eps;
    let mut key_to_gid: std::collections::HashMap<(i64, i64, i64), usize> = std::collections::HashMap::new();
    let mut vert_gid = vec![0usize; nv];
    let mut gid_pos: Vec<Vec3> = Vec::new();
    let mut gid_cnt: Vec<u32> = Vec::new();
    for (i, &p) in mesh.positions.iter().enumerate() {
        let k = (
            (p.x as f64 * inv_eps as f64).round() as i64,
            (p.y as f64 * inv_eps as f64).round() as i64,
            (p.z as f64 * inv_eps as f64).round() as i64,
        );
        let gid = *key_to_gid.entry(k).or_insert_with(|| {
            let id = gid_pos.len();
            gid_pos.push(Vec3::ZERO);
            gid_cnt.push(0);
            id
        });
        vert_gid[i] = gid;
        gid_pos[gid] += p;
        gid_cnt[gid] += 1;
    }
    let ng = gid_pos.len();
    for g in 0..ng {
        gid_pos[g] = gid_pos[g] * (1.0 / gid_cnt[g].max(1) as f32);
    }
    let mut gadj: Vec<Vec<usize>> = vec![Vec::new(); ng];
    for &[a, b, c] in &mesh.indices {
        let ga = vert_gid[a as usize];
        let gb = vert_gid[b as usize];
        let gc = vert_gid[c as usize];
        for (u, v) in [(ga, gb), (gb, gc), (gc, ga)] {
            if u != v {
                if !gadj[u].contains(&v) { gadj[u].push(v); }
                if !gadj[v].contains(&u) { gadj[v].push(u); }
            }
        }
    }

    let global = radius <= 0.0;
    let centers = mask.sym_centers(pos);
    let mut gweights = vec![0.0f32; ng];
    let mut g_zw = vec![0.0f32; ng];
    if let Some(ref vw) = mask.vert_weights {
        for (vi, &gid) in vert_gid.iter().enumerate() {
            g_zw[gid] = g_zw[gid].max(vw.get(vi).copied().unwrap_or(0.0).clamp(0.0, 1.0));
        }
    } else {
        g_zw.fill(1.0);
    }
    for g in 0..ng {
        let p = gid_pos[g];
        if !mask.allowed(p) || g_zw[g] <= 1e-5 { continue; }
        gweights[g] = if global {
            g_zw[g]
        } else {
            let mut mw = 0.0f32;
            for &c in &centers {
                mw = mw.max(falloff.eval(p.dist(c), radius));
            }
            mw * g_zw[g]
        };
    }
    let affected = (0..nv).filter(|&i| gweights[vert_gid[i]] > 1e-5).count();
    if affected == 0 {
        return 0;
    }

    let lam = if taubin { lambda.clamp(0.02, 0.33) } else { lambda.clamp(0.02, 0.95) };
    let mu = -lam * 1.02;
    let mut tmp = gid_pos.clone();

    for _ in 0..iters.clamp(1, 200) {
        let step = |src: &[Vec3], dst: &mut [Vec3], factor: f32| {
            for g in 0..ng {
                let w = gweights[g];
                if w <= 1e-5 || gadj[g].is_empty() {
                    dst[g] = src[g];
                    continue;
                }
                let mut avg = Vec3::ZERO;
                for &nb in &gadj[g] {
                    avg += src[nb];
                }
                avg = avg * (1.0 / gadj[g].len() as f32);
                dst[g] = src[g] + (avg - src[g]) * (factor * w);
            }
        };
        step(&gid_pos, &mut tmp, lam);
        if taubin {
            step(&tmp, &mut gid_pos, mu);
        } else {
            gid_pos.copy_from_slice(&tmp);
        }
    }
    for i in 0..nv {
        if gweights[vert_gid[i]] > 1e-5 {
            mesh.positions[i] = gid_pos[vert_gid[i]];
        }
    }
    mesh.compute_normals();
    affected
}

/// Flatten surface vertices onto the local weighted average plane (or custom normal plane)
pub fn brush_flatten(
    mesh: &mut Mesh,
    pos: Vec3,
    radius: f32,
    strength: f32,
    custom_normal: Option<Vec3>,
    falloff: Falloff,
    mask: &BrushMask,
) -> usize {
    mesh.ensure_normals();
    let centers = mask.sym_centers(pos);
    let mut changed = 0;
    for (ci, &c) in centers.iter().enumerate() {
        let mut avg_p = Vec3::ZERO;
        let mut avg_n = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        for (i, &p) in mesh.positions.iter().enumerate() {
            let w = falloff.eval(p.dist(c), radius) * mask.vert_weight(i, p);
            if w > 1e-5 {
                avg_p += p * w;
                avg_n += mesh.normals[i] * w;
                w_sum += w;
            }
        }
        if w_sum < 1e-5 {
            continue;
        }
        let plane_p = avg_p * (1.0 / w_sum);
        let plane_n = if let Some(cn) = custom_normal {
            let nn = if ci == 1 { cn.mirror_axis(mask.sym.unwrap_or('x')) } else { cn };
            nn.norm_or(Vec3::Y)
        } else {
            avg_n.norm_or(Vec3::Y)
        };
        for (vi, p) in mesh.positions.iter_mut().enumerate() {
            let zw = mask.vert_weight(vi, *p);
            if zw <= 1e-5 {
                continue;
            }
            let w = falloff.eval(p.dist(c), radius) * strength.clamp(0.0, 1.0) * zw;
            if w > 1e-5 {
                let d = (*p - plane_p).dot(plane_n);
                *p -= plane_n * (d * w);
                changed += 1;
            }
        }
    }
    mesh.compute_normals();
    changed
}

/// Pinch vertices radially toward the brush center (great for hair tips, chin, nose, ridges!)
pub fn brush_pinch(
    mesh: &mut Mesh,
    pos: Vec3,
    radius: f32,
    strength: f32,
    falloff: Falloff,
    mask: &BrushMask,
) -> usize {
    let centers = mask.sym_centers(pos);
    let mut changed = 0;
    for (vi, p) in mesh.positions.iter_mut().enumerate() {
        let zw = mask.vert_weight(vi, *p);
        if zw <= 1e-5 {
            continue;
        }
        let mut best_w = 0.0f32;
        let mut best_c = pos;
        for &c in &centers {
            let w = falloff.eval(p.dist(c), radius);
            if w > best_w {
                best_w = w;
                best_c = c;
            }
        }
        let bw = best_w * zw;
        if bw > 1e-5 {
            *p += (best_c - *p) * (strength.clamp(-1.0, 0.95) * bw);
            changed += 1;
        }
    }
    mesh.compute_normals();
    changed
}

/// Carve a crisp crease/groove (or ridge if depth < 0) along a polyline stroke OR at a single brush `pos`!
pub fn brush_crease_stroke(
    mesh: &mut Mesh,
    points: &[Vec3],
    radius: f32,
    depth: f32,
    pinch: f32,
    mask: &BrushMask,
) -> usize {
    if points.is_empty() || radius <= 1e-6 {
        return 0;
    }
    mesh.ensure_normals();
    let normals = mesh.normals.clone();
    let mut changed = 0;
    let sym_ax = mask.sym;

    for (i, p) in mesh.positions.iter_mut().enumerate() {
        let zw = mask.vert_weight(i, *p);
        if zw <= 1e-5 {
            continue;
        }
        let mut best_d = f32::INFINITY;
        let mut best_cp = Vec3::ZERO;
        if points.len() == 1 {
            let c0 = points[0];
            best_d = p.dist(c0);
            best_cp = c0;
            if let Some(ax) = sym_ax {
                let cm = c0.mirror_axis(ax);
                let dm = p.dist(cm);
                if dm < best_d { best_d = dm; best_cp = cm; }
            }
        } else {
            for w in points.windows(2) {
                let (cp, _) = closest_on_segment(*p, w[0], w[1]);
                let d = p.dist(cp);
                if d < best_d {
                    best_d = d;
                    best_cp = cp;
                }
                if let Some(ax) = sym_ax {
                    let (cpm, _) = closest_on_segment(*p, w[0].mirror_axis(ax), w[1].mirror_axis(ax));
                    let dm = p.dist(cpm);
                    if dm < best_d {
                        best_d = dm;
                        best_cp = cpm;
                    }
                }
            }
        }
        if best_d < radius {
            let u = best_d / radius;
            let w_groove = (1.0 - u).powi(3) * zw;
            let w_pinch = (1.0 - u * u).max(0.0) * zw;
            // Pull inward along normal + pinch slightly toward centerline
            *p -= normals[i] * (depth * w_groove);
            *p += (best_cp - *p) * (pinch.clamp(0.0, 0.7) * w_pinch * 0.4);
            changed += 1;
        }
    }
    mesh.compute_normals();
    changed
}

/// Apply procedural organic displacement noise (great for rocks, fur puffs, hair texture, clay feel)
pub fn brush_noise(
    mesh: &mut Mesh,
    pos: Option<Vec3>,
    radius: f32,
    amp: f32,
    freq: f32,
    seed: u32,
    octaves: u32,
    falloff: Falloff,
    mask: &BrushMask,
) -> usize {
    mesh.ensure_normals();
    let normals = mesh.normals.clone();
    let mut changed = 0;
    for (i, p) in mesh.positions.iter_mut().enumerate() {
        let zw = mask.vert_weight(i, *p);
        if zw <= 1e-5 {
            continue;
        }
        let w = if let Some(c) = pos {
            let mut mw = falloff.eval(p.dist(c), radius);
            if let Some(ax) = mask.sym {
                mw = mw.max(falloff.eval(p.dist(c.mirror_axis(ax)), radius));
            }
            mw * zw
        } else {
            zw
        };
        if w > 1e-5 {
            let n = fbm3(*p * freq, octaves.clamp(1, 5), seed);
            *p += normals[i] * (n * amp * w);
            changed += 1;
        }
    }
    mesh.compute_normals();
    changed
}

/// Global / bounded deformation modifiers: bend, twist, taper, squash, shear
pub fn deform_modifier(mesh: &mut Mesh, kind: &str, axis: char, amount: f32, pivot: Option<Vec3>, mask: &BrushMask) -> usize {
    if amount.abs() < 1e-6 {
        return 0;
    }
    let bb = mesh.bbox();
    if !bb.is_valid() {
        return 0;
    }
    let center = pivot.unwrap_or_else(|| bb.center());
    let size = bb.size();
    let kind_l = kind.to_ascii_lowercase();
    // For `bend`, if bending a tall/long mesh around a thin cross-section axis (e.g. axis='x' on a vertical cylinder),
    // bend the mesh's longest spine around that axis so it never folds inside-out into an hourglass/bowtie!
    let (bend_spine, bend_perp_axis, bend_h, bend_max_perp) = if kind_l == "bend" {
        match axis {
            'x' | 'X' => {
                if size.y > size.x * 1.5 {
                    ('y', 'z', size.y.max(1e-4), size.z * 0.5)
                } else {
                    ('x', 'y', size.x.max(1e-4), size.y * 0.5)
                }
            }
            'z' | 'Z' => {
                if size.y > size.z * 1.5 {
                    ('y', 'x', size.y.max(1e-4), size.x * 0.5)
                } else {
                    ('z', 'y', size.z.max(1e-4), size.y * 0.5)
                }
            }
            _ => ('y', 'x', size.y.max(1e-4), size.x * 0.5),
        }
    } else {
        ('y', 'x', size.y.max(1e-4), size.x * 0.5)
    };
    let h = match axis {
        'x' | 'X' => size.x,
        'z' | 'Z' => size.z,
        _ => size.y,
    }
    .max(1e-4);

    let mut changed = 0;
    for (vi, p) in mesh.positions.iter_mut().enumerate() {
        let zw = mask.vert_weight(vi, *p);
        if zw <= 1e-5 {
            continue;
        }
        let orig_p = *p;
        let rel = orig_p - center;
        let t = match axis {
            'x' | 'X' => rel.x / (h * 0.5),
            'z' | 'Z' => rel.z / (h * 0.5),
            _ => rel.y / (h * 0.5),
        };
        match kind_l.as_str() {
            "twist" => {
                let ang = amount.to_radians() * t;
                let (s, c) = ang.sin_cos();
                let np = match axis {
                    'x' | 'X' => Vec3::new(rel.x, rel.y * c - rel.z * s, rel.y * s + rel.z * c),
                    'z' | 'Z' => Vec3::new(rel.x * c - rel.y * s, rel.x * s + rel.y * c, rel.z),
                    _ => Vec3::new(rel.x * c + rel.z * s, rel.y, -rel.x * s + rel.z * c),
                };
                *p = center + np;
            }
            "bend" => {
                // Exact symmetric arc-length-preserving bend; clamp curvature radius > max_perp so mesh NEVER inverts!
                let rad = amount.to_radians();
                let raw_r = bend_h / rad;
                let min_r = (bend_max_perp * 1.15).max(1e-4);
                let r = if raw_r.abs() < min_r { min_r * raw_r.signum() } else { raw_r };
                let eff_rad = bend_h / r;
                let np = match (bend_spine, bend_perp_axis) {
                    ('x', 'y') => {
                        let theta = (rel.x / bend_h) * eff_rad;
                        let (s, c) = theta.sin_cos();
                        Vec3::new((r - rel.y) * s, r - (r - rel.y) * c, rel.z)
                    }
                    ('z', 'y') => {
                        let theta = (rel.z / bend_h) * eff_rad;
                        let (s, c) = theta.sin_cos();
                        Vec3::new(rel.x, r - (r - rel.y) * c, (r - rel.y) * s)
                    }
                    ('y', 'z') => {
                        let theta = (rel.y / bend_h) * eff_rad;
                        let (s, c) = theta.sin_cos();
                        Vec3::new(rel.x, (r - rel.z) * s, r - (r - rel.z) * c)
                    }
                    _ => {
                        let theta = (rel.y / bend_h) * eff_rad;
                        let (s, c) = theta.sin_cos();
                        Vec3::new(r - (r - rel.x) * c, (r - rel.x) * s, rel.z)
                    }
                };
                *p = center + np;
            }
            "taper" => {
                let factor = (1.0 + amount * t).max(0.05);
                let np = match axis {
                    'x' | 'X' => Vec3::new(rel.x, rel.y * factor, rel.z * factor),
                    'z' | 'Z' => Vec3::new(rel.x * factor, rel.y * factor, rel.z),
                    _ => Vec3::new(rel.x * factor, rel.y, rel.z * factor),
                };
                *p = center + np;
            }
            "squash" => {
                let sy = (1.0 + amount).max(0.1);
                let sxz = 1.0 / sy.sqrt();
                let np = match axis {
                    'x' | 'X' => Vec3::new(rel.x * sy, rel.y * sxz, rel.z * sxz),
                    'z' | 'Z' => Vec3::new(rel.x * sxz, rel.y * sxz, rel.z * sy),
                    _ => Vec3::new(rel.x * sxz, rel.y * sy, rel.z * sxz),
                };
                *p = center + np;
            }
            "shear" => {
                let np = match axis {
                    'x' | 'X' => Vec3::new(rel.x, rel.y + amount * rel.x, rel.z),
                    _ => Vec3::new(rel.x + amount * rel.y, rel.y, rel.z),
                };
                *p = center + np;
            }
            _ => continue,
        }
        if zw < 0.9999 {
            *p = orig_p.lerp(*p, zw);
        }
        changed += 1;
    }
    mesh.compute_normals();
    changed
}

/// Paint vertices within a sphere with smooth falloff
pub fn paint_sphere(mesh: &mut Mesh, pos: Vec3, radius: f32, color: [f32; 3], strength: f32, falloff: Falloff, mask: &BrushMask) -> usize {
    let centers = mask.sym_centers(pos);
    let str_c = strength.clamp(0.0, 1.0);
    let mut vert_w = vec![0.0f32; mesh.positions.len()];
    let mut changed = 0;
    for (i, &p) in mesh.positions.iter().enumerate() {
        let zw = mask.vert_weight(i, p);
        if zw <= 1e-5 {
            continue;
        }
        let mut w = 0.0f32;
        for &c in &centers {
            w = w.max(falloff.eval(p.dist(c), radius));
        }
        w *= zw;
        if w > 1e-5 {
            vert_w[i] = w;
            mesh.colors[i] = lerp_color(mesh.colors[i], color, w * str_c);
            changed += 1;
        }
    }
    if mesh.face_colors.len() == mesh.indices.len() {
        for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
            let fw = (vert_w[a as usize] + vert_w[b as usize] + vert_w[c as usize]) / 3.0;
            if fw > 1e-5 {
                mesh.face_colors[ti] = lerp_color(mesh.face_colors[ti], color, fw * str_c);
            }
        }
    }
    changed
}

/// Deterministic fast hash in [-1, 1] for Minecraft/Blockbench per-face color jitter!
#[inline]
fn hash_face(i: usize, seed: u32, channel: u32) -> f32 {
    let mut x = (i as u32)
        .wrapping_mul(747796405)
        .wrapping_add(seed.wrapping_mul(2891336453))
        .wrapping_add(channel.wrapping_mul(277803737));
    x = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277803737);
    x = (x >> 22) ^ x;
    (x as f32 / 2147483648.0) - 1.0
}

fn jitter_rgb(base: [f32; 3], val_j: f32, hue_j: f32, sat_j: f32, fi: usize, seed: u32) -> [f32; 3] {
    let dv = hash_face(fi, seed, 1) * val_j;
    let dh = hash_face(fi, seed, 2) * hue_j;
    let ds = hash_face(fi, seed, 3) * sat_j;
    // Simple luminance-preserving RGB jitter (fast, vibrant, zero washed-out gray!)
    let lum = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2];
    let sat_mul = (1.0 + ds).clamp(0.5, 1.5);
    let mut r = lum + (base[0] - lum) * sat_mul;
    let mut g = lum + (base[1] - lum) * sat_mul;
    let mut b = lum + (base[2] - lum) * sat_mul;
    // Subtle warm/cool hue shift across R/B
    r += dh * 0.9;
    g += dh * 0.25;
    b -= dh * 0.7;
    // Value shift proportional + additive so darks & brights both look organic (like Blockbench/Minecraft!)
    let mul = (1.0 + dv * 1.4).max(0.2);
    r = r * mul + dv * 0.22;
    g = g * mul + dv * 0.22;
    b = b * mul + dv * 0.22;
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

#[derive(Clone, Debug, Default)]
pub struct PaintParams {
    pub color: [f32; 3],
    pub color2: Option<[f32; 3]>,
    pub mix_mode: String, // "solid"|"random"|"noise"|"height"|"normal"|"checker"
    pub jitter: f32,      // Minecraft-style ±brightness variation per triangle face (e.g. 0.08)
    pub hue_jitter: f32,  // subtle warm/cool variation per face (e.g. 0.025)
    pub sat_jitter: f32,
    pub noise_freq: f32,
    pub seed: u32,
    pub strength: f32,
    pub faces: Option<Vec<usize>>,
    pub sphere: Option<(Vec3, f32)>,
    pub box_range: Option<([f32; 3], [f32; 3])>,
    pub normal_dir: Option<(Vec3, f32, f32)>,
}

/// Painterly per-face / Minecraft-jitter fill & region painting!
/// Can target whole part, specific triangle IDs, sphere, box, height band, or normal orientation.
pub fn paint_faces_textured(mesh: &mut Mesh, p: &PaintParams, mask: &BrushMask) -> usize {
    mesh.ensure_normals();
    mesh.ensure_face_colors();
    let bb = mesh.bbox();
    let h_min = bb.min.y;
    let h_span = (bb.max.y - bb.min.y).max(1e-4);
    let mode = p.mix_mode.to_ascii_lowercase();
    let centers = p.sphere.map(|(c, _)| mask.sym_centers(c)).unwrap_or_default();
    let s_rad = p.sphere.map(|(_, r)| r).unwrap_or(0.0);
    let mut changed = 0usize;

    for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
        if let Some(ref fl) = p.faces {
            if !fl.contains(&ti) {
                continue;
            }
        }
        let pa = mesh.positions[a as usize];
        let pb = mesh.positions[b as usize];
        let pc = mesh.positions[c as usize];
        let cen = (pa + pb + pc) * (1.0 / 3.0);
        if !mask.allowed(cen) {
            continue;
        }
        let face_zw = if let Some(ref vw) = mask.vert_weights {
            let z = (vw.get(a as usize).copied().unwrap_or(0.0)
                + vw.get(b as usize).copied().unwrap_or(0.0)
                + vw.get(c as usize).copied().unwrap_or(0.0))
                * (1.0 / 3.0);
            if z <= 1e-5 { continue; }
            z
        } else {
            1.0
        };
        if let Some([lo, hi]) = p.box_range.map(|(lo, hi)| [lo, hi]) {
            if cen.x < lo[0] || cen.x > hi[0] || cen.y < lo[1] || cen.y > hi[1] || cen.z < lo[2] || cen.z > hi[2] {
                continue;
            }
        }
        let mut w = p.strength.clamp(0.0, 1.0) * face_zw;
        if p.sphere.is_some() {
            let mut best = 0.0f32;
            for &sc in &centers {
                if cen.dist(sc) <= s_rad {
                    best = 1.0;
                }
            }
            if best <= 0.0 {
                continue;
            }
            w *= best;
        }
        let tri_n = mesh.tri_normals.get(ti).copied().unwrap_or(Vec3::Y);
        if let Some((dir, min_d, max_d)) = p.normal_dir {
            let t = smoothstep(min_d, max_d, tri_n.dot(dir.norm_or(Vec3::Y)));
            if t <= 1e-4 {
                continue;
            }
            w *= t;
        }

        let base = if let Some(c2) = p.color2 {
            let mix_t = match mode.as_str() {
                "noise" => (fbm3(cen * p.noise_freq.max(0.5), 2, p.seed) * 0.5 + 0.5).clamp(0.0, 1.0),
                "height" | "gradient" => ((cen.y - h_min) / h_span).clamp(0.0, 1.0),
                "radial" => {
                    if let Some((sc, sr)) = p.sphere {
                        (cen.dist(sc) / sr.max(1e-4)).clamp(0.0, 1.0)
                    } else {
                        let c = bb.center();
                        let r = (bb.size().len() * 0.5).max(1e-4);
                        (cen.dist(c) / r).clamp(0.0, 1.0)
                    }
                }
                "normal" => (tri_n.y * 0.5 + 0.5).clamp(0.0, 1.0),
                "checker" => {
                    let f = p.noise_freq.max(1.0);
                    let sum = (cen.x * f).floor() as i32 + (cen.y * f).floor() as i32 + (cen.z * f).floor() as i32;
                    if sum & 1 == 0 { 0.0 } else { 1.0 }
                }
                _ => (hash_face(ti, p.seed, 9) * 0.5 + 0.5).clamp(0.0, 1.0),
            };
            lerp_color(p.color, c2, mix_t)
        } else {
            p.color
        };

        let target = if p.jitter > 1e-5 || p.hue_jitter > 1e-5 || p.sat_jitter > 1e-5 {
            jitter_rgb(base, p.jitter, p.hue_jitter, p.sat_jitter, ti, p.seed)
        } else {
            base
        };

        mesh.face_colors[ti] = lerp_color(mesh.face_colors[ti], target, w);
        // Keep vertex colors loosely synchronized when painting whole part
        if p.faces.is_none() && p.sphere.is_none() && p.box_range.is_none() && p.normal_dir.is_none() {
            for vi in [a, b, c] {
                let vzw = mask.vert_weights.as_ref()
                    .map(|vw| vw.get(vi as usize).copied().unwrap_or(0.0).clamp(0.0, 1.0))
                    .unwrap_or(1.0);
                if vzw > 1e-5 {
                    mesh.colors[vi as usize] = lerp_color(mesh.colors[vi as usize], target, w * 0.5 * vzw);
                }
            }
        }
        changed += 1;
    }
    changed
}

/// Paint vertices matching a normal direction / upward facing (great for grass tops, snow, fur highlights)
pub fn paint_normal(mesh: &mut Mesh, dir: Vec3, min_dot: f32, max_dot: f32, color: [f32; 3], strength: f32) -> usize {
    mesh.ensure_normals();
    let d = dir.norm_or(Vec3::Y);
    let str_c = strength.clamp(0.0, 1.0);
    let mut changed = 0;
    for (i, &n) in mesh.normals.iter().enumerate() {
        let t = smoothstep(min_dot, max_dot, n.dot(d));
        if t > 1e-4 {
            mesh.colors[i] = lerp_color(mesh.colors[i], color, t * str_c);
            changed += 1;
        }
    }
    if mesh.face_colors.len() == mesh.indices.len() {
        for (ti, &tn) in mesh.tri_normals.iter().enumerate() {
            let t = smoothstep(min_dot, max_dot, tn.dot(d));
            if t > 1e-4 {
                mesh.face_colors[ti] = lerp_color(mesh.face_colors[ti], color, t * str_c);
            }
        }
    }
    changed
}

/// Bake subtle vertex Ambient Occlusion / cavity darkening directly into vertex colors (looks sculpted!)
pub fn bake_vertex_ao(mesh: &mut Mesh, strength: f32, radius: f32) {
    mesh.ensure_normals();
    let nv = mesh.positions.len();
    if nv == 0 {
        return;
    }
    let rad = if radius > 1e-5 {
        radius
    } else {
        mesh.bbox().diag() * 0.14
    }
    .max(1e-4);
    let adj = mesh.build_adjacency();
    let mut occ = vec![0.0f32; nv];
    for i in 0..nv {
        let p = mesh.positions[i];
        let n = mesh.normals[i];
        let mut c = 0.0f32;
        for &nb in &adj[i] {
            let v = mesh.positions[nb as usize] - p;
            let dist = v.len();
            if dist > 1e-5 {
                let d = v.dot(n) / dist;
                if d > 0.05 {
                    c += d * (1.0 - (dist / (rad * 2.0)).clamp(0.0, 1.0));
                }
            }
        }
        let deg = adj[i].len().max(1) as f32;
        occ[i] = (c / deg * 2.4).clamp(0.0, 0.75);
    }
    let s = strength.clamp(0.0, 1.0);
    let mut v_shade = vec![1.0f32; nv];
    for i in 0..nv {
        let shade = 1.0 - occ[i] * s;
        v_shade[i] = shade;
        for ch in 0..3 {
            mesh.colors[i][ch] = (mesh.colors[i][ch] * shade).clamp(0.0, 1.0);
        }
    }
    if mesh.face_colors.len() == mesh.indices.len() {
        for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
            let shade = (v_shade[a as usize] + v_shade[b as usize] + v_shade[c as usize]) / 3.0;
            for ch in 0..3 {
                mesh.face_colors[ti][ch] = (mesh.face_colors[ti][ch] * shade).clamp(0.0, 1.0);
            }
        }
    }
}

// =========================================================================
// Free-Form Deformation (FFD) Lattice Cage — AI's best sculpting superpower!
// =========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatticeCage {
    pub dims: [usize; 3], // [nx, ny, nz], typically [3, 3, 3]
    pub bounds: Aabb,
    /// Control points in rest/current world space, index = (iz * ny + iy) * nx + ix
    pub points: Vec<Vec3>,
    /// Original rest offsets inside [0..1]^3 (stored indirectly via bounds)
    pub rest_positions: Vec<Vec3>,
}

impl LatticeCage {
    pub fn from_mesh(mesh: &Mesh, nx: usize, ny: usize, nz: usize, pad: f32) -> Self {
        let dims = [nx.clamp(2, 6), ny.clamp(2, 6), nz.clamp(2, 6)];
        let b = mesh.bbox().pad(pad.max(0.005));
        let sz = b.size();
        let mut pts = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
        for iz in 0..dims[2] {
            let tz = iz as f32 / (dims[2] - 1) as f32;
            for iy in 0..dims[1] {
                let ty = iy as f32 / (dims[1] - 1) as f32;
                for ix in 0..dims[0] {
                    let tx = ix as f32 / (dims[0] - 1) as f32;
                    pts.push(Vec3::new(
                        b.min.x + sz.x * tx,
                        b.min.y + sz.y * ty,
                        b.min.z + sz.z * tz,
                    ));
                }
            }
        }
        Self {
            dims,
            bounds: b,
            points: pts,
            rest_positions: mesh.positions.clone(),
        }
    }

    #[inline]
    pub fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.dims[1] + iy) * self.dims[0] + ix
    }

    pub fn ijk(&self, id: usize) -> (usize, usize, usize) {
        let nx = self.dims[0];
        let ny = self.dims[1];
        let ix = id % nx;
        let iy = (id / nx) % ny;
        let iz = id / (nx * ny);
        (ix, iy, iz)
    }

    /// Smooth Bernstein basis polynomial B_{i,n}(t)
    fn bernstein(n: usize, i: usize, t: f32) -> f32 {
        let binom = |nn: usize, kk: usize| -> f32 {
            let mut r = 1.0f32;
            for j in 0..kk {
                r *= (nn - j) as f32 / (j + 1) as f32;
            }
            r
        };
        binom(n, i) * t.powi(i as i32) * (1.0 - t).powi((n - i) as i32)
    }

    pub fn apply(&self, mesh: &mut Mesh) {
        let sz = self.bounds.size().max(Vec3::new(1e-5, 1e-5, 1e-5));
        let [nx, ny, nz] = self.dims;
        let src = if self.rest_positions.len() == mesh.positions.len() {
            &self.rest_positions
        } else {
            &mesh.positions
        };
        let mut out = vec![Vec3::ZERO; src.len()];
        for (vi, &p) in src.iter().enumerate() {
            let u = ((p.x - self.bounds.min.x) / sz.x).clamp(0.0, 1.0);
            let v = ((p.y - self.bounds.min.y) / sz.y).clamp(0.0, 1.0);
            let w = ((p.z - self.bounds.min.z) / sz.z).clamp(0.0, 1.0);

            let mut np = Vec3::ZERO;
            for iz in 0..nz {
                let bw = Self::bernstein(nz - 1, iz, w);
                for iy in 0..ny {
                    let bv = Self::bernstein(ny - 1, iy, v);
                    for ix in 0..nx {
                        let bu = Self::bernstein(nx - 1, ix, u);
                        np += self.points[self.idx(ix, iy, iz)] * (bu * bv * bw);
                    }
                }
            }
            out[vi] = np;
        }
        mesh.positions = out;
        mesh.compute_normals();
    }

    pub fn move_node(&mut self, id: usize, delta: Vec3, sym_x: bool) -> usize {
        if id >= self.points.len() {
            return 0;
        }
        self.points[id] += delta;
        let mut count = 1usize;
        if sym_x {
            let (ix, iy, iz) = self.ijk(id);
            let mx = self.dims[0] - 1 - ix;
            if mx != ix {
                let mid = self.idx(mx, iy, iz);
                self.points[mid] += delta.mirror_axis('x');
                count += 1;
            }
        }
        count
    }
}

// =========================================================================
// Auto Surface Handles — numbered spatial landmarks drawn right onto the mesh!
// =========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfaceHandle {
    pub id: usize,
    pub vertex: u32,
    pub pos: Vec3,
    pub normal: Vec3,
    pub label: String,
}

/// Farthest Point Sampling over surface vertices so handles evenly cover the part's shape.
pub fn compute_surface_handles(mesh: &mut Mesh, count: usize) -> Vec<SurfaceHandle> {
    mesh.ensure_normals();
    let nv = mesh.positions.len();
    if nv == 0 {
        return Vec::new();
    }
    let count = count.clamp(1, 64).min(nv);
    let bb = mesh.bbox();
    let center = bb.center();
    let half = (bb.size() * 0.5).max(Vec3::new(1e-4, 1e-4, 1e-4));

    // Seed with highest vertex (+Y crown)
    let mut seed = 0usize;
    for i in 1..nv {
        if mesh.positions[i].y > mesh.positions[seed].y {
            seed = i;
        }
    }

    let mut chosen = Vec::with_capacity(count);
    let mut min_dist = vec![f32::INFINITY; nv];
    chosen.push(seed);
    for _ in 1..count {
        let last_p = mesh.positions[*chosen.last().unwrap()];
        let mut best_i = 0usize;
        let mut best_d = -1.0f32;
        for i in 0..nv {
            let d = mesh.positions[i].dist_sq(last_p);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
            if min_dist[i] > best_d {
                best_d = min_dist[i];
                best_i = i;
            }
        }
        chosen.push(best_i);
    }

    chosen
        .into_iter()
        .enumerate()
        .map(|(id, vi)| {
            let p = mesh.positions[vi];
            let n = mesh.normals[vi];
            let r = (p - center).div_comp(half);
            let mut tags = Vec::new();
            if r.y > 0.4 { tags.push("top"); } else if r.y < -0.4 { tags.push("bot"); } else { tags.push("mid"); }
            if r.z > 0.3 { tags.push("front"); } else if r.z < -0.3 { tags.push("back"); }
            if r.x > 0.3 { tags.push("right"); } else if r.x < -0.3 { tags.push("left"); }
            SurfaceHandle {
                id,
                vertex: vi as u32,
                pos: p,
                normal: n,
                label: tags.join("-"),
            }
        })
        .collect()
}

/// Shrinkwrap / conform any part flush onto a target mesh surface!
/// Modes:
/// - "closest": snap every vertex to closest point on target + `offset * normal`
/// - "project": cast rays from vertices along `dir` (e.g. `[0,0,-1]` for face decals/eyes/pockets!) onto target
/// - "decal": project center onto target, build tangent frame, and curve the entire thin part flush over target keeping thickness!
pub fn conform_to_target(
    part: &mut Mesh,
    target: &Mesh,
    mode: &str,
    dir: Vec3,
    offset: f32,
    strength: f32,
) -> usize {
    if part.positions.is_empty() || target.is_empty() {
        return 0;
    }
    let s = strength.clamp(0.0, 1.0);
    let m = mode.to_ascii_lowercase();
    let d = dir.norm_or(Vec3::new(0.0, 0.0, -1.0));
    let comb_bb = target.bbox().union(&part.bbox());
    let ray_backoff = (comb_bb.size().len() * 1.25).max(2.0);
    let mut changed = 0usize;

    if m == "decal" || m == "preserve" || m == "thickness" {
        let bb = part.bbox();
        let center = bb.center();
        // Find depth along -d so front face preserves exact layered thickness!
        let (back_q, back_n, _) = {
            let start = center - d * ray_backoff;
            if let Some((_, hp, hn)) = target.raycast(start, d) {
                (hp, hn, 0.0)
            } else {
                target.closest_point(center)
            }
        };
        let depth_ref = center.dot(d);
        let _ = back_n;
        let max_rel = part.positions.iter().map(|p| p.dot(d) - depth_ref).fold(f32::NEG_INFINITY, f32::max);
        let _ = back_q;
        for p in &mut part.positions {
            let rel_depth = max_rel - (p.dot(d) - depth_ref); // 0 at backmost, positive toward viewer (-d)
            let start = *p - d * ray_backoff;
            let (surf, nrm) = if let Some((_, hp, hn)) = target.raycast(start, d) {
                (hp, hn)
            } else {
                let (cq, cn, _) = target.closest_point(*p);
                (cq, cn)
            };
            let out_n = if nrm.dot(d) > 0.0 { -nrm } else { nrm };
            let target_p = surf + out_n * (offset + rel_depth * 0.65);
            *p = p.lerp(target_p, s);
            changed += 1;
        }
    } else if m == "project" || m == "ray" {
        // Preserve solid thickness along `-d` when projecting a closed/thick part (e.g. a 2cm decal box),
        // while staying exact on flat 0-thickness sheets!
        let max_d = part.positions.iter().map(|p| p.dot(d)).fold(f32::NEG_INFINITY, f32::max);
        let min_d = part.positions.iter().map(|p| p.dot(d)).fold(f32::INFINITY, f32::min);
        let preserve_thick = (max_d - min_d) > 1e-4;
        for p in &mut part.positions {
            let rel_depth = if preserve_thick { (max_d - p.dot(d)).max(0.0) } else { 0.0 };
            let start = *p - d * ray_backoff;
            if let Some((_, hp, hn)) = target.raycast(start, d) {
                let out_n = if hn.dot(d) > 0.0 { -hn } else { hn };
                let target_p = hp + out_n * (offset + rel_depth);
                *p = p.lerp(target_p, s);
                changed += 1;
            }
        }
    } else {
        for p in &mut part.positions {
            let (q, n, _) = target.closest_point(*p);
            let target_p = q + n * offset;
            *p = p.lerp(target_p, s);
            changed += 1;
        }
    }
    part.compute_normals();
    changed
}

/// Build a closed strap/belt/collar/cuff ring wrapped tightly around a target mesh at height `y`!
pub fn make_wrapped_band(
    target: &Mesh,
    y: f32,
    height: f32,
    thickness: f32,
    sides: usize,
    offset: f32,
    tilt_x_deg: f32,
    color: [f32; 3],
) -> Mesh {
    let sides = sides.max(8).min(64);
    let bb = target.bbox();
    // Compute LOCAL slice centroid & radius around `y` (prevents hovering hula-hoops on splayed legs/tapers!).
    let y_win = height.max(0.08);
    let (mut sx, mut sz, mut cnt) = (0.0f32, 0.0f32, 0u32);
    for &p in &target.positions {
        if (p.y - y).abs() <= y_win {
            sx += p.x; sz += p.z; cnt += 1;
        }
    }
    let (cx, cz) = if cnt >= 3 { (sx / cnt as f32, sz / cnt as f32) } else { (bb.center().x, bb.center().z) };
    let mut r_sum = 0.0f32;
    let mut r_cnt = 0u32;
    if cnt >= 3 {
        for &p in &target.positions {
            if (p.y - y).abs() <= y_win {
                r_sum += ((p.x - cx).powi(2) + (p.z - cz).powi(2)).sqrt();
                r_cnt += 1;
            }
        }
    }
    let r_est = if r_cnt > 0 { (r_sum / r_cnt as f32).max(0.02) } else { (bb.size().x.min(bb.size().z) * 0.45).max(0.05) };
    let rad_probe = bb.size().x.max(bb.size().z).max(r_est * 3.0).max(0.5) * 1.6;
    let hh = height * 0.5;
    let tilt = tilt_x_deg.to_radians().tan();

    let mut m = Mesh::new();
    let rings = 2; // bottom & top
    let mut ring_inner = vec![Vec::with_capacity(sides); rings];
    let mut ring_outer = vec![Vec::with_capacity(sides); rings];

    for ir in 0..rings {
        let ry_base = if ir == 0 { y - hh } else { y + hh };
        let mut rs = Vec::with_capacity(sides);
        let mut pts_raw = Vec::with_capacity(sides);
        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
            let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
            let ry = ry_base + dir.z * r_est * tilt;
            let origin = Vec3::new(cx, ry, cz) + dir * rad_probe;
            if let Some((_, hp, n)) = target.raycast(origin, -dir) {
                let rad = ((hp.x - cx).powi(2) + (hp.z - cz).powi(2)).sqrt();
                rs.push(rad);
                pts_raw.push((dir, ry, Some((hp, Vec3::new(n.x, 0.0, n.z).norm_or(dir), rad))));
            } else {
                pts_raw.push((dir, ry, None));
            }
        }
        // Reject wild concave outlier hits (e.g. boot instep gaps!) via median radial clamp
        let fallback_r = if !rs.is_empty() {
            rs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            rs[rs.len() / 2]
        } else {
            (bb.size().x.min(bb.size().z) * 0.45).max(0.05)
        };
        let r_lo = fallback_r * 0.62;
        let r_hi = fallback_r * 1.42;
        for (dir, ry, hit_opt) in pts_raw {
            let (hit, hn) = match hit_opt {
                Some((hp, n, rad)) if rad >= r_lo && rad <= r_hi => (hp, n),
                _ => (Vec3::new(cx + dir.x * fallback_r, ry, cz + dir.z * fallback_r), dir),
            };
            let pi = hit + hn * offset;
            let po = hit + hn * (offset + thickness);
            ring_inner[ir].push(m.add_vert(pi, color));
            ring_outer[ir].push(m.add_vert(po, color));
        }
    }
    for s in 0..sides {
        let sn = (s + 1) % sides;
        // Outer wall
        m.add_quad(ring_outer[0][s], ring_outer[1][s], ring_outer[1][sn], ring_outer[0][sn]);
        // Inner wall
        m.add_quad(ring_inner[0][sn], ring_inner[1][sn], ring_inner[1][s], ring_inner[0][s]);
        // Top cap
        m.add_quad(ring_inner[1][s], ring_inner[1][sn], ring_outer[1][sn], ring_outer[1][s]);
        // Bottom cap
        m.add_quad(ring_outer[0][s], ring_outer[0][sn], ring_inner[0][sn], ring_inner[0][s]);
    }
    m.fix_winding();
    m.compute_normals();
    m
}

/// Symmetrize a mesh along axis by exact Sutherland-Hodgman half-space clipping (`coord >= 0`)
/// and seam-welded mirroring across `coord == 0`, preserving closed 2-manifold topology & winding!
pub fn symmetrize_mesh(mesh: &mut Mesh, axis: char) {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return;
    }
    let ax = match axis {
        'y' | 'Y' => 1usize,
        'z' | 'Z' => 2usize,
        _ => 0usize,
    };
    let get_c = |p: Vec3| match ax { 1 => p.y, 2 => p.z, _ => p.x };
    let set_zero = |mut p: Vec3| {
        match ax { 1 => p.y = 0.0, 2 => p.z = 0.0, _ => p.x = 0.0 }
        p
    };
    let mirror_pt = |mut p: Vec3| {
        match ax { 1 => p.y = -p.y, 2 => p.z = -p.z, _ => p.x = -p.x }
        p
    };
    let eps = 1e-5f32;
    let has_fc = mesh.face_colors.len() == mesh.indices.len();
    let has_uv = mesh.uvs.len() == mesh.positions.len();

    // 1) Exact half-space clip of all triangles against `coord >= 0`
    let mut pos_half = Mesh::new();
    pos_half.flat_shading = mesh.flat_shading;
    pos_half.normal_target = mesh.normal_target.clone();
    pos_half.normal_blend = mesh.normal_blend;
    let lerp_col = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
    };
    let lerp_uv = |a: [f32; 2], b: [f32; 2], t: f32| -> [f32; 2] {
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    };
    let mut push_tri = |p0: Vec3, c0: [f32; 3], u0: [f32; 2], p1: Vec3, c1: [f32; 3], u1: [f32; 2], p2: Vec3, c2: [f32; 3], u2: [f32; 2], fc: Option<[f32; 3]>| {
        // Drop internal cap triangles lying completely on the symmetry plane (would create internal non-manifold walls!)
        if get_c(p0).abs() <= eps && get_c(p1).abs() <= eps && get_c(p2).abs() <= eps {
            return;
        }
        if (p1 - p0).cross(p2 - p0).len_sq() < 1e-12 {
            return;
        }
        let i0 = pos_half.add_vert(p0, c0);
        let i1 = pos_half.add_vert(p1, c1);
        let i2 = pos_half.add_vert(p2, c2);
        if has_uv {
            pos_half.uvs.push(u0);
            pos_half.uvs.push(u1);
            pos_half.uvs.push(u2);
        }
        pos_half.indices.push([i0, i1, i2]);
        if let Some(fcol) = fc {
            pos_half.face_colors.push(fcol);
        }
    };

    for (ti, &[ia, ib, ic]) in mesh.indices.iter().enumerate() {
        let fc = if has_fc { Some(mesh.face_colors[ti]) } else { None };
        let mut pts = [mesh.positions[ia as usize], mesh.positions[ib as usize], mesh.positions[ic as usize]];
        let cols = [mesh.colors[ia as usize], mesh.colors[ib as usize], mesh.colors[ic as usize]];
        let uvs = if has_uv {
            mesh.tri_uvs(ia, ib, ic)
        } else {
            [[0.0, 0.0]; 3]
        };
        let mut ds = [get_c(pts[0]), get_c(pts[1]), get_c(pts[2])];
        for k in 0..3 {
            if ds[k].abs() <= eps {
                ds[k] = 0.0;
                pts[k] = set_zero(pts[k]);
            }
        }
        let inside = [ds[0] >= 0.0, ds[1] >= 0.0, ds[2] >= 0.0];
        let n_in = inside.iter().filter(|&&b| b).count();
        match n_in {
            0 => continue,
            3 => {
                push_tri(pts[0], cols[0], uvs[0], pts[1], cols[1], uvs[1], pts[2], cols[2], uvs[2], fc);
            }
            1 => {
                // Rotate cyclically so k0 is the unique inside vertex (preserves triangle winding!)
                let k0 = if inside[0] { 0 } else if inside[1] { 1 } else { 2 };
                let k1 = (k0 + 1) % 3;
                let k2 = (k0 + 2) % 3;
                let t01 = (ds[k0] / (ds[k0] - ds[k1])).clamp(0.0, 1.0);
                let t02 = (ds[k0] / (ds[k0] - ds[k2])).clamp(0.0, 1.0);
                let p01 = set_zero(pts[k0].lerp(pts[k1], t01));
                let p02 = set_zero(pts[k0].lerp(pts[k2], t02));
                let c01 = lerp_col(cols[k0], cols[k1], t01);
                let c02 = lerp_col(cols[k0], cols[k2], t02);
                let u01 = lerp_uv(uvs[k0], uvs[k1], t01);
                let u02 = lerp_uv(uvs[k0], uvs[k2], t02);
                push_tri(pts[k0], cols[k0], uvs[k0], p01, c01, u01, p02, c02, u02, fc);
            }
            2 => {
                // Rotate cyclically so k2 is the unique outside vertex (preserves triangle winding!)
                let k2 = if !inside[0] { 0 } else if !inside[1] { 1 } else { 2 };
                let k0 = (k2 + 1) % 3;
                let k1 = (k2 + 2) % 3;
                let t12 = (ds[k1] / (ds[k1] - ds[k2])).clamp(0.0, 1.0);
                let t20 = (ds[k0] / (ds[k0] - ds[k2])).clamp(0.0, 1.0);
                let p12 = set_zero(pts[k1].lerp(pts[k2], t12));
                let p20 = set_zero(pts[k0].lerp(pts[k2], t20));
                let c12 = lerp_col(cols[k1], cols[k2], t12);
                let c20 = lerp_col(cols[k0], cols[k2], t20);
                let u12 = lerp_uv(uvs[k1], uvs[k2], t12);
                let u20 = lerp_uv(uvs[k0], uvs[k2], t20);
                push_tri(pts[k0], cols[k0], uvs[k0], pts[k1], cols[k1], uvs[k1], p12, c12, u12, fc);
                push_tri(pts[k0], cols[k0], uvs[k0], p12, c12, u12, p20, c20, u20, fc);
            }
            _ => {}
        }
    }

    if pos_half.indices.is_empty() {
        return;
    }
    // Weld the positive half cleanly so shared seam vertices have unique IDs
    pos_half.weld(1e-5);
    let nv_half = pos_half.positions.len();
    let has_fc_half = pos_half.face_colors.len() == pos_half.indices.len();
    let has_uv_half = pos_half.uvs.len() == nv_half;

    // 2) Mirror across `coord == 0` sharing exact on-plane seam vertices directly (100% watertight!)
    let mut mirror_map = vec![0u32; nv_half];
    for i in 0..nv_half {
        let p = pos_half.positions[i];
        if get_c(p).abs() <= eps * 2.0 {
            pos_half.positions[i] = set_zero(p);
            mirror_map[i] = i as u32;
        } else {
            mirror_map[i] = pos_half.add_vert(mirror_pt(p), pos_half.colors[i]);
            if has_uv_half {
                let u = pos_half.uvs[i];
                pos_half.uvs.push([1.0 - u[0], u[1]]);
            }
        }
    }
    let orig_tri_count = pos_half.indices.len();
    for ti in 0..orig_tri_count {
        let [a, b, c] = pos_half.indices[ti];
        let ma = mirror_map[a as usize];
        let mb = mirror_map[b as usize];
        let mc = mirror_map[c as usize];
        // Flip winding on mirrored copy so outward normals match seamlessly across the plane!
        pos_half.indices.push([ma, mc, mb]);
        if has_fc_half {
            let col = pos_half.face_colors[ti];
            pos_half.face_colors.push(col);
        }
    }
    pos_half.compute_normals();
    *mesh = pos_half;
}
