use crate::math::{Aabb, Vec2, Vec3, basis_from_tangent, catmull_rom_f32, catmull_rom_vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::cmp::Ordering;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub colors: Vec<[f32; 3]>,
    #[serde(default)]
    pub face_colors: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    /// When true, renderer & exporters emit flat faceted normals per triangle
    pub flat_shading: bool,
    /// Optional per-vertex texture coordinates (TEXCOORD_0 in glTF 2.0)
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    /// True when parametric UVs wrap periodically around U in [0, 1) on watertight seam topology
    #[serde(default)]
    pub uv_periodic_u: bool,
    /// True when parametric UVs wrap periodically around V in [0, 1) on closed loop topology
    #[serde(default)]
    pub uv_periodic_v: bool,
    /// Optional named blendshapes / morph targets (per-vertex POSITION deltas, glTF 2.0 targets)
    #[serde(default)]
    pub morph_targets: BTreeMap<String, Vec<[f32; 3]>>,
    /// Active morph target weights (0..1) evaluated during rendering & exported as glTF weights
    #[serde(default)]
    pub morph_weights: BTreeMap<String, f32>,
    /// Optional per-vertex skeletal skinning (4 bone indices + 4 normalized weights, glTF 2.0 standard)
    #[serde(default)]
    pub skin_joints: Vec<[u16; 4]>,
    #[serde(default)]
    pub skin_weights: Vec<[f32; 4]>,
    /// Optional smooth-normal target mode ("ellipsoid" | "sphere" | "") blended during compute_normals()
    #[serde(default)]
    pub normal_target: String,
    /// Blend weight (0.0..=1.0) toward `normal_target` when `!flat_shading`
    #[serde(default)]
    pub normal_blend: f32,
    /// Named semantic vertex zones (e.g. "head", "eyelid_upper", "lips", "arm_L") for masked sculpting/subdivision/texturing
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub zones: BTreeMap<String, Vec<u32>>,
    /// Optional cached vertex normals (recomputed lazily/explicitly)
    #[serde(skip)]
    pub normals: Vec<Vec3>,
    /// Optional cached triangle normals
    #[serde(skip)]
    pub tri_normals: Vec<Vec3>,
}

impl Default for Mesh {
    fn default() -> Self {
        Self::new()
    }
}

impl Mesh {
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            colors: Vec::new(),
            face_colors: Vec::new(),
            indices: Vec::new(),
            flat_shading: true,
            uvs: Vec::new(),
            uv_periodic_u: false,
            uv_periodic_v: false,
            morph_targets: BTreeMap::new(),
            morph_weights: BTreeMap::new(),
            skin_joints: Vec::new(),
            skin_weights: Vec::new(),
            normal_target: String::new(),
            normal_blend: 0.0,
            zones: BTreeMap::new(),
            normals: Vec::new(),
            tri_normals: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty() || self.positions.is_empty()
    }

    pub fn add_vert(&mut self, p: Vec3, c: [f32; 3]) -> u32 {
        let id = self.positions.len() as u32;
        self.positions.push(p);
        self.colors.push(c);
        id
    }

    pub fn add_tri(&mut self, a: u32, b: u32, c: u32) {
        if a != b && b != c && a != c {
            self.indices.push([a, b, c]);
        }
    }

    pub fn add_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.add_tri(a, b, c);
        self.add_tri(a, c, d);
    }

    /// Read triangle corner UVs, unwrapping periodic U/V seam jumps (`[0..1)` -> `[0..1]`) on the fly!
    #[inline]
    pub fn tri_uvs(&self, a: u32, b: u32, c: u32) -> [[f32; 2]; 3] {
        let mut uvs = [self.uvs[a as usize], self.uvs[b as usize], self.uvs[c as usize]];
        if self.uv_periodic_u {
            let min_u = uvs[0][0].min(uvs[1][0]).min(uvs[2][0]);
            let max_u = uvs[0][0].max(uvs[1][0]).max(uvs[2][0]);
            if max_u - min_u > 0.5 {
                for uv in &mut uvs { if uv[0] < 0.5 { uv[0] += 1.0; } }
            }
        }
        if self.uv_periodic_v {
            let min_v = uvs[0][1].min(uvs[1][1]).min(uvs[2][1]);
            let max_v = uvs[0][1].max(uvs[1][1]).max(uvs[2][1]);
            if max_v - min_v > 0.5 {
                for uv in &mut uvs { if uv[1] < 0.5 { uv[1] += 1.0; } }
            }
        }
        uvs
    }

    /// Split periodic U/V wrap seams (`[0..1)` -> `[0..1]`) cleanly into per-corner seam vertices
    /// while preserving pre-split smooth vertex normals, colors, face colors, skin weights, and morphs!
    pub fn resolve_periodic_uvs(&mut self) {
        if (!self.uv_periodic_u && !self.uv_periodic_v)
            || self.uvs.len() != self.positions.len()
            || self.indices.is_empty()
        {
            self.uv_periodic_u = false;
            self.uv_periodic_v = false;
            return;
        }
        let wrap_u = self.uv_periodic_u;
        let wrap_v = self.uv_periodic_v;
        let mut needs_split = false;
        let mut corner_uvs: Vec<[[f32; 2]; 3]> = Vec::with_capacity(self.indices.len());
        for &[ia, ib, ic] in &self.indices {
            let mut uvs = [self.uvs[ia as usize], self.uvs[ib as usize], self.uvs[ic as usize]];
            if wrap_u {
                let min_u = uvs[0][0].min(uvs[1][0]).min(uvs[2][0]);
                let max_u = uvs[0][0].max(uvs[1][0]).max(uvs[2][0]);
                if max_u - min_u > 0.5 {
                    needs_split = true;
                    for uv in &mut uvs {
                        if uv[0] < 0.5 { uv[0] += 1.0; }
                    }
                }
            }
            if wrap_v {
                let min_v = uvs[0][1].min(uvs[1][1]).min(uvs[2][1]);
                let max_v = uvs[0][1].max(uvs[1][1]).max(uvs[2][1]);
                if max_v - min_v > 0.5 {
                    needs_split = true;
                    for uv in &mut uvs {
                        if uv[1] < 0.5 { uv[1] += 1.0; }
                    }
                }
            }
            corner_uvs.push(uvs);
        }
        self.uv_periodic_u = false;
        self.uv_periodic_v = false;
        if !needs_split {
            return;
        }
        self.ensure_normals();
        let nv = self.positions.len();
        let has_norm = self.normals.len() == nv;
        let has_skin = self.skin_joints.len() == nv && self.skin_weights.len() == nv;
        let valid_morphs: Vec<(String, Vec<[f32; 3]>)> = self
            .morph_targets
            .iter()
            .filter(|(_, d)| d.len() == nv)
            .map(|(k, d)| (k.clone(), d.clone()))
            .collect();
        let mut new_morphs: Vec<Vec<[f32; 3]>> = valid_morphs.iter().map(|_| Vec::with_capacity(nv)).collect();

        let mut new_pos = Vec::with_capacity(nv + 32);
        let mut new_norm = if has_norm { Vec::with_capacity(nv + 32) } else { Vec::new() };
        let mut new_col = Vec::with_capacity(nv + 32);
        let mut new_uv = Vec::with_capacity(nv + 32);
        let mut new_sj = if has_skin { Vec::with_capacity(nv + 32) } else { Vec::new() };
        let mut new_sw = if has_skin { Vec::with_capacity(nv + 32) } else { Vec::new() };
        let mut new_idx = Vec::with_capacity(self.indices.len());
        let mut map: HashMap<(u32, i64, i64), u32> = HashMap::with_capacity(nv * 2);
        let mut old_to_new: Vec<Vec<u32>> = if !self.zones.is_empty() { vec![Vec::new(); nv] } else { Vec::new() };

        for (ti, &[ia, ib, ic]) in self.indices.iter().enumerate() {
            let orig = [ia, ib, ic];
            let uvs = corner_uvs[ti];
            let mut tri_out = [0u32; 3];
            for c in 0..3 {
                let vi = orig[c];
                let uv = [
                    if uvs[c][0].is_finite() { uvs[c][0] } else { 0.0 },
                    if uvs[c][1].is_finite() { uvs[c][1] } else { 0.0 },
                ];
                let key = (vi, (uv[0] as f64 * 10000.0).round() as i64, (uv[1] as f64 * 10000.0).round() as i64);
                let dst_i = *map.entry(key).or_insert_with(|| {
                    let id = new_pos.len() as u32;
                    let u = vi as usize;
                    new_pos.push(self.positions[u]);
                    if has_norm { new_norm.push(self.normals[u]); }
                    new_col.push(self.colors[u]);
                    new_uv.push(uv);
                    if has_skin {
                        new_sj.push(self.skin_joints[u]);
                        new_sw.push(self.skin_weights[u]);
                    }
                    for (mi, (_, deltas)) in valid_morphs.iter().enumerate() {
                        new_morphs[mi].push(deltas[u]);
                    }
                    if !old_to_new.is_empty() {
                        old_to_new[u].push(id);
                    }
                    id
                });
                tri_out[c] = dst_i;
            }
            new_idx.push(tri_out);
        }

        if !self.zones.is_empty() {
            let mut remapped = std::collections::BTreeMap::new();
            for (zn, vs) in &self.zones {
                let mut nv_list = Vec::with_capacity(vs.len());
                for &ov in vs {
                    if let Some(clones) = old_to_new.get(ov as usize) {
                        nv_list.extend_from_slice(clones);
                    }
                }
                nv_list.sort_unstable();
                nv_list.dedup();
                if !nv_list.is_empty() {
                    remapped.insert(zn.clone(), nv_list);
                }
            }
            self.zones = remapped;
        }

        self.positions = new_pos;
        if has_norm { self.normals = new_norm; }
        self.colors = new_col;
        self.uvs = new_uv;
        if has_skin {
            self.skin_joints = new_sj;
            self.skin_weights = new_sw;
        }
        if !valid_morphs.is_empty() {
            self.morph_targets.clear();
            for ((k, _), deltas) in valid_morphs.into_iter().zip(new_morphs.into_iter()) {
                self.morph_targets.insert(k, deltas);
            }
        }
        self.indices = new_idx;
        if has_norm && !self.flat_shading && self.normal_blend <= 1e-4 {
            self.tri_normals = self.indices.iter().map(|&[a, b, c]| {
                let pa = self.positions[a as usize];
                let pb = self.positions[b as usize];
                let pc = self.positions[c as usize];
                (pb - pa).cross(pc - pa).norm_or(Vec3::Y)
            }).collect();
        } else {
            self.compute_normals();
        }
    }

    pub fn merge(&mut self, other: &Mesh) {
        if self.uv_periodic_u || self.uv_periodic_v {
            self.resolve_periodic_uvs();
        }
        let owned_other;
        let other = if other.uv_periodic_u || other.uv_periodic_v {
            let mut c = other.clone();
            c.resolve_periodic_uvs();
            owned_other = c;
            &owned_other
        } else {
            other
        };
        let had_fc = !self.face_colors.is_empty() || !other.face_colors.is_empty();
        if had_fc && self.face_colors.len() != self.indices.len() {
            self.ensure_face_colors();
        }
        let had_skin = !self.skin_joints.is_empty() || !other.skin_joints.is_empty();
        if had_skin && self.skin_joints.len() != self.positions.len() {
            self.skin_joints.resize(self.positions.len(), [0; 4]);
            self.skin_weights.resize(self.positions.len(), [1.0, 0.0, 0.0, 0.0]);
        }
        let had_uv = !self.uvs.is_empty() || !other.uvs.is_empty();
        if had_uv && self.uvs.len() != self.positions.len() {
            self.uvs.resize(self.positions.len(), [0.0, 0.0]);
        }
        let off = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.colors.extend_from_slice(&other.colors);
        self.morph_targets.clear();
        self.morph_weights.clear();
        if had_uv {
            if other.uvs.len() == other.positions.len() {
                self.uvs.extend_from_slice(&other.uvs);
            } else {
                self.uvs.resize(self.positions.len(), [0.0, 0.0]);
            }
        }
        if had_skin {
            if other.skin_joints.len() == other.positions.len() && other.skin_weights.len() == other.positions.len() {
                self.skin_joints.extend_from_slice(&other.skin_joints);
                self.skin_weights.extend_from_slice(&other.skin_weights);
            } else {
                self.skin_joints.resize(self.positions.len(), [0; 4]);
                self.skin_weights.resize(self.positions.len(), [1.0, 0.0, 0.0, 0.0]);
            }
        }
        if had_fc {
            if other.face_colors.len() == other.indices.len() {
                self.face_colors.extend_from_slice(&other.face_colors);
            } else {
                for &[a, b, c] in &other.indices {
                    let ca = other.colors[a as usize];
                    let cb = other.colors[b as usize];
                    let cc = other.colors[c as usize];
                    self.face_colors.push([
                        (ca[0] + cb[0] + cc[0]) / 3.0,
                        (ca[1] + cb[1] + cc[1]) / 3.0,
                        (ca[2] + cb[2] + cc[2]) / 3.0,
                    ]);
                }
            }
        }
        for &[a, b, c] in &other.indices {
            self.indices.push([a + off, b + off, c + off]);
        }
        for (zname, verts) in &other.zones {
            let entry = self.zones.entry(zname.clone()).or_default();
            entry.extend(verts.iter().map(|&v| v + off));
            entry.sort_unstable();
            entry.dedup();
        }
        self.normals.clear();
        self.tri_normals.clear();
    }

    pub fn ensure_face_colors(&mut self) {
        if self.face_colors.len() == self.indices.len() {
            return;
        }
        self.face_colors.clear();
        self.face_colors.reserve(self.indices.len());
        for &[a, b, c] in &self.indices {
            let ca = self.colors[a as usize];
            let cb = self.colors[b as usize];
            let cc = self.colors[c as usize];
            self.face_colors.push([
                (ca[0] + cb[0] + cc[0]) / 3.0,
                (ca[1] + cb[1] + cc[1]) / 3.0,
                (ca[2] + cb[2] + cc[2]) / 3.0,
            ]);
        }
    }

    pub fn bbox(&self) -> Aabb {
        let mut b = Aabb::empty();
        for &p in &self.positions {
            b.expand(p);
        }
        b
    }

    pub fn compute_normals(&mut self) {
        let nv = self.positions.len();
        let nt = self.indices.len();
        self.normals.clear();
        self.normals.resize(nv, Vec3::ZERO);
        self.tri_normals.clear();
        self.tri_normals.reserve(nt);
        for &[a, b, c] in &self.indices {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let cr = (pb - pa).cross(pc - pa);
            let n = cr.norm_or(Vec3::Y);
            self.tri_normals.push(n);
            self.normals[a as usize] += cr;
            self.normals[b as usize] += cr;
            self.normals[c as usize] += cr;
        }
        for n in &mut self.normals {
            *n = n.norm_or(Vec3::Y);
        }
        // Optional smooth egg/sphere normal transfer (ideal for anime faces, foliage & stylized domes!)
        if !self.flat_shading && self.normal_blend > 1e-4 && !self.positions.is_empty() {
            let mode = self.normal_target.as_str();
            if matches!(mode, "ellipsoid" | "sphere") {
                let bb = self.bbox();
                if bb.is_valid() {
                    let c = bb.center();
                    let h = (bb.max - bb.min) * 0.5;
                    let inv_rx2 = 1.0 / (h.x.max(1e-4) * h.x.max(1e-4));
                    let inv_ry2 = 1.0 / (h.y.max(1e-4) * h.y.max(1e-4));
                    let inv_rz2 = 1.0 / (h.z.max(1e-4) * h.z.max(1e-4));
                    let b = self.normal_blend.clamp(0.0, 1.0);
                    let ib = 1.0 - b;
                    for i in 0..nv {
                        let d = self.positions[i] - c;
                        let target_n = if mode == "ellipsoid" {
                            Vec3::new(d.x * inv_rx2, d.y * inv_ry2, d.z * inv_rz2).norm_or(self.normals[i])
                        } else {
                            d.norm_or(self.normals[i])
                        };
                        self.normals[i] = (self.normals[i] * ib + target_n * b).norm_or(target_n);
                    }
                }
            }
        }
    }

    pub fn ensure_normals(&mut self) {
        if self.normals.len() != self.positions.len() || self.tri_normals.len() != self.indices.len()
        {
            self.compute_normals();
        }
    }

    /// Validate & sanitize untrusted mesh invariants (prevents OOB index/color panics on malformed .karv.json!).
    pub fn validate_and_sanitize(&mut self, part_name: &str) -> Result<(), String> {
        let nv = self.positions.len();
        for (i, p) in self.positions.iter().enumerate() {
            if !p.is_finite() {
                return Err(format!("part '{part_name}' has non-finite vertex position at index {i}"));
            }
        }
        for (ti, &[a, b, c]) in self.indices.iter().enumerate() {
            if a as usize >= nv || b as usize >= nv || c as usize >= nv {
                return Err(format!(
                    "part '{part_name}' triangle {ti} has out-of-bounds vertex index [{a}, {b}, {c}] (mesh has {nv} vertices)"
                ));
            }
        }
        if self.colors.len() < nv {
            self.colors.resize(nv, [0.78, 0.72, 0.66]);
        } else if self.colors.len() > nv {
            self.colors.truncate(nv);
        }
        for c in &mut self.colors {
            for ch in c.iter_mut() {
                if !ch.is_finite() { *ch = 0.75; } else { *ch = ch.clamp(0.0, 1.0); }
            }
        }
        if !self.face_colors.is_empty() && self.face_colors.len() != self.indices.len() {
            self.face_colors.clear();
        }
        if !self.uvs.is_empty() && self.uvs.len() != nv {
            self.uvs.clear();
        }
        for uv in &mut self.uvs {
            if !uv[0].is_finite() { uv[0] = 0.0; }
            if !uv[1].is_finite() { uv[1] = 0.0; }
        }
        if !self.skin_joints.is_empty() && (self.skin_joints.len() != nv || self.skin_weights.len() != nv) {
            self.skin_joints.clear();
            self.skin_weights.clear();
        }
        self.morph_targets.retain(|_, d| d.len() == nv && d.iter().all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite()));
        self.morph_weights.retain(|k, w| self.morph_targets.contains_key(k) && w.is_finite());
        if !self.normal_blend.is_finite() {
            self.normal_blend = 0.0;
        } else {
            self.normal_blend = self.normal_blend.clamp(0.0, 1.0);
        }
        if !matches!(self.normal_target.as_str(), "" | "ellipsoid" | "sphere") {
            self.normal_target.clear();
            self.normal_blend = 0.0;
        }
        for verts in self.zones.values_mut() {
            verts.retain(|&v| (v as usize) < nv);
            verts.sort_unstable();
            verts.dedup();
        }
        self.zones.retain(|_, v| !v.is_empty());
        Ok(())
    }

    pub fn signed_volume(&self) -> f32 {
        if self.positions.is_empty() || self.indices.is_empty() {
            return 0.0;
        }
        // Anchor tetrahedra to p0 in f64 so small closed meshes far from world origin never suffer f32 cancellation!
        let p0 = self.positions[0];
        let mut v = 0.0f64;
        for &[a, b, c] in &self.indices {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let ax = (pa.x - p0.x) as f64;
            let ay = (pa.y - p0.y) as f64;
            let az = (pa.z - p0.z) as f64;
            let ex = (pb.x - pa.x) as f64;
            let ey = (pb.y - pa.y) as f64;
            let ez = (pb.z - pa.z) as f64;
            let fx = (pc.x - pa.x) as f64;
            let fy = (pc.y - pa.y) as f64;
            let fz = (pc.z - pa.z) as f64;
            let cx = ey * fz - ez * fy;
            let cy = ez * fx - ex * fz;
            let cz = ex * fy - ey * fx;
            v += (ax * cx + ay * cy + az * cz) / 6.0;
        }
        v as f32
    }

    #[allow(dead_code)]
    pub fn surface_area(&self) -> f32 {
        let mut s = 0.0f32;
        for &[a, b, c] in &self.indices {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            s += 0.5 * (pb - pa).cross(pc - pa).len();
        }
        s
    }

    pub fn fix_winding(&mut self) {
        if self.signed_volume() < 0.0 {
            for t in &mut self.indices {
                t.swap(1, 2);
            }
            self.compute_normals();
        }
    }

    /// Apply linear rotation + scale (without translation) to all morph target displacement vectors!
    pub fn transform_morphs(&mut self, rotate_deg: Vec3, scale: Vec3) {
        if self.morph_targets.is_empty() {
            return;
        }
        for deltas in self.morph_targets.values_mut() {
            for d in deltas.iter_mut() {
                let v = Vec3::from_arr(*d).mul_comp(scale).rotate_euler_deg(rotate_deg);
                *d = v.to_arr();
            }
        }
    }

    pub fn transform(&mut self, translate: Vec3, rotate_deg: Vec3, scale: Vec3) {
        for p in &mut self.positions {
            *p = p.mul_comp(scale).rotate_euler_deg(rotate_deg) + translate;
        }
        self.transform_morphs(rotate_deg, scale);
        let neg_flip = (scale.x * scale.y * scale.z) < 0.0;
        if neg_flip {
            for t in &mut self.indices {
                t.swap(1, 2);
            }
        }
        self.compute_normals();
    }

    pub fn set_color(&mut self, c: [f32; 3]) {
        for vc in &mut self.colors {
            *vc = c;
        }
        if !self.face_colors.is_empty() {
            for fc in &mut self.face_colors {
                *fc = c;
            }
        }
    }

    pub fn mirror_copy(&mut self, axis: char) {
        let nv = self.positions.len();
        let nt = self.indices.len();
        let has_fc = self.face_colors.len() == nt;
        let has_uv = self.uvs.len() == nv;
        let has_skin = self.skin_joints.len() == nv && self.skin_weights.len() == nv;
        self.positions.reserve(nv);
        self.colors.reserve(nv);
        self.indices.reserve(nt);
        for i in 0..nv {
            self.positions.push(self.positions[i].mirror_axis(axis));
            self.colors.push(self.colors[i]);
            if has_uv {
                self.uvs.push(self.uvs[i]);
            }
            if has_skin {
                self.skin_joints.push(self.skin_joints[i]);
                self.skin_weights.push(self.skin_weights[i]);
            }
        }
        if !has_uv { self.uvs.clear(); }
        if !has_skin { self.skin_joints.clear(); self.skin_weights.clear(); }
        let flip_delta = |d: [f32; 3]| -> [f32; 3] {
            match axis.to_ascii_lowercase() {
                'y' => [d[0], -d[1], d[2]],
                'z' => [d[0], d[1], -d[2]],
                _ => [-d[0], d[1], d[2]],
            }
        };
        let valid_morphs: Vec<(String, Vec<[f32; 3]>)> = self.morph_targets.iter()
            .filter(|(_, d)| d.len() == nv)
            .map(|(k, d)| {
                let mut out = Vec::with_capacity(nv * 2);
                out.extend_from_slice(d);
                for &v in d { out.push(flip_delta(v)); }
                (k.clone(), out)
            })
            .collect();
        self.morph_targets.clear();
        for (k, v) in valid_morphs {
            self.morph_targets.insert(k, v);
        }
        self.morph_weights.retain(|k, _| self.morph_targets.contains_key(k));
        let off = nv as u32;
        if !self.zones.is_empty() {
            let orig_zones = self.zones.clone();
            for (zname, verts) in orig_zones {
                let target_z = if axis.eq_ignore_ascii_case(&'x') {
                    crate::rig::swap_lr_bone_name(&zname).unwrap_or(zname)
                } else {
                    zname
                };
                let entry = self.zones.entry(target_z).or_default();
                entry.extend(verts.iter().map(|&v| v + off));
                entry.sort_unstable();
                entry.dedup();
            }
        }
        for i in 0..nt {
            let [a, b, c] = self.indices[i];
            // Reverse winding for mirrored half
            self.indices.push([a + off, c + off, b + off]);
            if has_fc {
                let fc = self.face_colors[i];
                self.face_colors.push(fc);
            }
        }
        self.compute_normals();
    }

    pub fn mirrored(&self, axis: char) -> Mesh {
        let mut m = self.clone();
        for p in &mut m.positions {
            *p = p.mirror_axis(axis);
        }
        for deltas in m.morph_targets.values_mut() {
            for d in deltas.iter_mut() {
                match axis.to_ascii_lowercase() {
                    'y' => d[1] = -d[1],
                    'z' => d[2] = -d[2],
                    _ => d[0] = -d[0],
                }
            }
        }
        for t in &mut m.indices {
            t.swap(1, 2);
        }
        if axis.eq_ignore_ascii_case(&'x') && !m.zones.is_empty() {
            let mut swapped = BTreeMap::new();
            for (zname, verts) in std::mem::take(&mut m.zones) {
                let new_name = crate::rig::swap_lr_bone_name(&zname).unwrap_or(zname);
                let entry = swapped.entry(new_name).or_insert_with(Vec::new);
                entry.extend(verts);
                entry.sort_unstable();
                entry.dedup();
            }
            m.zones = swapped;
        }
        m.compute_normals();
        m
    }

    pub fn build_adjacency(&self) -> Vec<Vec<u32>> {
        let nv = self.positions.len();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for &[a, b, c] in &self.indices {
            let pairs = [(a, b), (b, c), (c, a)];
            for (u, v) in pairs {
                let lu = &mut adj[u as usize];
                if !lu.contains(&v) {
                    lu.push(v);
                }
                let lv = &mut adj[v as usize];
                if !lv.contains(&u) {
                    lv.push(u);
                }
            }
        }
        adj
    }

    /// Weld vertices within epsilon distance while preserving UVs, skin weights, and morph targets!
    pub fn weld(&mut self, eps: f32) {
        if self.positions.is_empty() {
            return;
        }
        let wrap_u = self.uv_periodic_u;
        let wrap_v = self.uv_periodic_v;
        let n_orig = self.positions.len();
        let has_uv = self.uvs.len() == n_orig;
        let has_skin = self.skin_joints.len() == n_orig && self.skin_weights.len() == n_orig;
        let inv = 1.0f64 / (eps.max(1e-8) as f64);
        let bmin = self.bbox().min;
        let mut map: HashMap<(i64, i64, i64), u32> = HashMap::new();
        let mut remap = vec![0u32; n_orig];
        let mut new_pos: Vec<Vec3> = Vec::with_capacity(n_orig);
        let mut new_col: Vec<[f32; 3]> = Vec::with_capacity(self.colors.len());
        let mut new_uv: Vec<[f32; 2]> = if has_uv { Vec::with_capacity(n_orig) } else { Vec::new() };
        let mut skin_accum: Vec<HashMap<u16, f32>> = if has_skin { Vec::with_capacity(n_orig) } else { Vec::new() };
        let mut counts = Vec::with_capacity(n_orig);

        for (i, &p) in self.positions.iter().enumerate() {
            let key = (
                ((p.x as f64 - bmin.x as f64) * inv).round() as i64,
                ((p.y as f64 - bmin.y as f64) * inv).round() as i64,
                ((p.z as f64 - bmin.z as f64) * inv).round() as i64,
            );
            if let Some(&id) = map.get(&key) {
                remap[i] = id;
                let k = id as usize;
                let c = counts[k] as f32;
                new_pos[k] = (new_pos[k] * c + p) / (c + 1.0);
                for ch in 0..3 {
                    new_col[k][ch] = (new_col[k][ch] * c + self.colors[i][ch]) / (c + 1.0);
                }
                if has_uv {
                    let mut u_add = self.uvs[i][0];
                    if wrap_u && (u_add - new_uv[k][0]).abs() > 0.5 {
                        if u_add < new_uv[k][0] { u_add += 1.0; } else { u_add -= 1.0; }
                    }
                    let mut v_add = self.uvs[i][1];
                    if wrap_v && (v_add - new_uv[k][1]).abs() > 0.5 {
                        if v_add < new_uv[k][1] { v_add += 1.0; } else { v_add -= 1.0; }
                    }
                    new_uv[k][0] = (new_uv[k][0] * c + u_add) / (c + 1.0);
                    new_uv[k][1] = (new_uv[k][1] * c + v_add) / (c + 1.0);
                    if wrap_u { new_uv[k][0] = new_uv[k][0].rem_euclid(1.0); }
                    if wrap_v { new_uv[k][1] = new_uv[k][1].rem_euclid(1.0); }
                }
                if has_skin {
                    let acc = &mut skin_accum[k];
                    for m in 0..4 {
                        let w = self.skin_weights[i][m];
                        if w > 1e-6 {
                            *acc.entry(self.skin_joints[i][m]).or_insert(0.0) += w;
                        }
                    }
                }
                counts[k] += 1;
            } else {
                let id = new_pos.len() as u32;
                map.insert(key, id);
                remap[i] = id;
                new_pos.push(p);
                new_col.push(self.colors[i]);
                if has_uv {
                    new_uv.push(self.uvs[i]);
                }
                if has_skin {
                    let mut acc = HashMap::new();
                    for m in 0..4 {
                        let w = self.skin_weights[i][m];
                        if w > 1e-6 {
                            *acc.entry(self.skin_joints[i][m]).or_insert(0.0) += w;
                        }
                    }
                    skin_accum.push(acc);
                }
                counts.push(1u32);
            }
        }

        let new_nv = new_pos.len();
        let has_fc = self.face_colors.len() == self.indices.len();
        let mut new_tris = Vec::with_capacity(self.indices.len());
        let mut new_fc = if has_fc { Vec::with_capacity(self.indices.len()) } else { Vec::new() };
        for (ti, &[a, b, c]) in self.indices.iter().enumerate() {
            let ra = remap[a as usize];
            let rb = remap[b as usize];
            let rc = remap[c as usize];
            if ra != rb && rb != rc && ra != rc {
                new_tris.push([ra, rb, rc]);
                if has_fc {
                    new_fc.push(self.face_colors[ti]);
                }
            }
        }

        // Remap morph target deltas by averaging across welded vertices
        if !self.morph_targets.is_empty() {
            let mut new_morphs = std::collections::BTreeMap::new();
            for (mname, deltas) in &self.morph_targets {
                if deltas.len() == n_orig {
                    let mut nd = vec![[0.0f32; 3]; new_nv];
                    for (i, d) in deltas.iter().enumerate() {
                        let k = remap[i] as usize;
                        nd[k][0] += d[0];
                        nd[k][1] += d[1];
                        nd[k][2] += d[2];
                    }
                    for k in 0..new_nv {
                        let inv_c = 1.0 / counts[k].max(1) as f32;
                        nd[k][0] *= inv_c;
                        nd[k][1] *= inv_c;
                        nd[k][2] *= inv_c;
                    }
                    new_morphs.insert(mname.clone(), nd);
                }
            }
            self.morph_targets = new_morphs;
            self.morph_weights.retain(|k, _| self.morph_targets.contains_key(k));
        }
        if !self.zones.is_empty() {
            for verts in self.zones.values_mut() {
                for v in verts.iter_mut() {
                    if (*v as usize) < remap.len() {
                        *v = remap[*v as usize];
                    }
                }
                verts.retain(|&v| (v as usize) < new_nv);
                verts.sort_unstable();
                verts.dedup();
            }
            self.zones.retain(|_, v| !v.is_empty());
        }

        self.positions = new_pos;
        self.colors = new_col;
        self.indices = new_tris;
        self.face_colors = new_fc;
        self.uvs = new_uv;
        if has_skin {
            let mut nj = Vec::with_capacity(new_nv);
            let mut nw = Vec::with_capacity(new_nv);
            for acc in skin_accum {
                let mut pairs: Vec<(u16, f32)> = acc.into_iter().collect();
                pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let mut j = [0u16; 4];
                let mut w = [0.0f32; 4];
                let mut sum = 0.0f32;
                for m in 0..pairs.len().min(4) {
                    j[m] = pairs[m].0;
                    w[m] = pairs[m].1;
                    sum += pairs[m].1;
                }
                if sum > 1e-6 {
                    for m in 0..4 { w[m] /= sum; }
                } else {
                    w[0] = 1.0;
                }
                nj.push(j);
                nw.push(w);
            }
            self.skin_joints = nj;
            self.skin_weights = nw;
        } else {
            self.skin_joints.clear();
            self.skin_weights.clear();
        }
        self.compute_normals();
    }

    /// Blend two 4-bone skin weight entries equally (50/50) and renormalize top-4 influences.
    pub fn blend_skin_pair(
        ja: [u16; 4], wa: [f32; 4],
        jb: [u16; 4], wb: [f32; 4],
    ) -> ([u16; 4], [f32; 4]) {
        let mut acc: Vec<(u16, f32)> = Vec::with_capacity(8);
        for &(js, ws) in &[(ja, wa), (jb, wb)] {
            for k in 0..4 {
                if ws[k] > 1e-6 {
                    if let Some(e) = acc.iter_mut().find(|(j, _)| *j == js[k]) {
                        e.1 += ws[k] * 0.5;
                    } else {
                        acc.push((js[k], ws[k] * 0.5));
                    }
                }
            }
        }
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        let mut out_j = [0u16; 4];
        let mut out_w = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (i, &(j, w)) in acc.iter().take(4).enumerate() {
            out_j[i] = j;
            out_w[i] = w;
            sum += w;
        }
        if sum > 1e-6 {
            for w in &mut out_w { *w /= sum; }
        } else {
            out_w[0] = 1.0;
        }
        (out_j, out_w)
    }

    /// Loop-style smooth subdivision (or midpoint linear subdivision when smooth=false).
    /// Preserves UVs, face_colors, skeletal skin weights, and subdivides morph targets cleanly!
    pub fn subdivide(&mut self, levels: u32, smooth: bool) {
        for _ in 0..levels.min(4) {
            let nv = self.positions.len();
            let has_uv = self.uvs.len() == nv;
            let has_skin = self.skin_joints.len() == nv && self.skin_weights.len() == nv;
            let morph_keys: Vec<String> = self.morph_targets.iter()
                .filter(|(_, d)| d.len() == nv)
                .map(|(k, _)| k.clone())
                .collect();
            let mut new_morphs: Vec<Vec<[f32; 3]>> = morph_keys.iter()
                .map(|k| self.morph_targets[k].clone())
                .collect();
            let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
            let mut edge_opp: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            let mut new_pos = self.positions.clone();
            let mut new_col = self.colors.clone();
            let mut new_uv = if has_uv { self.uvs.clone() } else { Vec::new() };
            let mut new_sj = if has_skin { self.skin_joints.clone() } else { Vec::new() };
            let mut new_sw = if has_skin { self.skin_weights.clone() } else { Vec::new() };
            let zone_names: Vec<String> = self.zones.keys().cloned().collect();
            let mut vert_zones: Vec<Vec<usize>> = if !zone_names.is_empty() { vec![Vec::new(); nv] } else { Vec::new() };
            for (zi, zn) in zone_names.iter().enumerate() {
                if let Some(vs) = self.zones.get(zn) {
                    for &vi in vs {
                        if (vi as usize) < nv { vert_zones[vi as usize].push(zi); }
                    }
                }
            }
            let mut new_zones: Vec<Vec<u32>> = zone_names.iter()
                .map(|zn| self.zones.get(zn).cloned().unwrap_or_default())
                .collect();

            if smooth {
                for &[a, b, c] in &self.indices {
                    for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let key = if u < v { (u, v) } else { (v, u) };
                        edge_opp.entry(key).or_default().push(opp);
                    }
                }
            }

            let mut get_mid = |u: u32, v: u32| -> u32 {
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(&id) = edge_mid.get(&key) {
                    return id;
                }
                let pu = self.positions[u as usize];
                let pv = self.positions[v as usize];
                let p = if smooth {
                    if let Some(opps) = edge_opp.get(&key) {
                        if opps.len() == 2 {
                            (pu + pv) * 0.375
                                + (self.positions[opps[0] as usize]
                                    + self.positions[opps[1] as usize])
                                    * 0.125
                        } else {
                            (pu + pv) * 0.5
                        }
                    } else {
                        (pu + pv) * 0.5
                    }
                } else {
                    (pu + pv) * 0.5
                };
                let cu = self.colors[u as usize];
                let cv = self.colors[v as usize];
                let col = [
                    0.5 * (cu[0] + cv[0]),
                    0.5 * (cu[1] + cv[1]),
                    0.5 * (cu[2] + cv[2]),
                ];
                let id = new_pos.len() as u32;
                new_pos.push(p);
                new_col.push(col);
                if has_uv {
                    let ua = self.uvs[u as usize];
                    let ub = self.uvs[v as usize];
                    let mut u0 = ua[0];
                    let mut u1 = ub[0];
                    if self.uv_periodic_u && (u1 - u0).abs() > 0.5 {
                        if u0 < u1 { u0 += 1.0; } else { u1 += 1.0; }
                    }
                    let mut v0 = ua[1];
                    let mut v1 = ub[1];
                    if self.uv_periodic_v && (v1 - v0).abs() > 0.5 {
                        if v0 < v1 { v0 += 1.0; } else { v1 += 1.0; }
                    }
                    let um = if self.uv_periodic_u { (0.5 * (u0 + u1)).rem_euclid(1.0) } else { 0.5 * (u0 + u1) };
                    let vm = if self.uv_periodic_v { (0.5 * (v0 + v1)).rem_euclid(1.0) } else { 0.5 * (v0 + v1) };
                    new_uv.push([um, vm]);
                }
                if has_skin {
                    let (bj, bw) = Self::blend_skin_pair(
                        self.skin_joints[u as usize], self.skin_weights[u as usize],
                        self.skin_joints[v as usize], self.skin_weights[v as usize],
                    );
                    new_sj.push(bj);
                    new_sw.push(bw);
                }
                for md in &mut new_morphs {
                    let du = md[u as usize];
                    let dv = md[v as usize];
                    md.push([0.5 * (du[0] + dv[0]), 0.5 * (du[1] + dv[1]), 0.5 * (du[2] + dv[2])]);
                }
                if !vert_zones.is_empty() {
                    let zu = &vert_zones[u as usize];
                    let zv = &vert_zones[v as usize];
                    for &zi in zu {
                        if zv.contains(&zi) {
                            new_zones[zi].push(id);
                        }
                    }
                }
                edge_mid.insert(key, id);
                id
            };

            let has_fc = self.face_colors.len() == self.indices.len();
            let mut new_fc = Vec::with_capacity(if has_fc { self.indices.len() * 4 } else { 0 });
            let mut new_tris = Vec::with_capacity(self.indices.len() * 4);
            for (ti, &[a, b, c]) in self.indices.iter().enumerate() {
                let ab = get_mid(a, b);
                let bc = get_mid(b, c);
                let ca = get_mid(c, a);
                new_tris.push([a, ab, ca]);
                new_tris.push([ab, b, bc]);
                new_tris.push([ca, bc, c]);
                new_tris.push([ab, bc, ca]);
                if has_fc {
                    let fc = self.face_colors[ti];
                    new_fc.extend_from_slice(&[fc, fc, fc, fc]);
                }
            }

            if smooth {
                let adj = self.build_adjacency();
                for i in 0..nv {
                    let nbrs = &adj[i];
                    let n = nbrs.len();
                    if n >= 3 {
                        // Check boundary edge count quickly
                        let mut is_boundary = false;
                        let mut b_sum = Vec3::ZERO;
                        let mut b_cnt = 0;
                        for &nb in nbrs {
                            let key = if (i as u32) < nb {
                                (i as u32, nb)
                            } else {
                                (nb, i as u32)
                            };
                            if edge_opp.get(&key).map(|v| v.len()).unwrap_or(0) == 1 {
                                is_boundary = true;
                                b_sum += self.positions[nb as usize];
                                b_cnt += 1;
                            }
                        }
                        if is_boundary && b_cnt >= 2 {
                            new_pos[i] = self.positions[i] * 0.75 + b_sum * (0.25 / b_cnt as f32);
                        } else {
                            let nf = n as f32;
                            let beta = if n == 3 {
                                3.0 / 16.0
                            } else {
                                (0.625 - (0.375 + 0.25 * (2.0 * std::f32::consts::PI / nf).cos()).powi(2)) / nf
                            };
                            let mut sum = Vec3::ZERO;
                            for &nb in nbrs {
                                sum += self.positions[nb as usize];
                            }
                            new_pos[i] = self.positions[i] * (1.0 - nf * beta) + sum * beta;
                        }
                    }
                }
            }

            self.positions = new_pos;
            self.colors = new_col;
            self.indices = new_tris;
            self.face_colors = new_fc;
            if has_uv { self.uvs = new_uv; } else { self.uvs.clear(); }
            if has_skin {
                self.skin_joints = new_sj;
                self.skin_weights = new_sw;
            } else {
                self.skin_joints.clear();
                self.skin_weights.clear();
            }
            self.morph_targets.clear();
            for (k, md) in morph_keys.into_iter().zip(new_morphs.into_iter()) {
                self.morph_targets.insert(k, md);
            }
            if !zone_names.is_empty() {
                self.zones.clear();
                for (zn, mut zv) in zone_names.into_iter().zip(new_zones.into_iter()) {
                    zv.sort_unstable();
                    zv.dedup();
                    if !zv.is_empty() { self.zones.insert(zn, zv); }
                }
            }
        }
        self.compute_normals();
    }

    /// Quadric Error Metrics (QEM) curvature-preserving low-poly decimation.
    /// Keeps silhouettes & sharp creases intact while drastically lowering triangle count.
    /// Preserves vertex colors, UVs (seam-safe), and skeletal skin weights across every collapse!
    pub fn decimate_qem(&mut self, target_tris: usize) {
        let target_tris = target_tris.max(4);
        if self.indices.len() <= target_tris {
            return;
        }
        if self.uvs.len() == self.positions.len() && (self.uv_periodic_u || self.uv_periodic_v) {
            self.resolve_periodic_uvs();
        }
        let has_uvs = self.uvs.len() == self.positions.len();
        let has_skin = self.skin_joints.len() == self.positions.len() && self.skin_weights.len() == self.positions.len();
        // Symmetric 4x4 matrix stored as 10 f64s:
        // [0]=a2, [1]=ab, [2]=ac, [3]=ad, [4]=b2, [5]=bc, [6]=bd, [7]=c2, [8]=cd, [9]=d2
        #[derive(Clone, Copy, Default)]
        struct Quad([f64; 10]);
        impl Quad {
            fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
                Self([
                    a * a, a * b, a * c, a * d,
                    b * b, b * c, b * d,
                    c * c, c * d,
                    d * d,
                ])
            }
            fn add(self, o: Self) -> Self {
                let mut r = [0.0; 10];
                for i in 0..10 {
                    r[i] = self.0[i] + o.0[i];
                }
                Self(r)
            }
            fn eval(&self, p: Vec3) -> f64 {
                let (x, y, z) = (p.x as f64, p.y as f64, p.z as f64);
                let q = &self.0;
                q[0] * x * x
                    + 2.0 * q[1] * x * y
                    + 2.0 * q[2] * x * z
                    + 2.0 * q[3] * x
                    + q[4] * y * y
                    + 2.0 * q[5] * y * z
                    + 2.0 * q[6] * y
                    + q[7] * z * z
                    + 2.0 * q[8] * z
                    + q[9]
            }
            fn solve_optimal(&self, a: Vec3, b: Vec3) -> (Vec3, f64) {
                // Attempt 3x3 solve for Q' * x = -[ad, bd, cd]
                let q = &self.0;
                let a00 = q[0]; let a01 = q[1]; let a02 = q[2];
                let a11 = q[4]; let a12 = q[5]; let a22 = q[7];
                let det = a00 * (a11 * a22 - a12 * a12)
                    - a01 * (a01 * a22 - a12 * a02)
                    + a02 * (a01 * a12 - a11 * a02);
                if det.abs() > 1e-10 {
                    let b0 = -q[3]; let b1 = -q[6]; let b2 = -q[8];
                    let inv = 1.0 / det;
                    let x = ((a11 * a22 - a12 * a12) * b0
                        + (a02 * a12 - a01 * a22) * b1
                        + (a01 * a12 - a02 * a11) * b2) * inv;
                    let y = ((a02 * a12 - a01 * a22) * b0
                        + (a00 * a22 - a02 * a02) * b1
                        + (a02 * a01 - a00 * a12) * b2) * inv;
                    let z = ((a01 * a12 - a02 * a11) * b0
                        + (a02 * a01 - a00 * a12) * b1
                        + (a00 * a11 - a01 * a01) * b2) * inv;
                    let opt = Vec3::new(x as f32, y as f32, z as f32);
                    // Clamp wild extrapolations (scale-invariant down to sub-millimeter meshes!)
                    let mid = (a + b) * 0.5;
                    let edge_len = a.dist(b).max(1e-9);
                    if opt.is_finite() && opt.dist(mid) <= edge_len * 2.0 {
                        return (opt, self.eval(opt).max(0.0));
                    }
                }
                let mid = (a + b) * 0.5;
                let ea = self.eval(a).max(0.0);
                let eb = self.eval(b).max(0.0);
                let em = self.eval(mid).max(0.0);
                if em <= ea && em <= eb {
                    (mid, em)
                } else if ea <= eb {
                    (a, ea)
                } else {
                    (b, eb)
                }
            }
        }

        #[derive(Clone, Copy)]
        struct Entry {
            cost: f64,
            u: u32,
            v: u32,
            ver_u: u32,
            ver_v: u32,
            pos: Vec3,
        }
        impl PartialEq for Entry {
            fn eq(&self, o: &Self) -> bool {
                self.cost == o.cost
            }
        }
        impl Eq for Entry {}
        impl PartialOrd for Entry {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                o.cost.partial_cmp(&self.cost)
            }
        }
        impl Ord for Entry {
            fn cmp(&self, o: &Self) -> Ordering {
                self.partial_cmp(o).unwrap_or(Ordering::Equal)
            }
        }

        let nv = self.positions.len();
        let diag = self.bbox().size().len().max(1e-6);
        let diag2 = diag * diag;
        let min_a2 = (1e-12 * diag2 * diag2).max(1e-28);
        let min_area2 = (1e-10 * diag2).max(1e-20);
        // Scale-normalize triangle quadric weights so QEM achieves full f64 precision from 1mm to 10km!
        let mut area_sum = 0.0f64;
        let mut area_cnt = 0usize;
        for &[a, b, c] in &self.indices {
            let area2 = (self.positions[b as usize] - self.positions[a as usize])
                .cross(self.positions[c as usize] - self.positions[a as usize])
                .len();
            if area2 > min_area2 {
                area_sum += (area2 * 0.5) as f64;
                area_cnt += 1;
            }
        }
        let inv_mean_area = if area_cnt > 0 && area_sum > 1e-30 {
            (area_cnt as f64) / area_sum
        } else {
            1.0
        };

        let mut quads = vec![Quad::default(); nv];
        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut alive_tri = vec![true; self.indices.len()];
        let mut tris = self.indices.clone();

        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let cr = (pb - pa).cross(pc - pa);
            let area2 = cr.len();
            let (n, w) = if area2 > min_area2 {
                (cr * (1.0 / area2), ((area2 * 0.5) as f64 * inv_mean_area).max(1e-4))
            } else {
                // Keep tiny triangles alive so QEM collapses them cleanly via manifold edge collapses (never punch holes!)
                (Vec3::Y, 1e-6)
            };
            let d = -(n.x as f64 * pa.x as f64 + n.y as f64 * pa.y as f64 + n.z as f64 * pa.z as f64);
            let mut q = Quad::from_plane(n.x as f64, n.y as f64, n.z as f64, d);
            for k in 0..10 {
                q.0[k] *= w;
            }
            quads[a as usize] = quads[a as usize].add(q);
            quads[b as usize] = quads[b as usize].add(q);
            quads[c as usize] = quads[c as usize].add(q);
            v_tris[a as usize].push(ti);
            v_tris[b as usize].push(ti);
            v_tris[c as usize].push(ti);
        }

        // Flat sorted edge list: 100% deterministic collapse order & ~10x faster than BTreeMap on 100k-tri meshes!
        let mut all_edges: Vec<(u32, u32)> = Vec::with_capacity(tris.len() * 3);
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            if !alive_tri[ti] {
                continue;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                all_edges.push(if u < v { (u, v) } else { (v, u) });
            }
        }
        all_edges.sort_unstable();
        let mut is_bnd_v = vec![false; nv];
        let mut has_any_boundary = false;
        let mut unique_edges: Vec<(u32, u32)> = Vec::with_capacity(all_edges.len() / 2 + 1);
        let mut ei = 0usize;
        while ei < all_edges.len() {
            let e = all_edges[ei];
            let mut ej = ei + 1;
            while ej < all_edges.len() && all_edges[ej] == e {
                ej += 1;
            }
            let cnt = ej - ei;
            unique_edges.push(e);
            if cnt == 1 {
                has_any_boundary = true;
                let (u, v) = (e.0 as usize, e.1 as usize);
                is_bnd_v[u] = true;
                is_bnd_v[v] = true;
                let pu = self.positions[u];
                let pv = self.positions[v];
                let dir = (pv - pu).norm_or(Vec3::X);
                let n = dir.cross(Vec3::Y).norm_or(Vec3::Z);
                let d = -(n.dot(pu) as f64);
                let mut q = Quad::from_plane(n.x as f64, n.y as f64, n.z as f64, d);
                for k in 0..10 {
                    q.0[k] *= 10.0;
                }
                quads[u] = quads[u].add(q);
                quads[v] = quads[v].add(q);
            }
            ei = ej;
        }

        // Detect UV-seam twin vertices (coincident 3D positions belonging to split UV islands) so QEM never rips cracks/T-junctions!
        let mut is_seam_v = vec![false; nv];
        if has_uvs {
            let q_inv = 1.0 / (diag * 1e-4).max(1e-5);
            let mut pos_cnt: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(nv);
            for &p in &self.positions {
                let k = ((p.x * q_inv).round() as i64, (p.y * q_inv).round() as i64, (p.z * q_inv).round() as i64);
                *pos_cnt.entry(k).or_insert(0) += 1;
            }
            for (i, &p) in self.positions.iter().enumerate() {
                let k = ((p.x * q_inv).round() as i64, (p.y * q_inv).round() as i64, (p.z * q_inv).round() as i64);
                if pos_cnt.get(&k).copied().unwrap_or(0) > 1 {
                    is_seam_v[i] = true;
                }
            }
        }

        let mut alive_v = vec![true; nv];
        let mut collapse_parent: Vec<u32> = (0..nv as u32).collect();
        let mut ver = vec![0u32; nv];
        let mut heap = BinaryHeap::with_capacity(unique_edges.len() * 2);

        // Edge-length & valence tie-breaker (scale-normalized by diag^2): prevents zero-cost planar "star hub" blowup!
        let inv_diag2 = 1.0 / (diag2 as f64).max(1e-18);
        let eval_edge = |quads: &[Quad], positions: &[Vec3], v_tris: &[Vec<usize>], is_seam_v: &[bool], u: usize, v: usize| -> Option<(Vec3, f64)> {
            // Never collapse one side of a UV seam independently of its coincident twin on the adjacent UV island!
            if is_seam_v[u] && is_seam_v[v] {
                return None;
            }
            let q = quads[u].add(quads[v]);
            let (pu, pv) = (positions[u], positions[v]);
            // Pin interior-to-seam collapses exactly onto the seam vertex's 3D position so coincident twins stay sealed!
            let (pos, raw_cost) = if is_seam_v[u] {
                (pu, q.eval(pu).max(0.0))
            } else if is_seam_v[v] {
                (pv, q.eval(pv).max(0.0))
            } else {
                q.solve_optimal(pu, pv)
            };
            let elen2 = (pu - pv).len_sq() as f64 * inv_diag2;
            let deg_pen = 1.0 + 0.15 * ((v_tris[u].len() + v_tris[v].len()) as f64);
            Some((pos, raw_cost + 1e-10 * elen2 * deg_pen))
        };

        for &(u, v) in &unique_edges {
            if let Some((pos, cost)) = eval_edge(&quads, &self.positions, &v_tris, &is_seam_v, u as usize, v as usize) {
                heap.push(Entry { cost, u, v, ver_u: 0, ver_v: 0, pos });
            }
        }

        // O(1) stamp arrays & hoisted scratch buffers (0 heap allocations per edge pop!)
        let mut mark_u = vec![0u32; nv];
        let mut mark_c = vec![0u32; nv];
        let mut mark_n = vec![0u32; nv];
        let mut stamp: u32 = 0;
        let mut nbrs: Vec<u32> = Vec::with_capacity(32);

        let mut live_tri_count = alive_tri.iter().filter(|&&x| x).count();
        while live_tri_count > target_tris {
            let Some(e) = heap.pop() else { break };
            let (u, v) = (e.u as usize, e.v as usize);
            if !alive_v[u] || !alive_v[v] || ver[u] != e.ver_u || ver[v] != e.ver_v || (is_seam_v[u] && is_seam_v[v]) {
                continue;
            }

            // Lazy-compact dead triangles from u and v so degree stays minimal
            v_tris[u].retain(|&ti| alive_tri[ti]);
            v_tris[v].retain(|&ti| alive_tri[ti]);

            // Advance stamp (handle u32 wrap safely)
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                mark_u.fill(0);
                mark_c.fill(0);
                mark_n.fill(0);
                stamp = 1;
            }

            // Full Topological Link Condition (Dey-Edelsbrunner-Guha) in O(deg(u) + deg(v)):
            // Edge collapse (u,v) preserves 2-manifold topology iff:
            //   1. shared_tris is 1 (boundary edge) or 2 (interior edge)
            //   2. common_nbrs(u, v) == shared_tris
            //   3. No tetrahedron edge (w0, w1) forms triangles with BOTH u and v
            //   4. If interior edge (shared_tris == 2), u and v are not BOTH boundary vertices
            let mut shared_tris = 0usize;
            let mut shared_opp: [u32; 2] = [u32::MAX; 2];
            for &ti in &v_tris[u] {
                let t = tris[ti];
                let has_v = t[0] == e.v || t[1] == e.v || t[2] == e.v;
                if has_v {
                    if shared_tris < 2 {
                        for &k in &t {
                            if k != e.u && k != e.v { shared_opp[shared_tris] = k; }
                        }
                    }
                    shared_tris += 1;
                }
                for &k in &t {
                    if k != e.u && k != e.v {
                        mark_u[k as usize] = stamp;
                    }
                }
            }
            if shared_tris != 1 && shared_tris != 2 {
                continue;
            }
            let mut common_nbrs = 0usize;
            for &ti in &v_tris[v] {
                let t = tris[ti];
                for &k in &t {
                    if k != e.u && k != e.v {
                        let ku = k as usize;
                        if mark_u[ku] == stamp && mark_c[ku] != stamp {
                            mark_c[ku] = stamp;
                            common_nbrs += 1;
                        }
                    }
                }
            }
            if common_nbrs != shared_tris {
                continue;
            }
            if shared_tris == 2 {
                let (w0, w1) = (shared_opp[0], shared_opp[1]);
                if w0 == w1 { continue; }
                // Tetrahedron guard: reject if both (u, w0, w1) and (v, w0, w1) exist
                let u_has_w01 = v_tris[u].iter().any(|&ti| {
                    let t = tris[ti];
                    (t[0] == w0 || t[1] == w0 || t[2] == w0) && (t[0] == w1 || t[1] == w1 || t[2] == w1)
                });
                if u_has_w01 {
                    let v_has_w01 = v_tris[v].iter().any(|&ti| {
                        let t = tris[ti];
                        (t[0] == w0 || t[1] == w0 || t[2] == w0) && (t[0] == w1 || t[1] == w1 || t[2] == w1)
                    });
                    if v_has_w01 { continue; }
                }
                // O(1) Boundary-pinch guard: reject collapsing an interior edge connecting two boundary vertices
                if has_any_boundary && is_bnd_v[u] && is_bnd_v[v] {
                    continue;
                }
            }

            // Flip & zero-area sliver guard: never invert or squash surviving neighbor triangles!
            let mut flip = false;
            for &ti in v_tris[u].iter().chain(v_tris[v].iter()) {
                let t = tris[ti];
                if (t[0] == e.u || t[1] == e.u || t[2] == e.u)
                    && (t[0] == e.v || t[1] == e.v || t[2] == e.v)
                {
                    continue;
                }
                let p0 = self.positions[t[0] as usize];
                let p1 = self.positions[t[1] as usize];
                let p2 = self.positions[t[2] as usize];
                let old_cr = (p1 - p0).cross(p2 - p0);
                let old_a2 = old_cr.len_sq();
                let np0 = if t[0] == e.u || t[0] == e.v { e.pos } else { p0 };
                let np1 = if t[1] == e.u || t[1] == e.v { e.pos } else { p1 };
                let np2 = if t[2] == e.u || t[2] == e.v { e.pos } else { p2 };
                let new_cr = (np1 - np0).cross(np2 - np0);
                let new_a2 = new_cr.len_sq();
                if new_a2 < min_a2 && new_a2 < old_a2 {
                    flip = true;
                    break;
                }
                if old_a2 > min_a2 && new_a2 > min_a2 {
                    let n_old = old_cr * (1.0 / old_a2.sqrt());
                    let n_new = new_cr * (1.0 / new_a2.sqrt());
                    if n_old.dot(n_new) < 0.1 {
                        flip = true;
                        break;
                    }
                }
            }
            if flip {
                continue;
            }

            // Blend vertex color, UVs, and skeletal skin weights by distance to old positions (pin exact seam attributes!)
            let du = self.positions[u].dist(e.pos);
            let dv = self.positions[v].dist(e.pos);
            let min_eps = (diag * 1e-7).max(1e-12);
            let wt = if is_seam_v[u] {
                1.0
            } else if is_seam_v[v] {
                0.0
            } else if du + dv > min_eps {
                dv / (du + dv)
            } else {
                0.5
            };
            let iv = 1.0 - wt;
            for ch in 0..3 {
                self.colors[u][ch] = self.colors[u][ch] * wt + self.colors[v][ch] * iv;
            }
            if has_uvs {
                self.uvs[u][0] = self.uvs[u][0] * wt + self.uvs[v][0] * iv;
                self.uvs[u][1] = self.uvs[u][1] * wt + self.uvs[v][1] * iv;
            }
            if has_skin {
                let mut pairs: [(u16, f32); 8] = [(0, 0.0); 8];
                let mut np = 0usize;
                for &(j_arr, w_arr, fac) in &[
                    (self.skin_joints[u], self.skin_weights[u], wt),
                    (self.skin_joints[v], self.skin_weights[v], iv),
                ] {
                    for m in 0..4 {
                        let bw = w_arr[m] * fac;
                        if bw <= 1e-6 { continue; }
                        let bj = j_arr[m];
                        let mut found = false;
                        for slot in &mut pairs[..np] {
                            if slot.0 == bj {
                                slot.1 += bw;
                                found = true;
                                break;
                            }
                        }
                        if !found && np < 8 {
                            pairs[np] = (bj, bw);
                            np += 1;
                        }
                    }
                }
                pairs[..np].sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                let mut nj = [0u16; 4];
                let mut nw = [0.0f32; 4];
                let mut s = 0.0f32;
                for m in 0..4.min(np) {
                    nj[m] = pairs[m].0;
                    nw[m] = pairs[m].1;
                    s += pairs[m].1;
                }
                if s > 1e-6 {
                    for m in 0..4 { nw[m] /= s; }
                } else {
                    nw[0] = 1.0;
                }
                self.skin_joints[u] = nj;
                self.skin_weights[u] = nw;
            }
            self.positions[u] = e.pos;
            quads[u] = quads[u].add(quads[v]);
            is_bnd_v[u] = is_bnd_v[u] || is_bnd_v[v];
            is_seam_v[u] = is_seam_v[u] || is_seam_v[v];
            alive_v[v] = false;
            collapse_parent[v] = e.u;
            ver[u] = ver[u].wrapping_add(1);

            let mut moved = std::mem::take(&mut v_tris[v]);
            for ti in moved.drain(..) {
                if !alive_tri[ti] {
                    continue;
                }
                let t = &mut tris[ti];
                for k in 0..3 {
                    if t[k] == e.v {
                        t[k] = e.u;
                    }
                }
                if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                    alive_tri[ti] = false;
                    live_tri_count = live_tri_count.saturating_sub(1);
                } else {
                    // Non-degenerate moved triangle did NOT previously contain e.u, so it cannot be in v_tris[u]
                    v_tris[u].push(ti);
                }
            }
            // Also kill degenerate triangles that were on u
            v_tris[u].retain(|&ti| {
                if !alive_tri[ti] {
                    return false;
                }
                let t = tris[ti];
                if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                    alive_tri[ti] = false;
                    live_tri_count = live_tri_count.saturating_sub(1);
                    false
                } else {
                    true
                }
            });

            // Re-push incident edges of u (O(deg(u)) via stamp array)
            nbrs.clear();
            for &ti in &v_tris[u] {
                for &k in &tris[ti] {
                    if k != e.u {
                        let ku = k as usize;
                        if alive_v[ku] && mark_n[ku] != stamp {
                            mark_n[ku] = stamp;
                            nbrs.push(k);
                        }
                    }
                }
            }
            for &nb in &nbrs {
                if let Some((pos, cost)) = eval_edge(&quads, &self.positions, &v_tris, &is_seam_v, u, nb as usize) {
                    heap.push(Entry {
                        cost,
                        u: e.u,
                        v: nb,
                        ver_u: ver[u],
                        ver_v: ver[nb as usize],
                        pos,
                    });
                }
            }
        }

        // Compact mesh
        let mut remap = vec![u32::MAX; nv];
        let has_fc = self.face_colors.len() == tris.len();
        let mut new_pos = Vec::new();
        let mut new_col = Vec::new();
        let mut new_uvs = if has_uvs { Vec::new() } else { Vec::new() };
        let mut new_joints = if has_skin { Vec::new() } else { Vec::new() };
        let mut new_weights = if has_skin { Vec::new() } else { Vec::new() };
        let mut new_tris = Vec::new();
        let mut new_fc = Vec::new();
        for (ti, &alive) in alive_tri.iter().enumerate() {
            if !alive {
                continue;
            }
            let t = tris[ti];
            let mut nt = [0u32; 3];
            for k in 0..3 {
                let vi = t[k] as usize;
                if remap[vi] == u32::MAX {
                    remap[vi] = new_pos.len() as u32;
                    new_pos.push(self.positions[vi]);
                    new_col.push(self.colors[vi]);
                    if has_uvs {
                        new_uvs.push(self.uvs[vi]);
                    }
                    if has_skin {
                        new_joints.push(self.skin_joints[vi]);
                        new_weights.push(self.skin_weights[vi]);
                    }
                }
                nt[k] = remap[vi];
            }
            if nt[0] != nt[1] && nt[1] != nt[2] && nt[0] != nt[2] {
                new_tris.push(nt);
                if has_fc {
                    new_fc.push(self.face_colors[ti]);
                }
            }
        }
        if !self.zones.is_empty() {
            let find_root = |mut x: u32, parents: &[u32]| -> u32 {
                let mut steps = 0usize;
                while (x as usize) < parents.len() && parents[x as usize] != x && steps < parents.len() {
                    x = parents[x as usize];
                    steps += 1;
                }
                x
            };
            let mut remapped = std::collections::BTreeMap::new();
            for (zn, vs) in &self.zones {
                let mut nv_list = Vec::with_capacity(vs.len());
                for &ov in vs {
                    if (ov as usize) < nv {
                        let r = find_root(ov, &collapse_parent) as usize;
                        if r < remap.len() && remap[r] != u32::MAX {
                            nv_list.push(remap[r]);
                        }
                    }
                }
                nv_list.sort_unstable();
                nv_list.dedup();
                if !nv_list.is_empty() {
                    remapped.insert(zn.clone(), nv_list);
                }
            }
            self.zones = remapped;
        }
        self.positions = new_pos;
        self.colors = new_col;
        self.indices = new_tris;
        self.face_colors = new_fc;
        self.uvs = new_uvs;
        self.morph_targets.clear();
        self.morph_weights.clear();
        self.skin_joints = new_joints;
        self.skin_weights = new_weights;
        self.compute_normals();
    }

    /// Collapse zero-area / collinear sliver triangles via strictly 2-manifold edge collapses
    /// (preserves 0 open edges & 0 non-manifold edges while remaining 100% scale-invariant down to sub-millimeter!).
    pub fn clean_degenerate_manifold(&mut self) {
        if self.indices.len() < 4 {
            return;
        }
        let diag = self.bbox().size().len().max(1e-6);
        let min_a2 = (1e-10 * diag.powi(4)).max(1e-28);
        let nv = self.positions.len();
        let mut tris = self.indices.clone();
        let mut alive_tri = vec![true; tris.len()];
        let mut alive_v = vec![true; nv];
        let mut collapse_parent: Vec<u32> = (0..nv as u32).collect();
        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            if a == b || b == c || a == c {
                alive_tri[ti] = false;
                continue;
            }
            v_tris[a as usize].push(ti);
            v_tris[b as usize].push(ti);
            v_tris[c as usize].push(ti);
        }
        let mut any_changed = false;
        for _pass in 0..6 {
            let mut pass_changed = false;
            for ti in 0..tris.len() {
                if !alive_tri[ti] { continue; }
                let [a, b, c] = tris[ti];
                if a == b || b == c || a == c {
                    alive_tri[ti] = false;
                    any_changed = true;
                    continue;
                }
                let pa = self.positions[a as usize];
                let pb = self.positions[b as usize];
                let pc = self.positions[c as usize];
                let a2 = (pb - pa).cross(pc - pa).len_sq();
                if a2 >= min_a2 { continue; }
                // Try collapsing shortest edge first, then second shortest, then third
                let mut edges = [
                    (pa.dist_sq(pb), a, b),
                    (pb.dist_sq(pc), b, c),
                    (pc.dist_sq(pa), c, a),
                ];
                edges.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(Ordering::Equal));
                let mut fixed_tri = false;
                for &(_, eu, ev) in &edges {
                    let (u, v) = (eu as usize, ev as usize);
                    if !alive_v[u] || !alive_v[v] { continue; }
                    // Link Condition check
                    let mut u_nbrs: Vec<u32> = Vec::with_capacity(12);
                    let mut shared_tris = 0usize;
                    let mut shared_opp = [u32::MAX; 2];
                    for &tj in &v_tris[u] {
                        if !alive_tri[tj] { continue; }
                        let t = tris[tj];
                        if t[0] == ev || t[1] == ev || t[2] == ev {
                            if shared_tris < 2 {
                                for &k in &t { if k != eu && k != ev { shared_opp[shared_tris] = k; } }
                            }
                            shared_tris += 1;
                        }
                        for &k in &t {
                            if k != eu && k != ev && !u_nbrs.contains(&k) { u_nbrs.push(k); }
                        }
                    }
                    if shared_tris != 1 && shared_tris != 2 { continue; }
                    let mut common = 0usize;
                    let mut seen: Vec<u32> = Vec::with_capacity(6);
                    for &tj in &v_tris[v] {
                        if !alive_tri[tj] { continue; }
                        for &k in &tris[tj] {
                            if k != eu && k != ev && u_nbrs.contains(&k) && !seen.contains(&k) {
                                seen.push(k);
                                common += 1;
                            }
                        }
                    }
                    if common != shared_tris { continue; }
                    if shared_tris == 2 {
                        let (w0, w1) = (shared_opp[0], shared_opp[1]);
                        if w0 == w1 { continue; }
                        let u_has = v_tris[u].iter().any(|&tj| alive_tri[tj] && tris[tj].contains(&w0) && tris[tj].contains(&w1));
                        let v_has = v_tris[v].iter().any(|&tj| alive_tri[tj] && tris[tj].contains(&w0) && tris[tj].contains(&w1));
                        if u_has && v_has { continue; }
                    }
                    // Try endpoint positions first (keeps anchor vertex stationary so adjacent fans don't flip!), then midpoint
                    let candidates = [
                        (self.positions[u], self.colors[u]),
                        (self.positions[v], self.colors[v]),
                        (
                            (self.positions[u] + self.positions[v]) * 0.5,
                            [
                                0.5 * (self.colors[u][0] + self.colors[v][0]),
                                0.5 * (self.colors[u][1] + self.colors[v][1]),
                                0.5 * (self.colors[u][2] + self.colors[v][2]),
                            ],
                        ),
                    ];
                    let mut chosen: Option<(Vec3, [f32; 3])> = None;
                    for &(cpos, ccol) in &candidates {
                        let mut bad = false;
                        for &tj in v_tris[u].iter().chain(v_tris[v].iter()) {
                            if !alive_tri[tj] { continue; }
                            let t = tris[tj];
                            if (t[0] == eu || t[1] == eu || t[2] == eu) && (t[0] == ev || t[1] == ev || t[2] == ev) {
                                continue;
                            }
                            let p0 = self.positions[t[0] as usize];
                            let p1 = self.positions[t[1] as usize];
                            let p2 = self.positions[t[2] as usize];
                            let old_cr = (p1 - p0).cross(p2 - p0);
                            let old_a2 = old_cr.len_sq();
                            let np0 = if t[0] == eu || t[0] == ev { cpos } else { p0 };
                            let np1 = if t[1] == eu || t[1] == ev { cpos } else { p1 };
                            let np2 = if t[2] == eu || t[2] == ev { cpos } else { p2 };
                            let new_cr = (np1 - np0).cross(np2 - np0);
                            let new_a2 = new_cr.len_sq();
                            if new_a2 < min_a2 && new_a2 < old_a2 { bad = true; break; }
                            if old_a2 > min_a2 && new_a2 > min_a2 && old_cr.dot(new_cr) <= 0.0 { bad = true; break; }
                        }
                        if !bad {
                            chosen = Some((cpos, ccol));
                            break;
                        }
                    }
                    let Some((mid, col_new)) = chosen else { continue; };
                    // Perform manifold collapse v -> u
                    self.positions[u] = mid;
                    self.colors[u] = col_new;
                    alive_v[v] = false;
                    collapse_parent[v] = eu;
                    let mut moved = std::mem::take(&mut v_tris[v]);
                    for tj in moved.drain(..) {
                        if !alive_tri[tj] { continue; }
                        let t = &mut tris[tj];
                        for k in 0..3 { if t[k] == ev { t[k] = eu; } }
                        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                            alive_tri[tj] = false;
                        } else if !v_tris[u].contains(&tj) {
                            v_tris[u].push(tj);
                        }
                    }
                    v_tris[u].retain(|&tj| {
                        if !alive_tri[tj] { return false; }
                        let t = tris[tj];
                        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                            alive_tri[tj] = false;
                            false
                        } else {
                            true
                        }
                    });
                    any_changed = true;
                    pass_changed = true;
                    fixed_tri = true;
                    break;
                }
                // Fallback for obtuse collinear slivers whose edge collapses fail link condition:
                // 2-manifold diagonal edge-flip on the longest edge splits the cap sliver into 2 healthy triangles!
                if !fixed_tri && alive_tri[ti] {
                    let (_, lu, lv) = edges[2];
                    let lw = if a != lu && a != lv { a } else if b != lu && b != lv { b } else { c };
                    let mut twins: Vec<usize> = Vec::new();
                    for &tj in &v_tris[lu as usize] {
                        if tj != ti && alive_tri[tj] && tris[tj].contains(&lv) {
                            twins.push(tj);
                        }
                    }
                    if twins.len() == 1 {
                        let tj = twins[0];
                        let t2 = tris[tj];
                        if let Some(&lz) = t2.iter().find(|&&k| k != lu && k != lv) {
                            if lz != lw {
                                // Ensure diagonal (lw, lz) does not already exist (preserves 2-manifoldness!)
                                let diag_exists = v_tris[lw as usize].iter().any(|&tk| alive_tri[tk] && tris[tk].contains(&lz));
                                if !diag_exists {
                                    // Preserve consistent winding from twin triangle t2
                                    let (e0, e1) = if (t2[0] == lu && t2[1] == lv) || (t2[1] == lu && t2[2] == lv) || (t2[2] == lu && t2[0] == lv) {
                                        (lu, lv) // t2 has directed edge lu -> lv, so ti has lv -> lu
                                    } else {
                                        (lv, lu) // t2 has directed edge lv -> lu, so ti has lu -> lv
                                    };
                                    let nt1 = [lw, lz, e1];
                                    let nt2 = [lz, lw, e0];
                                    let cr_old = (self.positions[t2[1] as usize] - self.positions[t2[0] as usize])
                                        .cross(self.positions[t2[2] as usize] - self.positions[t2[0] as usize]);
                                    let cr1 = (self.positions[nt1[1] as usize] - self.positions[nt1[0] as usize])
                                        .cross(self.positions[nt1[2] as usize] - self.positions[nt1[0] as usize]);
                                    let cr2 = (self.positions[nt2[1] as usize] - self.positions[nt2[0] as usize])
                                        .cross(self.positions[nt2[2] as usize] - self.positions[nt2[0] as usize]);
                                    if cr1.len_sq() >= min_a2 && cr2.len_sq() >= min_a2
                                        && cr1.dot(cr_old) > 0.0 && cr2.dot(cr_old) > 0.0
                                    {
                                        tris[ti] = nt1;
                                        tris[tj] = nt2;
                                        v_tris[e0 as usize].retain(|&x| x != ti);
                                        v_tris[e1 as usize].retain(|&x| x != tj);
                                        if !v_tris[lz as usize].contains(&ti) { v_tris[lz as usize].push(ti); }
                                        if !v_tris[lw as usize].contains(&tj) { v_tris[lw as usize].push(tj); }
                                        any_changed = true;
                                        pass_changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !pass_changed { break; }
        }
        if !any_changed { return; }
        let mut remap = vec![u32::MAX; nv];
        let mut new_pos = Vec::new();
        let mut new_col = Vec::new();
        let mut new_tris = Vec::new();
        for (ti, &alive) in alive_tri.iter().enumerate() {
            if !alive { continue; }
            let t = tris[ti];
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] { continue; }
            let mut nt = [0u32; 3];
            for k in 0..3 {
                let vi = t[k] as usize;
                if remap[vi] == u32::MAX {
                    remap[vi] = new_pos.len() as u32;
                    new_pos.push(self.positions[vi]);
                    new_col.push(self.colors[vi]);
                }
                nt[k] = remap[vi];
            }
            new_tris.push(nt);
        }
        if !self.zones.is_empty() {
            let find_root = |mut x: u32, parents: &[u32]| -> u32 {
                let mut steps = 0usize;
                while (x as usize) < parents.len() && parents[x as usize] != x && steps < parents.len() {
                    x = parents[x as usize];
                    steps += 1;
                }
                x
            };
            let mut remapped = std::collections::BTreeMap::new();
            for (zn, vs) in &self.zones {
                let mut nv_list = Vec::with_capacity(vs.len());
                for &ov in vs {
                    if (ov as usize) < nv {
                        let r = find_root(ov, &collapse_parent) as usize;
                        if r < remap.len() && remap[r] != u32::MAX {
                            nv_list.push(remap[r]);
                        }
                    }
                }
                nv_list.sort_unstable();
                nv_list.dedup();
                if !nv_list.is_empty() {
                    remapped.insert(zn.clone(), nv_list);
                }
            }
            self.zones = remapped;
        }
        self.positions = new_pos;
        self.colors = new_col;
        self.indices = new_tris;
        self.face_colors.clear();
        self.uvs.clear();
        self.morph_targets.clear();
        self.morph_weights.clear();
        self.skin_joints.clear();
        self.skin_weights.clear();
        self.compute_normals();
    }

    /// Closest point on any triangle of this mesh to query point `p`, returning `(closest_point, tri_normal, dist)`.
    pub fn closest_point(&self, p: Vec3) -> (Vec3, Vec3, f32) {
        let mut best_d2 = f32::INFINITY;
        let mut best_q = p;
        let mut best_n = Vec3::Y;
        for (ti, &[a, b, c]) in self.indices.iter().enumerate() {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let q = closest_point_on_tri(p, pa, pb, pc);
            let d2 = p.dist_sq(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_q = q;
                best_n = self.tri_normals.get(ti).copied().unwrap_or_else(|| (pb - pa).cross(pc - pa).norm_or(Vec3::Y));
            }
        }
        (best_q, best_n, best_d2.sqrt())
    }

    /// Ray-mesh intersection returning closest hit `(t, hit_pos, tri_normal)`.
    pub fn raycast(&self, origin: Vec3, dir: Vec3) -> Option<(f32, Vec3, Vec3)> {
        let d = dir.norm();
        let mut best_t = f32::INFINITY;
        let mut best_n = Vec3::Y;
        for (ti, &[a, b, c]) in self.indices.iter().enumerate() {
            let v0 = self.positions[a as usize];
            let v1 = self.positions[b as usize];
            let v2 = self.positions[c as usize];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let h = d.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-7 { continue; }
            let inv = 1.0 / det;
            let s = origin - v0;
            let u = inv * s.dot(h);
            if u < -1e-4 || u > 1.0001 { continue; }
            let q = s.cross(e1);
            let v = inv * d.dot(q);
            if v < -1e-4 || u + v > 1.0001 { continue; }
            let t = inv * e2.dot(q);
            if t > 1e-5 && t < best_t {
                best_t = t;
                best_n = self.tri_normals.get(ti).copied().unwrap_or_else(|| e1.cross(e2).norm_or(Vec3::Y));
            }
        }
        if best_t.is_finite() {
            Some((best_t, origin + d * best_t, best_n))
        } else {
            None
        }
    }
}

/// Real-time Ericson closest point on triangle (fast, branch-light).
fn closest_point_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { return a; }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { return b; }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { return c; }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc).max(1e-10);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

// =========================================================================
// Primitive & Organic Procedural Mesh Builders
// =========================================================================

/// Geodesic icosphere (subdiv 0..5) — WAY better topology for sculpting than UV sphere!
pub fn make_icosphere(radius: f32, subdiv: u32, color: [f32; 3]) -> Mesh {
    let t = (1.0 + 5.0f32.sqrt()) * 0.5;
    let raw = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ];
    let mut m = Mesh::new();
    for v in raw {
        m.add_vert(Vec3::from_arr(v).norm() * radius, color);
    }
    let faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for f in faces {
        m.add_tri(f[0], f[1], f[2]);
    }
    for _ in 0..subdiv.min(5) {
        let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next_tris = Vec::with_capacity(m.indices.len() * 4);
        let mut mid = |mesh: &mut Mesh, a: u32, b: u32| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&id) = cache.get(&key) {
                return id;
            }
            let p = ((mesh.positions[a as usize] + mesh.positions[b as usize]) * 0.5).norm() * radius;
            let id = mesh.add_vert(p, color);
            cache.insert(key, id);
            id
        };
        let old = std::mem::take(&mut m.indices);
        for [a, b, c] in old {
            let ab = mid(&mut m, a, b);
            let bc = mid(&mut m, b, c);
            let ca = mid(&mut m, c, a);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        m.indices = next_tris;
    }
    m.compute_normals();
    m
}

pub fn make_subdiv_box(half: Vec3, segs: u32, bevel: f32, color: [f32; 3]) -> Mesh {
    let n = segs.max(1) as usize;
    let mut m = Mesh::new();
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::new(0.0, 0.0, 1.0), Vec3::X, Vec3::Y),
        (Vec3::new(0.0, 0.0, -1.0), -Vec3::X, Vec3::Y),
        (Vec3::X, -Vec3::Z, Vec3::Y),
        (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, -Vec3::Z),
        (-Vec3::Y, Vec3::X, Vec3::Z),
    ];
    let min_half = half.x.min(half.y).min(half.z).max(1e-7);
    let b = bevel.clamp(0.0, min_half * 0.95);
    let inner = Vec3::new(
        (half.x - b).max(min_half * 1e-3),
        (half.y - b).max(min_half * 1e-3),
        (half.z - b).max(min_half * 1e-3),
    );
    for (normal, u, v) in faces {
        let base = m.positions.len() as u32;
        for iy in 0..=n {
            let ty = (iy as f32 / n as f32) * 2.0 - 1.0;
            for ix in 0..=n {
                let tx = (ix as f32 / n as f32) * 2.0 - 1.0;
                let mut p = (normal + u * tx + v * ty).mul_comp(half);
                if b > min_half * 1e-4 {
                    let clamped = Vec3::new(
                        p.x.clamp(-inner.x, inner.x),
                        p.y.clamp(-inner.y, inner.y),
                        p.z.clamp(-inner.z, inner.z),
                    );
                    let d = (p - clamped).norm();
                    if d.len_sq() > 1e-6 {
                        p = clamped + d * b;
                    }
                }
                m.add_vert(p, color);
            }
        }
        let stride = (n + 1) as u32;
        for iy in 0..n as u32 {
            for ix in 0..n as u32 {
                let a = base + iy * stride + ix;
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                m.add_quad(a, b, c, d);
            }
        }
    }
    let weld_eps = ((min_half / n as f32) * 0.05).clamp(1e-8, 1e-4);
    m.weld(weld_eps);
    m.compute_normals();
    m
}

#[allow(dead_code)]
pub fn make_cylinder(r_bot: f32, r_top: f32, height: f32, sides: u32, rings: u32, color: [f32; 3]) -> Mesh {
    make_cylinder_caps(r_bot, r_top, height, sides, rings, color, true, true)
}

pub fn make_cylinder_caps(
    r_bot: f32,
    r_top: f32,
    height: f32,
    sides: u32,
    rings: u32,
    color: [f32; 3],
    cap_bottom: bool,
    cap_top: bool,
) -> Mesh {
    let sides = sides.max(3) as usize;
    let rings = rings.max(1) as usize;
    let mut m = Mesh::new();
    let half_h = height * 0.5;
    let bot_apex = r_bot <= 1e-5;
    let top_apex = r_top <= 1e-5;
    if bot_apex && top_apex {
        // Degenerate zero-radius cylinder/cone: emit tiny non-zero base so mesh stays valid
        return make_cylinder_caps(1e-4, 0.0, height, sides as u32, rings as u32, color, cap_bottom, cap_top);
    }
    enum Ring {
        Pole(u32),
        Circle(u32),
    }
    let mut ring_info: Vec<Ring> = Vec::with_capacity(rings + 1);
    for ir in 0..=rings {
        let t = ir as f32 / rings as f32;
        let y = -half_h + t * height;
        let r = (r_bot + (r_top - r_bot) * t).max(0.0);
        if r <= 1e-5 {
            let pid = m.add_vert(Vec3::new(0.0, y, 0.0), color);
            ring_info.push(Ring::Pole(pid));
        } else {
            let start = m.positions.len() as u32;
            for is in 0..sides {
                let ang = (is as f32 / sides as f32) * std::f32::consts::TAU;
                m.add_vert(Vec3::new(ang.cos() * r, y, ang.sin() * r), color);
            }
            ring_info.push(Ring::Circle(start));
        }
    }
    for ir in 0..rings {
        match (&ring_info[ir], &ring_info[ir + 1]) {
            (&Ring::Circle(r0), &Ring::Circle(r1)) => {
                for is in 0..sides {
                    let next = (is + 1) % sides;
                    let a = r0 + is as u32;
                    let b = r0 + next as u32;
                    let c = r1 + next as u32;
                    let d = r1 + is as u32;
                    m.add_quad(a, d, c, b);
                }
            }
            (&Ring::Circle(r0), &Ring::Pole(p)) => {
                for is in 0..sides {
                    let next = (is + 1) % sides;
                    m.add_tri(r0 + is as u32, p, r0 + next as u32);
                }
            }
            (&Ring::Pole(p), &Ring::Circle(r1)) => {
                for is in 0..sides {
                    let next = (is + 1) % sides;
                    m.add_tri(p, r1 + is as u32, r1 + next as u32);
                }
            }
            (&Ring::Pole(_), &Ring::Pole(_)) => {}
        }
    }
    if cap_bottom {
        if let Ring::Circle(bot_base) = ring_info[0] {
            let bc = m.add_vert(Vec3::new(0.0, -half_h, 0.0), color);
            for is in 0..sides {
                let next = (is + 1) % sides;
                m.add_tri(bc, bot_base + is as u32, bot_base + next as u32);
            }
        }
    }
    if cap_top {
        if let Ring::Circle(top_base) = ring_info[rings] {
            let tc = m.add_vert(Vec3::new(0.0, half_h, 0.0), color);
            for is in 0..sides {
                let next = (is + 1) % sides;
                m.add_tri(tc, top_base + next as u32, top_base + is as u32);
            }
        }
    }
    m.compute_normals();
    m
}

pub fn make_torus(major: f32, minor: f32, seg_u: u32, seg_v: u32, color: [f32; 3]) -> Mesh {
    let su = seg_u.max(4) as usize;
    let sv = seg_v.max(4) as usize;
    let mut m = Mesh::new();
    for iu in 0..su {
        let u = (iu as f32 / su as f32) * std::f32::consts::TAU;
        let (su_, cu_) = u.sin_cos();
        for iv in 0..sv {
            let v = (iv as f32 / sv as f32) * std::f32::consts::TAU;
            let (sv_, cv_) = v.sin_cos();
            let r = major + minor * cv_;
            m.add_vert(Vec3::new(r * cu_, minor * sv_, r * su_), color);
        }
    }
    for iu in 0..su {
        let nu = (iu + 1) % su;
        for iv in 0..sv {
            let nv = (iv + 1) % sv;
            let a = (iu * sv + iv) as u32;
            let b = (nu * sv + iv) as u32;
            let c = (nu * sv + nv) as u32;
            let d = (iu * sv + nv) as u32;
            m.add_quad(a, d, c, b);
        }
    }
    m.compute_normals();
    m
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrandPoint {
    pub pos: [f32; 3],
    pub rx: f32,
    #[serde(default)]
    pub ry: f32,
    #[serde(default)]
    pub twist_deg: f32,
}

/// Build an organic sculpted swept strand / lock / limb / grass blade / strap along a 3D Catmull-Rom curve.
/// `profile`: "circle" | "diamond" | "rect" | "teardrop" | "tri" | "oct" | "flat" | "star"
#[allow(dead_code)]
pub fn make_strand(
    points: &[StrandPoint],
    samples: usize,
    sides: usize,
    profile: &str,
    cap_start: bool,
    cap_end: bool,
    color: [f32; 3],
    up_hint: Option<Vec3>,
) -> Mesh {
    make_strand_ext(points, samples, sides, profile, cap_start, cap_end, false, color, up_hint)
}

pub fn make_strand_ext(
    points: &[StrandPoint],
    samples: usize,
    sides: usize,
    profile: &str,
    cap_start: bool,
    cap_end: bool,
    closed: bool,
    color: [f32; 3],
    up_hint: Option<Vec3>,
) -> Mesh {
    let mut m = Mesh::new();
    if points.len() < 2 {
        return m;
    }
    let samples = samples.max(points.len()).min(512);
    let sides = sides.max(3).min(96);

    // Evaluate spline frames
    let n = points.len();
    let eval_pt = |u: f32| -> (Vec3, f32, f32, f32) {
        let (i0, i1, i2, i3, t) = if closed {
            let seg_f = u.rem_euclid(1.0) * n as f32;
            let i1 = (seg_f.floor() as usize) % n;
            let t = (seg_f - seg_f.floor()).clamp(0.0, 1.0);
            ((i1 + n - 1) % n, i1, (i1 + 1) % n, (i1 + 2) % n, t)
        } else {
            let seg_f = u * (n - 1) as f32;
            let i1 = (seg_f.floor() as usize).min(n - 2);
            let t = (seg_f - i1 as f32).clamp(0.0, 1.0);
            (i1.saturating_sub(1), i1, (i1 + 1).min(n - 1), (i1 + 2).min(n - 1), t)
        };
        let p = catmull_rom_vec3(
            Vec3::from_arr(points[i0].pos),
            Vec3::from_arr(points[i1].pos),
            Vec3::from_arr(points[i2].pos),
            Vec3::from_arr(points[i3].pos),
            t,
        );
        let rx0 = points[i0].rx.max(0.0005);
        let rx1 = points[i1].rx.max(0.0005);
        let rx2 = points[i2].rx.max(0.0005);
        let rx3 = points[i3].rx.max(0.0005);
        let ry0 = if points[i0].ry > 0.0 { points[i0].ry } else { rx0 };
        let ry1 = if points[i1].ry > 0.0 { points[i1].ry } else { rx1 };
        let ry2 = if points[i2].ry > 0.0 { points[i2].ry } else { rx2 };
        let ry3 = if points[i3].ry > 0.0 { points[i3].ry } else { rx3 };
        let rx = catmull_rom_f32(rx0, rx1, rx2, rx3, t).max(0.0005);
        let ry = catmull_rom_f32(ry0, ry1, ry2, ry3, t).max(0.0005);
        let tw = catmull_rom_f32(points[i0].twist_deg, points[i1].twist_deg, points[i2].twist_deg, points[i3].twist_deg, t);
        (p, rx, ry, tw)
    };

    let mut path = Vec::with_capacity(samples);
    for i in 0..samples {
        let u = if closed {
            i as f32 / samples as f32
        } else {
            i as f32 / (samples - 1) as f32
        };
        path.push(eval_pt(u));
    }

    // Build parallel-transport frame to avoid flipping twists
    let mut tangents = Vec::with_capacity(samples);
    for i in 0..samples {
        let (a, b) = if closed {
            (path[(i + samples - 1) % samples].0, path[(i + 1) % samples].0)
        } else {
            let a = if i == 0 { path[0].0 } else { path[i - 1].0 };
            let b = if i + 1 == samples { path[i].0 } else { path[i + 1].0 };
            (a, b)
        };
        tangents.push((b - a).norm_or(Vec3::Y));
    }

    let (right0, up0) = if let Some(uh) = up_hint {
        let t = tangents[0];
        let r = uh.cross(t).norm_or(basis_from_tangent(t).0);
        let u_vec = t.cross(r).norm_or(Vec3::Z);
        (r, u_vec)
    } else {
        basis_from_tangent(tangents[0])
    };

    let mut rights = Vec::with_capacity(samples);
    let mut ups = Vec::with_capacity(samples);
    let mut right = right0;
    let mut up = up0;
    for i in 0..samples {
        if i > 0 {
            let t0 = tangents[i - 1];
            let t1 = tangents[i];
            let axis = t0.cross(t1);
            let axis_len = axis.len();
            if axis_len > 1e-5 {
                let ang = t0.dot(t1).clamp(-1.0, 1.0).acos();
                right = right.rotate_axis_angle(axis * (1.0 / axis_len), ang);
            }
            right = (right - t1 * right.dot(t1)).norm_or(right);
            up = t1.cross(right).norm_or(up);
        }
        rights.push(right);
        ups.push(up);
    }

    // Close parallel-transport holonomy twist around closed loops so seam aligns cleanly.
    let twist_fix_rad = if closed && samples >= 3 {
        let t_last = tangents[samples - 1];
        let t0 = tangents[0];
        let mut r_end = right;
        let axis = t_last.cross(t0);
        let axis_len = axis.len();
        if axis_len > 1e-5 {
            let ang = t_last.dot(t0).clamp(-1.0, 1.0).acos();
            r_end = r_end.rotate_axis_angle(axis * (1.0 / axis_len), ang);
        }
        r_end = (r_end - t0 * r_end.dot(t0)).norm_or(r_end);
        let sin_a = t0.dot(r_end.cross(right0));
        let cos_a = r_end.dot(right0).clamp(-1.0, 1.0);
        sin_a.atan2(cos_a)
    } else {
        0.0
    };

    // Cumulative arc length along the spline for isotropic curve-following V UVs
    let mut arc_lens = Vec::with_capacity(samples);
    let mut acc_len = 0.0f32;
    arc_lens.push(0.0);
    for i in 1..samples {
        acc_len += path[i].0.dist(path[i - 1].0);
        arc_lens.push(acc_len);
    }
    let total_arc = if closed && samples >= 2 {
        acc_len + path[0].0.dist(path[samples - 1].0)
    } else {
        acc_len
    }.max(1e-4);
    let avg_r = path.iter().map(|p| 0.5 * (p.1 + p.2)).sum::<f32>() / samples.max(1) as f32;
    let mean_circ = (std::f32::consts::TAU * avg_r).max(1e-3);
    let v_repeat = if closed {
        (total_arc / mean_circ).round().max(1.0)
    } else {
        (total_arc / mean_circ).max(0.25)
    };

    let mut ring_offsets = Vec::with_capacity(samples);
    for i in 0..samples {
        let (center, rx, ry, tw) = path[i];
        let tw_rad = tw.to_radians() + twist_fix_rad * (i as f32 / samples as f32);
        let (st, ct) = tw_rad.sin_cos();
        let rr = rights[i] * ct + ups[i] * st;
        let uu = -rights[i] * st + ups[i] * ct;

        let base = m.positions.len() as u32;
        ring_offsets.push(base);
        let v_coord = if closed {
            arc_lens[i] / total_arc
        } else {
            (1.0 - arc_lens[i] / total_arc) * v_repeat
        };
        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
            let (px, py) = profile_point(profile, ang, s);
            let p = center + rr * (px * rx) + uu * (py * ry);
            m.add_vert(p, color);
            m.uvs.push([s as f32 / sides as f32, v_coord]);
        }
    }

    for i in 0..samples - 1 {
        let r0 = ring_offsets[i];
        let r1 = ring_offsets[i + 1];
        for s in 0..sides {
            let sn = (s + 1) % sides;
            m.add_quad(r0 + s as u32, r0 + sn as u32, r1 + sn as u32, r1 + s as u32);
        }
    }

    if closed && samples >= 3 {
        let r0 = ring_offsets[samples - 1];
        let r1 = ring_offsets[0];
        for s in 0..sides {
            let sn = (s + 1) % sides;
            m.add_quad(r0 + s as u32, r0 + sn as u32, r1 + sn as u32, r1 + s as u32);
        }
    } else {
        if cap_start {
            let c0 = m.add_vert(path[0].0, color);
            m.uvs.push([0.5, v_repeat]);
            let r0 = ring_offsets[0];
            for s in 0..sides {
                let sn = (s + 1) % sides;
                m.add_tri(c0, r0 + sn as u32, r0 + s as u32);
            }
        }
        if cap_end {
            let last = samples - 1;
            let tip = path[last].0 + tangents[last] * (path[last].1.min(path[last].2) * 0.45);
            let ce = m.add_vert(tip, color);
            m.uvs.push([0.5, 0.0]);
            let re = ring_offsets[last];
            for s in 0..sides {
                let sn = (s + 1) % sides;
                m.add_tri(ce, re + s as u32, re + sn as u32);
            }
        }
    }
    m.uv_periodic_u = true;
    m.uv_periodic_v = closed;
    if closed || (cap_start && cap_end) {
        m.fix_winding();
    }
    m.compute_normals();
    m
}

fn profile_point(profile: &str, ang: f32, idx: usize) -> (f32, f32) {
    let (s, c) = ang.sin_cos();
    match profile.to_ascii_lowercase().as_str() {
        "diamond" => {
            // Sharp diamond cross-section (ideal for low-poly spiky hair!)
            let k = 1.0 / (c.abs() + s.abs()).max(1e-4);
            (c * k, s * k)
        }
        "blade" | "lock" | "wedge" => {
            // Sculpted curved hair-lock / feather / fur-tuft section:
            // full rounded back/top ridge tapering to crisp faceted side edges!
            let ridge = if s > 0.0 { 1.0 - 0.55 * s * s } else { 0.72 + 0.28 * s.abs() };
            let x = c * if s > 0.0 { 1.05 } else { 0.85 };
            let y = s * ridge + if s > 0.0 { 0.12 * s } else { 0.0 };
            (x, y)
        }
        "arch" => {
            // Slightly flat bottom, domed top (great for straps, fur collars, brows, lids!)
            let y = if s < 0.0 { s * 0.35 } else { s * 1.1 };
            (c, y)
        }
        "flat" => (c, s * 0.28),
        "teardrop" => {
            let pinch = if s > 0.0 { 1.0 - 0.65 * s } else { 1.0 };
            (c * pinch, s * if s > 0.0 { 1.35 } else { 0.85 })
        }
        "rect" | "square" => {
            let k = 1.0 / c.abs().max(s.abs()).max(1e-4);
            (c * k * 0.85, s * k * 0.85)
        }
        "star" => {
            let r = if idx % 2 == 0 { 1.0 } else { 0.52 };
            (c * r, s * r)
        }
        "tri" => {
            let step = std::f32::consts::TAU / 3.0;
            let sector = (ang.rem_euclid(std::f32::consts::TAU) / step).floor() as i32;
            let mid = (sector as f32 + 0.5) * step;
            let d = (ang - mid).cos().max(0.5);
            let r = 0.5 / d;
            (c * r, s * r)
        }
        _ => (c, s),
    }
}

/// Revolve a 2D profile `[(radius, y), ...]` around the Y axis (watertight poles when r == 0!).
pub fn make_lathe(profile: &[[f32; 2]], sides: u32, color: [f32; 3], cap_bottom: bool, cap_top: bool) -> Mesh {
    make_lathe_ex(profile, sides, color, cap_bottom, cap_top, false)
}

/// Revolve a 2D `[radius, y]` profile around Y. Set `closed_profile = true` to connect the last ring back
/// to the first ring for watertight hollow rings, collars, rims, and flanges (no endcaps!).
pub fn make_lathe_ex(
    profile: &[[f32; 2]],
    sides: u32,
    color: [f32; 3],
    cap_bottom: bool,
    cap_top: bool,
    closed_profile: bool,
) -> Mesh {
    let mut m = Mesh::new();
    let sides = sides.max(3) as usize;
    if profile.len() < 2 {
        return m;
    }
    enum Ring {
        Pole(u32),
        Circle(usize), // start vertex index of `sides` verts
    }
    let mut rings: Vec<Ring> = Vec::with_capacity(profile.len());
    for &[r, y] in profile {
        if r <= 1e-5 {
            let pid = m.add_vert(Vec3::new(0.0, y, 0.0), color);
            rings.push(Ring::Pole(pid));
        } else {
            let start = m.positions.len();
            for s in 0..sides {
                let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
                m.add_vert(Vec3::new(ang.cos() * r, y, ang.sin() * r), color);
            }
            rings.push(Ring::Circle(start));
        }
    }
    let connect = |m: &mut Mesh, r0: &Ring, r1: &Ring| {
        match (r0, r1) {
            (Ring::Circle(b0), Ring::Circle(b1)) => {
                for s in 0..sides {
                    let sn = (s + 1) % sides;
                    m.add_quad((b0 + s) as u32, (b1 + s) as u32, (b1 + sn) as u32, (b0 + sn) as u32);
                }
            }
            (Ring::Pole(p), Ring::Circle(b1)) => {
                for s in 0..sides {
                    let sn = (s + 1) % sides;
                    m.add_tri(*p, (b1 + s) as u32, (b1 + sn) as u32);
                }
            }
            (Ring::Circle(b0), Ring::Pole(p)) => {
                for s in 0..sides {
                    let sn = (s + 1) % sides;
                    m.add_tri((b0 + s) as u32, *p, (b0 + sn) as u32);
                }
            }
            (Ring::Pole(_), Ring::Pole(_)) => {}
        }
    };
    for i in 0..rings.len() - 1 {
        connect(&mut m, &rings[i], &rings[i + 1]);
    }
    if closed_profile && rings.len() >= 3 {
        connect(&mut m, &rings[rings.len() - 1], &rings[0]);
        m.fix_winding();
        m.compute_normals();
        return m;
    }
    if cap_bottom {
        if let Ring::Circle(b0) = rings[0] {
            let bc = m.add_vert(Vec3::new(0.0, profile[0][1], 0.0), color);
            for s in 0..sides {
                let sn = (s + 1) % sides;
                m.add_tri(bc, (b0 + s) as u32, (b0 + sn) as u32);
            }
        }
    }
    if cap_top {
        let last = rings.len() - 1;
        if let Ring::Circle(bl) = rings[last] {
            let tc = m.add_vert(Vec3::new(0.0, profile[last][1], 0.0), color);
            for s in 0..sides {
                let sn = (s + 1) % sides;
                m.add_tri(tc, (bl + sn) as u32, (bl + s) as u32);
            }
        }
    }
    let is_closed = (cap_bottom || profile[0][0] <= 1e-5) && (cap_top || profile[profile.len() - 1][0] <= 1e-5);
    if is_closed {
        m.fix_winding();
    }
    m.compute_normals();
    m
}

/// Rotate mesh in-place around origin so local `+Y` aligns smoothly to `axis` (exact quaternion minimal arc, zero Euler gimbal issues!).
pub fn orient_mesh_to_axis(mesh: &mut Mesh, axis: Vec3) {
    let dir = axis.norm_or(Vec3::Y);
    if (dir - Vec3::Y).len_sq() < 1e-10 {
        return;
    }
    let q = crate::rig::Quat::from_to_rotation(Vec3::Y, dir);
    for p in &mut mesh.positions {
        *p = q.rot_vec(*p);
    }
    for deltas in mesh.morph_targets.values_mut() {
        for d in deltas {
            *d = q.rot_vec(Vec3::from_arr(*d)).to_arr();
        }
    }
    mesh.compute_normals();
}

/// Extrude a 2D polygon `[[x, y], ...]` along Z from `-depth/2` to `+depth/2` with optional bevel inset.
pub fn make_extrude(poly: &[[f32; 2]], depth: f32, bevel: f32, color: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    let n = poly.len();
    if n < 3 {
        return m;
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &[x, y] in poly {
        cx += x;
        cy += y;
    }
    cx /= n as f32;
    cy /= n as f32;
    let center2 = Vec2::new(cx, cy);
    let hz = depth * 0.5;
    let b = bevel.clamp(0.0, hz * 0.85);
    let min_r = poly
        .iter()
        .map(|&[x, y]| (Vec2::new(x, y) - center2).len())
        .fold(f32::INFINITY, f32::min)
        .max(1e-4);
    let inset_scale = (1.0 - (b / min_r).clamp(0.0, 0.35)).max(0.65);

    // Ensure polygon is CCW in XY so all quads, miter bevels, & ear-clipped caps wind outward
    let mut signed_area = 0.0f32;
    for i in 0..n {
        let [x0, y0] = poly[i];
        let [x1, y1] = poly[(i + 1) % n];
        signed_area += x0 * y1 - x1 * y0;
    }
    let ccw_poly: Vec<[f32; 2]> = if signed_area >= 0.0 {
        poly.to_vec()
    } else {
        poly.iter().rev().copied().collect()
    };

    let cross2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f32 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let pt_in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> bool {
        let c1 = cross2(a, b, p);
        let c2 = cross2(b, c, p);
        let c3 = cross2(c, a, p);
        c1 >= -1e-7 && c2 >= -1e-7 && c3 >= -1e-7
    };
    let ear_clip = |pts: &[[f32; 2]]| -> Option<Vec<[usize; 3]>> {
        let mut idx: Vec<usize> = (0..pts.len()).collect();
        let mut tris = Vec::with_capacity(pts.len().saturating_sub(2));
        let mut guard = pts.len() * pts.len() + 4;
        while idx.len() > 3 && guard > 0 {
            guard -= 1;
            let mut clipped = false;
            let mlen = idx.len();
            for k in 0..mlen {
                let ia = idx[(k + mlen - 1) % mlen];
                let ib = idx[k];
                let ic = idx[(k + 1) % mlen];
                if cross2(pts[ia], pts[ib], pts[ic]) <= 1e-7 {
                    continue;
                }
                let mut inside = false;
                for &id in &idx {
                    if id == ia || id == ib || id == ic { continue; }
                    if pt_in_tri(pts[id], pts[ia], pts[ib], pts[ic]) {
                        inside = true;
                        break;
                    }
                }
                if !inside {
                    tris.push([ia, ib, ic]);
                    idx.remove(k);
                    clipped = true;
                    break;
                }
            }
            if !clipped { return None; }
        }
        if idx.len() == 3 {
            tris.push([idx[0], idx[1], idx[2]]);
            Some(tris)
        } else {
            None
        }
    };

    // Build clamped miter-inset polygon for crisp bevels on concave silhouettes too
    let inset_poly: Vec<[f32; 2]> = (0..n).map(|i| {
        let prev = ccw_poly[(i + n - 1) % n];
        let curr = ccw_poly[i];
        let next = ccw_poly[(i + 1) % n];
        let e0 = Vec2::new(curr[0] - prev[0], curr[1] - prev[1]);
        let e1 = Vec2::new(next[0] - curr[0], next[1] - curr[1]);
        let l0 = e0.len();
        let l1 = e1.len();
        if l0 < 1e-5 || l1 < 1e-5 {
            let v = Vec2::new(curr[0], curr[1]);
            let p = center2 + (v - center2) * inset_scale;
            return [p.x, p.y];
        }
        let d0 = Vec2::new(e0.x / l0, e0.y / l0);
        let d1 = Vec2::new(e1.x / l1, e1.y / l1);
        let n0 = Vec2::new(-d0.y, d0.x);
        let n1 = Vec2::new(-d1.y, d1.x);
        let bx = n0.x + n1.x;
        let by = n0.y + n1.y;
        let blen = (bx * bx + by * by).sqrt();
        if blen < 1e-4 {
            [curr[0] + n0.x * b, curr[1] + n0.y * b]
        } else {
            let bis = Vec2::new(bx / blen, by / blen);
            let denom = (bis.x * n0.x + bis.y * n0.y).max(0.45);
            let dist = (b / denom).min(l0.min(l1) * 0.42).min(b * 2.0);
            [curr[0] + bis.x * dist, curr[1] + bis.y * dist]
        }
    }).collect();

    let add_poly_ring = |mesh: &mut Mesh, ring: &[[f32; 2]], z: f32| -> u32 {
        let base = mesh.positions.len() as u32;
        for &[x, y] in ring {
            mesh.add_vert(Vec3::new(x, y, z), color);
        }
        base
    };

    let (r_back, r_front, cap_tris_src) = if b > 1e-4 {
        let r0 = add_poly_ring(&mut m, &inset_poly, -hz);
        let r1 = add_poly_ring(&mut m, &ccw_poly, -hz + b);
        let r2 = add_poly_ring(&mut m, &ccw_poly, hz - b);
        let r3 = add_poly_ring(&mut m, &inset_poly, hz);
        for (ra, rb) in [(r0, r1), (r1, r2), (r2, r3)] {
            for i in 0..n as u32 {
                let ni = (i + 1) % n as u32;
                m.add_quad(ra + i, ra + ni, rb + ni, rb + i);
            }
        }
        (r0, r3, &inset_poly)
    } else {
        let r0 = add_poly_ring(&mut m, &ccw_poly, -hz);
        let r1 = add_poly_ring(&mut m, &ccw_poly, hz);
        for i in 0..n as u32 {
            let ni = (i + 1) % n as u32;
            m.add_quad(r0 + i, r0 + ni, r1 + ni, r1 + i);
        }
        (r0, r1, &ccw_poly)
    };

    if let Some(tris) = ear_clip(cap_tris_src) {
        for [ia, ib, ic] in tris {
            m.add_tri(r_back + ia as u32, r_back + ic as u32, r_back + ib as u32);
            m.add_tri(r_front + ia as u32, r_front + ib as u32, r_front + ic as u32);
        }
    } else {
        let cb = m.add_vert(Vec3::new(cx, cy, -hz), color);
        let cf = m.add_vert(Vec3::new(cx, cy, hz), color);
        for i in 0..n as u32 {
            let ni = (i + 1) % n as u32;
            m.add_tri(cb, r_back + ni, r_back + i);
            m.add_tri(cf, r_front + i, r_front + ni);
        }
    }
    m.fix_winding();
    m.compute_normals();
    m
}

/// Hollow beveled rectangular/octagonal frame (perfect for buckles, goggles bezels, rims, windows!).
pub fn make_hollow_frame(outer_w: f32, outer_h: f32, thickness: f32, depth: f32, sides: usize, color: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    let hw = (outer_w * 0.5).max(0.004);
    let hh = (outer_h * 0.5).max(0.004);
    let th = thickness.clamp(0.002, hw.min(hh) * 0.85);
    let hz = (depth * 0.5).max(0.002);
    let n = sides.clamp(4, 32);

    let ring_pt = |i: usize, rw: f32, rh: f32| -> (f32, f32) {
        if n == 4 {
            match i % 4 {
                0 => (-rw, -rh),
                1 => (rw, -rh),
                2 => (rw, rh),
                _ => (-rw, rh),
            }
        } else {
            let off = if n == 8 { 22.5f32.to_radians() } else { 0.0 };
            let a = off + (i as f32 / n as f32) * std::f32::consts::TAU;
            (a.cos() * rw, a.sin() * rh)
        }
    };

    let (mut of, mut ob, mut inf, mut inb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (ox, oy) = ring_pt(i, hw, hh);
        let (ix, iy) = ring_pt(i, hw - th, hh - th);
        of.push(m.add_vert(Vec3::new(ox, oy, hz), color));
        ob.push(m.add_vert(Vec3::new(ox, oy, -hz), color));
        inf.push(m.add_vert(Vec3::new(ix, iy, hz), color));
        inb.push(m.add_vert(Vec3::new(ix, iy, -hz), color));
    }
    for i in 0..n {
        let j = (i + 1) % n;
        m.add_quad(of[i], of[j], inf[j], inf[i]);
        m.add_quad(ob[j], ob[i], inb[i], inb[j]);
        m.add_quad(ob[i], ob[j], of[j], of[i]);
        m.add_quad(inf[i], inf[j], inb[j], inb[i]);
    }
    m.fix_winding();
    m.compute_normals();
    m
}

/// Faceted low-poly domed gem / lens centered at `y = 0` with exact total vertical extent `[-height/2, +height/2]`.
pub fn make_gem(radius: f32, height: f32, sides: usize, rings: usize, color: [f32; 3]) -> Mesh {
    let sides = sides.clamp(6, 32);
    let rings = rings.clamp(1, 6);
    let h = height.max(1e-4);
    let y_bot = -0.5 * h;
    let y_girdle = -0.32 * h;
    let y_table = 0.47 * h;
    let y_top = 0.5 * h;
    let dome_h = y_table - y_girdle;
    let mut prof = Vec::with_capacity(rings + 3);
    prof.push([0.0, y_bot]);
    prof.push([radius, y_girdle]);
    for r in 1..rings {
        let t = r as f32 / rings as f32;
        let ang = t * std::f32::consts::FRAC_PI_2;
        prof.push([radius * ang.cos(), y_girdle + dome_h * ang.sin()]);
    }
    prof.push([radius * 0.35, y_table]);
    prof.push([0.0, y_top]);
    make_lathe(&prof, sides as u32, color, true, true)
}

/// Parametric lofted clean symmetric quad mesh (zero chaotic QEM triangles!).
/// Each ring specifies `[y, rx, rz, cx, cz, flat_front_01, twist_deg, squareness_01]`.
pub fn make_param_loft(
    rings: &[[f32; 8]],
    sides: usize,
    cap_bottom: bool,
    cap_top: bool,
    color: [f32; 3],
) -> Mesh {
    let mut m = Mesh::new();
    if rings.len() < 2 {
        return m;
    }
    let sides = sides.clamp(6, 64);
    let mut arc_lens = Vec::with_capacity(rings.len());
    let mut acc = 0.0f32;
    arc_lens.push(0.0);
    for ir in 1..rings.len() {
        let p0 = Vec3::new(rings[ir - 1][3], rings[ir - 1][0], rings[ir - 1][4]);
        let p1 = Vec3::new(rings[ir][3], rings[ir][0], rings[ir][4]);
        acc += p1.dist(p0);
        arc_lens.push(acc);
    }
    let total_arc = acc.max(1e-4);
    let avg_r = rings.iter().map(|r| 0.5 * (r[1] + r[2])).sum::<f32>() / rings.len() as f32;
    let mean_circ = (std::f32::consts::TAU * avg_r).max(1e-3);
    let v_repeat = (total_arc / mean_circ).max(0.25);

    let mut ring_ids: Vec<Vec<u32>> = Vec::with_capacity(rings.len());
    for (ir, &[y, rx, rz, cx, cz, flat_front, twist_deg, squareness]) in rings.iter().enumerate() {
        let mut ids = Vec::with_capacity(sides);
        let tw = twist_deg.to_radians();
        let v_coord = (1.0 - arc_lens[ir] / total_arc) * v_repeat;
        for s in 0..sides {
            let a = tw + (s as f32 / sides as f32) * std::f32::consts::TAU;
            let (sa, ca) = a.sin_cos();
            // Optional superellipse squaring (great for stylized jackets, pockets, boots, anime heads!)
            let sq = squareness.clamp(0.0, 0.85);
            let exp = 1.0 - sq * 0.55;
            let ux = ca.signum() * ca.abs().powf(exp);
            let uz = sa.signum() * sa.abs().powf(exp);
            let mut z = uz * rz;
            // Subtle front-face flattening (gives soft clean anime cheek/face planes!)
            if uz > 0.0 && flat_front > 0.0 {
                let flatten = 1.0 - flat_front.clamp(0.0, 0.5) * uz;
                z *= flatten;
            }
            let x = ux * rx;
            ids.push(m.add_vert(Vec3::new(cx + x, y, cz + z), color));
            m.uvs.push([s as f32 / sides as f32, v_coord]);
        }
        ring_ids.push(ids);
    }
    for ir in 0..ring_ids.len() - 1 {
        for s in 0..sides {
            let sn = (s + 1) % sides;
            let a = ring_ids[ir][s];
            let b = ring_ids[ir][sn];
            let c = ring_ids[ir + 1][sn];
            let d = ring_ids[ir + 1][s];
            m.add_quad(a, d, c, b);
        }
    }
    if cap_bottom {
        let r0 = rings[0];
        let bc = m.add_vert(Vec3::new(r0[3], r0[0], r0[4]), color);
        m.uvs.push([0.5, v_repeat]);
        for s in 0..sides {
            let sn = (s + 1) % sides;
            m.add_tri(bc, ring_ids[0][s], ring_ids[0][sn]);
        }
    }
    if cap_top {
        let rl = rings[rings.len() - 1];
        let tc = m.add_vert(Vec3::new(rl[3], rl[0], rl[4]), color);
        m.uvs.push([0.5, 0.0]);
        let last = ring_ids.len() - 1;
        for s in 0..sides {
            let sn = (s + 1) % sides;
            m.add_tri(tc, ring_ids[last][sn], ring_ids[last][s]);
        }
    }
    m.uv_periodic_u = true;
    if cap_bottom && cap_top {
        m.fix_winding();
    }
    m.compute_normals();
    m
}

/// Arbitrary multi-ring loft: each ring is a list of `[x, y, z]` vertices (must have equal length >= 3).
pub fn make_loft_rings(rings: &[Vec<[f32; 3]>], cap_bottom: bool, cap_top: bool, color: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    if rings.len() < 2 || rings[0].len() < 3 {
        return m;
    }
    let sides = rings[0].len();
    let valid_rings: Vec<&Vec<[f32; 3]>> = rings.iter().filter(|r| r.len() == sides).collect();
    if valid_rings.len() < 2 {
        return m;
    }
    let ring_centers: Vec<Vec3> = valid_rings.iter().map(|r| {
        let mut c = Vec3::ZERO;
        for &p in *r { c += Vec3::from_arr(p); }
        c * (1.0 / sides as f32)
    }).collect();
    let mut arc_lens = Vec::with_capacity(valid_rings.len());
    let mut acc = 0.0f32;
    arc_lens.push(0.0);
    for ir in 1..ring_centers.len() {
        acc += ring_centers[ir].dist(ring_centers[ir - 1]);
        arc_lens.push(acc);
    }
    let total_arc = acc.max(1e-4);
    let avg_circ: f32 = valid_rings.iter().map(|r| {
        let mut p_len = 0.0f32;
        for s in 0..sides {
            p_len += Vec3::from_arr(r[s]).dist(Vec3::from_arr(r[(s + 1) % sides]));
        }
        p_len
    }).sum::<f32>() / valid_rings.len() as f32;
    let v_repeat = (total_arc / avg_circ.max(1e-3)).max(0.25);

    let mut ring_ids = Vec::with_capacity(valid_rings.len());
    for (ir, ring) in valid_rings.iter().enumerate() {
        let mut ids = Vec::with_capacity(sides);
        let v_coord = (1.0 - arc_lens[ir] / total_arc) * v_repeat;
        for (s, &p) in ring.iter().enumerate() {
            ids.push(m.add_vert(Vec3::from_arr(p), color));
            m.uvs.push([s as f32 / sides as f32, v_coord]);
        }
        ring_ids.push(ids);
    }
    for ir in 0..ring_ids.len() - 1 {
        for s in 0..sides {
            let sn = (s + 1) % sides;
            m.add_quad(ring_ids[ir][s], ring_ids[ir + 1][s], ring_ids[ir + 1][sn], ring_ids[ir][sn]);
        }
    }
    if cap_bottom {
        let bc = m.add_vert(ring_centers[0], color);
        m.uvs.push([0.5, v_repeat]);
        for s in 0..sides { m.add_tri(bc, ring_ids[0][s], ring_ids[0][(s + 1) % sides]); }
    }
    if cap_top {
        let last = ring_ids.len() - 1;
        let tc = m.add_vert(ring_centers[last], color);
        m.uvs.push([0.5, 0.0]);
        for s in 0..sides { m.add_tri(tc, ring_ids[last][(s + 1) % sides], ring_ids[last][s]); }
    }
    m.uv_periodic_u = true;
    if cap_bottom && cap_top {
        m.fix_winding();
    }
    m.compute_normals();
    m
}

/// Subdivided zero-thickness curved foliage / decal card with exact native `[0..1]^2` parametric UVs!
/// Ideal for AAA alpha-cutout tropical leaves (Monstera, palm fronds, ferns), hanging moss, feathers, and decals.
#[allow(clippy::too_many_arguments)]
pub fn make_card(
    width: f32,
    length: f32,
    segs_u: usize,
    segs_v: usize,
    bend_deg: f32,
    arch: f32,
    cup: f32,
    twist_deg: f32,
    taper_base: f32,
    taper_tip: f32,
    pivot: &str,
    axis: &str,
    color: [f32; 3],
) -> Mesh {
    let mut m = Mesh::new();
    let w = width.max(0.002);
    let len = length.max(0.002);
    let su = segs_u.clamp(1, 32);
    let sv = segs_v.clamp(1, 48);
    let bend_rad = bend_deg.clamp(-240.0, 240.0).to_radians();
    let twist_rad = twist_deg.clamp(-360.0, 360.0).to_radians();
    let tb = taper_base.clamp(0.02, 2.0);
    let tt = taper_tip.clamp(0.02, 2.0);
    let ax = axis.trim().to_ascii_lowercase();
    let is_up_y = ax == "y" || ax == "+y" || ax == "up";
    let is_down_y = ax == "-y" || ax == "down" || ax == "hang";

    // Precompute exact arc-length spine curve + frame along t in [0..1]
    let eval_spine = |t: f32| -> (f32, f32) {
        let (along, perp) = if bend_rad.abs() > 1e-4 {
            let th = bend_rad * t;
            (len * th.sin() / bend_rad, -len * (1.0 - th.cos()) / bend_rad)
        } else {
            (len * t, 0.0)
        };
        let arch_off = arch * len * 4.0 * t * (1.0 - t);
        (along, perp + arch_off)
    };
    let to_world = |along: f32, perp: f32| -> Vec3 {
        if is_up_y {
            Vec3::new(0.0, along, -perp)
        } else if is_down_y {
            Vec3::new(0.0, -along, -perp)
        } else {
            Vec3::new(0.0, perp, along)
        }
    };

    let mut spine_pts = Vec::with_capacity(sv + 1);
    for iv in 0..=sv {
        let t = iv as f32 / sv as f32;
        let (al, pe) = eval_spine(t);
        spine_pts.push(to_world(al, pe));
    }
    let center_shift = if pivot.eq_ignore_ascii_case("center") {
        let (al_m, pe_m) = eval_spine(0.5);
        to_world(al_m, pe_m)
    } else {
        Vec3::ZERO
    };

    let smoothstep = |x: f32| -> f32 {
        let c = x.clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c)
    };

    let cols = su + 1;
    for iv in 0..=sv {
        let t = iv as f32 / sv as f32;
        let p_c = spine_pts[iv] - center_shift;
        let fwd = if iv == 0 {
            (spine_pts[1] - spine_pts[0]).norm_or(Vec3::Z)
        } else if iv == sv {
            (spine_pts[sv] - spine_pts[sv - 1]).norm_or(Vec3::Z)
        } else {
            (spine_pts[iv + 1] - spine_pts[iv - 1]).norm_or(Vec3::Z)
        };
        let base_right = Vec3::X;
        let base_up = if is_up_y {
            base_right.cross(fwd).norm_or(Vec3::Z)
        } else {
            fwd.cross(base_right).norm_or(if is_down_y { Vec3::Z } else { Vec3::Y })
        };
        let (st, ct) = (twist_rad * t).sin_cos();
        let rr = base_right * ct + base_up * st;
        let uu = -base_right * st + base_up * ct;

        // Taper profile: 1.0 across full card by default (tb=1, tt=1) so alpha cutouts map 1:1
        let wf = if (tb - 1.0).abs() > 1e-4 && t < 0.30 {
            tb + (1.0 - tb) * smoothstep(t / 0.30)
        } else if (tt - 1.0).abs() > 1e-4 && t > 0.65 {
            1.0 + (tt - 1.0) * smoothstep((t - 0.65) / 0.35)
        } else {
            1.0
        };
        let cup_env = 0.35 + 0.65 * (4.0 * t * (1.0 - t)).max(0.0).sqrt();
        // PNG convention: v=0 top of image, v=1 bottom.
        // Hanging moss (-y): v=0 top anchor, v=1 bottom tip. Upright/horizontal: v=1 stem base, v=0 leaf tip.
        let v_uv = if is_down_y { t } else { 1.0 - t };

        for iu in 0..=su {
            let u_frac = iu as f32 / su as f32;
            let lat = (u_frac - 0.5) * 2.0; // -1..+1
            let cup_h = cup * w * lat * lat * cup_env;
            let pos = p_c + rr * (lat * 0.5 * w * wf) + uu * cup_h;
            m.add_vert(pos, color);
            m.uvs.push([u_frac, v_uv]);
        }
    }

    for iv in 0..sv {
        for iu in 0..su {
            let v00 = (iv * cols + iu) as u32;
            let v10 = v00 + 1;
            let v01 = ((iv + 1) * cols + iu) as u32;
            let v11 = v01 + 1;
            if is_up_y {
                m.add_quad(v00, v10, v11, v01);
            } else {
                m.add_quad(v00, v01, v11, v10);
            }
        }
    }
    m.flat_shading = false;
    m.uv_periodic_u = false;
    m.uv_periodic_v = false;
    m.compute_normals();
    m
}
