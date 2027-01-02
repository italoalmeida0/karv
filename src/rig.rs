//! Skeletal rigging, rigid per-part attachment, joint-focused smooth skinning (LBS + DQS),
//! parametric animation cycles (idle, walk, run, jump, wave, attack, celebrate),
//! 8-12 frame animation contact sheets, and automated 3D animation QA diagnostics.

use crate::math::{Aabb, Vec3};
use crate::mesh::Mesh;
use crate::render::{Framebuffer, RenderMode, RenderOptions, render_scene};
use crate::scene::{AnimClip, Bone, BonePose, Keyframe, RigData, SceneData};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

/// Unit quaternion `[x, y, z, w]` (glTF 2.0 convention!).
#[derive(Clone, Copy, Debug)]
pub struct Quat(pub [f32; 4]);

impl Quat {
    pub const IDENTITY: Self = Self([0.0, 0.0, 0.0, 1.0]);

    pub fn from_euler_xyz_deg(deg: [f32; 3]) -> Self {
        let (sx, cx) = (deg[0].to_radians() * 0.5).sin_cos();
        let (sy, cy) = (deg[1].to_radians() * 0.5).sin_cos();
        let (sz, cz) = (deg[2].to_radians() * 0.5).sin_cos();
        // q = qz * qy * qx (intrinsic XYZ / extrinsic ZYX)
        Self([
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ])
        .norm()
    }

    pub fn norm(self) -> Self {
        let [x, y, z, w] = self.0;
        let l = (x * x + y * y + z * z + w * w).sqrt();
        if l > 1e-8 {
            Self([x / l, y / l, z / l, w / l])
        } else {
            Self::IDENTITY
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], self.0[3]])
    }

    pub fn from_axis_angle(axis: Vec3, rad: f32) -> Self {
        let a = axis.norm_or(Vec3::Y);
        let (s, c) = (rad * 0.5).sin_cos();
        Self([a.x * s, a.y * s, a.z * s, c]).norm()
    }

    pub fn from_to_rotation(from: Vec3, to: Vec3) -> Self {
        let f = from.norm_or(Vec3::Y);
        let t = to.norm_or(Vec3::Y);
        let d = f.dot(t).clamp(-1.0, 1.0);
        if d > 0.999999 {
            return Self::IDENTITY;
        }
        if d < -0.999999 {
            let ortho = if f.x.abs() < 0.8 { Vec3::X } else { Vec3::Z };
            let ax = f.cross(ortho).norm_or(Vec3::Y);
            return Self([ax.x, ax.y, ax.z, 0.0]);
        }
        let c = f.cross(t);
        Self([c.x, c.y, c.z, 1.0 + d]).norm()
    }

    /// Exact inverse of `from_euler_xyz_deg` (`q = qz * qy * qx`).
    pub fn to_euler_xyz_deg(self) -> [f32; 3] {
        let [qx, qy, qz, qw] = self.norm().0;
        let r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
        let r10 = 2.0 * (qx * qy + qw * qz);
        let r20 = 2.0 * (qx * qz - qw * qy);
        let r21 = 2.0 * (qy * qz + qw * qx);
        let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
        let sin_y = (-r20).clamp(-1.0, 1.0);
        let y = sin_y.asin();
        let cos_y = (1.0 - sin_y * sin_y).max(0.0).sqrt();
        let (x, z) = if cos_y > 1e-5 {
            (r21.atan2(r22), r10.atan2(r00))
        } else {
            let r01 = 2.0 * (qx * qy - qw * qz);
            let r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
            (0.0, (-r01).atan2(r11))
        };
        [x.to_degrees(), y.to_degrees(), z.to_degrees()]
    }

    pub fn mul(self, r: Self) -> Self {
        let [ax, ay, az, aw] = self.0;
        let [bx, by, bz, bw] = r.0;
        Self([
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ])
    }

    pub fn rot_vec(self, v: Vec3) -> Vec3 {
        let [qx, qy, qz, qw] = self.0;
        let qv = Vec3::new(qx, qy, qz);
        let t = qv.cross(v) * 2.0;
        v + t * qw + qv.cross(t)
    }

    pub fn slerp(self, mut b: Self, t: f32) -> Self {
        let mut dot = self.0[0] * b.0[0] + self.0[1] * b.0[1] + self.0[2] * b.0[2] + self.0[3] * b.0[3];
        if dot < 0.0 {
            dot = -dot;
            b.0 = [-b.0[0], -b.0[1], -b.0[2], -b.0[3]];
        }
        if dot > 0.9995 {
            return Self([
                self.0[0] + (b.0[0] - self.0[0]) * t,
                self.0[1] + (b.0[1] - self.0[1]) * t,
                self.0[2] + (b.0[2] - self.0[2]) * t,
                self.0[3] + (b.0[3] - self.0[3]) * t,
            ])
            .norm();
        }
        let theta0 = dot.clamp(-1.0, 1.0).acos();
        let theta = theta0 * t;
        let sin_t = theta.sin();
        let sin_t0 = theta0.sin().max(1e-6);
        let s0 = (theta0 - theta).sin() / sin_t0;
        let s1 = sin_t / sin_t0;
        Self([
            self.0[0] * s0 + b.0[0] * s1,
            self.0[1] * s0 + b.0[1] * s1,
            self.0[2] * s0 + b.0[2] * s1,
            self.0[3] * s0 + b.0[3] * s1,
        ])
        .norm()
    }
}

/// World-space bone transform at rest or posed time: `p_world = world_pos + world_rot.rot_vec(p_local * world_scale)`.
#[derive(Clone, Copy, Debug)]
pub struct BoneWorldTransform {
    pub rest_head: Vec3,
    pub world_head: Vec3,
    pub world_tail: Vec3,
    pub delta_rot: Quat,
    pub world_scale: Vec3,
}

impl BoneWorldTransform {
    #[inline]
    pub fn transform_point(&self, rest_p: Vec3) -> Vec3 {
        let local = rest_p - self.rest_head;
        let scaled = Vec3::new(local.x * self.world_scale.x, local.y * self.world_scale.y, local.z * self.world_scale.z);
        self.world_head + self.delta_rot.rot_vec(scaled)
    }

    pub fn transform_normal(&self, rest_n: Vec3) -> Vec3 {
        let sx = if self.world_scale.x.abs() > 1e-4 { 1.0 / self.world_scale.x } else { 1.0 };
        let sy = if self.world_scale.y.abs() > 1e-4 { 1.0 / self.world_scale.y } else { 1.0 };
        let sz = if self.world_scale.z.abs() > 1e-4 { 1.0 / self.world_scale.z } else { 1.0 };
        let inv_s = Vec3::new(rest_n.x * sx, rest_n.y * sy, rest_n.z * sz);
        self.delta_rot.rot_vec(inv_s).norm_or(rest_n)
    }
}

/// Split identifier into lowercase whole-word tokens (splits on `_`, `-`, spaces, digits, and camelCase).
/// Prevents substring bugs like `"forearm"` matching `"ear"` or `"armor"` matching `"arm"`.
fn extract_word_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for ch in s.chars() {
        if !ch.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                let trimmed = cur.trim_end_matches(|c: char| c.is_ascii_digit());
                if !trimmed.is_empty() { out.push(trimmed.to_string()); }
                cur.clear();
            }
            prev_lower = false;
        } else if ch.is_ascii_digit() {
            if !cur.is_empty() {
                out.push(cur.clone());
                cur.clear();
            }
            prev_lower = false;
        } else {
            if ch.is_ascii_uppercase() && prev_lower && !cur.is_empty() {
                out.push(cur.clone());
                cur.clear();
            }
            cur.push(ch.to_ascii_lowercase());
            prev_lower = ch.is_ascii_lowercase();
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn is_env_or_float_part(name: &str, group: &str) -> bool {
    let name_low = name.to_ascii_lowercase();
    let grp_low = group.to_ascii_lowercase();
    if grp_low == "env" || grp_low == "environment" || grp_low == "terrain" || grp_low == "ground"
        || grp_low == "base" || grp_low == "island" || grp_low == "float" || grp_low == "props" || grp_low == "scenery"
    {
        return true;
    }
    if name_low.starts_with("isl_") || name_low.starts_with("env_") || name_low.starts_with("base_")
        || name_low.starts_with("float_") || name_low.starts_with("terrain_") || name_low.starts_with("ground_")
    {
        return true;
    }
    const ENV_TOKENS: &[&str] = &[
        "base", "ground", "floor", "pedestal", "plinth", "terrain",
        "grass", "rock", "rocks", "stone", "stones", "boulder", "dirt", "road", "street", "island",
        "isl", "tuft", "pebble", "env", "tree", "bush", "shrub", "building", "float", "floating",
        "scenery", "foliage", "clover", "moss", "soil", "meadow",
    ];
    for tok in extract_word_tokens(&name_low) {
        if ENV_TOKENS.contains(&tok.as_str()) {
            return true;
        }
    }
    false
}

/// Detect the character's primary spatially connected body cluster, automatically excluding
/// wide flat ground slabs, disconnected floating side props (e.g. companion helmet), and stray
/// scattered pedestal props (e.g. grass tufts named `gC_3`)!
/// Returns `(primary_body_names, excluded_static_or_floating_names)`.
fn detect_primary_body_parts(scene: &SceneData) -> (std::collections::HashSet<String>, Vec<String>) {
    let full_bb = scene.bbox(None);
    let full_sz = full_bb.size();
    let scene_h = full_sz.y.max(1e-3);
    let scene_w = full_sz.x.max(1e-3);
    let scene_d = full_sz.z.max(1e-3);

    const BODY_GROUPS: &[&str] = &[
        "head", "face", "hair", "goggles", "neck", "torso", "chest", "jacket", "shirt",
        "pack", "backpack", "arms", "arm", "hands", "hand", "gloves", "legs", "leg",
        "pants", "boots", "boot", "shoes", "shoe", "feet", "foot", "body",
    ];
    let is_body_part_hint = |name: &str, group: &str| -> bool {
        let g = group.to_ascii_lowercase();
        if BODY_GROUPS.contains(&g.as_str()) { return true; }
        let toks = extract_word_tokens(name);
        toks.iter().any(|t| matches!(t.as_str(), "sole" | "boot" | "boots" | "shoe" | "shoes" | "foot" | "feet" | "heel" | "toe" | "toes" | "leg" | "pant" | "pants"))
    };

    let mut cands: Vec<(String, Aabb)> = Vec::new();
    let mut excluded: Vec<String> = Vec::new();
    let mut slab_top_y: Option<f32> = None;
    for (name, p) in &scene.parts {
        if !p.visible || p.mesh.is_empty() { continue; }
        let bb = p.mesh.bbox();
        let sz = bb.size();
        // A true terrain/ground slab must be wide across the scene (not a boot sole!) and never in a body group!
        let is_ground_slab = !is_body_part_hint(name, &p.group)
            && sz.x > scene_w * 0.45 && sz.z > scene_d * 0.45
            && sz.x > sz.y * 2.4 && sz.z > sz.y * 2.4
            && sz.y < scene_h * 0.25 && bb.min.y <= full_bb.min.y + scene_h * 0.08;
        if is_ground_slab {
            slab_top_y = Some(slab_top_y.map_or(bb.max.y, |v| v.max(bb.max.y)));
            excluded.push(name.clone());
            continue;
        }
        if is_env_or_float_part(name, &p.group) {
            excluded.push(name.clone());
            continue;
        }
        cands.push((name.clone(), bb));
    }

    if cands.len() <= 2 {
        return (cands.into_iter().map(|(n, _)| n).collect(), excluded);
    }

    // Stage 1: Scale-invariant tight 3D connected components (1.2% of scene height: 2mm on 18cm toy, 2.4cm on 2m Aviador, 6cm on 5m giant).
    // Cleanly separates floating side props (e.g. companion helmet 4.4 cm away) and pedestal rocks/grass (>= 4.8 cm away)
    // while keeping continuous character clusters intact. Joint gaps (3..15+ cm) are rescued at component level below!
    let pad = (scene_h * 0.012).max(1e-4);
    let n = cands.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for i in 0..n {
        let a = &cands[i].1;
        for j in (i + 1)..n {
            let b = &cands[j].1;
            if a.min.x - pad <= b.max.x && a.max.x + pad >= b.min.x
                && a.min.y - pad <= b.max.y && a.max.y + pad >= b.min.y
                && a.min.z - pad <= b.max.z && a.max.z + pad >= b.min.z
            {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj { parent[ri] = rj; }
            }
        }
    }

    let mut comps: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        comps.entry(r).or_default().push(i);
    }
    if comps.len() <= 1 {
        return (cands.into_iter().map(|(n, _)| n).collect(), excluded);
    }

    // Scale-invariant component score: part count + normalized height + normalized volume
    let mut comp_bbs: HashMap<usize, Aabb> = HashMap::new();
    let mut best_root = 0usize;
    let mut best_score = -1.0f32;
    for (&root, idxs) in &comps {
        let mut cbb = Aabb::empty();
        for &i in idxs { cbb = cbb.union(&cands[i].1); }
        comp_bbs.insert(root, cbb);
        let csz = cbb.size();
        let score = idxs.len() as f32 * 2.0 + (csz.y / scene_h) * 8.0 + ((csz.x * csz.y * csz.z).cbrt() / scene_h) * 4.0;
        if score > best_score {
            best_score = score;
            best_root = root;
        }
    }

    // Stage 2: Whole-component rescue (100% scale-invariant!):
    //   0) Skip pedestal/ground scatter resting on a detected ground slab (rocks, grass tufts, dirt decals even when unnamed!).
    //   1) Component centered inside the primary TRUNK column (vertically under/above torso/hips/legs/head across any Y gap).
    //   2) Centerline axial extension (quadruped tail behind -Z or snout/head in front +Z within 14% of body length).
    //   3) Part-level mirror-symmetric L/R twin in another non-scatter component (detached hands, even holding a sword!).
    //   4) Component carrying a held-weapon token close to the kept body.
    let pbb = comp_bbs[&best_root];
    let pcx = (pbb.min.x + pbb.max.x) * 0.5;
    let pcz = (pbb.min.z + pbb.max.z) * 0.5;
    let core_half_w = (pbb.size().x * 0.24).min(scene_h * 0.18).max(scene_h * 0.10);
    let core_half_d = (pbb.size().z * 0.48).max(scene_h * 0.12);
    let mut kept_roots: std::collections::HashSet<usize> = std::collections::HashSet::new();
    kept_roots.insert(best_root);

    let aabb_gap = |a: &Aabb, b: &Aabb| -> f32 {
        let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
        let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
        let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let is_weapon_comp = |idxs: &[usize]| -> bool {
        idxs.iter().any(|&i| {
            let toks = extract_word_tokens(&cands[i].0);
            toks.iter().any(|t| matches!(
                t.as_str(),
                "sword" | "blade" | "dagger" | "axe" | "hammer" | "staff" | "wand" | "spear"
                | "shield" | "gun" | "pistol" | "rifle" | "bow" | "torch" | "lantern" | "katana"
                | "saber" | "club" | "wrench" | "tool" | "weapon"
            ))
        })
    };

    let scatter_roots: std::collections::HashSet<usize> = comp_bbs.iter()
        .filter(|&(&root, cbb)| {
            if root == best_root { return false; }
            let Some(sty) = slab_top_y else { return false; };
            let rests_on_slab = cbb.min.y <= sty + scene_h * 0.025 && cbb.max.y <= sty + scene_h * 0.22;
            if !rests_on_slab { return false; }
            // Keep ONLY if a tall limb/foot sits directly vertically underneath a primary-body leg/ankle!
            let tall_enough = cbb.size().y >= scene_h * 0.025;
            let under_leg = tall_enough && comps[&best_root].iter().any(|&bi| {
                let bb = &cands[bi].1;
                let ov_x = bb.max.x.min(cbb.max.x) - bb.min.x.max(cbb.min.x);
                let ov_z = bb.max.z.min(cbb.max.z) - bb.min.z.max(cbb.min.z);
                let dy = bb.min.y - cbb.max.y;
                ov_x > 0.0 && ov_z > 0.0 && dy >= -scene_h * 0.02 && dy <= scene_h * 0.08
            });
            !under_leg
        })
        .map(|(&r, _)| r)
        .collect();

    let axial_max_gap = scene_d.max(scene_h) * 0.14;
    for (&root, &cbb) in &comp_bbs {
        if root == best_root || scatter_roots.contains(&root) { continue; }
        let cc = cbb.center();
        let under_or_above_body = (cc.x - pcx).abs() <= core_half_w && (cc.z - pcz).abs() <= core_half_d;
        // Centerline axial extension (e.g. quadruped tail behind rump or snout in front) above any ground slab
        let centerline_axial = (cc.x - pcx).abs() <= core_half_w && aabb_gap(&cbb, &pbb) <= axial_max_gap;
        // Part-level symmetric twin check so a detached hand holding an asymmetric sword STILL matches the opposite hand!
        let has_symmetric_twin = comps[&root].iter().any(|&i| {
            let ci = cands[i].1.center();
            (ci.x - pcx).abs() > scene_h * 0.08 && comp_bbs.keys().any(|&oroot| {
                if oroot == root || oroot == best_root || scatter_roots.contains(&oroot) { return false; }
                comps[&oroot].iter().any(|&j| {
                    let cj = cands[j].1.center();
                    ((ci.x - pcx) + (cj.x - pcx)).abs() < scene_h * 0.06
                        && (ci.y - cj.y).abs() < scene_h * 0.06
                        && (ci.z - cj.z).abs() < scene_h * 0.08
                })
            })
        });
        if under_or_above_body || centerline_axial || has_symmetric_twin {
            kept_roots.insert(root);
        }
    }
    // Pass 2b: Held weapon component close to any kept body component
    let mut kept_bb = Aabb::empty();
    for &r in &kept_roots { kept_bb = kept_bb.union(&comp_bbs[&r]); }
    for (&root, &cbb) in &comp_bbs {
        if kept_roots.contains(&root) || scatter_roots.contains(&root) { continue; }
        if is_weapon_comp(&comps[&root]) && aabb_gap(&cbb, &kept_bb) <= scene_h * 0.14 {
            kept_roots.insert(root);
        }
    }

    // Safety: if even after rescue the kept cluster holds < 45% of non-scatter candidates, keep all non-scatter candidates.
    let non_scatter_count: usize = comps.iter()
        .filter(|(r, _)| !scatter_roots.contains(r))
        .map(|(_, v)| v.len())
        .sum();
    let kept_count: usize = kept_roots.iter().map(|r| comps[r].len()).sum();
    if non_scatter_count > 0 && kept_count * 100 < non_scatter_count * 45 {
        let mut body = std::collections::HashSet::with_capacity(n);
        for (i, (name, _)) in cands.into_iter().enumerate() {
            if !scatter_roots.contains(&find(&mut parent, i)) {
                body.insert(name);
            } else {
                excluded.push(name);
            }
        }
        return (body, excluded);
    }

    let mut body = std::collections::HashSet::with_capacity(n);
    for (i, (name, _)) in cands.into_iter().enumerate() {
        if kept_roots.contains(&find(&mut parent, i)) {
            body.insert(name);
        } else {
            excluded.push(name);
        }
    }
    (body, excluded)
}

/// Return any non-environment, non-ground-slab parts excluded as disconnected in `rig.floating_parts`
/// so rig commands can explicitly notify the caller instead of silently dropping parts.
pub fn non_env_excluded_parts(scene: &SceneData, excluded: &[String]) -> Vec<String> {
    let full_bb = scene.bbox(None);
    let full_sz = full_bb.size();
    let scene_h = full_sz.y.max(1e-3);
    let scene_w = full_sz.x.max(1e-3);
    let scene_d = full_sz.z.max(1e-3);
    let mut out = Vec::new();
    for name in excluded {
        let Some(p) = scene.parts.get(name) else { continue; };
        if is_env_or_float_part(name, &p.group) { continue; }
        let bb = p.mesh.bbox();
        let sz = bb.size();
        let is_slab = sz.x > scene_w * 0.45 && sz.z > scene_d * 0.45
            && sz.x > sz.y * 2.4 && sz.z > sz.y * 2.4
            && sz.y < scene_h * 0.25 && bb.min.y <= full_bb.min.y + scene_h * 0.08;
        if !is_slab {
            out.push(name.clone());
        }
    }
    out
}

/// Compute character rest-pose floor Y (ignoring environment ground slabs & disconnected floating props).
pub fn default_char_floor_y(scene: &SceneData) -> f32 {
    // If rig already has bound parts, anchor floor directly to the animated character parts!
    if let Some(ref rig) = scene.rig {
        let mut min_y = f32::INFINITY;
        for (name, p) in &scene.parts {
            if !p.visible || p.mesh.is_empty() { continue; }
            if rig.part_bindings.contains_key(name) || !p.mesh.skin_joints.is_empty() {
                min_y = min_y.min(p.mesh.bbox().min.y);
            }
        }
        if min_y.is_finite() { return min_y; }
    }
    let (body, _) = detect_primary_body_parts(scene);
    let mut min_y = f32::INFINITY;
    for name in &body {
        if let Some(p) = scene.parts.get(name) {
            min_y = min_y.min(p.mesh.bbox().min.y);
        }
    }
    if min_y.is_finite() { min_y } else { 0.0 }
}

/// Build a ready-to-use game rig template automatically fitted to the character's primary body cluster!
/// Presets: `"humanoid"` | `"chibi"` | `"biped"` | `"quadruped"` | `"humanoid_fingers"` | `"chibi_fingers"`.
/// Set `fingers = true` to include 5 articulated fingers (2 phalanges each = 20 bones) on both hands.
/// Held weapons/long tools that bind to hands but should NOT stretch skeleton auto-fit height/center!
fn is_held_weapon_part(name: &str, group: &str) -> bool {
    let gl = group.to_ascii_lowercase();
    if matches!(gl.as_str(), "weapon" | "weapons") {
        return true;
    }
    let toks = extract_word_tokens(&format!("{name} {gl}"));
    toks.iter().any(|t| matches!(
        t.as_str(),
        "sword" | "blade" | "spear" | "polearm" | "halberd" | "lance" | "bow" | "longbow"
        | "crossbow" | "katana" | "saber" | "axe" | "hammer" | "dagger" | "wand" | "staff"
        | "shield" | "weapon" | "weapons" | "gun" | "rifle" | "pistol" | "torch" | "lantern"
        | "club" | "bat" | "wrench" | "tool" | "quiver"
    ))
}

#[allow(dead_code)]
pub fn build_rig_template(
    scene: &SceneData,
    preset: &str,
    auto_fit: bool,
    floor_y_opt: Option<f32>,
    fingers: bool,
) -> RigData {
    build_rig_template_ex(scene, preset, auto_fit, floor_y_opt, fingers, "auto")
}

pub fn build_rig_template_ex(
    scene: &SceneData,
    preset: &str,
    auto_fit: bool,
    floor_y_opt: Option<f32>,
    fingers: bool,
    fit_mode: &str,
) -> RigData {
    let (all_body_parts, disconnected_parts) = detect_primary_body_parts(scene);
    // Exclude tall held weapons (spear, bow, staff, sword, polearm...) from auto-fit body height/center/arm-reach!
    let non_weapon_body: std::collections::HashSet<String> = all_body_parts
        .iter()
        .filter(|name| {
            scene.parts.get(*name).map(|p| !is_held_weapon_part(name, &p.group)).unwrap_or(true)
        })
        .cloned()
        .collect();
    let body_parts = if !non_weapon_body.is_empty() { non_weapon_body } else { all_body_parts };
    let mut char_bb = Aabb::empty();
    for name in &body_parts {
        if let Some(p) = scene.parts.get(name) {
            char_bb = char_bb.union(&p.mesh.bbox());
        }
    }
    let bb = if char_bb.is_valid() { char_bb } else { scene.bbox(None) };
    let min_y = floor_y_opt.unwrap_or(if auto_fit { bb.min.y } else { 0.0 });
    let h = if auto_fit { (bb.max.y - min_y).max(0.01) } else { 1.8 };

    // Robust centerline X/Z via symmetric body bounds (immune to asymmetric part counts like hair spikes or straps!)
    let (cx, cz) = if auto_fit && !body_parts.is_empty() {
        let mut min_xs: Vec<f32> = Vec::new();
        let mut max_xs: Vec<f32> = Vec::new();
        let mut zs: Vec<f32> = Vec::new();
        for name in &body_parts {
            if let Some(p) = scene.parts.get(name) {
                let pbb = p.mesh.bbox();
                let c = pbb.center();
                if c.y >= min_y + h * 0.05 && c.y <= min_y + h * 0.95 {
                    min_xs.push(pbb.min.x);
                    max_xs.push(pbb.max.x);
                    zs.push(c.z);
                }
            }
        }
        if min_xs.len() >= 4 {
            min_xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            max_xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            // 5th percentile min_x & 95th percentile max_x gives exact symmetric character centerline!
            let k = (min_xs.len() / 20).min(min_xs.len() - 1);
            let sym_cx = 0.5 * (min_xs[k] + max_xs[max_xs.len() - 1 - k]);
            (sym_cx, zs[zs.len() / 2])
        } else {
            ((bb.min.x + bb.max.x) * 0.5, (bb.min.z + bb.max.z) * 0.5)
        }
    } else {
        (0.0, 0.0)
    };
    let half_w = if auto_fit { ((bb.max.x - bb.min.x) * 0.5).clamp(h * 0.14, h * 0.45) } else { h * 0.25 };

    let key = preset.to_ascii_lowercase();
    let want_fingers = fingers || key.contains("finger") || key.contains("hand");
    let bones = if key == "quadruped" {
        // Measure REAL leg stance (fz, bz, sx) & head/tail extents directly from lower-35% body vertices
        // so quadruped bones land dead-center inside legs, spine, neck, head, and tail (works for both multi-part & sculpted meshes!).
        let mut leg_min_z = f32::INFINITY;
        let mut leg_max_z = f32::NEG_INFINITY;
        let mut leg_abs_x_sum = 0.0f32;
        let mut leg_abs_x_cnt = 0usize;
        if auto_fit && !body_parts.is_empty() {
            let low_y_cut = min_y + h * 0.35;
            for name in &body_parts {
                if let Some(p) = scene.parts.get(name) {
                    for v in &p.mesh.positions {
                        if v.y <= low_y_cut {
                            leg_min_z = leg_min_z.min(v.z);
                            leg_max_z = leg_max_z.max(v.z);
                            leg_abs_x_sum += (v.x - cx).abs();
                            leg_abs_x_cnt += 1;
                        }
                    }
                }
            }
        }
        let body_len = (bb.max.z - bb.min.z).max(h * 0.8);
        let (fz, bz, q_cz, sx) = if leg_abs_x_cnt >= 8 && (leg_max_z - leg_min_z) > h * 0.25 {
            let lspan = leg_max_z - leg_min_z;
            let bz_m = leg_min_z + lspan * 0.09;
            let fz_m = leg_max_z - lspan * 0.09;
            let sx_m = (leg_abs_x_sum / leg_abs_x_cnt as f32).clamp(h * 0.06, half_w * 0.92);
            (fz_m, bz_m, 0.5 * (bz_m + fz_m), sx_m)
        } else {
            let q_cz_m = 0.5 * (bb.min.z + bb.max.z);
            (q_cz_m + body_len * 0.24, q_cz_m - body_len * 0.24, q_cz_m, half_w * 0.55)
        };
        let hip_y = min_y + h * 0.54;
        let knee_y = min_y + (hip_y - min_y) * 0.50;
        let head_span = (bb.max.z - fz).max(body_len * 0.22);
        let neck_end_z = fz + head_span * 0.38;
        let head_end_z = fz + head_span * 0.86;
        let tail_span = (bz - bb.min.z).max(body_len * 0.20);
        let tail_mid_z = bz - tail_span * 0.48;
        let tail_end_z = bz - tail_span * 0.92;
        vec![
            Bone { name: "root".into(), parent: None, head: [cx, min_y, q_cz], tail: [cx, hip_y, q_cz], roll_deg: 0.0 },
            Bone { name: "hips".into(), parent: Some("root".into()), head: [cx, hip_y, bz], tail: [cx, hip_y, q_cz], roll_deg: 0.0 },
            Bone { name: "spine".into(), parent: Some("hips".into()), head: [cx, hip_y, q_cz], tail: [cx, hip_y + h * 0.04, fz], roll_deg: 0.0 },
            Bone { name: "neck".into(), parent: Some("spine".into()), head: [cx, hip_y + h * 0.04, fz], tail: [cx, min_y + h * 0.78, neck_end_z], roll_deg: 0.0 },
            Bone { name: "head".into(), parent: Some("neck".into()), head: [cx, min_y + h * 0.78, neck_end_z], tail: [cx, min_y + h * 0.88, head_end_z], roll_deg: 0.0 },
            Bone { name: "tail_0".into(), parent: Some("hips".into()), head: [cx, hip_y + h * 0.04, bz], tail: [cx, hip_y + h * 0.12, tail_mid_z], roll_deg: 0.0 },
            Bone { name: "tail_1".into(), parent: Some("tail_0".into()), head: [cx, hip_y + h * 0.12, tail_mid_z], tail: [cx, hip_y + h * 0.20, tail_end_z], roll_deg: 0.0 },
            Bone { name: "front_upper_L".into(), parent: Some("spine".into()), head: [cx + sx, hip_y, fz], tail: [cx + sx, knee_y, fz], roll_deg: 0.0 },
            Bone { name: "front_lower_L".into(), parent: Some("front_upper_L".into()), head: [cx + sx, knee_y, fz], tail: [cx + sx, min_y + h * 0.03, fz], roll_deg: 0.0 },
            Bone { name: "front_upper_R".into(), parent: Some("spine".into()), head: [cx - sx, hip_y, fz], tail: [cx - sx, knee_y, fz], roll_deg: 0.0 },
            Bone { name: "front_lower_R".into(), parent: Some("front_upper_R".into()), head: [cx - sx, knee_y, fz], tail: [cx - sx, min_y + h * 0.03, fz], roll_deg: 0.0 },
            Bone { name: "back_upper_L".into(), parent: Some("hips".into()), head: [cx + sx, hip_y, bz], tail: [cx + sx, knee_y, bz], roll_deg: 0.0 },
            Bone { name: "back_lower_L".into(), parent: Some("back_upper_L".into()), head: [cx + sx, knee_y, bz], tail: [cx + sx, min_y + h * 0.03, bz], roll_deg: 0.0 },
            Bone { name: "back_upper_R".into(), parent: Some("hips".into()), head: [cx - sx, hip_y, bz], tail: [cx - sx, knee_y, bz], roll_deg: 0.0 },
            Bone { name: "back_lower_R".into(), parent: Some("back_upper_R".into()), head: [cx - sx, knee_y, bz], tail: [cx - sx, min_y + h * 0.03, bz], roll_deg: 0.0 },
        ]
    } else {
        // Humanoid / Chibi biped proportions with REAL vertex-measured shoulder height (auto-adapts to chibi proportions!),
        // arm angle (T-pose, A-pose, hanging 80-90°, AND raised -45° arms!) & hip stance!
        let mut is_chibi = key.contains("chibi") || key.contains("stylized");
        // Auto-detect chibi proportions via contiguous central head-core width vs neck pinch (100% immune to T-pose & raised arms!)
        if auto_fit && !is_chibi && !body_parts.is_empty() {
            let bins = 24usize;
            let x_step = (h * 0.025).max(1e-4);
            let half_slots = 24usize; // covers ±0.60 * h around cx
            let mut occ = vec![vec![false; half_slots * 2 + 1]; bins];
            for name in &body_parts {
                let low = name.to_ascii_lowercase();
                if low.contains("arm") || low.contains("hand") || low.contains("finger") || low.contains("sleeve") || low.contains("glove") || low.contains("wrist") {
                    continue;
                }
                if let Some(p) = scene.parts.get(name) {
                    for v in &p.mesh.positions {
                        let f = ((v.y - min_y) / h).clamp(0.0, 0.999);
                        let bi = (f * bins as f32) as usize;
                        let xi = ((v.x - cx) / x_step).round() as isize + half_slots as isize;
                        if xi >= 0 && (xi as usize) <= half_slots * 2 {
                            occ[bi][xi as usize] = true;
                        }
                    }
                }
            }
            // Measure ONLY the contiguous central mass connected to cx (never jumps across air gaps to raised arms!)
            let central_span = |row: &[bool]| -> f32 {
                let mid = half_slots;
                let mut left = mid;
                let mut gap = 0usize;
                for s in (0..mid).rev() {
                    if row[s] { left = s; gap = 0; } else { gap += 1; if gap > 2 { break; } }
                }
                let mut right = mid;
                gap = 0;
                for s in (mid + 1)..row.len() {
                    if row[s] { right = s; gap = 0; } else { gap += 1; if gap > 2 { break; } }
                }
                if right <= left { 0.0 } else { (right - left) as f32 * x_step }
            };
            let mut max_head_w = 0.0f32;
            // Measure strictly in the TOP head zone (0.83..0.96 * h, ABOVE adult shoulders at 0.72..0.80 * h!)
            // so single-mesh adult humanoids (head width ~0.16..0.21*h) NEVER trigger chibi false-positives,
            // while true chibis (head width ~0.30..0.45*h above a 0.54..0.68*h neck pinch) are detected cleanly!
            for bi in 20..23 {
                max_head_w = max_head_w.max(central_span(&occ[bi]));
            }
            let mut neck_w = f32::INFINITY;
            let mut neck_y_frac = 0.84f32;
            for bi in 13..17 {
                let w_bin = central_span(&occ[bi]);
                if w_bin > 0.0 && w_bin < neck_w {
                    neck_w = w_bin;
                    neck_y_frac = (bi as f32 + 0.5) / bins as f32;
                }
            }
            let head_above_neck = (1.0 - neck_y_frac) > 0.30;
            if head_above_neck && max_head_w > h * 0.27 && neck_w < max_head_w * 0.68 {
                is_chibi = true;
            }
        }
        let (hips_f, spine_f, chest_f, neck_f, head_top_f, sh_x_f, default_arm_reach_f, knee_f, ankle_f) = if is_chibi {
            (0.37, 0.44, 0.55, 0.60, 0.96, 0.11, 0.27, 0.21, 0.07)
        } else {
            (0.50, 0.62, 0.79, 0.84, 0.99, 0.10, 0.38, 0.27, 0.06)
        };
        let y_hips = min_y + h * hips_f;
        let y_spine = min_y + h * spine_f;
        let y_chest = min_y + h * chest_f;
        let y_neck = min_y + h * neck_f;
        let y_head_top = min_y + h * head_top_f;
        let y_knee = min_y + h * knee_f;
        let y_ankle = min_y + h * ankle_f;

        // Measure actual shoulder-to-hand vector directly from vertices (works for T-pose, A-pose, hanging 80-90°, AND raised -45° arms!)
        let mut hand_reach = h * default_arm_reach_f;
        let mut measured_shoulder_y = y_chest;
        let mut measured_hand_y = y_chest - h * 0.18;
        let mut hip_x = (h * sh_x_f * 0.72).min(half_w * 0.38);
        if auto_fit && !body_parts.is_empty() {
            let arm_y_lo = min_y + h * if is_chibi { 0.24 } else { 0.30 };
            let arm_y_hi = if is_chibi { min_y + h * 0.64 } else { bb.max.y + h * 0.02 };
            let head_core_x = h * if is_chibi { 0.24 } else { 0.145 };
            let mut max_pos_x = 0.0f32;
            let mut max_neg_x = 0.0f32;
            let mut leg_xs: Vec<f32> = Vec::new();
            for name in &body_parts {
                if let Some(p) = scene.parts.get(name) {
                    let low = name.to_ascii_lowercase();
                    let pbb = p.mesh.bbox();
                    let pc = pbb.center();
                    let is_head_part = low.contains("head") || low.contains("hair") || low.contains("hat") || low.contains("gogg") || low.contains("ear") || low.contains("eye");
                    if !is_head_part && pc.y >= arm_y_lo && pc.y <= arm_y_hi {
                        let rx = (pbb.max.x - cx).max(0.0);
                        let lx = (cx - pbb.min.x).max(0.0);
                        if rx > max_pos_x { max_pos_x = rx; }
                        if lx > max_neg_x { max_neg_x = lx; }
                    }
                    if pc.y >= min_y && pc.y <= y_hips && (pc.x - cx).abs() > h * 0.025 {
                        leg_xs.push((pc.x - cx).abs());
                    }
                }
            }
            if !leg_xs.is_empty() {
                leg_xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                hip_x = leg_xs[leg_xs.len() / 2].clamp(h * 0.045, half_w * 0.65);
            }
            let sym_reach = if max_pos_x > h * 0.11 && max_neg_x > h * 0.11 {
                let mn = max_pos_x.min(max_neg_x);
                let avg = 0.5 * (max_pos_x + max_neg_x);
                mn * 0.7 + avg * 0.3
            } else {
                max_pos_x.max(max_neg_x)
            };
            // Measure torso core half-width in upper chest/waist band to separate hanging arms from torso
            let est_sh_x = (h * sh_x_f).min(sym_reach.max(h * 0.12) * 0.52).max(h * 0.06);
            let outer_x_cut = (est_sh_x * 1.18).max(hip_x * 1.25);

            // Collect arm-side vertices (outside torso core) to measure true shoulder centerline AND tip centerline
            // (prevents picking bottom rim vertex on horizontal T-pose cylinders!).
            let mut pos_arm_pts: Vec<(f32, f32)> = Vec::new();
            let mut neg_arm_pts: Vec<(f32, f32)> = Vec::new();
            let mut best_pos_d = 0.0f32;
            let mut best_pos_pt = (sym_reach, y_chest - h * 0.18);
            let mut best_neg_d = 0.0f32;
            let mut best_neg_pt = (sym_reach, y_chest - h * 0.18);
            for name in &body_parts {
                if let Some(p) = scene.parts.get(name) {
                    let low = name.to_ascii_lowercase();
                    if low.contains("leg") || low.contains("thigh") || low.contains("shin") || low.contains("boot") || low.contains("foot") || low.contains("pant")
                        || low.contains("head") || low.contains("hair") || low.contains("hat") || low.contains("gogg") || low.contains("ear")
                    {
                        continue;
                    }
                    let pbb = p.mesh.bbox();
                    let extends_pos = (pbb.max.x - cx) >= outer_x_cut;
                    let extends_neg = (cx - pbb.min.x) >= outer_x_cut;
                    if !extends_pos && !extends_neg { continue; }
                    // Separate arm parts don't overlap the torso centerline, so we can safely read their inner cap
                    // (handles 1-ring horizontal T-pose cylinder arms without ever sampling a single-mesh torso!).
                    let sep_pos = (pbb.min.x - cx) >= est_sh_x * 0.40;
                    let sep_neg = (cx - pbb.max.x) >= est_sh_x * 0.40;
                    let sh_cut_pos = if sep_pos { est_sh_x * 0.90 } else { outer_x_cut };
                    let sh_cut_neg = if sep_neg { est_sh_x * 0.90 } else { outer_x_cut };
                    for v in &p.mesh.positions {
                        if v.y < arm_y_lo || v.y > arm_y_hi { continue; }
                        let dx_c = v.x - cx;
                        let cut = if v.y > y_neck { outer_x_cut.max(head_core_x) } else { outer_x_cut };
                        if extends_pos && dx_c >= sh_cut_pos {
                            pos_arm_pts.push((dx_c, v.y));
                            if dx_c >= cut {
                                let d = ((dx_c - est_sh_x).powi(2) + (v.y - y_chest).powi(2)).sqrt();
                                if d > best_pos_d {
                                    best_pos_d = d;
                                    best_pos_pt = (dx_c, v.y);
                                }
                            }
                        } else if extends_neg && -dx_c >= sh_cut_neg {
                            neg_arm_pts.push((-dx_c, v.y));
                            if -dx_c >= cut {
                                let d = ((-dx_c - est_sh_x).powi(2) + (v.y - y_chest).powi(2)).sqrt();
                                if d > best_neg_d {
                                    best_neg_d = d;
                                    best_neg_pt = (-dx_c, v.y);
                                }
                            }
                        }
                    }
                }
            }
            // Refine each side's tip Y to the vertical midpoint of vertices within the outer tip band
            // (so cylindrical T-pose arms return exact centerline Y instead of the bottom rim!).
            let refine_side = |pts: &[(f32, f32)], best_pt: (f32, f32)| -> ((f32, f32), Option<f32>) {
                if pts.is_empty() { return (best_pt, None); }
                let mut tip_y_min = f32::INFINITY;
                let mut tip_y_max = f32::NEG_INFINITY;
                let mut tip_x_max = 0.0f32;
                let mut sh_y_min = f32::INFINITY;
                let mut sh_y_max = f32::NEG_INFINITY;
                let mut sh_cnt = 0usize;
                let tip_r = (h * 0.075).max(0.025);
                let sh_x_hi = outer_x_cut + ((best_pt.0 - outer_x_cut).max(h * 0.05) * 0.35);
                for &(ax, ay) in pts {
                    // Only vertices within a local ball around best_pt (never spans vertically up a hanging arm!)
                    if (ax - best_pt.0).hypot(ay - best_pt.1) <= tip_r {
                        tip_y_min = tip_y_min.min(ay);
                        tip_y_max = tip_y_max.max(ay);
                        tip_x_max = tip_x_max.max(ax);
                    }
                    // Inner shoulder band (near torso junction)
                    if ax <= sh_x_hi && ay >= y_spine && ay <= y_neck {
                        sh_y_min = sh_y_min.min(ay);
                        sh_y_max = sh_y_max.max(ay);
                        sh_cnt += 1;
                    }
                }
                let out_pt = if tip_y_min.is_finite() && tip_y_max >= tip_y_min {
                    (tip_x_max.max(best_pt.0), 0.5 * (tip_y_min + tip_y_max))
                } else {
                    best_pt
                };
                let sh_y = if sh_cnt >= 3 && sh_y_min.is_finite() {
                    Some(0.5 * (sh_y_min + sh_y_max))
                } else {
                    None
                };
                (out_pt, sh_y)
            };

            if best_pos_d > h * 0.08 && best_neg_d > h * 0.08 {
                let (p_tip, p_sh_y) = refine_side(&pos_arm_pts, best_pos_pt);
                let (n_tip, n_sh_y) = refine_side(&neg_arm_pts, best_neg_pt);
                // Blend symmetric sides (biased slightly toward shorter side so an asymmetric sword doesn't stretch both arms!)
                let (rx_tip, ry_tip) = if best_pos_d <= best_neg_d {
                    (p_tip.0 * 0.7 + n_tip.0 * 0.3, p_tip.1 * 0.7 + n_tip.1 * 0.3)
                } else {
                    (n_tip.0 * 0.7 + p_tip.0 * 0.3, n_tip.1 * 0.7 + p_tip.1 * 0.3)
                };
                hand_reach = rx_tip.clamp(est_sh_x + h * 0.03, h * 0.52);
                measured_hand_y = ry_tip.clamp(min_y + h * 0.28, bb.max.y + h * 0.05);
                if let (Some(sy1), Some(sy2)) = (p_sh_y, n_sh_y) {
                    let avg_sh = 0.5 * (sy1 + sy2);
                    // Only shift shoulder height off anatomical y_chest when the arm is genuinely horizontal (T-pose:
                    // shoulder Y ≈ hand Y within 6% of height), so sloped A-pose / hanging single-mesh shoulders stay exact!
                    if (measured_hand_y - avg_sh).abs() < h * 0.06 && (avg_sh - y_chest).abs() < h * 0.14 {
                        measured_shoulder_y = avg_sh.clamp(y_spine + (y_neck - y_spine) * 0.25, y_neck - h * 0.015);
                    }
                }
            } else if sym_reach > h * 0.14 {
                hand_reach = sym_reach.clamp(h * 0.16, h * 0.48);
                let mut tip_y_sum = 0.0f32;
                let mut tip_y_cnt = 0.0f32;
                for name in &body_parts {
                    if let Some(p) = scene.parts.get(name) {
                        let pbb = p.mesh.bbox();
                        let pc = pbb.center();
                        if pc.y >= arm_y_lo && pc.y <= arm_y_hi
                            && ((pbb.max.x - cx).max(cx - pbb.min.x) >= hand_reach * 0.78)
                        {
                            tip_y_sum += pc.y;
                            tip_y_cnt += 1.0;
                        }
                    }
                }
                if tip_y_cnt > 0.0 {
                    measured_hand_y = (tip_y_sum / tip_y_cnt).clamp(y_hips - h * 0.14, y_chest + h * 0.06);
                }
            }
        }

        let sh_x = (h * sh_x_f).min(hand_reach * 0.65).max(h * 0.06);
        let y_shoulder = measured_shoulder_y;
        let hand_end_reach = if want_fingers {
            sh_x + (hand_reach - sh_x) * 0.82
        } else {
            sh_x + (hand_reach - sh_x) * 0.94
        };
        let arm_dx = hand_end_reach - sh_x;
        let dy_arm = measured_hand_y - y_shoulder;
        let elbow_x = sh_x + arm_dx * 0.44;
        let wrist_x = sh_x + arm_dx * 0.80;
        let hand_x = sh_x + arm_dx * 1.00;
        let elbow_y = y_shoulder + dy_arm * 0.44;
        let wrist_y = y_shoulder + dy_arm * 0.80;
        let hand_y = y_shoulder + dy_arm * 1.00;

        vec![
            Bone { name: "root".into(), parent: None, head: [cx, min_y, cz], tail: [cx, y_hips, cz], roll_deg: 0.0 },
            Bone { name: "hips".into(), parent: Some("root".into()), head: [cx, y_hips, cz], tail: [cx, y_spine, cz], roll_deg: 0.0 },
            Bone { name: "spine".into(), parent: Some("hips".into()), head: [cx, y_spine, cz], tail: [cx, y_chest, cz], roll_deg: 0.0 },
            Bone { name: "chest".into(), parent: Some("spine".into()), head: [cx, y_chest, cz], tail: [cx, y_neck, cz], roll_deg: 0.0 },
            Bone { name: "neck".into(), parent: Some("chest".into()), head: [cx, y_neck, cz], tail: [cx, y_neck + h * 0.04, cz], roll_deg: 0.0 },
            Bone { name: "head".into(), parent: Some("neck".into()), head: [cx, y_neck + h * 0.04, cz], tail: [cx, y_head_top, cz], roll_deg: 0.0 },
            // Left arm (+X = character left / viewer right in standard front +Z)
            Bone { name: "shoulder_L".into(), parent: Some("chest".into()), head: [cx, y_shoulder, cz], tail: [cx + sh_x, y_shoulder, cz], roll_deg: 0.0 },
            Bone { name: "upper_arm_L".into(), parent: Some("shoulder_L".into()), head: [cx + sh_x, y_shoulder, cz], tail: [cx + elbow_x, elbow_y, cz], roll_deg: 0.0 },
            Bone { name: "lower_arm_L".into(), parent: Some("upper_arm_L".into()), head: [cx + elbow_x, elbow_y, cz], tail: [cx + wrist_x, wrist_y, cz], roll_deg: 0.0 },
            Bone { name: "hand_L".into(), parent: Some("lower_arm_L".into()), head: [cx + wrist_x, wrist_y, cz], tail: [cx + hand_x, hand_y, cz], roll_deg: 0.0 },
            // Right arm (-X)
            Bone { name: "shoulder_R".into(), parent: Some("chest".into()), head: [cx, y_shoulder, cz], tail: [cx - sh_x, y_shoulder, cz], roll_deg: 0.0 },
            Bone { name: "upper_arm_R".into(), parent: Some("shoulder_R".into()), head: [cx - sh_x, y_shoulder, cz], tail: [cx - elbow_x, elbow_y, cz], roll_deg: 0.0 },
            Bone { name: "lower_arm_R".into(), parent: Some("upper_arm_R".into()), head: [cx - elbow_x, elbow_y, cz], tail: [cx - wrist_x, wrist_y, cz], roll_deg: 0.0 },
            Bone { name: "hand_R".into(), parent: Some("lower_arm_R".into()), head: [cx - wrist_x, wrist_y, cz], tail: [cx - hand_x, hand_y, cz], roll_deg: 0.0 },
            // Left leg (+X)
            Bone { name: "upper_leg_L".into(), parent: Some("hips".into()), head: [cx + hip_x, y_hips, cz], tail: [cx + hip_x, y_knee, cz], roll_deg: 0.0 },
            Bone { name: "lower_leg_L".into(), parent: Some("upper_leg_L".into()), head: [cx + hip_x, y_knee, cz], tail: [cx + hip_x, y_ankle, cz], roll_deg: 0.0 },
            Bone { name: "foot_L".into(), parent: Some("lower_leg_L".into()), head: [cx + hip_x, y_ankle, cz], tail: [cx + hip_x, min_y + h * 0.015, cz + h * 0.10], roll_deg: 0.0 },
            // Right leg (-X)
            Bone { name: "upper_leg_R".into(), parent: Some("hips".into()), head: [cx - hip_x, y_hips, cz], tail: [cx - hip_x, y_knee, cz], roll_deg: 0.0 },
            Bone { name: "lower_leg_R".into(), parent: Some("upper_leg_R".into()), head: [cx - hip_x, y_knee, cz], tail: [cx - hip_x, y_ankle, cz], roll_deg: 0.0 },
            Bone { name: "foot_R".into(), parent: Some("lower_leg_R".into()), head: [cx - hip_x, y_ankle, cz], tail: [cx - hip_x, min_y + h * 0.015, cz + h * 0.10], roll_deg: 0.0 },
        ]
    };

    let mut rig = RigData {
        bones,
        part_bindings: BTreeMap::new(),
        floating_parts: disconnected_parts,
        sockets: Vec::new(),
    };
    let fm = fit_mode.trim().to_ascii_lowercase();
    if auto_fit && (fm == "topology" || fm == "topo" || fm == "auto") && key != "quadruped" {
        refine_humanoid_rig_by_topology(scene, &body_parts, &mut rig, min_y, h, cx, cz, fm == "topology" || fm == "topo");
    }

    // Optional full 5-finger articulated hands (added AFTER topology refinement so all 20 finger bones anchor cleanly to refined hand_L/hand_R!)
    if want_fingers && key != "quadruped" {
        let mut add_hand_fingers = |hand_name: &str, suffix: &str| {
            let Some(hb) = rig.bones.iter().find(|b| b.name == hand_name).cloned() else { return; };
            let wh = Vec3::from_arr(hb.head);
            let wt = Vec3::from_arr(hb.tail);
            let dir = (wt - wh).norm_or(if suffix == "_L" { Vec3::X } else { -Vec3::X });
            let hand_len = (wt - wh).len().max(h * 0.045);
            let fwd = Vec3::Z;
            let up = dir.cross(fwd).norm_or(Vec3::Y);
            let side_sign = if suffix == "_L" { 1.0f32 } else { -1.0f32 };
            let mut finger_parts: Vec<(String, Aabb)> = Vec::new();
            for pname in &body_parts {
                let toks = extract_word_tokens(pname);
                let is_fp = toks.iter().any(|t| matches!(t.as_str(), "thumb" | "index" | "middle" | "ring" | "pinky" | "finger" | "fingers" | "f"));
                if is_fp {
                    if let Some(p) = scene.parts.get(pname) {
                        let pbb = p.mesh.bbox();
                        let pc = pbb.center();
                        if (pc.x - cx) * side_sign > 0.0 && pc.dist(wt) < h * 0.18 {
                            finger_parts.push((pname.to_ascii_lowercase(), pbb));
                        }
                    }
                }
            }
            let zero_based = finger_parts.iter().any(|(pn, _)| pn.contains("finger0") || pn.contains("f0"));
            let finger_specs: [(&str, f32, f32, f32, &[&str]); 5] = if zero_based {
                [
                    ("thumb",  0.48,  0.46, 0.78, &["thumb"]),
                    ("index",  0.96,  0.32, 0.96, &["index", "finger0", "f0"]),
                    ("middle", 1.00,  0.10, 1.05, &["middle", "finger1", "f1"]),
                    ("ring",   0.96, -0.12, 0.96, &["ring", "finger2", "f2"]),
                    ("pinky",  0.90, -0.32, 0.78, &["pinky", "finger3", "f3"]),
                ]
            } else {
                [
                    ("thumb",  0.48,  0.46, 0.78, &["thumb"]),
                    ("index",  0.96,  0.32, 0.96, &["index", "finger1", "f1"]),
                    ("middle", 1.00,  0.10, 1.05, &["middle", "finger2", "f2"]),
                    ("ring",   0.96, -0.12, 0.96, &["ring", "finger3", "f3"]),
                    ("pinky",  0.90, -0.32, 0.78, &["pinky", "finger4", "f4"]),
                ]
            };
            for (fname, along, z_off, flen_scale, hints) in finger_specs {
                let matched_bb = finger_parts.iter()
                    .find(|(pn, _)| hints.iter().any(|h_tok| pn.contains(h_tok)))
                    .map(|(_, bb)| *bb);
                let (base, mid, tip) = if let Some(fbb) = matched_bb {
                    let fc = fbb.center();
                    let span_vec = fbb.size();
                    let flen = span_vec.x.max(span_vec.y).max(span_vec.z).max(hand_len * 0.45);
                    let fdir = (fc - wh).norm_or(dir);
                    let b = fc - fdir * (flen * 0.45);
                    let t = fc + fdir * (flen * 0.48);
                    (b, (b + t) * 0.5, t)
                } else {
                    let fdir = if fname == "thumb" { (dir * 0.60 + fwd * 0.78 - up * 0.1).norm() } else { dir };
                    let base = wh + dir * (hand_len * along) + fwd * (hand_len * z_off);
                    let mid = base + fdir * (hand_len * flen_scale * 0.54);
                    let tip = mid + fdir * (hand_len * flen_scale * 0.48);
                    (base, mid, tip)
                };
                let n1 = format!("{fname}_1{suffix}");
                let n2 = format!("{fname}_2{suffix}");
                rig.bones.push(Bone { name: n1.clone(), parent: Some(hand_name.into()), head: base.to_arr(), tail: mid.to_arr(), roll_deg: 0.0 });
                rig.bones.push(Bone { name: n2, parent: Some(n1), head: mid.to_arr(), tail: tip.to_arr(), roll_deg: 0.0 });
            }
        };
        add_hand_fingers("hand_L", "_L");
        add_hand_fingers("hand_R", "_R");
    }
    rig
}

/// Geodesic BFS mesh-branch topology limb refiner (`fit_mode="topology"`).
/// Places arm & leg joints directly inside the actual mesh branches for ANY pose
/// (arms hanging down at sides, A-pose, T-pose, raised arms, child, heavy build)!
#[allow(clippy::too_many_arguments)]
fn refine_humanoid_rig_by_topology(
    scene: &SceneData,
    body_parts: &std::collections::HashSet<String>,
    rig: &mut RigData,
    min_y: f32,
    h: f32,
    cx: f32,
    cz: f32,
    force_topology: bool,
) {
    // 1) Collect all body vertices & weld into a clean connectivity graph (weld_eps keeps armpit gaps separate!)
    let mut all_pos: Vec<Vec3> = Vec::new();
    let mut all_tris: Vec<[usize; 3]> = Vec::new();
    for pname in body_parts {
        let Some(p) = scene.parts.get(pname) else { continue };
        let base = all_pos.len();
        all_pos.extend_from_slice(&p.mesh.positions);
        for &[a, b, c] in &p.mesh.indices {
            all_tris.push([base + a as usize, base + b as usize, base + c as usize]);
        }
    }
    if all_pos.len() < 40 || all_tris.is_empty() {
        return;
    }

    // Weld nearby vertices using a tight cell (0.008 * h) so continuous limbs connect while armpit/leg gaps stay split
    let cell = (h * 0.008).clamp(1e-4, 0.02);
    let inv = 1.0f64 / cell as f64;
    let mut gmap: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(all_pos.len());
    let mut v2g = vec![0usize; all_pos.len()];
    let mut gpos: Vec<Vec3> = Vec::new();
    let mut gcnt: Vec<u32> = Vec::new();
    for (i, &p) in all_pos.iter().enumerate() {
        let k = ((p.x as f64 * inv).round() as i64, (p.y as f64 * inv).round() as i64, (p.z as f64 * inv).round() as i64);
        let g = *gmap.entry(k).or_insert_with(|| {
            let id = gpos.len();
            gpos.push(Vec3::ZERO);
            gcnt.push(0);
            id
        });
        v2g[i] = g;
        gpos[g] += p;
        gcnt[g] += 1;
    }
    let ng = gpos.len();
    for g in 0..ng {
        gpos[g] = gpos[g] * (1.0 / gcnt[g].max(1) as f32);
    }
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ng];
    for &[a, b, c] in &all_tris {
        let (ga, gb, gc) = (v2g[a], v2g[b], v2g[c]);
        for (u, v) in [(ga, gb), (gb, gc), (gc, ga)] {
            if u != v && !adj[u].iter().any(|&(nb, _)| nb == v) {
                let d = gpos[u].dist(gpos[v]);
                adj[u].push((v, d));
                adj[v].push((u, d));
            }
        }
    }

    // 2) Seed Dijkstra from the chest/upper-torso core near (cx, min_y + 0.72*h, cz)
    let torso_seed_target = Vec3::new(cx, min_y + h * 0.72, cz);
    let mut seed_nodes: Vec<usize> = Vec::new();
    let mut best_seed = 0usize;
    let mut best_sd = f32::INFINITY;
    let seed_rad = h * 0.08;
    for g in 0..ng {
        let d = gpos[g].dist(torso_seed_target);
        if d < best_sd { best_sd = d; best_seed = g; }
        if d < seed_rad && (gpos[g].x - cx).abs() < h * 0.06 {
            seed_nodes.push(g);
        }
    }
    if seed_nodes.is_empty() {
        seed_nodes.push(best_seed);
    }

    // Multi-source Dijkstra geodesic distance + parent pointers
    use std::cmp::Ordering;
    #[derive(Copy, Clone)]
    struct State { dist: f32, node: usize }
    impl PartialEq for State { fn eq(&self, o: &Self) -> bool { self.dist == o.dist && self.node == o.node } }
    impl Eq for State {}
    impl Ord for State {
        fn cmp(&self, o: &Self) -> Ordering {
            o.dist.total_cmp(&self.dist).then_with(|| self.node.cmp(&o.node))
        }
    }
    impl PartialOrd for State { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }

    let mut gdist = vec![f32::INFINITY; ng];
    let mut parent = vec![usize::MAX; ng];
    let mut heap = std::collections::BinaryHeap::new();
    for &s in &seed_nodes {
        gdist[s] = 0.0;
        heap.push(State { dist: 0.0, node: s });
    }
    while let Some(State { dist, node }) = heap.pop() {
        if dist > gdist[node] + 1e-6 { continue; }
        for &(nb, w) in &adj[node] {
            let nd = dist + w;
            if nd < gdist[nb] {
                gdist[nb] = nd;
                parent[nb] = node;
                heap.push(State { dist: nd, node: nb });
            }
        }
    }

    // Check if geodesic connected component covers >= 65% of mesh (otherwise e.g. detached multi-part mannequin -> keep standard heuristic unless forced!)
    let reached = gdist.iter().filter(|d| d.is_finite()).count();
    if reached * 100 < ng * 65 && !force_topology {
        return;
    }

    // Helper: trace geodesic path from extremity tip back toward shoulder/hip root, returning cross-section smoothed 3D points!
    let trace_limb = |tip_node: usize, stop_predicate: &dyn Fn(Vec3) -> bool| -> Vec<Vec3> {
        let mut raw_chain: Vec<Vec3> = Vec::new();
        let mut cur = tip_node;
        let mut guard = 0usize;
        while cur != usize::MAX && guard < 4096 {
            let p = gpos[cur];
            raw_chain.push(p);
            if stop_predicate(p) && raw_chain.len() >= 3 {
                break;
            }
            cur = parent[cur];
            guard += 1;
        }
        raw_chain.reverse(); // root -> tip
        if raw_chain.len() < 3 {
            return raw_chain;
        }
        // Recenter each chain node to the local cross-section centroid within a small ball (moves surface geodesic into interior bone axis!)
        let limb_r = (h * 0.055).max(0.015);
        let limb_r2 = limb_r * limb_r;
        raw_chain.iter().map(|&cp| {
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            for &gp in &gpos {
                if gp.dist_sq(cp) <= limb_r2 {
                    sum += gp;
                    cnt += 1;
                }
            }
            if cnt >= 4 { sum * (1.0 / cnt as f32) } else { cp }
        }).collect()
    };

    // Detect if arms are hanging close to torso (where bounding-box arm heuristic struggles!) or force_topology=true
    let sh_y_est = rig.bones.iter().find(|b| b.name == "upper_arm_L").map(|b| b.head[1]).unwrap_or(min_y + h * 0.78);
    let sh_x_est = rig.bones.iter().find(|b| b.name == "upper_arm_L").map(|b| (b.head[0] - cx).abs()).unwrap_or(h * 0.11);

    // Find geodesic arm tip on each side (+X = L, -X = R):
    // Arm tips live in y in [min_y + 0.30*h .. min_y + 0.98*h], |x - cx| > sh_x_est * 0.95, and maximize geodesic distance from chest!
    for &(side_sign, suf) in &[(1.0f32, "_L"), (-1.0f32, "_R")] {
        let mut best_arm_tip: Option<(usize, f32)> = None;
        for g in 0..ng {
            if !gdist[g].is_finite() { continue; }
            let p = gpos[g];
            let sx = (p.x - cx) * side_sign;
            // Exclude head (above chest & close to centerline) and feet (below 0.30 * h)
            if p.y < min_y + h * 0.28 || p.y > min_y + h * 0.96 { continue; }
            if sx < sh_x_est * 0.92 { continue; }
            // Score prefers long geodesic branch from chest (distinguishes hanging hands right beside hips from hips themselves!)
            // Hips are close geodesically (~0.25*h from chest), whereas hanging fingertips travel UP to shoulder then DOWN the whole arm (~0.50..0.75*h)!
            let min_arm_geodesic = h * 0.32;
            if gdist[g] >= min_arm_geodesic {
                if best_arm_tip.map(|(_, bd)| gdist[g] > bd).unwrap_or(true) {
                    best_arm_tip = Some((g, gdist[g]));
                }
            }
        }
        if let Some((tip_g, tip_gd)) = best_arm_tip {
            // Only apply in "auto" mode when arm tip is clearly displaced from default heuristic (e.g. arms-down pose!)
            let cur_hand = rig.bones.iter().find(|b| b.name == format!("hand{suf}")).map(|b| Vec3::from_arr(b.tail)).unwrap_or(Vec3::ZERO);
            let cur_err = cur_hand.dist(gpos[tip_g]);
            if force_topology || (tip_gd > h * 0.40 && cur_err > h * 0.09) {
                let chain = trace_limb(tip_g, &|p: Vec3| (p.x - cx) * side_sign <= sh_x_est * 1.05 && (p.y - sh_y_est).abs() < h * 0.14);
                if chain.len() >= 4 {
                    // Sample strictly by cumulative 3D Euclidean arc length (immune to dense hands/locally subdivided joints!)
                    let mut cum = Vec::with_capacity(chain.len());
                    cum.push(0.0f32);
                    for i in 1..chain.len() {
                        cum.push(cum[i - 1] + chain[i - 1].dist(chain[i]));
                    }
                    let total_len = *cum.last().unwrap_or(&0.0);
                    let sample_at = |frac: f32| -> Vec3 {
                        if total_len < 1e-6 { return chain[0]; }
                        let target = frac.clamp(0.0, 1.0) * total_len;
                        let mut i0 = 0usize;
                        while i0 + 1 < cum.len() && cum[i0 + 1] < target { i0 += 1; }
                        let i1 = (i0 + 1).min(chain.len() - 1);
                        let seg = (cum[i1] - cum[i0]).max(1e-6);
                        chain[i0].lerp(chain[i1], ((target - cum[i0]) / seg).clamp(0.0, 1.0))
                    };
                    let p_sh = sample_at(0.06);
                    let p_el = sample_at(0.46);
                    let p_wr = sample_at(0.84);
                    let p_hd = sample_at(0.98);
                    let sh_name = format!("shoulder{suf}");
                    let ua_name = format!("upper_arm{suf}");
                    let la_name = format!("lower_arm{suf}");
                    let hd_name = format!("hand{suf}");
                    if let Some(b) = rig.bones.iter_mut().find(|b| b.name == sh_name) {
                        b.head = [cx, p_sh.y, p_sh.z];
                        b.tail = p_sh.to_arr();
                    }
                    if let Some(b) = rig.bones.iter_mut().find(|b| b.name == ua_name) {
                        b.head = p_sh.to_arr();
                        b.tail = p_el.to_arr();
                    }
                    if let Some(b) = rig.bones.iter_mut().find(|b| b.name == la_name) {
                        b.head = p_el.to_arr();
                        b.tail = p_wr.to_arr();
                    }
                    if let Some(b) = rig.bones.iter_mut().find(|b| b.name == hd_name) {
                        b.head = p_wr.to_arr();
                        b.tail = p_hd.to_arr();
                    }
                }
            }
        }
    }

    // Also refine leg centerlines in explicit topology mode (handles wide stances, bent knees, children, etc.!)
    if force_topology {
        let y_hips = rig.bones.iter().find(|b| b.name == "hips").map(|b| b.head[1]).unwrap_or(min_y + h * 0.50);
        for &(side_sign, suf) in &[(1.0f32, "_L"), (-1.0f32, "_R")] {
            let mut best_foot: Option<(usize, f32)> = None;
            for g in 0..ng {
                if !gdist[g].is_finite() { continue; }
                let p = gpos[g];
                if p.y > min_y + h * 0.16 { continue; }
                if (p.x - cx) * side_sign < 0.0 { continue; }
                if best_foot.map(|(_, bd)| gdist[g] > bd).unwrap_or(true) {
                    best_foot = Some((g, gdist[g]));
                }
            }
            if let Some((foot_g, _)) = best_foot {
                let chain = trace_limb(foot_g, &|p: Vec3| p.y >= y_hips);
                if chain.len() >= 4 {
                    // Sample strictly by cumulative 3D Euclidean arc length (immune to dense boots/knees!)
                    let mut cum = Vec::with_capacity(chain.len());
                    cum.push(0.0f32);
                    for i in 1..chain.len() {
                        cum.push(cum[i - 1] + chain[i - 1].dist(chain[i]));
                    }
                    let total_len = *cum.last().unwrap_or(&0.0);
                    let sample_at = |frac: f32| -> Vec3 {
                        if total_len < 1e-6 { return chain[0]; }
                        let target = frac.clamp(0.0, 1.0) * total_len;
                        let mut i0 = 0usize;
                        while i0 + 1 < cum.len() && cum[i0 + 1] < target { i0 += 1; }
                        let i1 = (i0 + 1).min(chain.len() - 1);
                        let seg = (cum[i1] - cum[i0]).max(1e-6);
                        chain[i0].lerp(chain[i1], ((target - cum[i0]) / seg).clamp(0.0, 1.0))
                    };
                    let p_hip = sample_at(0.04);
                    let p_knee = sample_at(0.48);
                    let p_ank = sample_at(0.88);
                    let p_toe = sample_at(0.99);
                    let ul = format!("upper_leg{suf}");
                    let ll = format!("lower_leg{suf}");
                    let ft = format!("foot{suf}");
                    if let Some(b) = rig.bones.iter_mut().find(|b| b.name == ul) {
                        b.head = p_hip.to_arr();
                        b.tail = p_knee.to_arr();
                    }
                    if let Some(b) = rig.bones.iter_mut().find(|b| b.name == ll) {
                        b.head = p_knee.to_arr();
                        b.tail = p_ank.to_arr();
                    }
                    if let Some(b) = rig.bones.iter_mut().find(|b| b.name == ft) {
                        b.head = p_ank.to_arr();
                        b.tail = [p_toe.x, min_y + h * 0.015, p_toe.z.max(p_ank.z + h * 0.06)];
                    }
                }
            }
        }
    }
}

/// Permanently bake the active skeletal pose into rest geometry, bones, and sockets (`rig_apply_pose_as_rest`)!
/// Lets an artist pose arms/shoulders/limbs cleanly via `pose_set` / `anim_ik` and freeze it as the new rest pose
/// with ZERO elbow kinks or armpit tears, keeping all skin weights and sockets 100% synchronized!
pub fn apply_pose_as_rest(scene: &mut SceneData) -> Result<Value, String> {
    let rig_snap = scene.rig.clone().ok_or("no rig in scene; call rig_template first")?;
    if scene.active_pose.is_empty() {
        return Ok(json!({
            "ok": true, "cmd": "rig_apply_pose_as_rest",
            "parts_baked": 0, "bones_updated": 0, "sockets_updated": 0,
            "warnings": ["active_pose is empty; nothing changed"]
        }));
    }
    let xforms = compute_bone_transforms(&rig_snap, &scene.active_pose);
    let idx_map: HashMap<&str, usize> = rig_snap.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();

    // 1) Bake deformed vertex positions & rotate morph target deltas for every rigged/bound part
    //    Match evaluate_posed_scene precedence: check per-vertex skin_joints BEFORE rigid part_bindings!
    let mut parts_baked = 0usize;
    let mut verts_baked = 0usize;
    for (pname, part) in &mut scene.parts {
        let nv = part.mesh.positions.len();
        if part.mesh.skin_joints.len() == nv
            && part.mesh.skin_weights.len() == nv
            && !part.mesh.skin_joints.is_empty()
        {
            let orig = part.mesh.positions.clone();
            for vi in 0..nv {
                let js = part.mesh.skin_joints[vi];
                let ws = part.mesh.skin_weights[vi];
                let mut acc = Vec3::ZERO;
                let mut wsum = 0.0f32;
                for slot in 0..4 {
                    let w = ws[slot];
                    let bi = js[slot] as usize;
                    if w > 1e-6 && bi < xforms.len() {
                        acc += xforms[bi].transform_point(orig[vi]) * w;
                        wsum += w;
                    }
                }
                if wsum > 1e-6 {
                    part.mesh.positions[vi] = acc * (1.0 / wsum);
                }
            }
            // Transform morph target deltas using full 4-bone weighted linear blend (zero seams at multi-bone joints!)
            for deltas in part.mesh.morph_targets.values_mut() {
                if deltas.len() == nv {
                    for vi in 0..nv {
                        let js = part.mesh.skin_joints[vi];
                        let ws = part.mesh.skin_weights[vi];
                        let d0 = Vec3::from_arr(deltas[vi]);
                        let mut acc = Vec3::ZERO;
                        let mut wsum = 0.0f32;
                        for slot in 0..4 {
                            let w = ws[slot];
                            let bi = js[slot] as usize;
                            if w > 1e-6 && bi < xforms.len() {
                                let dv = d0.mul_comp(xforms[bi].world_scale);
                                acc += xforms[bi].delta_rot.rot_vec(dv) * w;
                                wsum += w;
                            }
                        }
                        if wsum > 1e-6 {
                            deltas[vi] = (acc * (1.0 / wsum)).to_arr();
                        }
                    }
                }
            }
            part.mesh.compute_normals();
            part.lattice = None;
            part.handles.clear();
            parts_baked += 1;
            verts_baked += nv;
        } else if let Some(bname) = rig_snap.part_bindings.get(pname) {
            if let Some(&bi) = idx_map.get(bname.as_str()) {
                let xf = xforms[bi];
                for v in &mut part.mesh.positions {
                    *v = xf.transform_point(*v);
                }
                for deltas in part.mesh.morph_targets.values_mut() {
                    for d in deltas.iter_mut() {
                        let dv = Vec3::from_arr(*d).mul_comp(xf.world_scale);
                        *d = xf.delta_rot.rot_vec(dv).to_arr();
                    }
                }
                for hh in &mut part.handles {
                    hh.pos = xf.transform_point(hh.pos);
                    hh.normal = xf.delta_rot.rot_vec(hh.normal).norm_or(hh.normal);
                }
                part.mesh.compute_normals();
                part.lattice = None;
                parts_baked += 1;
                verts_baked += nv;
            }
        }
    }

    // 2) Update every bone's rest head/tail and every socket's offset/rot_deg to match the baked pose
    let mut bones_updated = 0usize;
    let mut sockets_updated = 0usize;
    if let Some(ref mut rig) = scene.rig {
        for (bi, b) in rig.bones.iter_mut().enumerate() {
            if bi < xforms.len() {
                b.head = xforms[bi].world_head.to_arr();
                b.tail = xforms[bi].world_tail.to_arr();
                bones_updated += 1;
            }
        }
        for sock in &mut rig.sockets {
            if let Some(&bi) = idx_map.get(sock.bone.as_str()) {
                let xf = xforms[bi];
                let scaled_off = Vec3::from_arr(sock.offset).mul_comp(xf.world_scale);
                sock.offset = xf.delta_rot.rot_vec(scaled_off).to_arr();
                let new_q = xf.delta_rot.mul(Quat::from_euler_xyz_deg(sock.rot_deg)).norm();
                sock.rot_deg = new_q.to_euler_xyz_deg();
                sockets_updated += 1;
            }
        }
    }
    scene.active_pose.clear();
    Ok(json!({
        "ok": true,
        "cmd": "rig_apply_pose_as_rest",
        "parts_baked": parts_baked,
        "verts_baked": verts_baked,
        "bones_updated": bones_updated,
        "sockets_updated": sockets_updated,
    }))
}

/// Check whether character geometry appears oriented sideways along +/-X instead of the standard +Z front!
pub fn detect_orientation_warning(scene: &SceneData, rig: &RigData) -> Option<String> {
    let (body_parts, _) = detect_primary_body_parts(scene);
    if body_parts.is_empty() { return None; }
    let mut bb = Aabb::empty();
    for n in &body_parts {
        if let Some(p) = scene.parts.get(n) { bb = bb.union(&p.mesh.bbox()); }
    }
    if !bb.is_valid() { return None; }
    let sz = bb.size();
    let is_quad = rig.bones.iter().any(|b| b.name == "front_upper_L");
    if is_quad {
        if sz.x > sz.z * 1.25 {
            return Some(format!(
                "quadruped appears oriented sideways along +/-X (size_x={:.2}m > size_z={:.2}m); Karv expects +Z front — rotate 90 deg around Y before rigging",
                sz.x, sz.z
            ));
        }
        return None;
    }
    // Biped: measure upper-body arm-band span along X vs Z across slices; facing +/-X spreads arms along Z instead of X!
    let y_lo = bb.min.y + sz.y * 0.38;
    let y_hi = bb.min.y + sz.y * 0.85;
    let mut ax_min = f32::INFINITY; let mut ax_max = f32::NEG_INFINITY;
    let mut az_min = f32::INFINITY; let mut az_max = f32::NEG_INFINITY;
    let mut best_slice_ratio = 0.0f32;
    let mut best_sx = 0.0f32;
    let mut best_sz = 0.0f32;
    let n_sl = 6usize;
    let mut sl_xmin = vec![f32::INFINITY; n_sl];
    let mut sl_xmax = vec![f32::NEG_INFINITY; n_sl];
    let mut sl_zmin = vec![f32::INFINITY; n_sl];
    let mut sl_zmax = vec![f32::NEG_INFINITY; n_sl];
    for n in &body_parts {
        if let Some(p) = scene.parts.get(n) {
            for v in &p.mesh.positions {
                if v.y >= y_lo && v.y <= y_hi {
                    ax_min = ax_min.min(v.x); ax_max = ax_max.max(v.x);
                    az_min = az_min.min(v.z); az_max = az_max.max(v.z);
                    let si = (((v.y - y_lo) / (y_hi - y_lo).max(1e-4)) * n_sl as f32).clamp(0.0, (n_sl - 1) as f32) as usize;
                    sl_xmin[si] = sl_xmin[si].min(v.x); sl_xmax[si] = sl_xmax[si].max(v.x);
                    sl_zmin[si] = sl_zmin[si].min(v.z); sl_zmax[si] = sl_zmax[si].max(v.z);
                }
            }
        }
    }
    let span_x = (ax_max - ax_min).max(1e-4);
    let span_z = (az_max - az_min).max(1e-4);
    for si in 0..n_sl {
        if sl_xmax[si] > sl_xmin[si] && sl_zmax[si] > sl_zmin[si] {
            let sx = (sl_xmax[si] - sl_xmin[si]).max(1e-4);
            let sz_s = (sl_zmax[si] - sl_zmin[si]).max(1e-4);
            if sz_s / sx > best_slice_ratio {
                best_slice_ratio = sz_s / sx;
                best_sx = sx;
                best_sz = sz_s;
            }
        }
    }
    if span_z > span_x * 1.18 || (best_slice_ratio > 1.45 && best_sz > sz.y * 0.30) {
        return Some(format!(
            "character appears oriented facing +/-X instead of standard +Z front (arm-band span_z={:.2}m > span_x={:.2}m); rotate 90 deg around Y before rigging",
            span_z.max(best_sz), span_x.min(best_sx.max(span_x))
        ));
    }
    // Check for backward (-Z) facing using facial features (nose/eyes/mouth), backpack, or foot toes!
    let bc = bb.center();
    let mut front_z_sum = 0.0f32;
    let mut front_z_cnt = 0usize;
    let mut back_z_sum = 0.0f32;
    let mut back_z_cnt = 0usize;
    let mut l_arm_x = Vec::new();
    let mut r_arm_x = Vec::new();
    for n in &body_parts {
        let Some(p) = scene.parts.get(n) else { continue; };
        let pc = p.mesh.bbox().center();
        let toks = extract_word_tokens(n);
        if toks.iter().any(|t| matches!(t.as_str(), "nose" | "eye" | "eyes" | "mouth" | "face" | "snout" | "beak" | "visor" | "goggle" | "goggles")) {
            front_z_sum += pc.z - bc.z;
            front_z_cnt += 1;
        }
        if toks.iter().any(|t| matches!(t.as_str(), "backpack" | "pack" | "cape" | "tail")) {
            back_z_sum += pc.z - bc.z;
            back_z_cnt += 1;
        }
        if toks.iter().any(|t| matches!(t.as_str(), "arm" | "hand" | "leg" | "foot" | "shoulder" | "elbow" | "forearm" | "wrist")) {
            let nl = n.to_ascii_lowercase();
            if nl.ends_with("_l") || nl.ends_with("_left") || toks.iter().any(|t| t == "left") {
                l_arm_x.push(pc.x - bc.x);
            } else if nl.ends_with("_r") || nl.ends_with("_right") || toks.iter().any(|t| t == "right") {
                r_arm_x.push(pc.x - bc.x);
            }
        }
    }
    let face_backwards = front_z_cnt > 0 && (front_z_sum / front_z_cnt as f32) < -sz.z * 0.06;
    let pack_forwards = back_z_cnt > 0 && (back_z_sum / back_z_cnt as f32) > sz.z * 0.08;
    // Also detect flipped L/R limbs when there is no +Z facial confirmation (e.g. rotated 180 deg generic character)
    let limbs_flipped = front_z_cnt == 0 && !l_arm_x.is_empty() && !r_arm_x.is_empty()
        && (l_arm_x.iter().sum::<f32>() / l_arm_x.len() as f32) < -sz.x * 0.08
        && (r_arm_x.iter().sum::<f32>() / r_arm_x.len() as f32) > sz.x * 0.08;
    if face_backwards || pack_forwards || limbs_flipped {
        return Some(
            "character appears oriented facing -Z (backward) instead of standard +Z front (+X = character left); rotate 180 deg around Y before rigging".into()
        );
    }
    None
}

/// Apply a rigid/scale/rotation transform to every bone in `rig` around `pivot` (matching `group_transform`!).
pub fn transform_rig(rig: &mut RigData, pivot: Vec3, translate: Vec3, rotate_deg: Vec3, scale: Vec3) {
    let old_heads: HashMap<String, Vec3> = rig.bones.iter().map(|b| (b.name.clone(), Vec3::from_arr(b.head))).collect();
    for b in &mut rig.bones {
        let h = (Vec3::from_arr(b.head) - pivot).mul_comp(scale).rotate_euler_deg(rotate_deg) + pivot + translate;
        let t = (Vec3::from_arr(b.tail) - pivot).mul_comp(scale).rotate_euler_deg(rotate_deg) + pivot + translate;
        b.head = h.to_arr();
        b.tail = t.to_arr();
    }
    let new_heads: HashMap<String, Vec3> = rig.bones.iter().map(|b| (b.name.clone(), Vec3::from_arr(b.head))).collect();
    let dq = Quat::from_euler_xyz_deg(rotate_deg.to_arr());
    for s in &mut rig.sockets {
        if let (Some(&oh), Some(&nh)) = (old_heads.get(&s.bone), new_heads.get(&s.bone)) {
            let old_w = oh + Vec3::from_arr(s.offset);
            let new_w = (old_w - pivot).mul_comp(scale).rotate_euler_deg(rotate_deg) + pivot + translate;
            s.offset = (new_w - nh).to_arr();
        }
        let sq = Quat::from_euler_xyz_deg(s.rot_deg);
        s.rot_deg = dq.mul(sq).norm().to_euler_xyz_deg();
    }
}

/// Preserve skeletal skin weights across topology-changing edits (`decimate`, `boolean`, `bevel`, `inset_extrude`, `symmetrize`, `shell`, etc.).
/// If the part is rigidly bound to a bone, stamps `[bi,0,0,0]` / `[1,0,0,0]` directly; otherwise transfers smooth weights from the nearest original vertex!
pub fn preserve_mesh_skin_weights(
    old_positions: &[Vec3],
    old_joints: &[[u16; 4]],
    old_weights: &[[f32; 4]],
    new_mesh: &mut Mesh,
    rigid_bone_idx: Option<usize>,
) {
    let nv = new_mesh.positions.len();
    if nv == 0 { return; }
    if let Some(bi) = rigid_bone_idx {
        new_mesh.skin_joints = vec![[bi as u16, 0, 0, 0]; nv];
        new_mesh.skin_weights = vec![[1.0, 0.0, 0.0, 0.0]; nv];
        return;
    }
    if old_positions.is_empty() || old_joints.len() != old_positions.len() || old_weights.len() != old_positions.len() {
        return;
    }
    // Build spatial hash grid over `old_positions` for fast nearest-neighbor weight transfer
    let mut bb = Aabb::empty();
    for &p in old_positions { bb.expand(p); }
    let cell = (bb.size().len() / (old_positions.len() as f32).cbrt().max(2.0)).max(1e-3);
    let inv = 1.0 / cell;
    let key = |p: Vec3| -> (i32, i32, i32) {
        ((p.x * inv).floor() as i32, (p.y * inv).floor() as i32, (p.z * inv).floor() as i32)
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (i, &p) in old_positions.iter().enumerate() {
        grid.entry(key(p)).or_default().push(i);
    }
    new_mesh.skin_joints.clear();
    new_mesh.skin_weights.clear();
    new_mesh.skin_joints.reserve(nv);
    new_mesh.skin_weights.reserve(nv);
    for &p in &new_mesh.positions {
        let (gx, gy, gz) = key(p);
        let mut best_i = 0usize;
        let mut best_d2 = f32::INFINITY;
        for rad in 0..=2i32 {
            for dz in -rad..=rad {
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        if rad > 0 && dx.abs() < rad && dy.abs() < rad && dz.abs() < rad { continue; }
                        if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &oi in bucket {
                                let d2 = p.dist_sq(old_positions[oi]);
                                if d2 < best_d2 { best_d2 = d2; best_i = oi; }
                            }
                        }
                    }
                }
            }
            if best_d2.is_finite() { break; }
        }
        if !best_d2.is_finite() {
            for (oi, &op) in old_positions.iter().enumerate() {
                let d2 = p.dist_sq(op);
                if d2 < best_d2 { best_d2 = d2; best_i = oi; }
            }
        }
        new_mesh.skin_joints.push(old_joints[best_i]);
        new_mesh.skin_weights.push(old_weights[best_i]);
    }
}

/// Topological order (parents before children) for Forward Kinematics.
/// Uses iterative 3-state parent-chain walk (supports arbitrarily deep hierarchies >64 bones AND breaks cycles safely!).
pub fn bone_topo_order(rig: &RigData) -> Vec<usize> {
    let n = rig.bones.len();
    let idx_map: HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = on active stack, 2 = emitted
    let mut order = Vec::with_capacity(n);
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if state[start] == 2 { continue; }
        let mut cur = start;
        stack.clear();
        while state[cur] == 0 {
            state[cur] = 1;
            stack.push(cur);
            if let Some(ref pn) = rig.bones[cur].parent {
                if let Some(&pi) = idx_map.get(pn.as_str()) {
                    if state[pi] == 0 {
                        cur = pi;
                        continue;
                    }
                }
            }
            break;
        }
        // Pop in reverse so root-most ancestor is emitted first, then each descendant in exact parent->child order!
        while let Some(bi) = stack.pop() {
            if state[bi] != 2 {
                state[bi] = 2;
                order.push(bi);
            }
        }
    }
    order
}

/// Evaluate Forward Kinematics for every bone given a pose map.
pub fn compute_bone_transforms(rig: &RigData, pose: &BTreeMap<String, BonePose>) -> Vec<BoneWorldTransform> {
    let n = rig.bones.len();
    let mut out = vec![
        BoneWorldTransform {
            rest_head: Vec3::ZERO,
            world_head: Vec3::ZERO,
            world_tail: Vec3::ZERO,
            delta_rot: Quat::IDENTITY,
            world_scale: Vec3::ONE,
        };
        n
    ];
    let idx_map: HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let order = bone_topo_order(rig);

    for i in order {
        let b = &rig.bones[i];
        let rest_head = Vec3::from_arr(b.head);
        let rest_tail = Vec3::from_arr(b.tail);
        let bp = pose.get(&b.name);
        let local_rot = bp
            .map(|p| p.rot_quat.map(Quat).unwrap_or_else(|| Quat::from_euler_xyz_deg(p.rot_deg)))
            .unwrap_or(Quat::IDENTITY);
        let local_pos = bp.map(|p| Vec3::from_arr(p.pos)).unwrap_or(Vec3::ZERO);
        let local_scale = bp.map(|p| Vec3::from_arr(p.scale)).unwrap_or(Vec3::ONE);

        if let Some(pi) = b.parent.as_deref().and_then(|pn| idx_map.get(pn).copied()) {
            let par = out[pi];
            let rel_head = rest_head - par.rest_head + local_pos;
            let scaled_rel = Vec3::new(rel_head.x * par.world_scale.x, rel_head.y * par.world_scale.y, rel_head.z * par.world_scale.z);
            let world_head = par.world_head + par.delta_rot.rot_vec(scaled_rel);
            let delta_rot = par.delta_rot.mul(local_rot).norm();
            let world_scale = Vec3::new(par.world_scale.x * local_scale.x, par.world_scale.y * local_scale.y, par.world_scale.z * local_scale.z);
            let rel_tail = rest_tail - rest_head;
            let scaled_tail = Vec3::new(rel_tail.x * world_scale.x, rel_tail.y * world_scale.y, rel_tail.z * world_scale.z);
            let world_tail = world_head + delta_rot.rot_vec(scaled_tail);
            out[i] = BoneWorldTransform { rest_head, world_head, world_tail, delta_rot, world_scale };
        } else {
            let world_head = rest_head + local_pos;
            let rel_tail = rest_tail - rest_head;
            let scaled_tail = Vec3::new(rel_tail.x * local_scale.x, rel_tail.y * local_scale.y, rel_tail.z * local_scale.z);
            let world_tail = world_head + local_rot.rot_vec(scaled_tail);
            out[i] = BoneWorldTransform { rest_head, world_head, world_tail, delta_rot: local_rot, world_scale: local_scale };
        }
    }
    out
}

/// Point-to-segment distance and closest parameter `t` in `[0..1]`.
fn dist_point_segment(p: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let ab = b - a;
    let l2 = ab.len_sq();
    if l2 < 1e-10 {
        return (p.dist(a), 0.0);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p.dist(proj), t)
}

/// Automatically bind all (or unbound) parts to bones using semantic name matching + spatial proximity.
/// Skips terrain/base/ground parts unless `include_base=true`.
pub fn auto_bind_parts(scene: &mut SceneData, mode: &str, joint_blend: f32, include_base: bool, overwrite: bool) -> Result<Value, String> {
    let rig = scene.rig.clone().ok_or("no rig in scene; call rig_template or rig_add_bone first")?;
    if rig.bones.is_empty() {
        return Err("rig has no bones".into());
    }
    let bone_idx: HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let mut bound_rigid = 0usize;
    let mut bound_skinned = 0usize;
    let mut skipped_static = Vec::new();
    let mut assignments: BTreeMap<String, String> = BTreeMap::new();

    let rig_cx = rig.bones.iter().find(|b| b.name == "hips" || b.name == "root").map(|b| b.head[0]).unwrap_or(0.0);
    let rig_h = {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for b in &rig.bones {
            lo = lo.min(b.head[1]).min(b.tail[1]);
            hi = hi.max(b.head[1]).max(b.tail[1]);
        }
        (hi - lo).max(0.01)
    };
    let (primary_body, _) = detect_primary_body_parts(scene);
    let zero_based_fingers = scene.parts.keys().any(|k| {
        let kl = k.to_ascii_lowercase();
        kl.contains("finger0") || kl.contains("finger_0") || kl.contains("f0")
    });

    let pick_semantic_bone = |pname: &str, group: &str, bb: &Aabb| -> Option<usize> {
        let center = bb.center();
        let grp_low = group.to_ascii_lowercase();
        let name_toks = extract_word_tokens(pname);
        let grp_toks = extract_word_tokens(&grp_low);
        let has_name = |ws: &[&str]| name_toks.iter().any(|t| ws.contains(&t.as_str()));
        let has_grp = |ws: &[&str]| grp_toks.iter().any(|t| ws.contains(&t.as_str()));
        let try_b = |n: &str| bone_idx.get(n).copied();
        // Pick L vs R by actual physical side relative to the bone pair's X coordinates (never cross-bind!)
        let pick_lr = |base: &str| -> Option<usize> {
            let li = try_b(&format!("{base}_L"));
            let ri = try_b(&format!("{base}_R"));
            match (li, ri) {
                (Some(l), Some(r)) => {
                    let lx = (rig.bones[l].head[0] + rig.bones[l].tail[0]) * 0.5;
                    let rx = (rig.bones[r].head[0] + rig.bones[r].tail[0]) * 0.5;
                    if (center.x - lx).abs() <= (center.x - rx).abs() { Some(l) } else { Some(r) }
                }
                (Some(l), None) => Some(l),
                (None, Some(r)) => Some(r),
                (None, None) => None,
            }
        };
        let straddles_center = bb.min.x < rig_cx - rig_h * 0.008 && bb.max.x > rig_cx + rig_h * 0.008
            && (center.x - rig_cx).abs() < rig_h * 0.05;
        // Spatial sanity check: reject any name-only bone match that is > 34% of rig height away from the part!
        let spatial_ok = |bi: usize| -> bool {
            let b = &rig.bones[bi];
            let (d, _) = dist_point_segment(center, Vec3::from_arr(b.head), Vec3::from_arr(b.tail));
            d <= rig_h * 0.34
        };
        // Pick closest bone along the spine column (`hips` / `spine` / `chest`) so waistband ribs & lower zippers
        // attach to `hips` instead of detaching onto `chest` when the torso leans!
        let pick_torso_bone = || -> Option<usize> {
            ["hips", "spine", "chest"].iter()
                .filter_map(|&n| try_b(n))
                .min_by(|&a, &b| {
                    let da = dist_point_segment(center, Vec3::from_arr(rig.bones[a].head), Vec3::from_arr(rig.bones[a].tail)).0;
                    let db = dist_point_segment(center, Vec3::from_arr(rig.bones[b].head), Vec3::from_arr(rig.bones[b].tail)).0;
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
        };

        // ---- LAYER 1: EXPLICIT PART GROUP ALWAYS TAKES TOP PRIORITY! ----
        // Ensures buckles/straps inside `goggles` -> `head`, soles/straps inside `boots` -> `foot`, straps inside `pack` -> `chest`!
        if has_grp(&["head", "face", "hair", "goggles", "goggle", "eyes", "ears", "helmet"]) {
            if let Some(i) = try_b("head") { return Some(i); }
        }
        if has_grp(&["neck"]) {
            if let Some(i) = try_b("neck") { return Some(i); }
        }
        if has_grp(&["boots", "boot", "shoes", "shoe", "feet", "foot"]) {
            if let Some(i) = pick_lr("foot") { return Some(i); }
        }
        if has_grp(&["pack", "backpack", "bag", "cape", "cloak"]) {
            if let Some(i) = try_b("chest").or_else(|| try_b("spine")) { return Some(i); }
        }
        if has_grp(&["tail"]) {
            if let Some(i) = ["tail_0", "tail_1"].iter().filter_map(|&n| try_b(n)).min_by(|&a, &b| {
                let da = dist_point_segment(center, Vec3::from_arr(rig.bones[a].head), Vec3::from_arr(rig.bones[a].tail)).0;
                let db = dist_point_segment(center, Vec3::from_arr(rig.bones[b].head), Vec3::from_arr(rig.bones[b].tail)).0;
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            }) { return Some(i); }
        }
        if has_grp(&["hands", "hand", "gloves", "glove"]) {
            for fname in ["thumb", "index", "middle", "ring", "pinky"] {
                if has_name(&[fname]) {
                    if let Some(i) = pick_lr(&format!("{fname}_1")) { return Some(i); }
                }
            }
            if let Some(i) = pick_lr("hand") { return Some(i); }
        }

        // ---- LAYER 2: SPECIFIC ANATOMICAL NAME TOKENS (WITH 3D SPATIAL SANITY GUARD!) ----
        // Quadruped tail & limbs if present in rig
        if has_name(&["tail"]) {
            if let Some(i) = ["tail_0", "tail_1"].iter().filter_map(|&n| try_b(n)).min_by(|&a, &b| {
                let da = dist_point_segment(center, Vec3::from_arr(rig.bones[a].head), Vec3::from_arr(rig.bones[a].tail)).0;
                let db = dist_point_segment(center, Vec3::from_arr(rig.bones[b].head), Vec3::from_arr(rig.bones[b].tail)).0;
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            }) { return Some(i); }
        }
        let is_non_finger_ctx = has_grp(&[
            "torso", "chest", "spine", "hips", "pelvis", "waist", "jacket", "shirt", "vest", "armor",
            "legs", "leg", "pants", "base", "pedestal", "island",
        ]) || has_name(&[
            "iris", "pupil", "eye", "eyes", "head", "face", "ear", "ears", "goggle", "goggles",
            "hair", "hat", "helmet", "neck", "belt", "boot", "shoe", "leg", "pant", "jacket",
            "core", "chest", "torso", "spine", "pelvis", "waist", "hip", "hips", "armor", "collar",
            "shoulder", "base", "pedestal", "badge", "emblem", "buckle", "strap", "halo", "crown",
            "reactor", "thruster", "visor", "antenna",
        ]);
        let finger_spatial_ok = |bi: usize, max_frac: f32| -> bool {
            let b = &rig.bones[bi];
            let (d, _) = dist_point_segment(center, Vec3::from_arr(b.head), Vec3::from_arr(b.tail));
            d <= rig_h * max_frac
        };
        let has_hand_hint = has_name(&["finger", "fingers", "hand", "hands", "glove", "gloves"]);
        // 1) Fingers (named + numbered `finger0..finger4` / `f0..f3` / `glove_f0..f3` -> finger bones when fingers=true, else hand_L/R!)
        if !is_non_finger_ctx && !straddles_center {
            for fname in ["thumb", "index", "middle", "ring", "pinky"] {
                if has_name(&[fname]) {
                    // Ambiguous English tokens ("ring", "middle") require either an explicit hand/finger hint
                    // or tight proximity to the hand/finger bone so chest/armor rings never snap to hands!
                    let max_frac = if matches!(fname, "ring" | "middle") && !has_hand_hint { 0.12 } else { 0.18 };
                    if let Some(i) = pick_lr(&format!("{fname}_1")).or_else(|| pick_lr("hand")) {
                        if finger_spatial_ok(i, max_frac) { return Some(i); }
                    }
                }
            }
            // Numbered fingers (`finger0`, `finger1`, `finger2`, `finger3`, `glove_f0..f3`, `f0..f4`)
            let pl = pname.to_ascii_lowercase();
            let num_finger_bone = if pl.contains("finger0") || pl.contains("f0") || pl.contains("finger_0") {
                Some("index_1")
            } else if pl.contains("finger1") || pl.contains("f1") || pl.contains("finger_1") {
                Some("index_1")
            } else if pl.contains("finger2") || pl.contains("f2") || pl.contains("finger_2") {
                Some("middle_1")
            } else if pl.contains("finger3") || pl.contains("f3") || pl.contains("finger_3") {
                Some("ring_1")
            } else if pl.contains("finger4") || pl.contains("f4") || pl.contains("finger_4") {
                Some("pinky_1")
            } else {
                None
            };
            if let Some(fb) = num_finger_bone {
                let mapped = if zero_based_fingers {
                    if pl.contains("finger0") || pl.contains("f0") || pl.contains("finger_0") { "index_1" }
                    else if pl.contains("finger1") || pl.contains("f1") || pl.contains("finger_1") { "middle_1" }
                    else if pl.contains("finger2") || pl.contains("f2") || pl.contains("finger_2") { "ring_1" }
                    else { "pinky_1" }
                } else {
                    fb
                };
                if let Some(i) = pick_lr(mapped).or_else(|| pick_lr("hand")) {
                    if finger_spatial_ok(i, 0.18) { return Some(i); }
                }
            }
        }
        // 2) Hands, wrists & held weapons/props (sword, blade, axe, staff, shield, gun, tool -> hand_L/R!)
        if has_name(&[
            "hand", "hands", "glove", "gloves", "finger", "fingers", "thumb", "palm", "wrist", "knuckle", "mitten",
            "sword", "blade", "dagger", "axe", "hammer", "staff", "wand", "spear", "shield", "gun", "pistol",
            "rifle", "bow", "torch", "lantern", "katana", "saber", "club", "bat", "wrench", "tool", "weapon",
        ]) {
            if let Some(i) = pick_lr("hand") { if spatial_ok(i) { return Some(i); } }
        }
        // 3) Forearms BEFORE head so "forearm" NEVER matches "ear"!
        // Note: bare "cuff" is omitted so sleeve cuffs stay on upper_arm by proximity while "glove_cuff" hits hand via "glove"!
        if has_name(&["forearm", "forearms", "lowerarm", "bracer", "gauntlet"])
            || (has_name(&["lower"]) && has_name(&["arm"]))
        {
            if let Some(i) = pick_lr("lower_arm") { if spatial_ok(i) { return Some(i); } }
        }
        // 4) Upper arms & sleeves (whole-word tokens so "armor" NEVER matches "arm"!)
        if has_name(&["upperarm", "bicep", "arm", "arms", "sleeve", "sleeves", "armpatch", "pauldron"]) {
            if let Some(i) = pick_lr("upper_arm") { if spatial_ok(i) { return Some(i); } }
        }
        if has_name(&["shoulder", "shoulders"]) {
            if let Some(i) = pick_lr("shoulder").or_else(|| pick_lr("upper_arm")) {
                if spatial_ok(i) { return Some(i); }
            }
        }
        // 5) Feet & boots
        if has_name(&["boot", "boots", "shoe", "shoes", "foot", "feet", "sole", "toe", "toes", "heel", "lace", "laces", "sock"]) {
            if let Some(i) = pick_lr("foot") { if spatial_ok(i) { return Some(i); } }
        }
        // 6) Shins / calves
        if has_name(&["shin", "shins", "calf", "lowerleg", "ankle", "greave"])
            || (has_name(&["lower"]) && has_name(&["leg"]))
        {
            if let Some(i) = pick_lr("lower_leg") { if spatial_ok(i) { return Some(i); } }
        }
        // 7) Head & face BEFORE generic accessories (so goggle_buckle/goggle_strap ALWAYS hit head!)
        if has_name(&[
            "head", "hair", "bang", "bangs", "spike", "goggle", "goggles", "lens", "eye", "eyes",
            "iris", "pupil", "brow", "eyebrow", "nose", "mouth", "ear", "ears", "face", "cheek",
            "chin", "jaw", "teeth", "tooth", "tongue", "strand", "hairlock", "helmet", "hat", "cap", "crown",
            "snout", "muzzle", "horn", "horns", "beak",
        ]) {
            if let Some(i) = try_b("head") { if spatial_ok(i) { return Some(i); } }
        }
        // 8) Waist / belt / pelvis / hips / waistband ribs & wb_zip!
        if has_name(&["belt", "waist", "waistband", "wb", "pelvis", "hip", "hips", "crotch", "sash", "skirt", "shorts", "fly"]) {
            if let Some(i) = try_b("hips") { if spatial_ok(i) { return Some(i); } }
        }
        // 9) Thighs / pants / quadruped legs (front/back upper/lower + biped upper_leg!)
        if has_name(&["thigh", "thighs", "leg", "legs", "pant", "pants", "knee", "knees", "trouser", "trousers", "paw", "paws", "hoof", "hooves"])
            || has_grp(&["legs", "pants"])
        {
            if bone_idx.contains_key("front_upper_L") {
                let is_front = has_name(&["front", "fore"]);
                let is_back = has_name(&["back", "hind", "rear"]);
                let is_lower = has_name(&["lower", "shin", "paw", "paws", "hoof", "hooves", "ankle", "foot"]);
                let root_z = rig.bones.iter().find(|b| b.name == "root").map(|b| b.head[2]).unwrap_or(0.0);
                let base = if is_front {
                    if is_lower { "front_lower" } else { "front_upper" }
                } else if is_back {
                    if is_lower { "back_lower" } else { "back_upper" }
                } else if center.z >= root_z {
                    if is_lower { "front_lower" } else { "front_upper" }
                } else {
                    if is_lower { "back_lower" } else { "back_upper" }
                };
                if let Some(i) = pick_lr(base) { if spatial_ok(i) { return Some(i); } }
            }
            if straddles_center {
                if let Some(i) = try_b("hips") { return Some(i); }
            }
            if let Some(i) = pick_lr("upper_leg") { if spatial_ok(i) { return Some(i); } }
        }
        // 10) Upper-chest gear (`pack`, `collar`, `scarf`) -> `chest`; general torso/jacket/zip/rib -> closest of `hips`/`spine`/`chest`!
        if has_name(&["collar", "pack", "backpack", "bag", "cape", "cloak", "scarf"]) {
            if let Some(i) = try_b("chest").or_else(|| try_b("spine")) { if spatial_ok(i) { return Some(i); } }
        }
        if has_name(&["jacket", "torso", "chest", "shirt", "zip", "zipper", "rib", "vest", "armor", "pocket", "coat", "hoodie"])
            || has_grp(&["torso", "chest", "jacket", "shirt"])
        {
            if let Some(i) = pick_torso_bone() { if spatial_ok(i) { return Some(i); } }
        }
        // 11) Neck
        if has_name(&["neck"]) {
            if let Some(i) = try_b("neck") { if spatial_ok(i) { return Some(i); } }
        }
        None
    };

    let floating_set: std::collections::HashSet<String> = rig.floating_parts.iter().map(|s| s.to_ascii_lowercase()).collect();
    let mut new_bindings = rig.part_bindings.clone();
    let part_names: Vec<String> = scene.parts.keys().cloned().collect();
    for pname in part_names {
        if scene.parts[&pname].locked {
            continue;
        }
        let low = pname.to_ascii_lowercase();
        let grp_low = scene.parts[&pname].group.to_ascii_lowercase();
        let is_disconnected = !primary_body.is_empty() && !primary_body.contains(&pname);
        if !include_base && (floating_set.contains(&low) || is_env_or_float_part(&pname, &grp_low) || is_disconnected) {
            skipped_static.push(pname);
            continue;
        }
        if !overwrite && new_bindings.contains_key(&pname) {
            continue;
        }
        let bb = scene.parts[&pname].mesh.bbox();
        let center = bb.center();
        let span = bb.size().len();
        let toks = extract_word_tokens(&format!("{pname} {grp_low}"));
        let has_tok = |w: &str| toks.iter().any(|t| t == w);

        // Rigid props/gear (backpacks, goggles, boots, buckles, collars, zippers, pockets, belts, weapons, capes) NEVER smooth-stretch!
        let is_rigid_gear = matches!(
            grp_low.as_str(),
            "pack" | "backpack" | "goggles" | "boots" | "shoes" | "hair" | "face" | "head" | "props" | "weapon" | "weapons"
        ) || toks.iter().any(|t| matches!(
            t.as_str(),
            "pack" | "backpack" | "bag" | "goggle" | "goggles" | "helmet" | "hat" | "boot" | "boots"
            | "shoe" | "sole" | "belt" | "waistband" | "waist" | "wb" | "rib" | "buckle" | "zip"
            | "zipper" | "collar" | "pocket" | "button" | "badge"
            | "sword" | "blade" | "shield" | "weapon" | "staff" | "gun" | "rifle"
            | "spear" | "polearm" | "halberd" | "lance" | "bow" | "longbow" | "crossbow"
            | "katana" | "saber" | "axe" | "hammer" | "dagger" | "wand"
            | "pistol" | "torch" | "lantern" | "club" | "bat" | "wrench" | "tool" | "quiver"
            | "cape" | "cloak"
        ));

        // Decide rigid vs joint-weighted skinning (scale-invariant span threshold; also auto-skins unrigged continuous single-mesh imports!)
        let straddles_center_x = bb.min.x < rig_cx - rig_h * 0.04 && bb.max.x > rig_cx + rig_h * 0.04;
        let is_continuous_body = (primary_body.len() == 1 && span > rig_h * 0.35)
            || (bb.size().y > rig_h * 0.55 && straddles_center_x && !is_rigid_gear);
        let want_joints = !is_rigid_gear && (mode == "joints" || mode == "smooth"
            || (mode == "auto" && (is_continuous_body || (span > rig_h * 0.16 && (has_tok("body") || has_tok("torso") || has_tok("pants") || has_tok("arm") || has_tok("leg") || has_tok("jacket"))))));

        if want_joints {
            // Scope allowed bones by anatomical region so jacket/torso NEVER pulls with raised arms!
            let is_torso_mesh = matches!(grp_low.as_str(), "torso" | "chest" | "jacket" | "shirt")
                || (has_tok("jacket") || has_tok("torso") || has_tok("shirt") || has_tok("vest") || has_tok("coat"));
            let is_arm_mesh = matches!(grp_low.as_str(), "arms" | "arm")
                || (has_tok("arm") || has_tok("sleeve") || has_tok("forearm"));
            let is_leg_mesh = matches!(grp_low.as_str(), "legs" | "leg" | "pants")
                || (has_tok("leg") || has_tok("pant") || has_tok("pants") || has_tok("thigh") || has_tok("shin"));
            let scoped_bones: Option<Vec<String>> = if is_torso_mesh && !is_arm_mesh && !is_leg_mesh {
                let list: Vec<String> = rig.bones.iter()
                    .filter(|b| matches!(b.name.as_str(), "hips" | "spine" | "chest" | "neck"))
                    .map(|b| b.name.clone()).collect();
                if !list.is_empty() { Some(list) } else { None }
            } else if is_leg_mesh && !is_torso_mesh {
                let is_quad_rig = rig.bones.iter().any(|b| b.name == "front_upper_L");
                let list: Vec<String> = if is_quad_rig {
                    let rig_cz = {
                        let fz = rig.bones.iter().find(|b| b.name == "front_upper_L").map(|b| b.head[2]).unwrap_or(0.0);
                        let bz = rig.bones.iter().find(|b| b.name == "back_upper_L").map(|b| b.head[2]).unwrap_or(0.0);
                        0.5 * (fz + bz)
                    };
                    // Spatial side/front-back ALWAYS takes precedence when clearly off-center (handles viewer-side _L/_R naming cleanly!)
                    let is_front = if center.z > rig_cz + rig_h * 0.04 {
                        true
                    } else if center.z < rig_cz - rig_h * 0.04 {
                        false
                    } else {
                        has_tok("front") || has_tok("fore")
                    };
                    let is_back = if center.z < rig_cz - rig_h * 0.04 {
                        true
                    } else if center.z > rig_cz + rig_h * 0.04 {
                        false
                    } else {
                        has_tok("back") || has_tok("hind") || has_tok("rear")
                    };
                    let side = if center.x > rig_cx + rig_h * 0.02 {
                        Some("_L")
                    } else if center.x < rig_cx - rig_h * 0.02 {
                        Some("_R")
                    } else if (has_tok("l") || has_tok("left")) && !has_tok("r") && !has_tok("right") {
                        Some("_L")
                    } else if (has_tok("r") || has_tok("right")) && !has_tok("l") && !has_tok("left") {
                        Some("_R")
                    } else {
                        None
                    };
                    rig.bones.iter()
                        .filter(|b| {
                            let is_f_bone = b.name.starts_with("front_");
                            let is_b_bone = b.name.starts_with("back_");
                            if !is_f_bone && !is_b_bone { return false; }
                            if is_front && !is_f_bone { return false; }
                            if is_back && !is_b_bone { return false; }
                            if let Some(s) = side { b.name.ends_with(s) } else { true }
                        })
                        .map(|b| b.name.clone()).collect()
                } else {
                    let straddles_x = bb.min.x < rig_cx - rig_h * 0.01 && bb.max.x > rig_cx + rig_h * 0.01;
                    let side = if !straddles_x && center.x > rig_cx + rig_h * 0.02 {
                        Some("_L")
                    } else if !straddles_x && center.x < rig_cx - rig_h * 0.02 {
                        Some("_R")
                    } else {
                        None
                    };
                    rig.bones.iter()
                        .filter(|b| {
                            if b.name == "hips" { return side.is_none(); }
                            if !(b.name.contains("leg") || b.name.contains("foot")) { return false; }
                            if let Some(s) = side { b.name.ends_with(s) } else { true }
                        })
                        .map(|b| b.name.clone()).collect()
                };
                if !list.is_empty() { Some(list) } else { None }
            } else if is_arm_mesh && !is_torso_mesh {
                let straddles_x = bb.min.x < rig_cx - rig_h * 0.01 && bb.max.x > rig_cx + rig_h * 0.01;
                let side = if !straddles_x && center.x > rig_cx + rig_h * 0.02 {
                    Some("_L")
                } else if !straddles_x && center.x < rig_cx - rig_h * 0.02 {
                    Some("_R")
                } else {
                    None
                };
                let list: Vec<String> = rig.bones.iter()
                    .filter(|b| {
                        if b.name == "chest" { return side.is_none(); }
                        if !(b.name.contains("shoulder") || b.name.contains("arm") || b.name.contains("hand")) { return false; }
                        if let Some(s) = side { b.name.ends_with(s) } else { true }
                    })
                    .map(|b| b.name.clone()).collect();
                if !list.is_empty() { Some(list) } else { None }
            } else {
                None
            };
            let scaled_blend = (joint_blend * (rig_h / 1.8)).max(rig_h * 0.01);
            skin_mesh_to_bones(&mut scene.parts.get_mut(&pname).unwrap().mesh, &rig, scoped_bones.as_deref(), mode, scaled_blend)?;
            new_bindings.remove(&pname);
            bound_skinned += 1;
            assignments.insert(pname, format!("skinned:{mode}"));
        } else {
            let straddles_center = bb.min.x < rig_cx - rig_h * 0.008 && bb.max.x > rig_cx + rig_h * 0.008
                && (center.x - rig_cx).abs() < rig_h * 0.05;
            let bi = pick_semantic_bone(&pname, &grp_low, &bb).unwrap_or_else(|| {
                // Centerline-straddling parts (waist/pelvis/torso) prefer centerline bones instead of snapping to one thigh!
                let prefer_center = straddles_center && !has_tok("l") && !has_tok("r");
                let center_cand = if prefer_center {
                    rig.bones.iter().enumerate()
                        .filter(|(_, b)| b.name != "root" && !b.name.ends_with("_L") && !b.name.ends_with("_R"))
                        .map(|(i, b)| (i, dist_point_segment(center, Vec3::from_arr(b.head), Vec3::from_arr(b.tail)).0))
                        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i)
                } else {
                    None
                };
                let picked = center_cand.unwrap_or_else(|| {
                    rig.bones.iter().enumerate()
                        .filter(|(_, b)| b.name != "root" || rig.bones.len() == 1)
                        .map(|(i, b)| (i, dist_point_segment(center, Vec3::from_arr(b.head), Vec3::from_arr(b.tail)).0))
                        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i)
                        .unwrap_or(0)
                });
                // Prevent tiny `neck` bone from stealing unlabeled head spheres/blocks!
                if rig.bones[picked].name == "neck" && !has_tok("neck") {
                    if let Some(&hi) = bone_idx.get("head") {
                        if span > rig_h * 0.11 || center.y >= rig.bones[hi].head[1] - rig_h * 0.05 {
                            return hi;
                        }
                    }
                }
                picked
            });
            let bname = rig.bones[bi].name.clone();
            new_bindings.insert(pname.clone(), bname.clone());
            // Also stamp rigid skin_joints/skin_weights so GLB export is immediately skeletal!
            let m = &mut scene.parts.get_mut(&pname).unwrap().mesh;
            let nv = m.positions.len();
            m.skin_joints = vec![[bi as u16, 0, 0, 0]; nv];
            m.skin_weights = vec![[1.0, 0.0, 0.0, 0.0]; nv];
            bound_rigid += 1;
            assignments.insert(pname, bname);
        }
    }
    if let Some(ref mut r) = scene.rig {
        r.part_bindings = new_bindings;
    }
    let excluded_non_env = non_env_excluded_parts(scene, &skipped_static);
    let mut warnings: Vec<String> = Vec::new();
    if !excluded_non_env.is_empty() {
        let sample: Vec<&str> = excluded_non_env.iter().take(12).map(|s| s.as_str()).collect();
        warnings.push(format!(
            "{} non-environment part(s) were skipped as disconnected ({:?}); call rig_bind_part or pass include_base=true to bind them",
            excluded_non_env.len(), sample
        ));
    }
    Ok(json!({
        "ok": true,
        "cmd": "rig_auto_bind",
        "mode": mode,
        "bound_rigid": bound_rigid,
        "bound_skinned": bound_skinned,
        "skipped_static_count": skipped_static.len(),
        "excluded_non_env_count": excluded_non_env.len(),
        "warnings": warnings,
        "assignments_sample": assignments.into_iter().take(24).collect::<BTreeMap<_, _>>(),
    }))
}

/// Bind a part rigidly to one named bone (zero deformation — ideal for hair, goggles, boots, props!).
/// Pass empty `bone_name` (`""`) to cleanly unbind the part.
pub fn bind_part_rigid(scene: &mut SceneData, part_name: &str, bone_name: &str) -> Result<(), String> {
    if bone_name.is_empty() {
        let part = scene.parts.get_mut(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
        part.mesh.skin_joints.clear();
        part.mesh.skin_weights.clear();
        if let Some(ref mut r) = scene.rig {
            r.part_bindings.remove(part_name);
        }
        return Ok(());
    }
    let bi = {
        let rig = scene.rig.as_ref().ok_or("no rig in scene")?;
        rig.bones.iter().position(|b| b.name == bone_name)
            .ok_or_else(|| format!("bone '{bone_name}' not found"))?
    };
    let part = scene.parts.get_mut(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
    let nv = part.mesh.positions.len();
    part.mesh.skin_joints = vec![[bi as u16, 0, 0, 0]; nv];
    part.mesh.skin_weights = vec![[1.0, 0.0, 0.0, 0.0]; nv];
    if let Some(ref mut r) = scene.rig {
        r.part_bindings.insert(part_name.to_string(), bone_name.to_string());
    }
    Ok(())
}

/// Compute geodesic surface-aware skeletal skin weights (`skin_joints`, `skin_weights`) with Laplacian diffusion!
/// Uses interior line-of-sight BVH visibility + outward-normal check + multi-source geodesic Dijkstra along mesh edges
/// so raising arms 90° NEVER pulls the ribcage across the armpit air gap and inner thighs NEVER bleed across the crotch!
/// Followed by Laplacian weight smoothing so transitions across shoulders, belly, hips, and knees are silky smooth.
pub fn skin_mesh_to_bones(
    mesh: &mut Mesh,
    rig: &RigData,
    allowed_bones: Option<&[String]>,
    mode: &str,
    joint_blend: f32,
) -> Result<usize, String> {
    if rig.bones.is_empty() {
        return Err("rig has no bones".into());
    }
    let cand_bones: Vec<usize> = rig.bones.iter().enumerate()
        .filter(|(_, b)| {
            if let Some(allow) = allowed_bones {
                allow.iter().any(|n| n == &b.name)
            } else {
                b.name != "root" || rig.bones.len() == 1
            }
        })
        .map(|(i, _)| i)
        .collect();
    if cand_bones.is_empty() {
        return Err("no matching bones for skinning".into());
    }
    let nv = mesh.positions.len();
    if nv == 0 {
        return Ok(0);
    }
    mesh.ensure_normals();
    let rig_h = {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for b in &rig.bones {
            lo = lo.min(b.head[1]).min(b.tail[1]);
            hi = hi.max(b.head[1]).max(b.tail[1]);
        }
        if lo.is_finite() && hi > lo { (hi - lo).max(0.01) } else { 1.8 }
    };
    let blend_r = joint_blend.max(rig_h * 0.015);
    let joint_mode = !mode.eq_ignore_ascii_case("smooth");
    let nb = cand_bones.len();

    // 1) Weld coincident positions into unique topological graph nodes (so flat-shaded / split-UV meshes still diffuse smoothly!)
    let bb = mesh.bbox();
    let eps = (bb.size().len() * 1e-5).clamp(1e-6, 1e-4);
    let inv_eps = 1.0 / eps;
    let mut key_to_gid: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut vert_gid = vec![0usize; nv];
    let mut g_pos: Vec<Vec3> = Vec::new();
    let mut g_nrm: Vec<Vec3> = Vec::new();
    let mut g_cnt: Vec<u32> = Vec::new();
    for i in 0..nv {
        let p = mesh.positions[i];
        let k = (
            (p.x as f64 * inv_eps as f64).round() as i64,
            (p.y as f64 * inv_eps as f64).round() as i64,
            (p.z as f64 * inv_eps as f64).round() as i64,
        );
        let gid = *key_to_gid.entry(k).or_insert_with(|| {
            let id = g_pos.len();
            g_pos.push(Vec3::ZERO);
            g_nrm.push(Vec3::ZERO);
            g_cnt.push(0);
            id
        });
        vert_gid[i] = gid;
        g_pos[gid] += p;
        g_nrm[gid] += mesh.normals[i];
        g_cnt[gid] += 1;
    }
    let ng = g_pos.len();
    for g in 0..ng {
        g_pos[g] = g_pos[g] * (1.0 / g_cnt[g].max(1) as f32);
        g_nrm[g] = g_nrm[g].norm_or(Vec3::Y);
    }
    let mut g_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ng];
    for &[a, b, c] in &mesh.indices {
        let ga = vert_gid[a as usize];
        let gb = vert_gid[b as usize];
        let gc = vert_gid[c as usize];
        for (u, v) in [(ga, gb), (gb, gc), (gc, ga)] {
            if u != v && !g_adj[u].iter().any(|&(nb_id, _)| nb_id == v) {
                let d = g_pos[u].dist(g_pos[v]).max(1e-6);
                g_adj[u].push((v, d));
                g_adj[v].push((u, d));
            }
        }
    }

    // Compute rig lateral centerline `rig_cx` (from hips/root/spine or rig mean X) so off-center characters never bleed L/R!
    let rig_cx: f32 = rig.bones.iter().find(|b| matches!(b.name.as_str(), "hips" | "root" | "spine"))
        .map(|b| b.head[0])
        .unwrap_or_else(|| {
            if rig.bones.is_empty() { 0.0 }
            else { rig.bones.iter().map(|b| b.head[0]).sum::<f32>() / rig.bones.len() as f32 }
        });

    // Precompute lateral bone side (+1 for _L, -1 for _R, 0 for center) and whether cand_bones spans multiple sides/regions.
    // Single-chain limb scoping (e.g. [back_upper_R, back_lower_R]) has no cross-gap air cavities or opposite-side midline!
    let bone_side: Vec<i8> = cand_bones.iter().map(|&bi| {
        let b = &rig.bones[bi];
        let lo = b.name.to_ascii_lowercase();
        let hx = b.head[0] - rig_cx;
        let tx = b.tail[0] - rig_cx;
        if lo.ends_with("_l") && (hx > rig_h * 0.02 || tx > rig_h * 0.04) {
            1
        } else if lo.ends_with("_r") && (hx < -rig_h * 0.02 || tx < -rig_h * 0.04) {
            -1
        } else {
            0
        }
    }).collect();
    let has_multi_side = bone_side.iter().any(|&s| s == 0)
        || (bone_side.iter().any(|&s| s > 0) && bone_side.iter().any(|&s| s < 0));

    // 2) Pinocchio-style interior visibility + outward-normal bone seeding (zero bleed across armpits or inner thighs!)
    let bvh = crate::modeling::MeshBvh::build(mesh);
    let mut bone_seeds: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nb];
    let mut seed_bone = vec![0usize; ng];
    let mut seed_euc = vec![f32::INFINITY; ng];

    for g in 0..ng {
        let p = g_pos[g];
        let n = g_nrm[g];
        let mut best_k = 0usize;
        let mut best_score = f32::INFINITY;
        let mut best_raw = f32::INFINITY;
        let mut best_vis = false;
        for (k, &bi) in cand_bones.iter().enumerate() {
            let b = &rig.bones[bi];
            let a = Vec3::from_arr(b.head);
            let btail = Vec3::from_arr(b.tail);
            let (d, t) = dist_point_segment(p, a, btail);
            let ab = btail - a;
            let ab_l2 = ab.len_sq();
            let raw_t = if ab_l2 > 1e-8 { (p - a).dot(ab) / ab_l2 } else { 0.0 };
            let proj = a + ab * t;
            let v_out = p - proj;
            let dir = v_out.norm_or(n);
            let outward_dot = dir.dot(n);
            // Raycast from bone interior point toward vertex `p` ONLY when skinning multi-region bodies
            // (prevents armpit/crotch bleed without grazing-cap false blocks on isolated limb tubes!)
            let blocked = has_multi_side && d > rig_h * 0.01 && bvh.raycast(proj + dir * (d * 0.03), dir, d * 0.93).is_some();
            let visible = !has_multi_side || (!blocked && outward_dot >= -0.08);
            let base_penalty = if visible {
                1.0
            } else if !blocked && outward_dot >= -0.35 {
                2.5
            } else {
                12.0
            };
            // Parent-territory guard: vertices strictly behind a child bone's head (raw_t < 0, e.g. waist above hip
            // or ribcage inward of shoulder) belong to the parent bone, never bleeding limb seeds into the torso!
            let tail_penalty = if raw_t < 0.0 && b.parent.is_some() {
                1.0 + (-raw_t).min(1.0) * 1.8
            } else {
                1.0
            };
            // Lateral limb guard: arm bones never steal torso-core seeds inward of the shoulder, and _L/_R limbs never cross midline!
            let b_lo = b.name.to_ascii_lowercase();
            let ax_rel = a.x - rig_cx;
            let px_rel = p.x - rig_cx;
            let lateral_penalty = if !has_multi_side {
                1.0
            } else if b_lo.contains("arm") || b_lo.contains("hand") {
                let sh_x = ax_rel.abs();
                if sh_x > rig_h * 0.05 && ((ax_rel > 0.0 && px_rel < sh_x * 0.78) || (ax_rel < 0.0 && px_rel > -sh_x * 0.78)) {
                    3.0
                } else {
                    1.0
                }
            } else if (b_lo.ends_with("_l") && ax_rel > rig_h * 0.02 && px_rel < -rig_h * 0.01)
                || (b_lo.ends_with("_r") && ax_rel < -rig_h * 0.02 && px_rel > rig_h * 0.01)
            {
                6.0
            } else {
                1.0
            };
            let penalty = base_penalty * tail_penalty * lateral_penalty;
            let score = d * penalty;
            if score < best_score {
                best_score = score;
                best_k = k;
                best_raw = d;
                best_vis = visible;
            }
        }
        seed_bone[g] = best_k;
        seed_euc[g] = best_raw;
        if best_vis {
            bone_seeds[best_k].push((g, best_raw));
        }
    }
    // Ensure every candidate bone has at least its closest core vertices seeded (handles short bones like shoulder/neck)
    for (k, &bi) in cand_bones.iter().enumerate() {
        if bone_seeds[k].is_empty() {
            let b = &rig.bones[bi];
            let a = Vec3::from_arr(b.head);
            let btail = Vec3::from_arr(b.tail);
            let mut best = (0usize, f32::INFINITY);
            for g in 0..ng {
                let (d, _) = dist_point_segment(g_pos[g], a, btail);
                if d < best.1 { best = (g, d); }
            }
            bone_seeds[k].push(best);
        }
    }

    // 3) Multi-source geodesic Dijkstra along mesh surface edges for EVERY candidate bone!
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;
    #[derive(Copy, Clone)]
    struct State(f32, usize);
    impl PartialEq for State { fn eq(&self, o: &Self) -> bool { self.0.to_bits() == o.0.to_bits() } }
    impl Eq for State {}
    impl PartialOrd for State { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { o.0.partial_cmp(&self.0) } }
    impl Ord for State { fn cmp(&self, o: &Self) -> Ordering { self.partial_cmp(o).unwrap_or(Ordering::Equal) } }

    let mut geo_dist: Vec<Vec<f32>> = vec![vec![f32::INFINITY; ng]; nb];
    for k in 0..nb {
        let dists = &mut geo_dist[k];
        let mut heap = BinaryHeap::new();
        for &(g, d0) in &bone_seeds[k] {
            let init = d0 * 0.25; // small interior offset so surface distance dominates transitions!
            if init < dists[g] {
                dists[g] = init;
                heap.push(State(init, g));
            }
        }
        while let Some(State(du, u)) = heap.pop() {
            if du > dists[u] + 1e-6 { continue; }
            for &(v, elen) in &g_adj[u] {
                let nd = du + elen;
                if nd < dists[v] {
                    dists[v] = nd;
                    heap.push(State(nd, v));
                }
            }
        }
        // Fallback for disconnected mesh shells that couldn't be reached by edges from bone k
        let b = &rig.bones[cand_bones[k]];
        let a = Vec3::from_arr(b.head);
        let btail = Vec3::from_arr(b.tail);
        for g in 0..ng {
            if !dists[g].is_finite() {
                dists[g] = dist_point_segment(g_pos[g], a, btail).0 + rig_h;
            }
        }
    }

    // 4) Build compact C2-smooth geodesic weight field per graph vertex with midline isolation
    // Geodesic C2 kernel distributes extreme bends (e.g. 150° arm raise) smoothly across narrow armpit bridges
    // while parent-territory + torso-core + midline guards keep limb weights off the opposite torso (<= 4 active bones -> zero cliffs!).
    let eff_blend_r = blend_r.clamp(rig_h * 0.03, rig_h * 0.105);
    let cutoff = if joint_mode {
        (eff_blend_r * 1.05).max(rig_h * 0.04)
    } else {
        (eff_blend_r * 1.15).max(rig_h * 0.06)
    };
    let mut g_w: Vec<Vec<f32>> = vec![vec![0.0f32; nb]; ng];
    for g in 0..ng {
        let px = g_pos[g].x - rig_cx;
        let mut d_min = f32::INFINITY;
        let mut k_min = 0usize;
        for k in 0..nb {
            let side = if has_multi_side { bone_side[k] } else { 0 };
            if (side > 0 && px < -rig_h * 0.02) || (side < 0 && px > rig_h * 0.02) {
                continue;
            }
            if geo_dist[k][g] < d_min {
                d_min = geo_dist[k][g];
                k_min = k;
            }
        }
        let mut sum = 0.0f32;
        for k in 0..nb {
            let side = if has_multi_side { bone_side[k] } else { 0 };
            if (side > 0 && px < -rig_h * 0.02) || (side < 0 && px > rig_h * 0.02) {
                continue;
            }
            let excess = (geo_dist[k][g] - d_min).max(0.0);
            if excess < cutoff {
                // Smooth midline taper so _L/_R bones smoothly reach 0.0 at x = ±0.02*rig_h with zero step!
                let side_fade = if side > 0 {
                    ((px + rig_h * 0.02) / (rig_h * 0.06)).clamp(0.0, 1.0)
                } else if side < 0 {
                    ((-px + rig_h * 0.02) / (rig_h * 0.06)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                // Wendland-like C2 compact kernel (1 - u^2)^2: smooth 0-slope arrival at exact 0.0 at `cutoff`!
                let u = excess / cutoff;
                let t = 1.0 - u * u;
                let wt = t * t * side_fade;
                g_w[g][k] = wt;
                sum += wt;
            }
        }
        if sum > 1e-8 {
            for k in 0..nb { g_w[g][k] /= sum; }
        } else {
            g_w[g][k_min] = 1.0;
        }
    }

    // 5) Inverse-length-weighted Laplacian diffusion along mesh edges (silky smooth across irregular QEM triangles!)
    let smooth_iters = if joint_mode { 10 } else { 10 };
    let mut g_w_next = g_w.clone();
    for _ in 0..smooth_iters {
        for g in 0..ng {
            let nbrs = &g_adj[g];
            if nbrs.is_empty() {
                g_w_next[g].copy_from_slice(&g_w[g]);
                continue;
            }
            let px = g_pos[g].x - rig_cx;
            let mut w_tot = 0.0f32;
            for &(_, elen) in nbrs {
                w_tot += 1.0 / (elen + 1e-4);
            }
            let inv_wt = 1.0 / w_tot.max(1e-8);
            let mut sum = 0.0f32;
            for k in 0..nb {
                let side = if has_multi_side { bone_side[k] } else { 0 };
                if (side > 0 && px < -rig_h * 0.02) || (side < 0 && px > rig_h * 0.02) {
                    g_w_next[g][k] = 0.0;
                    continue;
                }
                let mut avg = 0.0f32;
                for &(nb_id, elen) in nbrs {
                    avg += g_w[nb_id][k] / (elen + 1e-4);
                }
                let val = g_w[g][k] * 0.50 + (avg * inv_wt) * 0.50;
                g_w_next[g][k] = val;
                sum += val;
            }
            if sum > 1e-8 {
                let inv_s = 1.0 / sum;
                for k in 0..nb { g_w_next[g][k] *= inv_s; }
            }
        }
        std::mem::swap(&mut g_w, &mut g_w_next);
    }

    // 6) Extract top-4 normalized bone weights per vertex with CONTINUOUS 5th-bone subtraction (guarantees ZERO cliff when bone #4/#5 swap!)
    mesh.skin_joints.clear();
    mesh.skin_weights.clear();
    mesh.skin_joints.reserve(nv);
    mesh.skin_weights.reserve(nv);
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(nb);
    for i in 0..nv {
        let g = vert_gid[i];
        pairs.clear();
        for k in 0..nb {
            let wt = g_w[g][k];
            if wt > 1e-5 {
                pairs.push((cand_bones[k], wt));
            }
        }
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let floor_w = if pairs.len() > 4 { pairs[4].1 } else { 0.0 };
        let mut j = [0u16; 4];
        let mut w = [0.0f32; 4];
        let mut sum = 0.0f32;
        for m in 0..pairs.len().min(4) {
            let wm = pairs[m].1;
            // Smooth cubic tail taper: vanishes continuously at wm == floor_w (zero cliff when #4/#5 swap)
            // without crushing dominant weights or amplifying weight gradients when 5 bones overlap!
            let adj_w = if floor_w > 1e-6 && wm > floor_w {
                let r = floor_w / wm;
                wm * (1.0 - r * r * r)
            } else if wm > floor_w {
                wm
            } else {
                0.0
            };
            if adj_w > 1e-6 {
                j[m] = pairs[m].0 as u16;
                w[m] = adj_w;
                sum += adj_w;
            }
        }
        if sum > 1e-6 {
            for m in 0..4 { w[m] /= sum; }
        } else {
            j[0] = cand_bones[seed_bone[g]] as u16;
            w[0] = 1.0;
        }
        mesh.skin_joints.push(j);
        mesh.skin_weights.push(w);
    }
    Ok(nv)
}

/// Transfer skeletal skin weights from one or more source character/body parts onto modular target
/// armor/clothing/accessory parts using normal-aware K-nearest surface interpolation + seam-safe
/// Laplacian weight smoothing (coincident UV-seam vertices always receive identical weights!).
pub fn transfer_skin_weights(
    scene: &mut SceneData,
    targets: &[String],
    sources: &[String],
    k_neighbors: usize,
    smooth_iters: usize,
    max_dist: Option<f32>,
) -> Result<Value, String> {
    let rig = scene.rig.as_ref().ok_or("no rig in scene (create one with rig_template or rig_add_bone first)")?;
    if rig.bones.is_empty() {
        return Err("rig has no bones".into());
    }
    let nb = rig.bones.len();
    let bone_idx: HashMap<String, u16> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.clone(), i as u16)).collect();
    let rigid_bindings: HashMap<String, u16> = rig.part_bindings.iter()
        .filter_map(|(pn, bn)| bone_idx.get(bn).map(|&bi| (pn.clone(), bi)))
        .collect();
    if targets.is_empty() {
        return Err("rig_transfer_weights requires at least one target part".into());
    }
    for t in targets {
        if !scene.parts.contains_key(t) {
            return Err(format!("target part '{t}' not found"));
        }
    }
    let target_set: std::collections::HashSet<&str> = targets.iter().map(|s| s.as_str()).collect();

    struct SrcVert {
        pos: Vec3,
        norm: Vec3,
        joints: [u16; 4],
        weights: [f32; 4],
    }

    let mut src_verts: Vec<SrcVert> = Vec::new();
    let mut sources_used: Vec<String> = Vec::new();
    let mut add_source_part = |name: &str, p: &crate::scene::Part| {
        if p.mesh.positions.is_empty() {
            return;
        }
        let has_skin = p.mesh.skin_joints.len() == p.mesh.positions.len()
            && p.mesh.skin_weights.len() == p.mesh.positions.len();
        let rigid_bi = rigid_bindings.get(name).copied();
        if !has_skin && rigid_bi.is_none() {
            return;
        }
        let mut n_ref = p.mesh.normals.clone();
        if n_ref.len() != p.mesh.positions.len() {
            let mut tmp = p.mesh.clone();
            tmp.compute_normals();
            n_ref = tmp.normals;
        }
        sources_used.push(name.to_string());
        for i in 0..p.mesh.positions.len() {
            let (j, w) = if has_skin {
                let mut jj = p.mesh.skin_joints[i];
                let mut ww = p.mesh.skin_weights[i];
                let mut s = 0.0f32;
                for m in 0..4 {
                    if (jj[m] as usize) >= nb { ww[m] = 0.0; jj[m] = 0; }
                    s += ww[m].max(0.0);
                }
                if s > 1e-6 {
                    for m in 0..4 { ww[m] = ww[m].max(0.0) / s; }
                    (jj, ww)
                } else if let Some(bi) = rigid_bi {
                    ([bi, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                } else {
                    continue;
                }
            } else {
                let bi = rigid_bi.unwrap();
                ([bi, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
            };
            src_verts.push(SrcVert {
                pos: p.mesh.positions[i],
                norm: n_ref.get(i).copied().unwrap_or(Vec3::ZERO),
                joints: j,
                weights: w,
            });
        }
    };

    if !sources.is_empty() {
        for sname in sources {
            let p = scene.parts.get(sname).ok_or_else(|| format!("source part '{sname}' not found"))?;
            add_source_part(sname, p);
        }
    } else {
        for (name, p) in &scene.parts {
            if !p.visible || target_set.contains(name.as_str()) {
                continue;
            }
            add_source_part(name, p);
        }
    }

    if src_verts.is_empty() {
        return Err("no skinned or rigidly-bound source vertices found to transfer weights from (run rig_auto_bind or rig_skin_part on the base body first)".into());
    }

    // Build spatial hash grid over source vertices
    let mut bb = Aabb::empty();
    for sv in &src_verts {
        bb.expand(sv.pos);
    }
    let diag = bb.size().len().max(1e-3);
    let cell = (diag / (src_verts.len() as f32).cbrt().max(3.0)).max(1e-3);
    let inv_cell = 1.0 / cell;
    let cell_key = |p: Vec3| -> (i32, i32, i32) {
        ((p.x * inv_cell).floor() as i32, (p.y * inv_cell).floor() as i32, (p.z * inv_cell).floor() as i32)
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (i, sv) in src_verts.iter().enumerate() {
        grid.entry(cell_key(sv.pos)).or_default().push(i);
    }

    let k = k_neighbors.clamp(1, 16).min(src_verts.len());
    let sm_iters = smooth_iters.min(8);

    let mut total_transferred = 0usize;
    let mut total_groups = 0usize;
    let mut sum_dist = 0.0f64;
    let mut worst_dist = 0.0f32;
    let mut far_verts = 0usize;
    let mut bones_used: std::collections::HashSet<u16> = std::collections::HashSet::new();

    // Helper: pack sparse bone weights into normalized top-4 [joints, weights]
    let pack_top4 = |accum: &mut Vec<(u16, f32)>| -> ([u16; 4], [f32; 4]) {
        accum.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut j = [0u16; 4];
        let mut w = [0.0f32; 4];
        let mut s = 0.0f32;
        for m in 0..4.min(accum.len()) {
            if accum[m].1 > 1e-6 {
                j[m] = accum[m].0;
                w[m] = accum[m].1;
                s += accum[m].1;
            }
        }
        if s > 1e-6 {
            for m in 0..4 { w[m] /= s; }
        } else {
            w[0] = 1.0;
        }
        (j, w)
    };

    for tname in targets {
        let p = scene.parts.get_mut(tname).unwrap();
        let nv = p.mesh.positions.len();
        if nv == 0 {
            continue;
        }
        if p.mesh.normals.len() != nv {
            p.mesh.compute_normals();
        }
        // Group coincident UV-seam vertices so seam duplicates always get identical weights!
        let q_eps = (diag * 1e-4).max(1e-5);
        let q_inv = 1.0 / q_eps;
        let mut pos_groups: HashMap<(i64, i64, i64), usize> = HashMap::new();
        let mut v_to_g = vec![0usize; nv];
        let mut g_pos: Vec<Vec3> = Vec::new();
        let mut g_norm: Vec<Vec3> = Vec::new();
        for i in 0..nv {
            let vp = p.mesh.positions[i];
            let gk = ((vp.x * q_inv).round() as i64, (vp.y * q_inv).round() as i64, (vp.z * q_inv).round() as i64);
            let gi = *pos_groups.entry(gk).or_insert_with(|| {
                let id = g_pos.len();
                g_pos.push(vp);
                g_norm.push(Vec3::ZERO);
                id
            });
            v_to_g[i] = gi;
            g_norm[gi] = g_norm[gi] + p.mesh.normals[i];
        }
        let ng = g_pos.len();
        total_groups += ng;
        for gn in &mut g_norm {
            *gn = gn.norm_or(Vec3::ZERO);
        }

        let mut g_joints: Vec<[u16; 4]> = Vec::with_capacity(ng);
        let mut g_weights: Vec<[f32; 4]> = Vec::with_capacity(ng);
        let mut cands: Vec<(f32, f32, usize)> = Vec::with_capacity(64); // (eff_dist, raw_dist, src_idx)
        let mut accum: Vec<(u16, f32)> = Vec::with_capacity(16);

        for gi in 0..ng {
            let tp = g_pos[gi];
            let tn = g_norm[gi];
            let has_tn = tn.len_sq() > 1e-6;
            let (gx, gy, gz) = cell_key(tp);
            cands.clear();
            let mut kth_eff = f32::INFINITY;

            for rad in 0..=4i32 {
                if cands.len() >= k && (rad as f32 - 1.0).max(0.0) * cell > kth_eff * 1.15 {
                    break;
                }
                for dz in -rad..=rad {
                    for dy in -rad..=rad {
                        for dx in -rad..=rad {
                            if rad > 0 && dx.abs() < rad && dy.abs() < rad && dz.abs() < rad {
                                continue;
                            }
                            if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                                for &si in bucket {
                                    let sv = &src_verts[si];
                                    let raw_d = tp.dist(sv.pos);
                                    let eff_d = if has_tn && sv.norm.len_sq() > 1e-6 && tn.dot(sv.norm) < -0.25 {
                                        raw_d * 2.2
                                    } else {
                                        raw_d
                                    };
                                    cands.push((eff_d, raw_d, si));
                                }
                            }
                        }
                    }
                }
                if cands.len() >= k {
                    cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    kth_eff = cands[k - 1].0;
                }
            }
            if cands.len() < k || 4.0 * cell < kth_eff {
                cands.clear();
                for (si, sv) in src_verts.iter().enumerate() {
                    let raw_d = tp.dist(sv.pos);
                    let eff_d = if has_tn && sv.norm.len_sq() > 1e-6 && tn.dot(sv.norm) < -0.25 {
                        raw_d * 2.2
                    } else {
                        raw_d
                    };
                    cands.push((eff_d, raw_d, si));
                }
            }
            cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            cands.truncate(k);

            let d_min = cands[0].0;
            let raw_min = cands[0].1;
            sum_dist += raw_min as f64;
            if raw_min > worst_dist {
                worst_dist = raw_min;
            }
            if let Some(md) = max_dist {
                if raw_min > md {
                    far_verts += 1;
                }
            }

            let eps = (d_min * 0.35).max(diag * 0.002).max(1e-4);
            let inv_eps = 1.0 / eps;
            accum.clear();
            for &(eff_d, _, si) in &cands {
                // Scale-invariant dimensionless IDW weight (immune to 1/d^2 underflow on mm/cm or huge scenes!)
                let d_norm = eff_d * inv_eps;
                let idw = 1.0 / (d_norm * d_norm + 1.0);
                let sv = &src_verts[si];
                for m in 0..4 {
                    let bw = sv.weights[m];
                    if bw <= 1e-6 { continue; }
                    let bj = sv.joints[m];
                    if let Some(slot) = accum.iter_mut().find(|x| x.0 == bj) {
                        slot.1 += bw * idw;
                    } else {
                        accum.push((bj, bw * idw));
                    }
                }
            }
            let (jj, ww) = pack_top4(&mut accum);
            g_joints.push(jj);
            g_weights.push(ww);
        }

        // Optional topological Laplacian smoothing on welded vertex groups
        if sm_iters > 0 && ng > 1 {
            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); ng];
            for &[a, b, c] in &p.mesh.indices {
                let ga = v_to_g[a as usize];
                let gb = v_to_g[b as usize];
                let gc = v_to_g[c as usize];
                for (u, v) in [(ga, gb), (gb, gc), (gc, ga)] {
                    if u != v {
                        if !adj[u].contains(&v) { adj[u].push(v); }
                        if !adj[v].contains(&u) { adj[v].push(u); }
                    }
                }
            }
            for _ in 0..sm_iters {
                let prev_j = g_joints.clone();
                let prev_w = g_weights.clone();
                for gi in 0..ng {
                    if adj[gi].is_empty() { continue; }
                    accum.clear();
                    for m in 0..4 {
                        if prev_w[gi][m] > 1e-6 {
                            accum.push((prev_j[gi][m], prev_w[gi][m] * 0.5));
                        }
                    }
                    let inv_deg = 0.5 / adj[gi].len() as f32;
                    for &nb_g in &adj[gi] {
                        for m in 0..4 {
                            let bw = prev_w[nb_g][m];
                            if bw <= 1e-6 { continue; }
                            let bj = prev_j[nb_g][m];
                            if let Some(slot) = accum.iter_mut().find(|x| x.0 == bj) {
                                slot.1 += bw * inv_deg;
                            } else {
                                accum.push((bj, bw * inv_deg));
                            }
                        }
                    }
                    let (jj, ww) = pack_top4(&mut accum);
                    g_joints[gi] = jj;
                    g_weights[gi] = ww;
                }
            }
        }

        p.mesh.skin_joints.clear();
        p.mesh.skin_weights.clear();
        p.mesh.skin_joints.reserve(nv);
        p.mesh.skin_weights.reserve(nv);
        for i in 0..nv {
            let gi = v_to_g[i];
            let jj = g_joints[gi];
            let ww = g_weights[gi];
            for m in 0..4 {
                if ww[m] > 0.01 {
                    bones_used.insert(jj[m]);
                }
            }
            p.mesh.skin_joints.push(jj);
            p.mesh.skin_weights.push(ww);
        }
        total_transferred += nv;
    }
    if let Some(ref mut r) = scene.rig {
        for tname in targets {
            r.part_bindings.remove(tname);
        }
    }

    let mean_dist = if total_groups > 0 { (sum_dist / total_groups as f64) as f32 } else { 0.0 };
    let mut warnings: Vec<String> = Vec::new();
    if far_verts > 0 {
        if let Some(md) = max_dist {
            warnings.push(format!("{far_verts} vertex group(s) were farther than max_dist={md:.4} from source mesh (max={worst_dist:.4}); weights were still projected from nearest surface"));
        }
    }
    let mut used_names: Vec<String> = bones_used.iter()
        .filter_map(|&bi| scene.rig.as_ref().and_then(|r| r.bones.get(bi as usize)).map(|b| b.name.clone()))
        .collect();
    used_names.sort();

    let mut resp = json!({
        "ok": true,
        "cmd": "rig_transfer_weights",
        "affected": targets.len(),
        "transferred_verts": total_transferred,
        "sources": sources_used,
        "bones_used": used_names,
        "k": k,
        "smooth_iters": sm_iters,
        "mean_dist": (mean_dist * 10000.0).round() / 10000.0,
        "max_dist": (worst_dist * 10000.0).round() / 10000.0,
    });
    if !warnings.is_empty() {
        resp["warnings"] = json!(warnings);
    }
    Ok(resp)
}

/// Apply Linear Blend Skinning (with quaternion rotation blending for smooth volume preservation)
/// to produce a posed copy of `scene` ready for rendering or collision/floor QA!
pub fn evaluate_posed_scene(scene: &SceneData, pose: &BTreeMap<String, BonePose>) -> SceneData {
    let Some(ref rig) = scene.rig else {
        return scene.clone();
    };
    if pose.is_empty() || rig.bones.is_empty() {
        return scene.clone();
    }
    let xforms = compute_bone_transforms(rig, pose);
    let idx_map: HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let mut posed = scene.clone();

    for (name, part) in &mut posed.parts {
        let m = &mut part.mesh;
        let nv = m.positions.len();
        let preserve_target_n = !m.flat_shading
            && m.normal_blend > 1e-4
            && matches!(m.normal_target.as_str(), "ellipsoid" | "sphere");
        if m.skin_joints.len() == nv && m.skin_weights.len() == nv {
            if preserve_target_n { m.ensure_normals(); }
            let rest_normals = if preserve_target_n { Some(m.normals.clone()) } else { None };
            let mut posed_normals = if preserve_target_n { vec![Vec3::Y; nv] } else { Vec::new() };
            for i in 0..nv {
                let p0 = m.positions[i];
                let js = m.skin_joints[i];
                let ws = m.skin_weights[i];
                let mut acc = Vec3::ZERO;
                let mut nacc = Vec3::ZERO;
                let mut wsum = 0.0f32;
                let n0 = rest_normals.as_ref().map(|rn| rn[i]).unwrap_or(Vec3::Y);
                for k in 0..4 {
                    let wt = ws[k];
                    let bi = js[k] as usize;
                    if wt > 1e-5 && bi < xforms.len() {
                        acc += xforms[bi].transform_point(p0) * wt;
                        if preserve_target_n {
                            nacc += xforms[bi].transform_normal(n0) * wt;
                        }
                        wsum += wt;
                    }
                }
                if wsum > 1e-5 {
                    m.positions[i] = acc * (1.0 / wsum);
                    if preserve_target_n {
                        posed_normals[i] = nacc.norm_or(n0);
                    }
                } else if preserve_target_n {
                    posed_normals[i] = n0;
                }
            }
            m.compute_normals();
            if preserve_target_n {
                m.normals = posed_normals;
            }
        } else if let Some(bname) = rig.part_bindings.get(name) {
            if let Some(&bi) = idx_map.get(bname.as_str()) {
                let xf = xforms[bi];
                if preserve_target_n { m.ensure_normals(); }
                let posed_normals = if preserve_target_n {
                    Some(m.normals.iter().map(|&n0| xf.transform_normal(n0)).collect::<Vec<_>>())
                } else {
                    None
                };
                for p in &mut m.positions {
                    *p = xf.transform_point(*p);
                }
                m.compute_normals();
                if let Some(pn) = posed_normals {
                    m.normals = pn;
                }
            }
        }
    }
    // Sync posed bone world endpoints & sockets so skeleton overlays track animated limbs accurately without double-deforming!
    if let Some(ref mut prig) = posed.rig {
        for (i, b) in prig.bones.iter_mut().enumerate() {
            b.head = xforms[i].world_head.to_arr();
            b.tail = xforms[i].world_tail.to_arr();
        }
        for s in &mut prig.sockets {
            if let Some(&bi) = idx_map.get(s.bone.as_str()) {
                let xf = xforms[bi];
                let off = Vec3::from_arr(s.offset).mul_comp(xf.world_scale);
                s.offset = xf.delta_rot.rot_vec(off).to_arr();
                s.rot_deg = xf.delta_rot.mul(Quat::from_euler_xyz_deg(s.rot_deg)).norm().to_euler_xyz_deg();
            }
        }
    }
    posed.active_pose.clear();
    posed
}

/// Evaluate morph targets + skeletal pose into a deformed render copy (returns `None` if neither is active -> zero clone overhead!).
pub fn evaluate_scene_deforms(scene: &SceneData) -> Option<SceneData> {
    let has_morphs = scene.parts.values().any(|p| {
        !p.mesh.morph_targets.is_empty()
            && p.mesh.morph_weights.values().any(|&w| w.abs() > 1e-5)
    });
    let has_pose = scene.rig.as_ref().map(|r| !r.bones.is_empty()).unwrap_or(false)
        && !scene.active_pose.is_empty();
    if !has_morphs && !has_pose {
        return None;
    }
    let mut out = scene.clone();
    if has_morphs {
        for part in out.parts.values_mut() {
            let m = &mut part.mesh;
            let nv = m.positions.len();
            let mut changed = false;
            for (tname, &w) in &m.morph_weights {
                if w.abs() <= 1e-5 { continue; }
                if let Some(deltas) = m.morph_targets.get(tname) {
                    if deltas.len() == nv {
                        for i in 0..nv {
                            m.positions[i] += Vec3::from_arr(deltas[i]) * w;
                        }
                        changed = true;
                    }
                }
            }
            if changed {
                m.compute_normals();
            }
            // Clear baked morph weights so any downstream render_scene(&morphed) never double-applies blendshapes!
            m.morph_weights.clear();
        }
    }
    if has_pose {
        let pose = out.active_pose.clone();
        out = evaluate_posed_scene(&out, &pose);
    }
    Some(out)
}

/// Sample an `AnimClip` at time `t` (with cyclic wrap when `clip.looping`), returning interpolated `BonePose` per bone.
pub fn sample_clip_pose(clip: &AnimClip, time: f32) -> BTreeMap<String, BonePose> {
    let dur = clip.duration.max(1e-4);
    let t = if clip.looping {
        time.rem_euclid(dur)
    } else {
        time.clamp(0.0, dur)
    };
    let mut by_bone: BTreeMap<&str, Vec<&Keyframe>> = BTreeMap::new();
    for kf in &clip.keyframes {
        by_bone.entry(kf.bone.as_str()).or_default().push(kf);
    }
    let mut out = BTreeMap::new();
    for (bone, mut kfs) in by_bone {
        kfs.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(std::cmp::Ordering::Equal));
        if kfs.is_empty() { continue; }
        if kfs.len() == 1 {
            let k = kfs[0];
            out.insert(bone.to_string(), BonePose {
                rot_deg: k.rot_deg,
                rot_quat: Some(Quat::from_euler_xyz_deg(k.rot_deg).0),
                pos: k.pos.unwrap_or([0.0; 3]),
                scale: k.scale.unwrap_or([1.0; 3]),
            });
            continue;
        }
        // Find surrounding keyframes
        let mut i0 = 0usize;
        let mut i1 = 0usize;
        let mut alpha = 0.0f32;
        if t <= kfs[0].time {
            if clip.looping && kfs[0].time > 1e-4 && kfs[kfs.len() - 1].time < dur - 1e-4 {
                i0 = kfs.len() - 1;
                i1 = 0;
                let span = (dur - kfs[i0].time) + kfs[0].time;
                alpha = (((dur - kfs[i0].time) + t) / span.max(1e-5)).clamp(0.0, 1.0);
            } else {
                i0 = 0; i1 = 0;
            }
        } else if t >= kfs[kfs.len() - 1].time {
            if clip.looping && kfs[kfs.len() - 1].time < dur - 1e-4 {
                i0 = kfs.len() - 1;
                i1 = 0;
                let span = (dur - kfs[i0].time) + kfs[0].time;
                alpha = ((t - kfs[i0].time) / span.max(1e-5)).clamp(0.0, 1.0);
            } else {
                i0 = kfs.len() - 1; i1 = i0;
            }
        } else {
            for k in 0..kfs.len() - 1 {
                if t >= kfs[k].time && t <= kfs[k + 1].time {
                    i0 = k;
                    i1 = k + 1;
                    let span = (kfs[i1].time - kfs[i0].time).max(1e-5);
                    alpha = ((t - kfs[i0].time) / span).clamp(0.0, 1.0);
                    break;
                }
            }
        }
        let a = kfs[i0];
        let b = kfs[i1];
        // Shortest-arc quaternion SLERP + linear alpha (matches glTF LINEAR exactly, zero +/-180 spin & zero keyframe stutter!)
        let qa = Quat::from_euler_xyz_deg(a.rot_deg);
        let qb = Quat::from_euler_xyz_deg(b.rot_deg);
        let q = qa.slerp(qb, alpha);
        let lerp3 = |u: [f32; 3], v: [f32; 3]| -> [f32; 3] {
            [u[0] + (v[0] - u[0]) * alpha, u[1] + (v[1] - u[1]) * alpha, u[2] + (v[2] - u[2]) * alpha]
        };
        let rot = lerp3(a.rot_deg, b.rot_deg);
        let pos = lerp3(a.pos.unwrap_or([0.0; 3]), b.pos.unwrap_or([0.0; 3]));
        let scl = lerp3(a.scale.unwrap_or([1.0; 3]), b.scale.unwrap_or([1.0; 3]));
        out.insert(bone.to_string(), BonePose { rot_deg: rot, rot_quat: Some(q.0), pos, scale: scl });
    }
    out
}

/// Generate reliable, game-ready parametric animation cycles (`idle`, `walk`, `run`, `jump`, `wave`, `attack`, `celebrate`).
/// Produces cleanly looped, floor-respecting keyframes across all matching rig bones.
pub fn build_anim_preset(
    rig: &RigData,
    scene_opt: Option<&SceneData>,
    name: &str,
    kind: &str,
    duration_opt: Option<f32>,
    stride: f32,
    arm_swing: f32,
    bounce: f32,
    lean_deg: f32,
    fps: f32,
) -> AnimClip {
    let k = kind.to_ascii_lowercase();
    let has = |b: &str| rig.bones.iter().any(|x| x.name == b);
    let rig_h = {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for b in &rig.bones {
            lo = lo.min(b.head[1]).min(b.tail[1]);
            hi = hi.max(b.head[1]).max(b.tail[1]);
        }
        if lo.is_finite() && hi > lo { (hi - lo).max(0.01) } else { 1.8 }
    };
    // Scale all positional translations proportionally to rig height (1.8 m reference -> works from 5 cm miniatures to 50 m giants!)
    let rig_scale = (rig_h / 1.8).max(0.005);
    let is_quad = has("front_upper_L");
    // Measure rest-pose arm drop angle below horizontal (0° = T-pose, ~35-45° = A-pose, ~75-85° = hanging arms)
    // so walk/run/idle/jump/attack/celebrate NEVER jam A-pose hands into thighs or over-stretch shoulders!
    let rest_arm_drop_deg: f32 = if let Some(ua) = rig.bones.iter().find(|b| b.name == "upper_arm_L") {
        let d = Vec3::from_arr(ua.tail) - Vec3::from_arr(ua.head);
        (-d.y).atan2(d.x.abs().max(1e-4)).to_degrees().clamp(-45.0, 88.0)
    } else {
        0.0
    };
    let rel_drop = |target_deg: f32| -> f32 { (target_deg - rest_arm_drop_deg).clamp(-12.0, 62.0) };
    let rel_raise = |target_elev_deg: f32, max_delta: f32| -> f32 {
        (target_elev_deg + rest_arm_drop_deg).clamp(18.0, max_delta)
    };
    let dur = duration_opt.unwrap_or(match k.as_str() {
        "idle" => 2.0,
        "walk" => 1.0,
        "run" => 0.65,
        "jump" => 0.9,
        "wave" => 1.4,
        "attack" => 0.6,
        "celebrate" => 1.2,
        _ => 1.0,
    }).max(0.2);
    let looping = matches!(k.as_str(), "idle" | "walk" | "run" | "wave" | "celebrate");
    let steps = if k == "walk" { 16usize } else { 12usize };
    let mut kfs: Vec<Keyframe> = Vec::new();

    let mut push = |t: f32, bone: &str, rot_deg: [f32; 3], pos: Option<[f32; 3]>| {
        if has(bone) {
            kfs.push(Keyframe { time: t, bone: bone.to_string(), rot_deg, pos, scale: None });
        }
    };

    for i in 0..=steps {
        let u = i as f32 / steps as f32;
        let t = u * dur;
        let ph = u * std::f32::consts::TAU;
        let s1 = ph.sin();
        let c1 = ph.cos();
        let s2 = (ph * 2.0).sin();
        let c2 = (ph * 2.0).cos();

        match k.as_str() {
            "idle" => {
                // Breathing & subtle posture sway with feet firmly planted on the floor (0.0 cm vertical lift!)
                push(t, "hips", [0.0, s1 * 2.0, 0.0], Some([0.0, 0.0, 0.0]));
                push(t, "spine", [s1 * 2.4 * bounce.clamp(0.4, 2.0), 0.0, 0.0], None);
                push(t, "chest", [s1 * 3.0 * bounce.clamp(0.4, 2.0), -s1 * 1.5, 0.0], None);
                push(t, "head", [-s1 * 2.0, c1 * 3.5, s1 * 1.5], None);
                let idle_drop = rel_drop(52.0);
                push(t, "upper_arm_L", [0.0, -5.0, -idle_drop - s1 * 3.0], None);
                push(t, "upper_arm_R", [0.0,  5.0,  idle_drop + s1 * 3.0], None);
                push(t, "lower_arm_L", [0.0, -14.0, -4.0], None);
                push(t, "lower_arm_R", [0.0,  14.0,  4.0], None);
                // Quadruped tail wag & gentle head/ear breathing
                push(t, "tail_0", [s1 * 6.0, c1 * 18.0, 0.0], None);
                push(t, "tail_1", [s1 * 8.0, (ph - 0.6).cos() * 24.0, 0.0], None);
                for b in &rig.bones {
                    if b.name.contains("hat") || b.name.contains("pet") || b.name.contains("float") {
                        push(t, &b.name, [s1 * 4.0, c1 * 5.0, s1 * 3.0], Some([0.0, s1 * 0.035 * rig_scale, 0.0]));
                    }
                }
            }
            "walk" | "run" => {
                let is_run = k == "run";
                let leg_amp = if is_run { 42.0 * stride } else { 25.0 * stride };
                let knee_amp = if is_run { 68.0 * stride } else { 36.0 * stride };
                let arm_amp = if is_run { 42.0 * arm_swing } else { 24.0 * arm_swing };
                let hip_lift = (if is_run { 0.055 } else { 0.025 }) * bounce * rig_scale;
                let fwd_lean = if lean_deg.abs() > 0.1 { lean_deg } else if is_run { 14.0 } else { 4.5 };

                // For walk, hips Y is solved analytically via exact FK stance-foot grounding below (0.0 initially);
                // for run, include natural flight-phase lift proportional to rig height!
                let hip_y = if is_run {
                    let base_clear = if is_quad { 0.095 } else { 0.022 } * rig_scale;
                    ((1.0 - c2) * 0.5) * hip_lift + base_clear
                } else {
                    0.0
                };
                if is_quad {
                    let q_pitch = if is_run { -c1 * 5.0 } else { 0.0 };
                    let s_pitch = if is_run { c1 * 6.0 } else { 0.0 };
                    push(t, "hips", [q_pitch, s1 * 4.0, c1 * 2.5], Some([0.0, hip_y, 0.0]));
                    push(t, "spine", [s_pitch, -s1 * 4.0, 0.0], None);
                    push(t, "chest", [s_pitch * 0.4, -s1 * 5.0, 0.0], None);
                    push(t, "head", [-s_pitch * 0.5 + s2 * 2.0, s1 * 3.0, 0.0], None);
                } else {
                    push(t, "hips", [fwd_lean * 0.3, s1 * (if is_run { 10.0 } else { 6.0 }), c1 * 3.0], Some([0.0, hip_y, 0.0]));
                    push(t, "spine", [fwd_lean * 0.4, -s1 * 6.0, 0.0], None);
                    push(t, "chest", [fwd_lean * 0.3, -s1 * (if is_run { 12.0 } else { 7.0 }), 0.0], None);
                    push(t, "head", [-fwd_lean * 0.5 + s2 * 2.5, s1 * 3.0, 0.0], None);
                }

                // EXACT right-hand rule for -Y downward leg bones facing +Z:
                //   rx < 0 tilts -Y leg FORWARD (+Z)
                //   rx > 0 tilts -Y leg BACKWARD (-Z) -> natural anatomical knee bend!
                let l_hip = -s1 * leg_amp;
                let r_hip =  s1 * leg_amp;
                // Knee bends BACKWARD (+X) during swing phase (c1 > 0 for L leg swinging fwd, c1 < 0 for R leg!)
                let l_knee = ((0.5 + 0.5 * c1).powf(1.4)) * knee_amp;
                let r_knee = ((0.5 - 0.5 * c1).powf(1.4)) * knee_amp;
                push(t, "upper_leg_L", [l_hip, 0.0, 0.0], None);
                push(t, "lower_leg_L", [l_knee, 0.0, 0.0], None);
                push(t, "foot_L", [(-(l_hip + l_knee) * 0.45).clamp(-20.0, 25.0), 0.0, 0.0], None);

                push(t, "upper_leg_R", [r_hip, 0.0, 0.0], None);
                push(t, "lower_leg_R", [r_knee, 0.0, 0.0], None);
                push(t, "foot_R", [(-(r_hip + r_knee) * 0.45).clamp(-20.0, 25.0), 0.0, 0.0], None);

                // Arms swing opposite to legs using Y rotation (q = qz * qy * qx):
                //   left arm (+X): -Y swings FORWARD (+Z), +Y swings BACKWARD (-Z); elbow bends FORWARD via -Y!
                //   right arm (-X): +Y swings FORWARD (+Z), -Y swings BACKWARD (-Z); elbow bends FORWARD via +Y!
                // Rest-pose-aware arm drop: keeps hands swinging cleanly OUTSIDE thighs for T-pose, A-pose, AND hanging rigs!
                let arm_drop = rel_drop(if is_run { 62.0 } else { 56.0 });
                let base_elbow = if is_run { 62.0 } else { 20.0 };
                let dyn_elbow = if is_run { 22.0 } else { 14.0 };
                push(t, "upper_arm_L", [0.0,  s1 * arm_amp, -arm_drop], None);
                push(t, "lower_arm_L", [0.0, -(base_elbow + (-s1).max(0.0) * dyn_elbow), 0.0], None);
                push(t, "upper_arm_R", [0.0,  s1 * arm_amp,  arm_drop], None);
                push(t, "lower_arm_R", [0.0,  (base_elbow +  s1.max(0.0) * dyn_elbow), 0.0], None);

                // Quadruped gait: diagonal trot for walk (front_L + back_R together), bounding gallop for run!
                if is_quad {
                    if is_run {
                        let fg = -s1 * leg_amp;
                        let bg = -(ph - 1.2).sin() * leg_amp;
                        let fk = ((0.5 + 0.5 * c1).powf(1.3)) * knee_amp * 0.75;
                        let bk = ((0.5 + 0.5 * (ph - 1.2).cos()).powf(1.3)) * knee_amp * 0.75;
                        push(t, "front_upper_L", [fg, 0.0, 0.0], None);
                        push(t, "front_lower_L", [fk, 0.0, 0.0], None);
                        push(t, "front_upper_R", [-(ph - 0.35).sin() * leg_amp, 0.0, 0.0], None);
                        push(t, "front_lower_R", [((0.5 + 0.5 * (ph - 0.35).cos()).powf(1.3)) * knee_amp * 0.75, 0.0, 0.0], None);
                        push(t, "back_upper_L", [bg, 0.0, 0.0], None);
                        push(t, "back_lower_L", [bk, 0.0, 0.0], None);
                        push(t, "back_upper_R", [-(ph - 1.55).sin() * leg_amp, 0.0, 0.0], None);
                        push(t, "back_lower_R", [((0.5 + 0.5 * (ph - 1.55).cos()).powf(1.3)) * knee_amp * 0.75, 0.0, 0.0], None);
                    } else {
                        // Diagonal trot: front_L + back_R move forward together, front_R + back_L opposite!
                        push(t, "front_upper_L", [l_hip, 0.0, 0.0], None);
                        push(t, "front_lower_L", [l_knee * 0.85, 0.0, 0.0], None);
                        push(t, "back_upper_R", [l_hip, 0.0, 0.0], None);
                        push(t, "back_lower_R", [l_knee * 0.85, 0.0, 0.0], None);
                        push(t, "front_upper_R", [r_hip, 0.0, 0.0], None);
                        push(t, "front_lower_R", [r_knee * 0.85, 0.0, 0.0], None);
                        push(t, "back_upper_L", [r_hip, 0.0, 0.0], None);
                        push(t, "back_lower_L", [r_knee * 0.85, 0.0, 0.0], None);
                    }
                    push(t, "tail_0", [s2 * 6.0, s1 * 16.0, 0.0], None);
                    push(t, "tail_1", [s2 * 8.0, (ph - 0.5).sin() * 22.0, 0.0], None);
                }

                for b in &rig.bones {
                    if b.name.contains("hat") || b.name.contains("pet") || b.name.contains("float") {
                        push(t, &b.name, [fwd_lean * 0.5, s1 * 6.0, c1 * 4.0], Some([0.0, hip_y * 1.4, -0.02 * rig_scale]));
                    }
                }
            }
            "jump" => {
                // Anticipation crouch (0..0.22), launch & airborne arc (0.22..0.76), landing recovery (0.76..1.0)
                let (hy, crouch, leg_tuck, arm_up) = if u < 0.22 {
                    let q = (u / 0.22) * std::f32::consts::PI;
                    (q.sin() * 0.020 * rig_scale, q.sin() * 24.0, 0.0, -15.0 * q.sin())
                } else if u < 0.76 {
                    let q = (u - 0.22) / 0.54;
                    let arc = (q * std::f32::consts::PI).sin();
                    (arc * 0.42 * bounce * rig_scale, 0.0, arc * 42.0, arc * 85.0)
                } else {
                    let q = ((u - 0.76) / 0.24) * std::f32::consts::PI;
                    (q.sin() * 0.018 * rig_scale, q.sin() * 20.0, 0.0, -10.0 * q.sin())
                };
                if is_quad {
                    // Quadruped pounce: coil hindquarters slightly back (-X) instead of nose-diving front shoulders into floor!
                    let q_hy = hy + (crouch / 24.0) * 0.025 * rig_scale;
                    push(t, "hips", [-crouch * 0.30, 0.0, 0.0], Some([0.0, q_hy, 0.0]));
                    push(t, "spine", [-crouch * 0.15, 0.0, 0.0], None);
                    push(t, "neck", [crouch * 0.35, 0.0, 0.0], None);
                    push(t, "head", [crouch * 0.15, 0.0, 0.0], None);
                    push(t, "front_upper_L", [-(crouch * 0.55 + leg_tuck * 0.95), 0.0, 0.0], None);
                    push(t, "front_lower_L", [crouch * 1.10 + leg_tuck * 0.95, 0.0, 0.0], None);
                    push(t, "front_upper_R", [-(crouch * 0.55 + leg_tuck * 0.95), 0.0, 0.0], None);
                    push(t, "front_lower_R", [crouch * 1.10 + leg_tuck * 0.95, 0.0, 0.0], None);
                    push(t, "back_upper_L", [leg_tuck * 0.85 - crouch * 0.45, 0.0, 0.0], None);
                    push(t, "back_lower_L", [crouch * 1.25 + leg_tuck * 0.45, 0.0, 0.0], None);
                    push(t, "back_upper_R", [leg_tuck * 0.85 - crouch * 0.45, 0.0, 0.0], None);
                    push(t, "back_lower_R", [crouch * 1.25 + leg_tuck * 0.45, 0.0, 0.0], None);
                    push(t, "tail_0", [leg_tuck * 0.4 - crouch * 0.3, 0.0, 0.0], None);
                    push(t, "tail_1", [leg_tuck * 0.5, 0.0, 0.0], None);
                } else {
                    push(t, "hips", [crouch * 0.4, 0.0, 0.0], Some([0.0, hy, 0.0]));
                    push(t, "chest", [crouch * 0.5, 0.0, 0.0], None);
                    // Thighs flex FORWARD (-X), knees bend BACKWARD (+X), ankles counter-pitch flat during crouch!
                    let ul_l = -(crouch + leg_tuck * 0.7);
                    let ll_l = crouch * 1.6 + leg_tuck * 1.1;
                    let ul_r = -(crouch + leg_tuck * 0.5);
                    let ll_r = crouch * 1.6 + leg_tuck * 0.9;
                    push(t, "upper_leg_L", [ul_l, 0.0, 4.0], None);
                    push(t, "lower_leg_L", [ll_l, 0.0, 0.0], None);
                    push(t, "foot_L", [(-(crouch * 0.4 + ul_l + ll_l) * 0.85).clamp(-35.0, 20.0), 0.0, 0.0], None);
                    push(t, "upper_leg_R", [ul_r, 0.0, -4.0], None);
                    push(t, "lower_leg_R", [ll_r, 0.0, 0.0], None);
                    push(t, "foot_R", [(-(crouch * 0.4 + ul_r + ll_r) * 0.85).clamp(-35.0, 20.0), 0.0, 0.0], None);
                    let jump_drop = rel_drop(52.0);
                    let jump_up = (arm_up * arm_swing).min(rel_raise(35.0, 76.0));
                    push(t, "upper_arm_L", [0.0, -14.0, -jump_drop + jump_up], None);
                    push(t, "lower_arm_L", [0.0, -28.0, 0.0], None);
                    push(t, "upper_arm_R", [0.0,  14.0,  jump_drop - jump_up], None);
                    push(t, "lower_arm_R", [0.0,  28.0, 0.0], None);
                }
            }
            "wave" => {
                let wave = (ph * 2.0).sin() * 24.0 * arm_swing;
                let wave_raise = rel_raise(38.0, 92.0);
                let rest_r_drop = rel_drop(54.0);
                push(t, "hips", [0.0, 5.0, 0.0], Some([0.0, 0.0, 0.0]));
                push(t, "chest", [0.0, -6.0, -4.0], None);
                push(t, "head", [0.0, 4.0, 6.0 + s1 * 4.0], None);
                push(t, "upper_arm_L", [0.0, -12.0, wave_raise], None);
                push(t, "lower_arm_L", [0.0, -22.0, 28.0 + wave], None);
                push(t, "hand_L", [0.0, 0.0, wave * 0.5], None);
                push(t, "upper_arm_R", [0.0, 8.0, rest_r_drop], None);
                push(t, "lower_arm_R", [0.0, 16.0, 0.0], None);
                push(t, "tail_0", [10.0, wave * 1.2, 0.0], None);
                push(t, "tail_1", [12.0, wave * 1.5, 0.0], None);
            }
            "attack" => {
                if is_quad {
                    // Quadruped paw swipe + bite lunge: rear chest gently so front shoulders stay ABOVE ground!
                    let (rear, swipe_up, swipe_bend, bite, lift) = if u < 0.34 {
                        let q = (u / 0.34).powf(0.85);
                        (-12.0 * q, -32.0 * q, 72.0 * q, -12.0 * q, 0.065 * q)
                    } else if u < 0.60 {
                        let q = (u - 0.34) / 0.26;
                        let s = q * q * (3.0 - 2.0 * q);
                        (-12.0 + 10.0 * s, -32.0 - 30.0 * s, 72.0 - 48.0 * s, -12.0 + 28.0 * s, 0.065 - 0.015 * s)
                    } else {
                        let q = (u - 0.60) / 0.40;
                        let r = 1.0 - q;
                        (-2.0 * r, -62.0 * r, 24.0 * r, 16.0 * r, 0.050 * r)
                    };
                    push(t, "hips", [rear * 0.5, 0.0, 0.0], Some([0.0, lift * rig_scale, 0.0]));
                    push(t, "spine", [rear * 0.5, 0.0, 0.0], None);
                    push(t, "neck", [bite * 0.8, 0.0, 0.0], None);
                    push(t, "head", [bite * 0.6, 0.0, 0.0], None);
                    // Striking front-left paw raises high & slashes forward cleanly above floor
                    push(t, "front_upper_L", [swipe_up * arm_swing, 0.0, 0.0], None);
                    push(t, "front_lower_L", [swipe_bend, 0.0, 0.0], None);
                    // Planted support legs counter-pitch gently to stay level above floor
                    push(t, "front_upper_R", [-rear * 0.5, 0.0, 0.0], None);
                    push(t, "front_lower_R", [(-rear).max(0.0) * 1.4, 0.0, 0.0], None);
                    push(t, "back_upper_L", [-rear * 0.4, 0.0, 0.0], None);
                    push(t, "back_lower_L", [(-rear).max(0.0) * 1.2, 0.0, 0.0], None);
                    push(t, "back_upper_R", [-rear * 0.4, 0.0, 0.0], None);
                    push(t, "back_lower_R", [(-rear).max(0.0) * 1.2, 0.0, 0.0], None);
                    push(t, "tail_0", [12.0, bite * 0.8, 0.0], None);
                    push(t, "tail_1", [14.0, bite * 1.0, 0.0], None);
                } else {
                    // Clear, extended overhead-to-forward strike (honors stride, arm_swing, and lean!):
                    let lean_bias = lean_deg;
                    let (twist, lean, arm_lift, arm_yaw, elbow_bend, step_f) = if u < 0.32 {
                        let q = (u / 0.32).powf(0.85);
                        (28.0 * q, (-8.0 + lean_bias * 0.4) * q, 72.0 * q, 34.0 * q, 64.0 * q, 0.2 * stride * q)
                    } else if u < 0.58 {
                        let q = (u - 0.32) / 0.26;
                        let s = q * q * (3.0 - 2.0 * q);
                        (28.0 - 64.0 * s, (-8.0 + lean_bias * 0.4) + (24.0 + lean_bias * 0.6) * s, 72.0 - 22.0 * s, 34.0 - 90.0 * s, 64.0 - 54.0 * s, (0.2 + 0.8 * s) * stride)
                    } else {
                        let q = (u - 0.58) / 0.42;
                        let r = 1.0 - q;
                        (-36.0 * r, (16.0 + lean_bias) * r, 50.0 * r, -56.0 * r, 10.0 * r, 1.0 * stride * r)
                    };
                    push(t, "hips", [lean * 0.35, twist * 0.35, 0.0], Some([0.0, 0.015 * rig_scale, step_f * 0.04 * rig_scale]));
                    push(t, "spine", [lean * 0.30, twist * 0.30, 0.0], None);
                    push(t, "chest", [lean * 0.45, twist * 0.45, 0.0], None);
                    push(t, "head", [-lean * 0.45, -twist * 0.65, 0.0], None);
                    // Striking arm (+X = L): clear extended forward strike bounded cleanly for continuous clay & rigid rigs!
                    let atk_scale = (rel_raise(28.0, 68.0) / 72.0).clamp(0.65, 1.0);
                    push(t, "upper_arm_L", [0.0, arm_yaw * arm_swing * 0.85, arm_lift * arm_swing * atk_scale], None);
                    push(t, "lower_arm_L", [0.0, -elbow_bend, 6.0 * (arm_lift / 72.0)], None);
                    // Guard arm (-X = R): pulls back & bent in defensive guard
                    let guard_drop = rel_drop(52.0);
                    push(t, "upper_arm_R", [0.0, -18.0 + (-twist).max(0.0) * 0.3, guard_drop], None);
                    push(t, "lower_arm_R", [0.0, 58.0, 0.0], None);
                    // Combat lunge stance (front leg forward -X, knee bent back +X)
                    push(t, "upper_leg_L", [-18.0 * step_f, 0.0, 0.0], None);
                    push(t, "lower_leg_L", [22.0 * step_f, 0.0, 0.0], None);
                    push(t, "upper_leg_R", [14.0 * step_f, 0.0, 0.0], None);
                    push(t, "lower_leg_R", [14.0 * step_f, 0.0, 0.0], None);
                }
            }
            _ => {
                // celebrate: energetic bounce + both arms raised!
                let hop = ((1.0 - c2) * 0.5) * 0.14 * bounce * rig_scale;
                push(t, "hips", [0.0, s1 * 12.0, 0.0], Some([0.0, hop, 0.0]));
                push(t, "chest", [-6.0, -s1 * 10.0, s1 * 5.0], None);
                push(t, "head", [-8.0 + s2 * 5.0, 0.0, s1 * 8.0], None);
                let cel_base = rel_raise(44.0, 92.0);
                let cel_swing = (12.0 * arm_swing).min(16.0);
                push(t, "upper_arm_L", [0.0, -10.0,  cel_base + s2 * cel_swing], None);
                push(t, "lower_arm_L", [0.0, -18.0, 0.0], None);
                push(t, "upper_arm_R", [0.0,  10.0, -cel_base - s2 * cel_swing], None);
                push(t, "lower_arm_R", [0.0,  18.0, 0.0], None);
                push(t, "upper_leg_L", [-s2.max(0.0) * 18.0, 0.0, 5.0], None);
                push(t, "lower_leg_L", [s2.max(0.0) * 28.0, 0.0, 0.0], None);
                push(t, "upper_leg_R", [-(-s2).max(0.0) * 18.0, 0.0, -5.0], None);
                push(t, "lower_leg_R", [(-s2).max(0.0) * 28.0, 0.0, 0.0], None);
                if is_quad {
                    push(t, "tail_0", [16.0, s1 * 28.0, 0.0], None);
                    push(t, "tail_1", [20.0, (ph - 0.4).sin() * 34.0, 0.0], None);
                }
            }
        }
    }

    let mut clip = AnimClip {
        name: name.to_string(),
        duration: dur,
        fps: fps.clamp(6.0, 120.0),
        looping,
        keyframes: kfs,
    };

    // Exact FK stance-foot grounding for `walk`: drops hips naturally on max-stride contact frames
    // and lifts back on passing frames so the stance foot stays planted on the floor with 0 hover & 0 clip!
    if k == "walk" {
        let mut rest_min_y = f32::INFINITY;
        let bound_parts_exist = scene_opt.map(|sc| {
            let fl: Vec<String> = rig.floating_parts.iter().map(|s| s.to_ascii_lowercase()).collect();
            let mut found = false;
            for (pn, p) in &sc.parts {
                if !p.visible || p.mesh.is_empty() { continue; }
                if is_env_or_float_part(pn, &p.group) || fl.iter().any(|f| f == &pn.to_ascii_lowercase()) { continue; }
                if rig.part_bindings.contains_key(pn) || !p.mesh.skin_joints.is_empty() {
                    rest_min_y = rest_min_y.min(p.mesh.bbox().min.y);
                    found = true;
                }
            }
            found
        }).unwrap_or(false);

        if !bound_parts_exist {
            for b in &rig.bones {
                rest_min_y = rest_min_y.min(b.head[1]).min(b.tail[1]);
            }
        }

        if rest_min_y.is_finite() {
            let fl: Vec<String> = rig.floating_parts.iter().map(|s| s.to_ascii_lowercase()).collect();
            let eval_min_y = |pose: &BTreeMap<String, BonePose>| -> f32 {
                if let (true, Some(sc)) = (bound_parts_exist, scene_opt) {
                    let posed = evaluate_posed_scene(sc, pose);
                    let mut mn = f32::INFINITY;
                    for (pn, p) in &posed.parts {
                        if !p.visible || p.mesh.is_empty() { continue; }
                        if is_env_or_float_part(pn, &p.group) || fl.iter().any(|f| f == &pn.to_ascii_lowercase()) { continue; }
                        if rig.part_bindings.contains_key(pn) || !p.mesh.skin_joints.is_empty() {
                            mn = mn.min(p.mesh.bbox().min.y);
                        }
                    }
                    mn
                } else {
                    let xfs = compute_bone_transforms(rig, pose);
                    let mut mn = f32::INFINITY;
                    for xf in &xfs {
                        mn = mn.min(xf.world_head.y).min(xf.world_tail.y);
                    }
                    mn
                }
            };

            let mut step_dy = vec![0.0f32; steps + 1];
            for i in 0..=steps {
                let t = (i as f32 / steps as f32) * dur;
                let mut pose = sample_clip_pose(&clip, t);
                if let Some(hp) = pose.get_mut("hips") {
                    hp.pos[1] = 0.0;
                }
                let cur_mn = eval_min_y(&pose);
                if cur_mn.is_finite() {
                    step_dy[i] = rest_min_y - cur_mn + 0.0025 * rig_scale;
                }
            }
            // Enforce exact loop seam parity (frame 0 == frame steps)
            step_dy[steps] = step_dy[0];

            let mut hip_idx = 0usize;
            for kf in &mut clip.keyframes {
                if kf.bone == "hips" && hip_idx <= steps {
                    let dy = step_dy[hip_idx];
                    if let Some(ref mut p) = kf.pos {
                        p[1] = dy;
                    } else {
                        kf.pos = Some([0.0, dy, 0.0]);
                    }
                    hip_idx += 1;
                }
            }
        }
    }

    clip
}

/// Automated 3D animation QA across every frame of a clip:
/// detects floor penetration, floating cycles, loop seam pops, extreme joint angles, and limb self-clipping!
pub fn diagnose_animation(
    scene: &SceneData,
    clip: &AnimClip,
    floor_y: f32,
) -> (Vec<Value>, BTreeMap<usize, Vec<String>>) {
    let mut diags: Vec<Value> = Vec::new();
    let mut frame_flags: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let Some(ref rig) = scene.rig else {
        diags.push(json!({ "severity": "error", "code": "NO_RIG", "message": "scene has no rig" }));
        return (diags, frame_flags);
    };
    let total_frames = ((clip.duration * clip.fps).round() as usize).clamp(4, 120);
    let floating_set: Vec<String> = rig.floating_parts.iter().map(|s| s.to_ascii_lowercase()).collect();
    let is_static_or_float = |pname: &str, grp: &str| -> bool {
        let l = pname.to_ascii_lowercase();
        floating_set.iter().any(|f| f == &l) || is_env_or_float_part(pname, grp)
    };

    // Pre-apply any active morph targets so floor & clip diagnostics see the exact morphed silhouette!
    let mut base_morphed = scene.clone();
    base_morphed.active_pose.clear();
    let morphed_scene = evaluate_scene_deforms(&base_morphed).unwrap_or(base_morphed);

    // Measure true character height `char_h` from bound parts & rig bones so ALL QA tolerances scale cleanly
    // from 10 cm figurines to 50 m mechs/giants!
    let mut bound_bb = Aabb::empty();
    for (n, p) in &morphed_scene.parts {
        if !p.visible || p.mesh.is_empty() { continue; }
        if rig.part_bindings.contains_key(n) || !p.mesh.skin_joints.is_empty() {
            bound_bb = bound_bb.union(&p.mesh.bbox());
        }
    }
    let rig_h = {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for b in &rig.bones {
            lo = lo.min(b.head[1]).min(b.tail[1]);
            hi = hi.max(b.head[1]).max(b.tail[1]);
        }
        if lo.is_finite() && hi > lo { hi - lo } else { 1.8 }
    };
    let char_h = if bound_bb.is_valid() {
        (bound_bb.max.y - floor_y).max(bound_bb.size().y).max(rig_h).max(0.01)
    } else {
        rig_h.max(0.01)
    };
    // Proportional QA tolerances (0.8% floor penetration, 2.8% floating cycle, 1.8% loop pos seam, etc.)
    let floor_tol = (char_h * 0.008).max(0.0015);
    let float_tol = (char_h * 0.028).max(0.005);
    let pos_seam_tol = (char_h * 0.018).max(0.004);
    let leg_clip_xz = (char_h * 0.020).max(0.004);
    let leg_clip_y = (char_h * 0.022).max(0.004);
    let rest_touch_tol = (char_h * 0.007).max(0.0015);
    let detach_chain_tol = (char_h * 0.078).max(0.014);
    let detach_strict_tol = (char_h * 0.036).max(0.006);

    // 0) UNBOUND_PARTS QA: warn clearly if non-environment body parts have no bone binding and stay frozen!
    // Disconnected side props outside the bound trunk column (e.g. intentional floating companion helmet on a legacy rig)
    // are reported as informational only (`severity: "info"`) so they never fail QA.
    let full_scene_bb = morphed_scene.bbox(None);
    let full_scene_sz = full_scene_bb.size();
    let bound_cx = if bound_bb.is_valid() { (bound_bb.min.x + bound_bb.max.x) * 0.5 } else { 0.0 };
    let bound_core_half_w = if bound_bb.is_valid() {
        (bound_bb.size().x * 0.24).min(char_h * 0.18).max(char_h * 0.10)
    } else {
        char_h * 0.18
    };
    let mut unbound_body_parts: Vec<String> = Vec::new();
    let mut unbound_side_props: Vec<String> = Vec::new();
    for (n, p) in &morphed_scene.parts {
        if !p.visible || p.mesh.is_empty() { continue; }
        if rig.part_bindings.contains_key(n) || !p.mesh.skin_joints.is_empty() { continue; }
        if is_env_or_float_part(n, &p.group) { continue; }
        let pbb = p.mesh.bbox();
        let psz = pbb.size();
        let is_wide_slab = psz.x > full_scene_sz.x * 0.45 && psz.z > full_scene_sz.z * 0.45
            && psz.x > psz.y * 2.4 && psz.z > psz.y * 2.4;
        if is_wide_slab { continue; }
        let in_floating = floating_set.iter().any(|f| f == &n.to_ascii_lowercase());
        if in_floating { continue; }
        let c = pbb.center();
        let is_side_floating = bound_bb.is_valid() && (c.x - bound_cx).abs() > bound_core_half_w * 1.15 && {
            let mut min_g = f32::INFINITY;
            for (bn, bp) in &morphed_scene.parts {
                if rig.part_bindings.contains_key(bn) || !bp.mesh.skin_joints.is_empty() {
                    let b = bp.mesh.bbox();
                    let dx = (pbb.min.x - b.max.x).max(b.min.x - pbb.max.x).max(0.0);
                    let dy = (pbb.min.y - b.max.y).max(b.min.y - pbb.max.y).max(0.0);
                    let dz = (pbb.min.z - b.max.z).max(b.min.z - pbb.max.z).max(0.0);
                    min_g = min_g.min((dx * dx + dy * dy + dz * dz).sqrt());
                }
            }
            min_g > char_h * 0.015
        };
        if is_side_floating {
            unbound_side_props.push(n.clone());
        } else {
            unbound_body_parts.push(n.clone());
        }
    }
    if !unbound_body_parts.is_empty() {
        let sample: Vec<&str> = unbound_body_parts.iter().take(12).map(|s| s.as_str()).collect();
        diags.push(json!({
            "severity": "warn",
            "code": "UNBOUND_PARTS",
            "count": unbound_body_parts.len(),
            "parts": sample,
            "message": format!("{} non-environment part(s) have no bone binding and stay frozen during animation ({:?}); call rig_auto_bind or rig_bind_part", unbound_body_parts.len(), sample)
        }));
    }
    if !unbound_side_props.is_empty() {
        let sample: Vec<&str> = unbound_side_props.iter().take(8).map(|s| s.as_str()).collect();
        diags.push(json!({
            "severity": "info",
            "code": "FLOATING_UNBOUND_PARTS",
            "count": unbound_side_props.len(),
            "parts": sample,
            "message": format!("{} disconnected side prop(s) are unbound and stay static ({:?})", unbound_side_props.len(), sample)
        }));
    }

    // Precompute rest-pose touching pairs for DETACHED_PART detection (catches soles left behind,
    // detached thumbs, or goggle buckles bound to the wrong bone!).
    let aabb_gap = |a: &Aabb, b: &Aabb| -> f32 {
        let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
        let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
        let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let rest_part_bbs: Vec<(String, String, Aabb, Option<String>, bool)> = morphed_scene.parts.iter()
        .filter(|(n, p)| p.visible && !p.mesh.is_empty() && !is_static_or_float(n, &p.group))
        .map(|(n, p)| {
            let b = rig.part_bindings.get(n).cloned();
            let skinned = !p.mesh.skin_joints.is_empty();
            (n.clone(), p.group.to_ascii_lowercase(), p.mesh.bbox(), b, skinned)
        })
        .collect();
    let mut watch_pairs: Vec<(String, String, f32)> = Vec::new();
    for i in 0..rest_part_bbs.len() {
        for j in (i + 1)..rest_part_bbs.len() {
            let (ref na, ref ga, ref bba, ref ba, ska) = rest_part_bbs[i];
            let (ref nb, ref gb, ref bbb, ref bb_, skb) = rest_part_bbs[j];
            let anim_a = ba.is_some() || ska;
            let anim_b = bb_.is_some() || skb;
            if !anim_a && !anim_b { continue; }
            // Skip pairs rigidly bound to the exact same bone (zero relative motion possible!)
            if ba.is_some() && ba == bb_ { continue; }
            // Check pairs in the same non-empty group OR where one touching non-env part was left unbound!
            let same_grp = !ga.is_empty() && ga == gb;
            let one_unbound = anim_a != anim_b;
            if !same_grp && !one_unbound { continue; }
            let rg = aabb_gap(bba, bbb);
            if rg <= rest_touch_tol {
                watch_pairs.push((na.clone(), nb.clone(), rg));
            }
        }
    }
    let mut detached_reported: std::collections::HashSet<String> = std::collections::HashSet::new();

    // Precompute rest edges for skinned meshes to detect severe SKIN_STRETCH (> 2.25x edge stretch!)
    let mut skinned_rest_edges: Vec<(String, Vec<(usize, usize, f32)>)> = Vec::new();
    let min_rest_edge = (char_h * 0.004).max(1e-4);
    for (n, p) in &morphed_scene.parts {
        if !p.visible || p.mesh.is_empty() || p.mesh.skin_joints.len() != p.mesh.positions.len() { continue; }
        // Only check multi-bone skinned meshes (rigid parts have identical weights everywhere so edges never stretch!)
        let is_rigid_only = rig.part_bindings.contains_key(n);
        if is_rigid_only { continue; }
        let mut seen = std::collections::HashSet::new();
        let mut edges = Vec::new();
        for &[a, b, c] in &p.mesh.indices {
            for (u, v) in [(a as usize, b as usize), (b as usize, c as usize), (c as usize, a as usize)] {
                let k = if u < v { (u, v) } else { (v, u) };
                if seen.insert(k) {
                    let len = p.mesh.positions[u].dist(p.mesh.positions[v]);
                    if len >= min_rest_edge {
                        edges.push((u, v, len));
                    }
                }
            }
        }
        if !edges.is_empty() {
            skinned_rest_edges.push((n.clone(), edges));
        }
    }
    let mut worst_stretch_ratio = 1.0f32;
    let mut worst_stretch_part = String::new();
    let mut worst_stretch_frame = 0usize;
    let stretch_min_delta = (char_h * 0.025).max(1e-4);

    // Compute rest-pose torso-core vs forearm/hand overlap so static outfits never false-positive on MESH_SELF_CLIP.
    let classify_clip_role = |pname: &str, bound_bone: &str| -> u8 {
        // 0 = none, 1 = torso core, 2 = left forearm/hand, 3 = right forearm/hand
        let low = pname.to_ascii_lowercase();
        let is_arm_l = bound_bone == "hand_l" || bound_bone == "lower_arm_l"
            || (bound_bone.is_empty() && (low.contains("hand_l") || low.contains("forearm_l") || low.contains("lower_arm_l")));
        if is_arm_l { return 2; }
        let is_arm_r = bound_bone == "hand_r" || bound_bone == "lower_arm_r"
            || (bound_bone.is_empty() && (low.contains("hand_r") || low.contains("forearm_r") || low.contains("lower_arm_r")));
        if is_arm_r { return 3; }
        let excl_torso = low.contains("sleeve") || low.contains("cuff") || low.contains("strap")
            || low.contains("pack") || low.contains("bag") || low.contains("wing")
            || low.contains("arm") || low.contains("hand") || low.contains("glove") || low.contains("shoulder");
        if excl_torso { return 0; }
        if !bound_bone.is_empty() {
            if bound_bone == "chest" || bound_bone == "spine" { 1 } else { 0 }
        } else if low.contains("torso") || low.contains("chest") || low.contains("jacket") || low.contains("shirt") {
            1
        } else {
            0
        }
    };
    let torso_core_overlap = |tb: Aabb, hb: Aabb| -> f32 {
        let tsz = tb.size();
        let core = Aabb {
            min: Vec3::new(tb.min.x + tsz.x * 0.22, tb.min.y + tsz.y * 0.15, tb.min.z + tsz.z * 0.20),
            max: Vec3::new(tb.max.x - tsz.x * 0.22, tb.max.y - tsz.y * 0.15, tb.max.z - tsz.z * 0.20),
        };
        if core.min.x >= core.max.x || core.min.y >= core.max.y || core.min.z >= core.max.z {
            return 0.0;
        }
        let ox = (hb.max.x.min(core.max.x) - hb.min.x.max(core.min.x)).max(0.0);
        let oy = (hb.max.y.min(core.max.y) - hb.min.y.max(core.min.y)).max(0.0);
        let oz = (hb.max.z.min(core.max.z) - hb.min.z.max(core.min.z)).max(0.0);
        ox.min(oy).min(oz)
    };
    let (rest_arm_clip_l, rest_arm_clip_r) = {
        let mut rtb: Option<Aabb> = None;
        let mut rhl: Option<Aabb> = None;
        let mut rhr: Option<Aabb> = None;
        for (pname, part) in &morphed_scene.parts {
            if !part.visible || part.mesh.is_empty() || is_static_or_float(pname, &part.group) { continue; }
            let bb = part.mesh.bbox();
            let bound_bone = rig.part_bindings.get(pname).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
            match classify_clip_role(pname, &bound_bone) {
                1 => rtb = Some(match rtb { Some(a) => a.union(&bb), None => bb }),
                2 => rhl = Some(match rhl { Some(a) => a.union(&bb), None => bb }),
                3 => rhr = Some(match rhr { Some(a) => a.union(&bb), None => bb }),
                _ => {}
            }
        }
        (
            rtb.zip(rhl).map(|(t, h)| torso_core_overlap(t, h)).unwrap_or(0.0),
            rtb.zip(rhr).map(|(t, h)| torso_core_overlap(t, h)).unwrap_or(0.0),
        )
    };

    let mut min_char_y_all = f32::INFINITY;
    let mut max_char_y_all = f32::NEG_INFINITY;
    let mut worst_hover_frame = 0usize;
    let mut worst_pen_m = 0.0f32;
    let mut worst_pen_frame = 0usize;
    let mut worst_pen_part = String::new();
    let mut pen_frames = 0usize;
    let mut reported_bone_codes: std::collections::HashSet<(String, &'static str)> = std::collections::HashSet::new();

    for f in 0..total_frames {
        let t = (f as f32 / total_frames as f32) * clip.duration;
        let pose = sample_clip_pose(clip, t);

        // 1) Check extreme joint angles & knee hyperextension independently per bone on EVERY frame!
        for (bname, bp) in &pose {
            let low = bname.to_ascii_lowercase();
            let max_a = bp.rot_deg[0].abs().max(bp.rot_deg[1].abs()).max(bp.rot_deg[2].abs());
            if max_a > 155.0 {
                frame_flags.entry(f).or_default().push(format!("ANGLE:{bname}"));
                if reported_bone_codes.insert((bname.clone(), "EXTREME_JOINT_ANGLE")) {
                    diags.push(json!({
                        "severity": "warn",
                        "code": "EXTREME_JOINT_ANGLE",
                        "frame": f,
                        "time": t,
                        "bone": bname,
                        "rot_deg": bp.rot_deg,
                        "message": format!("bone '{bname}' hits extreme rotation ({max_a:.0} deg) at frame {f} (t={t:.2}s)")
                    }));
                }
            }
            // Right-hand rule (+Z forward, -Y leg): +X bends knee naturally backward, -X hyperextends knee forward!
            if (low.contains("lower_leg") || low.contains("knee")) && bp.rot_deg[0] < -20.0 {
                frame_flags.entry(f).or_default().push(format!("KNEE:{bname}"));
                if reported_bone_codes.insert((bname.clone(), "KNEE_HYPEREXTENSION")) {
                    diags.push(json!({
                        "severity": "warn",
                        "code": "KNEE_HYPEREXTENSION",
                        "frame": f,
                        "time": t,
                        "bone": bname,
                        "rot_deg": bp.rot_deg,
                        "message": format!("knee '{bname}' hyperextends forward ({:.0} deg; natural bend is +X) at frame {f}", bp.rot_deg[0])
                    }));
                }
            }
            // Left elbow (+X) bends forward with -Y (+Y is backward hyperextension); Right elbow (-X) bends forward with +Y (-Y is backward hyperextension)
            let bad_elbow = (low.contains("lower_arm_l") && bp.rot_deg[1] > 20.0)
                || (low.contains("lower_arm_r") && bp.rot_deg[1] < -20.0);
            if bad_elbow {
                frame_flags.entry(f).or_default().push(format!("ELBOW:{bname}"));
                if reported_bone_codes.insert((bname.clone(), "ELBOW_HYPEREXTENSION")) {
                    diags.push(json!({
                        "severity": "warn",
                        "code": "ELBOW_HYPEREXTENSION",
                        "frame": f,
                        "time": t,
                        "bone": bname,
                        "rot_deg": bp.rot_deg,
                        "message": format!("elbow '{bname}' bends backward (ry={:.0} deg) at frame {f}", bp.rot_deg[1])
                    }));
                }
            }
        }

        // 2) Evaluate posed geometry for floor penetration & limb overlap (animated/bound character parts ONLY!)
        let has_any_bound = !rig.part_bindings.is_empty()
            || morphed_scene.parts.values().any(|p| !p.mesh.skin_joints.is_empty());
        let posed = evaluate_posed_scene(&morphed_scene, &pose);
        let mut frame_min_y = f32::INFINITY;
        let mut frame_worst_part = String::new();
        let mut leg_l_bb: Option<Aabb> = None;
        let mut leg_r_bb: Option<Aabb> = None;
        let mut torso_bb: Option<Aabb> = None;
        let mut hand_l_bb: Option<Aabb> = None;
        let mut hand_r_bb: Option<Aabb> = None;

        for (pname, part) in &posed.parts {
            if !part.visible || part.mesh.is_empty() || is_static_or_float(pname, &part.group) {
                continue;
            }
            // Never accuse unbound static scenery/props (rocks, grass clusters, terrain) of animation floor penetration!
            if has_any_bound && !rig.part_bindings.contains_key(pname) && part.mesh.skin_joints.is_empty() {
                continue;
            }
            let bb = part.mesh.bbox();
            if bb.min.y < frame_min_y {
                frame_min_y = bb.min.y;
                frame_worst_part = pname.clone();
            }
            let low = pname.to_ascii_lowercase();
            let bound_bone = rig.part_bindings.get(pname).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
            if low.contains("boot_l") || low.contains("foot_l") || low.contains("leg_l") {
                leg_l_bb = Some(match leg_l_bb { Some(a) => a.union(&bb), None => bb });
            } else if low.contains("boot_r") || low.contains("foot_r") || low.contains("leg_r") {
                leg_r_bb = Some(match leg_r_bb { Some(a) => a.union(&bb), None => bb });
            }
            match classify_clip_role(pname, &bound_bone) {
                1 => torso_bb = Some(match torso_bb { Some(a) => a.union(&bb), None => bb }),
                2 => hand_l_bb = Some(match hand_l_bb { Some(a) => a.union(&bb), None => bb }),
                3 => hand_r_bb = Some(match hand_r_bb { Some(a) => a.union(&bb), None => bb }),
                _ => {}
            }
        }

        if frame_min_y.is_finite() {
            min_char_y_all = min_char_y_all.min(frame_min_y);
            if frame_min_y > max_char_y_all {
                max_char_y_all = frame_min_y;
                worst_hover_frame = f;
            }
            let pen = floor_y - frame_min_y;
            if pen > floor_tol {
                pen_frames += 1;
                frame_flags.entry(f).or_default().push(format!("FLOOR -{:.1}cm", pen * 100.0));
                if pen > worst_pen_m {
                    worst_pen_m = pen;
                    worst_pen_frame = f;
                    worst_pen_part = frame_worst_part;
                }
            }
        }

        // 3) Left/Right leg severe cross-clipping & arm/hand-through-torso-core penetration check!
        if let (Some(bl), Some(br)) = (leg_l_bb, leg_r_bb) {
            let ox = (bl.max.x.min(br.max.x) - bl.min.x.max(br.min.x)).max(0.0);
            let oy = (bl.max.y.min(br.max.y) - bl.min.y.max(br.min.y)).max(0.0);
            let oz = (bl.max.z.min(br.max.z) - bl.min.z.max(br.min.z)).max(0.0);
            if ox > leg_clip_xz && oy > leg_clip_y && oz > leg_clip_xz {
                frame_flags.entry(f).or_default().push("LEG_CLIP".into());
                if diags.iter().filter(|d| d["code"] == "MESH_SELF_CLIP").count() < 2 {
                    diags.push(json!({
                        "severity": "warn",
                        "code": "MESH_SELF_CLIP",
                        "frame": f,
                        "time": t,
                        "message": format!("left/right leg overlap ({:.1}cm) at frame {f} (t={t:.2}s)", ox * 100.0)
                    }));
                }
            }
        }
        if let Some(tb) = torso_bb {
            for (side, h_opt, rest_ov) in [("left", hand_l_bb, rest_arm_clip_l), ("right", hand_r_bb, rest_arm_clip_r)] {
                if let Some(hb) = h_opt {
                    let ov = torso_core_overlap(tb, hb);
                    if ov > leg_clip_xz && ov > rest_ov + leg_clip_xz * 0.5 {
                        frame_flags.entry(f).or_default().push("ARM_CLIP".into());
                        if diags.iter().filter(|d| d["code"] == "MESH_SELF_CLIP").count() < 2 {
                            diags.push(json!({
                                "severity": "warn",
                                "code": "MESH_SELF_CLIP",
                                "frame": f,
                                "time": t,
                                "message": format!("{side} arm/hand penetrates torso core ({:.1}cm) at frame {f} (t={t:.2}s)", ov * 100.0)
                            }));
                        }
                    }
                }
            }
        }

        // 4) Detached-part QA: detect any rest-touching neighbor parts that rip apart during animation (scale-invariant!)
        if !watch_pairs.is_empty() && detached_reported.len() < 8 {
            let parent_of = |bn: &str| -> Option<&str> {
                rig.bones.iter().find(|b| b.name == bn).and_then(|b| b.parent.as_deref())
            };
            let within_2_hops = |b1: &str, b2: &str| -> bool {
                let p1 = parent_of(b1);
                let gp1 = p1.and_then(|p| parent_of(p));
                let p2 = parent_of(b2);
                let gp2 = p2.and_then(|p| parent_of(p));
                p1 == Some(b2) || gp1 == Some(b2) || p2 == Some(b1) || gp2 == Some(b1)
            };
            for (pa, pb, rest_g) in &watch_pairs {
                if detached_reported.contains(pa) || detached_reported.contains(pb) { continue; }
                let (Some(part_a), Some(part_b)) = (posed.parts.get(pa), posed.parts.get(pb)) else { continue; };
                let ba = rig.part_bindings.get(pa).map(|s| s.as_str()).unwrap_or(if part_a.mesh.skin_joints.is_empty() { "UNBOUND" } else { "skinned" });
                let bb_name = rig.part_bindings.get(pb).map(|s| s.as_str()).unwrap_or(if part_b.mesh.skin_joints.is_empty() { "UNBOUND" } else { "skinned" });
                let thresh = if ba != "UNBOUND" && bb_name != "UNBOUND" && (ba == "skinned" || bb_name == "skinned" || within_2_hops(ba, bb_name)) {
                    detach_chain_tol
                } else {
                    detach_strict_tol
                };
                let sep = aabb_gap(&part_a.mesh.bbox(), &part_b.mesh.bbox()) - *rest_g;
                if sep > thresh {
                    let key_part = if ba == "UNBOUND" { pa } else { pb };
                    detached_reported.insert(key_part.clone());
                    frame_flags.entry(f).or_default().push(format!("DETACH:{key_part}"));
                    diags.push(json!({
                        "severity": "warn",
                        "code": "DETACHED_PART",
                        "frame": f,
                        "time": t,
                        "part_a": pa,
                        "bone_a": ba,
                        "part_b": pb,
                        "bone_b": bb_name,
                        "separation_m": (sep * 1000.0).round() / 1000.0,
                        "message": format!("'{pa}' ({ba}) separated {:.1}cm from neighbor '{pb}' ({bb_name}) at frame {f} (t={t:.2}s)", sep * 100.0)
                    }));
                    if detached_reported.len() >= 8 { break; }
                }
            }
        }

        // 5) Skinned mesh edge-stretch QA (catches armpit webs / bad cross-bone weight bleed!)
        for (sname, edges) in &skinned_rest_edges {
            if let Some(sp) = posed.parts.get(sname) {
                for &(u, v, rlen) in edges {
                    if u < sp.mesh.positions.len() && v < sp.mesh.positions.len() {
                        let plen = sp.mesh.positions[u].dist(sp.mesh.positions[v]);
                        let ratio = plen / rlen;
                        if (plen - rlen) > stretch_min_delta && ratio > worst_stretch_ratio {
                            worst_stretch_ratio = ratio;
                            worst_stretch_part = sname.clone();
                            worst_stretch_frame = f;
                        }
                    }
                }
            }
        }
    }

    if worst_stretch_ratio > 4.2 {
        let wt = (worst_stretch_frame as f32 / total_frames as f32) * clip.duration;
        frame_flags.entry(worst_stretch_frame).or_default().push(format!("STRETCH {:.1}x", worst_stretch_ratio));
        diags.push(json!({
            "severity": "warn",
            "code": "SKIN_STRETCH",
            "frame": worst_stretch_frame,
            "time": wt,
            "part": worst_stretch_part,
            "max_ratio": (worst_stretch_ratio * 100.0).round() / 100.0,
            "message": format!("skinned part '{worst_stretch_part}' has severe edge stretching ({worst_stretch_ratio:.2}x rest length) at frame {worst_stretch_frame} (t={wt:.2}s); re-run rig_skin_part or check bone weights")
        }));
    }

    if worst_pen_m > floor_tol {
        let wt = (worst_pen_frame as f32 / total_frames as f32) * clip.duration;
        diags.push(json!({
            "severity": "error",
            "code": "FLOOR_PENETRATION",
            "frame": worst_pen_frame,
            "time": wt,
            "part": worst_pen_part,
            "penetration_m": worst_pen_m,
            "affected_frames": pen_frames,
            "message": format!("'{worst_pen_part}' penetrated floor (y={floor_y:.3}) by {:.1}cm at frame {worst_pen_frame} (t={wt:.2}s); {pen_frames}/{total_frames} frames affected", worst_pen_m * 100.0)
        }));
    }

    if min_char_y_all.is_finite() && (min_char_y_all - floor_y) > float_tol && !clip.name.to_ascii_lowercase().contains("jump") {
        diags.push(json!({
            "severity": "warn",
            "code": "FLOATING_CYCLE",
            "min_clearance_m": min_char_y_all - floor_y,
            "message": format!("character stays {:.1}cm above floor (y={floor_y:.3}) across entire cycle", (min_char_y_all - floor_y) * 100.0)
        }));
    } else if clip.name.to_ascii_lowercase().contains("walk")
        && max_char_y_all.is_finite()
        && (max_char_y_all - floor_y) > float_tol
    {
        let wt = (worst_hover_frame as f32 / total_frames as f32) * clip.duration;
        frame_flags.entry(worst_hover_frame).or_default().push(format!("HOVER +{:.1}cm", (max_char_y_all - floor_y) * 100.0));
        diags.push(json!({
            "severity": "warn",
            "code": "WALK_FOOT_HOVER",
            "frame": worst_hover_frame,
            "time": wt,
            "max_clearance_m": max_char_y_all - floor_y,
            "message": format!("walk cycle stance foot hovers {:.1}cm above floor (y={floor_y:.3}) at frame {worst_hover_frame} (t={wt:.2}s)", (max_char_y_all - floor_y) * 100.0)
        }));
    }

    // 4) Loop seam continuity check (true geodesic quaternion angle + translation jump!)
    if clip.looping {
        let p0 = sample_clip_pose(clip, 0.0);
        let pe = sample_clip_pose(clip, clip.duration - 1e-4);
        let mut max_pop_deg = 0.0f32;
        let mut pop_bone = String::new();
        let mut max_pos_pop = 0.0f32;
        let mut pos_pop_bone = String::new();
        for (bn, a) in &p0 {
            if let Some(b) = pe.get(bn) {
                let qa = a.rot_quat.map(Quat).unwrap_or_else(|| Quat::from_euler_xyz_deg(a.rot_deg)).0;
                let qb = b.rot_quat.map(Quat).unwrap_or_else(|| Quat::from_euler_xyz_deg(b.rot_deg)).0;
                let dot = (qa[0]*qb[0] + qa[1]*qb[1] + qa[2]*qb[2] + qa[3]*qb[3]).abs().min(1.0);
                let ang_deg = 2.0 * dot.acos().to_degrees();
                if ang_deg > max_pop_deg {
                    max_pop_deg = ang_deg;
                    pop_bone = bn.clone();
                }
                let dp = Vec3::from_arr(a.pos).dist(Vec3::from_arr(b.pos));
                if dp > max_pos_pop {
                    max_pos_pop = dp;
                    pos_pop_bone = bn.clone();
                }
            }
        }
        if max_pop_deg > 18.0 {
            diags.push(json!({
                "severity": "warn",
                "code": "LOOP_SEAM_POP",
                "bone": pop_bone,
                "delta_deg": max_pop_deg,
                "message": format!("loop seam rotation jump of {max_pop_deg:.1} deg on bone '{pop_bone}' between t=0 and t={:.2}s", clip.duration)
            }));
        }
        if max_pos_pop > pos_seam_tol {
            diags.push(json!({
                "severity": "warn",
                "code": "LOOP_SEAM_POP",
                "bone": pos_pop_bone,
                "delta_m": max_pos_pop,
                "message": format!("loop seam position jump of {:.1}cm on bone '{pos_pop_bone}' between t=0 and t={:.2}s", max_pos_pop * 100.0, clip.duration)
            }));
        }
    }

    (diags, frame_flags)
}

/// Render an 8–12 frame animation contact sheet in ONE image with timeline, frame timestamps, and visual error badges!
#[allow(clippy::too_many_arguments)]
pub fn render_anim_sheet(
    scene: &SceneData,
    clip: &AnimClip,
    frames: usize,
    view: &str,
    yaw_deg: Option<f32>,
    pitch_deg: Option<f32>,
    mode: RenderMode,
    lighting: &str,
    samples: u32,
    max_bounces: u32,
    denoise: bool,
    show_skeleton: bool,
    floor_y: f32,
    panel_w: u32,
    panel_h: u32,
) -> Result<(Vec<u8>, Value), String> {
    let n = frames.clamp(4, 16);
    let cols = if n <= 4 { n } else if n <= 8 { 4 } else { 4 };
    let rows = (n + cols - 1) / cols;
    let pw = panel_w.clamp(180, 420);
    let ph = panel_h.clamp(180, 420);

    let (diags, frame_flags) = diagnose_animation(scene, clip, floor_y);
    let total_fps_frames = ((clip.duration * clip.fps).round() as usize).clamp(4, 120);

    // Compute union bounds across sampled frames (including active morph targets!) so camera stays rock-steady
    let mut base_morphed = scene.clone();
    base_morphed.active_pose.clear();
    let morphed_scene = evaluate_scene_deforms(&base_morphed).unwrap_or(base_morphed);
    let mut frame_poses = Vec::with_capacity(n);
    let mut frame_times = Vec::with_capacity(n);
    let mut union_bb = morphed_scene.bbox(None);
    for i in 0..n {
        let u = if clip.looping { i as f32 / n as f32 } else { i as f32 / (n - 1).max(1) as f32 };
        let t = u * clip.duration;
        let pose = sample_clip_pose(clip, t);
        let ps = evaluate_posed_scene(&morphed_scene, &pose);
        union_bb = union_bb.union(&ps.bbox(None));
        frame_poses.push(pose);
        frame_times.push(t);
    }

    // Studio and PathTrace already parallelize internally across all CPU cores; run their frames
    // sequentially to avoid N*N thread oversubscription, while raster modes parallelize across frames.
    let mut panels: Vec<Framebuffer> = Vec::with_capacity(n);
    let view_s = view.to_string();
    let lighting_s = lighting.to_string();
    let dur = clip.duration.max(1e-4);
    let render_one = |i: usize| -> Framebuffer {
        let mut s_with_pose = scene.clone();
        s_with_pose.active_pose = frame_poses[i].clone();
        let mut opts = RenderOptions::default();
        opts.width = pw;
        opts.height = ph;
        opts.mode = mode;
        opts.lighting = lighting_s.clone();
        opts.samples = samples;
        opts.max_bounces = max_bounces;
        opts.denoise = denoise;
        opts.sheet = false;
        opts.view = view_s.clone();
        opts.yaw_deg = yaw_deg;
        opts.pitch_deg = pitch_deg;
        opts.show_grid = true;
        opts.show_rulers = false;
        opts.show_labels = false;
        opts.show_skeleton = show_skeleton;
        opts.zoom_box = Some(union_bb);
        opts.ao_rays = 8;
        let (mut fb, _) = render_scene(&s_with_pose, &opts, None, None);

        let fps_idx = ((frame_times[i] / dur) * total_fps_frames as f32).round() as usize;
        let is_err_flag = |s: &str| {
            s.starts_with("FLOOR") || s.starts_with("STRETCH") || s.starts_with("CLIP")
        };
        let top_flag = frame_flags.get(&fps_idx).and_then(|flags| {
            flags.iter().find(|s| is_err_flag(s)).or_else(|| flags.first())
        });
        let has_err = top_flag.map(|s| is_err_flag(s)).unwrap_or(false);
        let badge_bg = if has_err {
            [185, 36, 48]
        } else if top_flag.is_some() {
            [178, 112, 22]
        } else {
            [24, 30, 42]
        };
        let lbl = format!("F{:02} {:.2}s", fps_idx, frame_times[i]);
        fb.draw_pill_label(4, 4, &lbl, [255, 255, 255], badge_bg, 1);
        if let Some(first) = top_flag {
            fb.draw_pill_label(4, (ph as i32 - 18).max(20), first, [255, 240, 180], badge_bg, 1);
        }
        fb
    };
    if matches!(mode, RenderMode::Studio | RenderMode::PathTrace) {
        for i in 0..n {
            panels.push(render_one(i));
        }
    } else {
        let threads = crate::math::worker_threads().min(n);
        let chunk_sz = (n + threads - 1) / threads;
        let chunks: Vec<Vec<(usize, Framebuffer)>> = std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(threads);
            for t_idx in 0..threads {
                let i0 = t_idx * chunk_sz;
                if i0 >= n { break; }
                let i1 = (i0 + chunk_sz).min(n);
                let render_ref = &render_one;
                hs.push(sc.spawn(move || {
                    (i0..i1).map(|i| (i, render_ref(i))).collect()
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut ordered: Vec<Option<Framebuffer>> = (0..n).map(|_| None).collect();
        for ch in chunks {
            for (i, fb) in ch { ordered[i] = Some(fb); }
        }
        for fb_opt in ordered {
            if let Some(fb) = fb_opt { panels.push(fb); }
        }
    }

    let header_h = 28u32;
    let mut sheet = Framebuffer::new(pw * cols as u32, ph * rows as u32 + header_h, [18, 22, 30]);
    for (i, p) in panels.iter().enumerate() {
        let gx = (i % cols) as u32 * pw;
        let gy = header_h + (i / cols) as u32 * ph;
        sheet.blit(p, gx, gy);
    }
    let err_cnt = diags.iter().filter(|d| d["severity"] == "error").count();
    let warn_cnt = diags.iter().filter(|d| d["severity"] == "warn").count();
    let has_errors = err_cnt > 0;
    let status_lbl = if has_errors { "ERRORS" } else if warn_cnt > 0 { "WARNINGS" } else { "OK" };
    sheet.draw_pill_label(
        8,
        6,
        &format!("ANIM '{}'  {:.2}s  {}F  [{}]", clip.name, clip.duration, n, status_lbl),
        [240, 246, 255],
        if has_errors { [185, 36, 48] } else { [30, 42, 58] },
        1,
    );

    let png = crate::io::encode_png_bytes(sheet.w, sheet.h, &sheet.rgba)?;
    let meta = json!({
        "ok": true,
        "cmd": "anim_sheet",
        "clip": clip.name,
        "duration": clip.duration,
        "fps": clip.fps,
        "looping": clip.looping,
        "frames_rendered": n,
        "frame_times": frame_times,
        "width": sheet.w,
        "height": sheet.h,
        "pass": !has_errors,
        "has_errors": has_errors,
        "error_count": err_cnt,
        "warning_count": warn_cnt,
        "diagnostics": diags,
    });
    Ok((png, meta))
}

/// Target keyframe for analytic 2-bone Inverse Kinematics (`anim_ik`).
#[derive(Clone, Debug)]
pub struct IkTargetKey {
    pub time: f32,
    pub target: Vec3,
    pub weight: f32,
    pub end_rot_deg: Option<[f32; 3]>,
}

/// Resolved 2-bone IK chain (`upper -> lower -> optional end_bone + local offset`).
struct IkChain {
    upper_idx: usize,
    lower_idx: usize,
    end_idx: Option<usize>,
    eff_local_offset: Vec3,
    default_pole_rest: Vec3,
}

fn resolve_ik_chain(rig: &RigData, target_name: &str, use_tail: bool) -> Result<IkChain, String> {
    let idx_map: HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let infer_pole = |lower_name: &str, v1: Vec3, v2: Vec3| -> Vec3 {
        let total = v1 + v2;
        let tl2 = total.len_sq();
        if tl2 > 1e-6 {
            let proj = total * (v1.dot(total) / tl2);
            let bend = v1 - proj;
            if bend.len() > 0.015 * (v1.len() + v2.len()) {
                return bend.norm();
            }
        }
        let toks = extract_word_tokens(lower_name);
        if toks.iter().any(|t| matches!(t.as_str(), "forearm" | "elbow" | "arm" | "wrist" | "hand")) {
            // Down-and-back natural elbow pole: avoids the anti-parallel singularity when reaching straight forward (+Z)!
            Vec3::new(0.0, -0.35, -0.94).norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        }
    };

    // 1) Check sockets first (allows targeting e.g. "socket_hand_R" directly!)
    if let Some(sock) = rig.sockets.iter().find(|s| s.name == target_name) {
        let host_idx = *idx_map.get(sock.bone.as_str()).ok_or_else(|| format!("socket '{}' references missing bone '{}'", sock.name, sock.bone))?;
        let host_p = rig.bones[host_idx].parent.as_deref().and_then(|pn| idx_map.get(pn).copied());
        let host_gp = host_p.and_then(|pi| rig.bones[pi].parent.as_deref().and_then(|pn| idx_map.get(pn).copied()));
        if let (Some(lower_idx), Some(upper_idx)) = (host_p, host_gp) {
            let v1 = Vec3::from_arr(rig.bones[lower_idx].head) - Vec3::from_arr(rig.bones[upper_idx].head);
            let v2 = Vec3::from_arr(rig.bones[host_idx].head) - Vec3::from_arr(rig.bones[lower_idx].head);
            let pole = infer_pole(&rig.bones[lower_idx].name, v1, v2);
            return Ok(IkChain {
                upper_idx,
                lower_idx,
                end_idx: Some(host_idx),
                eff_local_offset: Vec3::from_arr(sock.offset),
                default_pole_rest: pole,
            });
        } else if let Some(upper_idx) = host_p {
            let lower_idx = host_idx;
            let v1 = Vec3::from_arr(rig.bones[lower_idx].head) - Vec3::from_arr(rig.bones[upper_idx].head);
            let v2 = Vec3::from_arr(sock.offset);
            let pole = infer_pole(&rig.bones[lower_idx].name, v1, v2);
            return Ok(IkChain {
                upper_idx,
                lower_idx,
                end_idx: None,
                eff_local_offset: Vec3::from_arr(sock.offset),
                default_pole_rest: pole,
            });
        }
        return Err(format!("socket '{}' bone '{}' needs at least 1 parent bone for 2-bone IK", sock.name, sock.bone));
    }

    // 2) Otherwise resolve as a bone name
    let bi = *idx_map.get(target_name).ok_or_else(|| format!("IK target bone or socket '{target_name}' not found in rig"))?;
    let par = rig.bones[bi].parent.as_deref().and_then(|pn| idx_map.get(pn).copied());
    let gpar = par.and_then(|pi| rig.bones[pi].parent.as_deref().and_then(|pn| idx_map.get(pn).copied()));
    if !use_tail {
        if let (Some(lower_idx), Some(upper_idx)) = (par, gpar) {
            let v1 = Vec3::from_arr(rig.bones[lower_idx].head) - Vec3::from_arr(rig.bones[upper_idx].head);
            let v2 = Vec3::from_arr(rig.bones[bi].head) - Vec3::from_arr(rig.bones[lower_idx].head);
            let pole = infer_pole(&rig.bones[lower_idx].name, v1, v2);
            return Ok(IkChain {
                upper_idx,
                lower_idx,
                end_idx: Some(bi),
                eff_local_offset: Vec3::ZERO,
                default_pole_rest: pole,
            });
        }
    }
    if let Some(upper_idx) = par {
        let lower_idx = bi;
        let v1 = Vec3::from_arr(rig.bones[lower_idx].head) - Vec3::from_arr(rig.bones[upper_idx].head);
        let v2 = Vec3::from_arr(rig.bones[lower_idx].tail) - Vec3::from_arr(rig.bones[lower_idx].head);
        let pole = infer_pole(&rig.bones[lower_idx].name, v1, v2);
        return Ok(IkChain {
            upper_idx,
            lower_idx,
            end_idx: None,
            eff_local_offset: v2,
            default_pole_rest: pole,
        });
    }
    Err(format!("bone '{target_name}' has no parent chain for 2-bone IK (pass a hand, foot, forearm, shin, or socket)"))
}

/// Solve exact analytic 2-bone Law-of-Cosines IK for a single pose, returning local Euler `rot_deg`
/// updates for `(upper, lower, optional end_bone)` and the residual reach error in meters.
#[allow(clippy::too_many_arguments)]
pub fn solve_two_bone_ik_single(
    rig: &RigData,
    base_pose: &BTreeMap<String, BonePose>,
    target_name: &str,
    target_world: Vec3,
    pole_world: Option<Vec3>,
    keep_end_orient: bool,
    end_rot_deg: Option<[f32; 3]>,
    weight: f32,
    use_tail: bool,
) -> Result<(Vec<(String, [f32; 3])>, f32), String> {
    let chain = resolve_ik_chain(rig, target_name, use_tail)?;
    let idx_map: HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let b_upper = &rig.bones[chain.upper_idx];
    let b_lower = &rig.bones[chain.lower_idx];

    // Evaluate parent chain pose cleanly (ignoring previous upper/lower rotations so parent hips/spine motion stays exact!)
    let mut parent_pose = base_pose.clone();
    parent_pose.remove(&b_upper.name);
    parent_pose.remove(&b_lower.name);
    if let Some(ei) = chain.end_idx {
        parent_pose.remove(&rig.bones[ei].name);
    }
    let xforms = compute_bone_transforms(rig, &parent_pose);
    let par_idx = b_upper.parent.as_deref().and_then(|pn| idx_map.get(pn).copied());
    let q_par = par_idx.map(|pi| xforms[pi].delta_rot).unwrap_or(Quat::IDENTITY);
    let par_scale = par_idx.map(|pi| xforms[pi].world_scale).unwrap_or(Vec3::ONE);

    // Respect local translation & scale on upper, lower, and optional end bone if already keyed
    let upper_bp = base_pose.get(&b_upper.name);
    let upper_local_pos = upper_bp.map(|p| Vec3::from_arr(p.pos)).unwrap_or(Vec3::ZERO);
    let upper_local_scale = upper_bp.map(|p| Vec3::from_arr(p.scale)).unwrap_or(Vec3::ONE);
    let upper_scale = par_scale.mul_comp(upper_local_scale);
    let a_world = xforms[chain.upper_idx].world_head
        + q_par.rot_vec(upper_local_pos.mul_comp(par_scale));

    let lower_bp = base_pose.get(&b_lower.name);
    let lower_local_pos = lower_bp.map(|p| Vec3::from_arr(p.pos)).unwrap_or(Vec3::ZERO);
    let lower_local_scale = lower_bp.map(|p| Vec3::from_arr(p.scale)).unwrap_or(Vec3::ONE);
    let lower_scale = upper_scale.mul_comp(lower_local_scale);

    let v1_sc = (Vec3::from_arr(b_lower.head) - Vec3::from_arr(b_upper.head) + lower_local_pos).mul_comp(upper_scale);
    let lock_end = chain.end_idx.is_some() && (keep_end_orient || end_rot_deg.is_some());
    let q_end_world_target = if lock_end {
        Quat::from_euler_xyz_deg(end_rot_deg.unwrap_or([0.0, 0.0, 0.0]))
    } else {
        Quat::IDENTITY
    };
    let (v2_sc, eff_target) = if let Some(ei) = chain.end_idx {
        let end_bp = base_pose.get(&rig.bones[ei].name);
        let end_local_pos = end_bp.map(|p| Vec3::from_arr(p.pos)).unwrap_or(Vec3::ZERO);
        let end_local_scale = end_bp.map(|p| Vec3::from_arr(p.scale)).unwrap_or(Vec3::ONE);
        let end_scale = lower_scale.mul_comp(end_local_scale);
        let end_head_rel = (Vec3::from_arr(rig.bones[ei].head) - Vec3::from_arr(b_lower.head) + end_local_pos).mul_comp(lower_scale);
        let eff_off_sc = chain.eff_local_offset.mul_comp(end_scale);
        if lock_end {
            let off_w = q_end_world_target.rot_vec(eff_off_sc);
            (end_head_rel, target_world - off_w)
        } else {
            let q_e_fk = end_bp
                .map(|p| p.rot_quat.map(Quat).unwrap_or_else(|| Quat::from_euler_xyz_deg(p.rot_deg)))
                .unwrap_or(Quat::IDENTITY);
            (end_head_rel + q_e_fk.rot_vec(eff_off_sc), target_world)
        }
    } else {
        (chain.eff_local_offset.mul_comp(lower_scale), target_world)
    };

    let l1 = v1_sc.len();
    let l2 = v2_sc.len();
    if l1 < 1e-5 || l2 < 1e-5 {
        return Err(format!("degenerate zero-length IK bone segment ({:.4}m, {:.4}m)", l1, l2));
    }

    let to_t = eff_target - a_world;
    let d_raw = to_t.len();
    let d_min = (l1 - l2).abs() + 1e-4;
    let d_max = (l1 + l2) - 1e-4;
    let d = d_raw.clamp(d_min, d_max.max(d_min));
    let reach_err = (d_raw - d).abs();
    let dir = if d_raw > 1e-6 { to_t * (1.0 / d_raw) } else { q_par.rot_vec(v1_sc).norm_or(Vec3::new(0.0, -1.0, 0.0)) };

    // Law of Cosines for angle at upper joint A
    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

    let pole_dir = if let Some(pw) = pole_world {
        pw - a_world
    } else {
        q_par.rot_vec(chain.default_pole_rest)
    };
    let pole_perp = pole_dir - dir * pole_dir.dot(dir);
    let bend_dir = if pole_perp.len_sq() > 1e-6 {
        pole_perp.norm()
    } else {
        let fb = if dir.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
        (fb - dir * fb.dot(dir)).norm_or(Vec3::Z)
    };

    let b_world = a_world + dir * (l1 * cos_a) + bend_dir * (l1 * sin_a);
    let c_world = a_world + dir * d;

    // 1) Upper bone world rotation (swing + pole-plane twist alignment so knees/elbows never twist sideways!)
    let u_cur = q_par.rot_vec(v1_sc).norm_or(Vec3::Y);
    let u_des = (b_world - a_world).norm_or(u_cur);
    let q_u_prelim = Quat::from_to_rotation(u_cur, u_des).mul(q_par).norm();

    let v1_dir = v1_sc.norm_or(Vec3::Y);
    let mut ref_bend_rest = chain.default_pole_rest - v1_dir * chain.default_pole_rest.dot(v1_dir);
    if ref_bend_rest.len_sq() < 1e-6 {
        let fb = if v1_dir.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
        ref_bend_rest = fb - v1_dir * fb.dot(v1_dir);
    }
    ref_bend_rest = ref_bend_rest.norm_or(Vec3::Z);
    let cur_bend = q_u_prelim.rot_vec(ref_bend_rest);
    let p_cur = cur_bend - u_des * cur_bend.dot(u_des);
    // Exact unit vector in the IK plane perpendicular to u_des, continuous across cos_a == 0 (no 180° flip when l2 > l1!)
    let p_des = bend_dir * cos_a - dir * sin_a;
    let q_u_world = if p_cur.len_sq() > 1e-6 && p_des.len_sq() > 1e-6 {
        let pc = p_cur.norm();
        let pd = p_des.norm();
        let tw = u_des.dot(pc.cross(pd)).atan2(pc.dot(pd).clamp(-1.0, 1.0));
        Quat::from_axis_angle(u_des, tw).mul(q_u_prelim).norm()
    } else {
        q_u_prelim
    };
    let mut q_u_local = q_par.conj().mul(q_u_world).norm();

    // 2) Lower bone world rotation
    let l_cur = q_u_world.rot_vec(v2_sc).norm_or(Vec3::Y);
    let l_des = (c_world - b_world).norm_or(l_cur);
    let q_l_world = Quat::from_to_rotation(l_cur, l_des).mul(q_u_world).norm();
    let mut q_l_local = q_u_world.conj().mul(q_l_world).norm();

    // Optional blend weight toward existing FK pose
    let w = weight.clamp(0.0, 1.0);
    if w < 0.9999 {
        let fk_u = base_pose.get(&b_upper.name)
            .map(|p| p.rot_quat.map(Quat).unwrap_or_else(|| Quat::from_euler_xyz_deg(p.rot_deg)))
            .unwrap_or(Quat::IDENTITY);
        let fk_l = base_pose.get(&b_lower.name)
            .map(|p| p.rot_quat.map(Quat).unwrap_or_else(|| Quat::from_euler_xyz_deg(p.rot_deg)))
            .unwrap_or(Quat::IDENTITY);
        q_u_local = fk_u.slerp(q_u_local, w);
        q_l_local = fk_l.slerp(q_l_local, w);
    }

    let mut updates = vec![
        (b_upper.name.clone(), q_u_local.to_euler_xyz_deg()),
        (b_lower.name.clone(), q_l_local.to_euler_xyz_deg()),
    ];

    if let Some(ei) = chain.end_idx {
        if lock_end {
            let eff_l_world = q_par.mul(q_u_local).mul(q_l_local).norm();
            let mut q_e_local = eff_l_world.conj().mul(q_end_world_target).norm();
            if w < 0.9999 {
                let fk_e = base_pose.get(&rig.bones[ei].name)
                    .map(|p| p.rot_quat.map(Quat).unwrap_or_else(|| Quat::from_euler_xyz_deg(p.rot_deg)))
                    .unwrap_or(Quat::IDENTITY);
                q_e_local = fk_e.slerp(q_e_local, w);
            }
            updates.push((rig.bones[ei].name.clone(), q_e_local.to_euler_xyz_deg()));
        }
    }

    Ok((updates, reach_err))
}

/// Bake a trajectory of 2-bone IK target keys (`[[t, x, y, z], ...]`) directly into `clip.keyframes`!
#[allow(clippy::too_many_arguments)]
pub fn bake_anim_ik_clip(
    rig: &RigData,
    clip: &mut AnimClip,
    target_name: &str,
    keys: &[IkTargetKey],
    pole_world: Option<Vec3>,
    keep_end_orient: bool,
    ease_smooth: bool,
    samples_opt: Option<usize>,
    use_tail: bool,
) -> Result<Value, String> {
    if keys.is_empty() {
        return Err("anim_ik requires at least 1 target key".into());
    }
    // Validate chain & sort keys by time upfront
    let chain = resolve_ik_chain(rig, target_name, use_tail)?;
    let mut skeys = keys.to_vec();
    skeys.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(std::cmp::Ordering::Equal));

    let t0 = skeys.first().unwrap().time;
    let t1 = skeys.last().unwrap().time;
    let mut sample_times: Vec<f32> = Vec::new();
    if (t1 - t0).abs() < 1e-5 {
        sample_times.push(t0);
    } else {
        let fps = clip.fps.clamp(4.0, 60.0);
        let default_n = (((t1 - t0) * fps).ceil() as usize + 1).clamp(2, 240);
        let n = samples_opt.unwrap_or(default_n).clamp(2, 240);
        for i in 0..n {
            sample_times.push(t0 + (t1 - t0) * (i as f32 / (n - 1) as f32));
        }
        // Always include exact authored key times so peaks/contacts never get skipped
        for k in &skeys {
            if !sample_times.iter().any(|&st| (st - k.time).abs() < 1e-4) {
                sample_times.push(k.time);
            }
        }
        sample_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }

    let eval_key = |t: f32| -> (Vec3, f32, Option<[f32; 3]>) {
        if skeys.len() == 1 || t <= skeys[0].time {
            let k = &skeys[0];
            return (k.target, k.weight, k.end_rot_deg);
        }
        let last = skeys.last().unwrap();
        if t >= last.time {
            return (last.target, last.weight, last.end_rot_deg);
        }
        for i in 0..(skeys.len() - 1) {
            let a = &skeys[i];
            let b = &skeys[i + 1];
            if t >= a.time && t <= b.time {
                let dt = (b.time - a.time).max(1e-6);
                let mut u = ((t - a.time) / dt).clamp(0.0, 1.0);
                if ease_smooth {
                    u = u * u * (3.0 - 2.0 * u);
                }
                let p = a.target + (b.target - a.target) * u;
                let w = a.weight + (b.weight - a.weight) * u;
                let er = match (a.end_rot_deg, b.end_rot_deg) {
                    (Some(ra), Some(rb)) => Some(Quat::from_euler_xyz_deg(ra).slerp(Quat::from_euler_xyz_deg(rb), u).to_euler_xyz_deg()),
                    (Some(ra), None) => Some(ra),
                    (None, Some(rb)) => Some(rb),
                    (None, None) => None,
                };
                return (p, w, er);
            }
        }
        (last.target, last.weight, last.end_rot_deg)
    };

    // Determine affected IK bones upfront so optional end_bone FK tracks are preserved on unlocked spans
    let mut affected_bones = vec![rig.bones[chain.upper_idx].name.clone(), rig.bones[chain.lower_idx].name.clone()];
    let end_bone_tracked = chain.end_idx.and_then(|ei| {
        if keep_end_orient || skeys.iter().any(|k| k.end_rot_deg.is_some()) {
            Some(rig.bones[ei].name.clone())
        } else {
            None
        }
    });
    if let Some(ref ebn) = end_bone_tracked {
        affected_bones.push(ebn.clone());
    }

    // Snapshot original clip keyframes before baking so parent chain samples remain completely deterministic
    let orig_clip = clip.clone();
    let mut new_kfs: Vec<Keyframe> = Vec::with_capacity(sample_times.len() * 3);
    let mut max_reach_err = 0.0f32;

    for &t in &sample_times {
        // For looping clips, evaluate the left-hand limit at t == duration instead of wrapping back to t == 0
        let sample_t = if orig_clip.looping && orig_clip.duration > 1e-4 && (t - orig_clip.duration).abs() < 1e-4 {
            (orig_clip.duration - 1e-5).max(0.0)
        } else {
            t
        };
        let base_pose = sample_clip_pose(&orig_clip, sample_t);
        let (target_p, w, end_rot) = eval_key(t);
        let (updates, reach_err) = solve_two_bone_ik_single(
            rig, &base_pose, target_name, target_p, pole_world, keep_end_orient, end_rot, w, use_tail,
        )?;
        max_reach_err = max_reach_err.max(reach_err);
        let mut wrote_end = false;
        for (bname, rot_deg) in updates {
            if end_bone_tracked.as_deref() == Some(bname.as_str()) {
                wrote_end = true;
            }
            let orig_bp = base_pose.get(&bname);
            let pos = orig_bp.and_then(|p| if p.pos.iter().any(|&v| v.abs() > 1e-6) { Some(p.pos) } else { None });
            let scale = orig_bp.and_then(|p| if p.scale.iter().any(|&v| (v - 1.0).abs() > 1e-5) { Some(p.scale) } else { None });
            new_kfs.push(Keyframe { time: t, bone: bname, rot_deg, pos, scale });
        }
        // Preserve pre-existing FK pose for end_bone at samples where IK did not override end_bone
        if let Some(ref ebn) = end_bone_tracked {
            if !wrote_end {
                if let Some(orig_bp) = base_pose.get(ebn) {
                    let rot_deg = orig_bp.rot_quat.map(|q| Quat(q).to_euler_xyz_deg()).unwrap_or(orig_bp.rot_deg);
                    let pos = if orig_bp.pos.iter().any(|&v| v.abs() > 1e-6) { Some(orig_bp.pos) } else { None };
                    let scale = if orig_bp.scale.iter().any(|&v| (v - 1.0).abs() > 1e-5) { Some(orig_bp.scale) } else { None };
                    new_kfs.push(Keyframe { time: t, bone: ebn.clone(), rot_deg, pos, scale });
                } else {
                    new_kfs.push(Keyframe { time: t, bone: ebn.clone(), rot_deg: [0.0; 3], pos: None, scale: None });
                }
            }
        }
    }

    // Clear old keyframes on affected IK bones inside [t0..t1] and insert clean solved track
    clip.keyframes.retain(|kf| {
        !(affected_bones.contains(&kf.bone) && kf.time >= t0 - 1e-4 && kf.time <= t1 + 1e-4)
    });
    let added = new_kfs.len();
    clip.keyframes.extend(new_kfs);

    Ok(json!({
        "ok": true,
        "cmd": "anim_ik",
        "clip": clip.name,
        "target": target_name,
        "bones": affected_bones,
        "samples": sample_times.len(),
        "keyframes_written": added,
        "max_reach_error_m": (max_reach_err * 10000.0).round() / 10000.0,
    }))
}

/// Swap left/right naming conventions (`_L`<->`_R`, `.L`<->`.R`, `left`<->`right`) for X-mirrored bones.
pub fn swap_lr_bone_name(name: &str) -> Option<String> {
    if let Some(s) = name.strip_suffix("_L") { return Some(format!("{s}_R")); }
    if let Some(s) = name.strip_suffix("_R") { return Some(format!("{s}_L")); }
    if let Some(s) = name.strip_suffix("_l") { return Some(format!("{s}_r")); }
    if let Some(s) = name.strip_suffix("_r") { return Some(format!("{s}_l")); }
    if let Some(s) = name.strip_suffix(".L") { return Some(format!("{s}.R")); }
    if let Some(s) = name.strip_suffix(".R") { return Some(format!("{s}.L")); }
    if let Some(s) = name.strip_prefix("L_") { return Some(format!("R_{s}")); }
    if let Some(s) = name.strip_prefix("R_") { return Some(format!("L_{s}")); }
    if let Some(s) = name.strip_prefix("left_") { return Some(format!("right_{s}")); }
    if let Some(s) = name.strip_prefix("right_") { return Some(format!("left_{s}")); }
    if let Some(s) = name.strip_prefix("Left") { return Some(format!("Right{s}")); }
    if let Some(s) = name.strip_prefix("Right") { return Some(format!("Left{s}")); }
    if let Some(pos) = name.find("_L_") {
        return Some(format!("{}_R_{}", &name[..pos], &name[pos + 3..]));
    }
    if let Some(pos) = name.find("_R_") {
        return Some(format!("{}_L_{}", &name[..pos], &name[pos + 3..]));
    }
    None
}

/// Build an index remap table mapping each bone index to its X-mirrored twin index (or itself if center bone).
pub fn build_lr_bone_remap(rig: &RigData) -> Vec<u16> {
    let idx_map: HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    rig.bones.iter().enumerate().map(|(i, b)| {
        if let Some(twin) = swap_lr_bone_name(&b.name) {
            if let Some(&ti) = idx_map.get(twin.as_str()) {
                return ti as u16;
            }
        }
        i as u16
    }).collect()
}

/// Remap `skin_joints[start_vert..]` using an L<->R bone remap table (fixes X-mirrored skinning!).
pub fn remap_skin_joints_slice(skin_joints: &mut [[u16; 4]], start_vert: usize, remap: &[u16]) {
    if remap.is_empty() || start_vert >= skin_joints.len() {
        return;
    }
    for js in &mut skin_joints[start_vert..] {
        for j in js.iter_mut() {
            if let Some(&mapped) = remap.get(*j as usize) {
                *j = mapped;
            }
        }
    }
}
