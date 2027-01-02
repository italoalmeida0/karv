//! Pure-Rust 3D Asset Importer (`.glb`, `.gltf`, `.obj`+`.mtl`, `.stl` binary & ASCII)
//! plus external-mesh diagnostics, topological repair, connected-island splitting, and texture baking.

use crate::io::{base64_decode, linear_to_srgb_f32};
use crate::math::{Aabb, Mat4, Vec3};
use crate::mesh::Mesh;
use crate::rig::Quat;
use crate::scene::{AnimClip, Bone, EmbeddedTexture, Keyframe, Material, Part, ProjectState, RigData};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

// ============================================================================
// Linear Algebra Helpers (column-major Mat4 matching crate::math::Mat4 & glTF)
// ============================================================================

fn mat4_from_trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> Mat4 {
    let qn = Quat(q).norm().0;
    let [x, y, z, w] = qn;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    Mat4 {
        m: [
            [(1.0 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0.0],
            [(xy - wz) * s[1], (1.0 - (xx + zz)) * s[1], (yz + wx) * s[1], 0.0],
            [(xz + wy) * s[2], (yz - wx) * s[2], (1.0 - (xx + yy)) * s[2], 0.0],
            [t[0], t[1], t[2], 1.0],
        ],
    }
}

fn mat4_from_slice(a: &[f32]) -> Mat4 {
    if a.len() < 16 {
        return Mat4::identity();
    }
    Mat4 {
        m: [
            [a[0], a[1], a[2], a[3]],
            [a[4], a[5], a[6], a[7]],
            [a[8], a[9], a[10], a[11]],
            [a[12], a[13], a[14], a[15]],
        ],
    }
}

#[inline]
fn mat4_transform_pos(m: &Mat4, p: Vec3) -> Vec3 {
    Vec3::new(
        m.m[0][0] * p.x + m.m[1][0] * p.y + m.m[2][0] * p.z + m.m[3][0],
        m.m[0][1] * p.x + m.m[1][1] * p.y + m.m[2][1] * p.z + m.m[3][1],
        m.m[0][2] * p.x + m.m[1][2] * p.y + m.m[2][2] * p.z + m.m[3][2],
    )
}

#[inline]
fn mat4_transform_vec(m: &Mat4, v: Vec3) -> Vec3 {
    Vec3::new(
        m.m[0][0] * v.x + m.m[1][0] * v.y + m.m[2][0] * v.z,
        m.m[0][1] * v.x + m.m[1][1] * v.y + m.m[2][1] * v.z,
        m.m[0][2] * v.x + m.m[1][2] * v.y + m.m[2][2] * v.z,
    )
}

fn mat4_det3(m: &Mat4) -> f32 {
    let a = m.m[0][0]; let b = m.m[1][0]; let c = m.m[2][0];
    let d = m.m[0][1]; let e = m.m[1][1]; let f = m.m[2][1];
    let g = m.m[0][2]; let h = m.m[1][2]; let i = m.m[2][2];
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

fn mat4_transform_normal(m: &Mat4, n: Vec3) -> Vec3 {
    // Cofactor matrix of upper-left 3x3 scaled by sign(det) handles both non-uniform AND negative/mirrored scales!
    let a = m.m[0][0]; let b = m.m[1][0]; let c = m.m[2][0];
    let d = m.m[0][1]; let e = m.m[1][1]; let f = m.m[2][1];
    let g = m.m[0][2]; let h = m.m[1][2]; let i = m.m[2][2];
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    let sign = if det < 0.0 { -1.0 } else { 1.0 };
    Vec3::new(
        (c00 * n.x + c01 * n.y + c02 * n.z) * sign,
        (c10 * n.x + c11 * n.y + c12 * n.z) * sign,
        (c20 * n.x + c21 * n.y + c22 * n.z) * sign,
    )
    .norm_or(Vec3::Y)
}

fn mat4_extract_rotation_quat(m: &Mat4) -> Quat {
    let mut c0 = Vec3::new(m.m[0][0], m.m[0][1], m.m[0][2]);
    let mut c1 = Vec3::new(m.m[1][0], m.m[1][1], m.m[1][2]);
    // Negate c0 when det < 0 so reflection is isolated into sx and rotation stays proper SO(3)!
    if mat4_det3(m) < 0.0 {
        c0 = -c0;
    }
    c0 = c0.norm_or(Vec3::X);
    c1 = (c1 - c0 * c0.dot(c1)).norm_or(Vec3::Y);
    let c2 = c0.cross(c1).norm_or(Vec3::Z);
    // Rotation matrix elements R[row][col]
    let m00 = c0.x; let m01 = c1.x; let m02 = c2.x;
    let m10 = c0.y; let m11 = c1.y; let m12 = c2.y;
    let m20 = c0.z; let m21 = c1.z; let m22 = c2.z;
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).max(1e-8).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).max(1e-8).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).max(1e-8).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    Quat(q).norm()
}

fn mat4_decompose_trs(m: &Mat4) -> ([f32; 3], Quat, [f32; 3]) {
    let t = [m.m[3][0], m.m[3][1], m.m[3][2]];
    let mut sx = Vec3::new(m.m[0][0], m.m[0][1], m.m[0][2]).len();
    let sy = Vec3::new(m.m[1][0], m.m[1][1], m.m[1][2]).len();
    let sz = Vec3::new(m.m[2][0], m.m[2][1], m.m[2][2]).len();
    if mat4_det3(m) < 0.0 {
        sx = -sx;
    }
    let q = mat4_extract_rotation_quat(m);
    (t, q, [sx, sy, sz])
}

fn quat_inv(q: Quat) -> Quat {
    let n = q.norm().0;
    Quat([-n[0], -n[1], -n[2], n[3]])
}

/// Exact inverse of `crate::rig::Quat::from_euler_xyz_deg` (`q = qz * qy * qx`).
fn quat_to_euler_xyz_deg(q: Quat) -> [f32; 3] {
    let [x, y, z, w] = q.norm().0;
    let m00 = 1.0 - 2.0 * (y * y + z * z);
    let m01 = 2.0 * (x * y - z * w);
    let m10 = 2.0 * (x * y + z * w);
    let m11 = 1.0 - 2.0 * (x * x + z * z);
    let m20 = 2.0 * (x * z - y * w);
    let m21 = 2.0 * (y * z + x * w);
    let m22 = 1.0 - 2.0 * (x * x + y * y);

    let sin_y = (-m20).clamp(-1.0, 1.0);
    let ry = sin_y.asin();
    let (rx, rz) = if sin_y.abs() < 0.9999 {
        (m21.atan2(m22), m10.atan2(m00))
    } else if sin_y > 0.0 {
        (m01.atan2(m11), 0.0)
    } else {
        ((-m01).atan2(m11), 0.0)
    };
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

fn sanitize_ident(raw: &str) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    let trimmed = s.trim_matches('_').to_string();
    if trimmed.is_empty() { "part".into() } else { trimmed }
}

fn unique_part_name(existing: &BTreeMap<String, Part>, base: &str) -> String {
    let clean = sanitize_ident(base);
    if !existing.contains_key(&clean) {
        return clean;
    }
    for i in 1..100_000 {
        let cand = format!("{clean}_{i}");
        if !existing.contains_key(&cand) {
            return cand;
        }
    }
    format!("{clean}_{}", existing.len())
}

fn unique_tex_name(existing: &BTreeMap<String, EmbeddedTexture>, base: &str) -> String {
    let clean = sanitize_ident(base);
    if !existing.contains_key(&clean) {
        return clean;
    }
    for i in 1..100_000 {
        let cand = format!("{clean}_{i}");
        if !existing.contains_key(&cand) {
            return cand;
        }
    }
    format!("{clean}_{}", existing.len())
}

/// Strictly validate a relative external sub-resource path (glTF URI, OBJ mtllib, MTL map_Kd).
/// Blocks rooted paths (`/` or `\`), Windows drive letters/URI schemes (`:`), NUL bytes, and `..` traversal,
/// while allowing valid filenames containing dots (e.g. `wood..albedo.png`).
fn validate_rel_subresource(raw: &str) -> Result<PathBuf, String> {
    let s = raw.trim();
    if s.is_empty() || s.contains('\0') || s.contains(':') || s.starts_with('/') || s.starts_with('\\') {
        return Err(format!("unsafe external resource path rejected: '{raw}'"));
    }
    let normalized = s.replace('\\', "/");
    let mut clean = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            std::path::Component::Normal(p) => clean.push(p),
            std::path::Component::CurDir => {}
            _ => return Err(format!("unsafe external resource path rejected: '{raw}'")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("unsafe external resource path rejected: '{raw}'"));
    }
    Ok(clean)
}

/// Resolve a validated relative sub-resource under `sub_dir`, enforcing BOTH canonical containment inside
/// `asset_root` (blocks symlinks/junctions escaping the asset folder) AND `resolve_read_path(state, ...)`.
fn resolve_subresource_in_dir(
    state: &ProjectState,
    asset_root: &Path,
    sub_dir: &Path,
    rel: &Path,
    raw_label: &str,
) -> Result<PathBuf, String> {
    let full = sub_dir.join(rel);
    if !crate::engine::canonical_within_base(&full, asset_root) {
        return Err(format!(
            "external resource '{raw_label}' resolves outside asset directory '{}'",
            asset_root.display()
        ));
    }
    crate::engine::resolve_read_path(state, &full.to_string_lossy())
}

// ============================================================================
// glTF 2.0 / GLB Accessor & Buffer Reader
// ============================================================================

struct GltfDoc {
    json: Value,
    buffers: Vec<Vec<u8>>,
    base_dir: PathBuf,
}

impl GltfDoc {
    fn resolve_uri_bytes(&self, state: &ProjectState, uri: &str) -> Result<Vec<u8>, String> {
        if let Some(rest) = uri.strip_prefix("data:") {
            let comma = rest.find(',').ok_or("malformed data: URI in glTF")?;
            let meta = &rest[..comma];
            let payload = &rest[comma + 1..];
            if meta.ends_with(";base64") {
                return base64_decode(payload);
            }
            return Ok(payload.as_bytes().to_vec());
        }
        let decoded = percent_decode(uri);
        let rel = validate_rel_subresource(&decoded)?;
        let safe = resolve_subresource_in_dir(state, &self.base_dir, &self.base_dir, &rel, uri)?;
        std::fs::read(&safe).map_err(|e| format!("failed to read glTF resource '{}': {e}", safe.display()))
    }

    fn read_accessor_f32(&self, acc_idx: usize) -> Result<(Vec<f32>, usize), String> {
        let acc = self.json.get("accessors").and_then(|v| v.get(acc_idx))
            .ok_or_else(|| format!("missing glTF accessor {acc_idx}"))?;
        let count_u64 = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
        let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126) as u32;
        let normalized = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
        let num_comp = gltf_type_components(acc.get("type").and_then(|v| v.as_str()).unwrap_or("SCALAR"));
        let count = usize::try_from(count_u64).map_err(|_| "glTF accessor count overflow")?;
        let total_elems = count.checked_mul(num_comp).ok_or("glTF accessor element count overflow")?;
        if count > 10_000_000 || total_elems > 20_000_000 {
            return Err(format!("glTF accessor {acc_idx} count {count} exceeds safety limit"));
        }

        let bv_idx_opt = acc.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize);
        if bv_idx_opt.is_none() && total_elems > 1_000_000 {
            return Err(format!("glTF zero-initialized accessor {acc_idx} ({total_elems} floats) exceeds safety limit"));
        }

        // Validate ALL buffer bounds with checked arithmetic BEFORE allocating `out`!
        let mut src_spec: Option<(&[u8], usize, usize, usize, usize)> = None;
        if let Some(bv_idx) = bv_idx_opt {
            let bv = self.json.get("bufferViews").and_then(|v| v.get(bv_idx))
                .ok_or_else(|| format!("missing glTF bufferView {bv_idx}"))?;
            let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let buf = self.buffers.get(buf_idx)
                .ok_or_else(|| format!("missing glTF buffer {buf_idx}"))?;
            let bv_off = usize::try_from(bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "bufferView byteOffset overflow")?;
            let bv_len = usize::try_from(bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or((buf.len().saturating_sub(bv_off)) as u64))
                .map_err(|_| "bufferView byteLength overflow")?;
            let bv_end = bv_off.checked_add(bv_len).filter(|&e| e <= buf.len())
                .ok_or_else(|| format!("glTF bufferView {bv_idx} exceeds buffer bounds"))?;
            let acc_off = usize::try_from(acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "accessor byteOffset overflow")?;
            let comp_size = gltf_component_size(comp_type);
            let elem_size = comp_size.checked_mul(num_comp).ok_or("element size overflow")?;
            let stride = match bv.get("byteStride").and_then(|v| v.as_u64()) {
                Some(s) => usize::try_from(s).map_err(|_| "byteStride overflow")?.max(elem_size),
                None => elem_size,
            };
            let base = bv_off.checked_add(acc_off).ok_or("accessor buffer offset overflow")?;
            if count > 0 {
                let last_off = base
                    .checked_add((count - 1).checked_mul(stride).ok_or("accessor stride overflow")?)
                    .ok_or("accessor last offset overflow")?;
                let end = last_off.checked_add(elem_size).ok_or("accessor end offset overflow")?;
                if end > bv_end {
                    return Err(format!("glTF accessor {acc_idx} out of bufferView bounds"));
                }
            }
            src_spec = Some((buf.as_slice(), base, stride, comp_size, elem_size));
        }

        let mut out = vec![0.0f32; total_elems];
        if let Some((buf, base, stride, comp_size, _elem_size)) = src_spec {
            for i in 0..count {
                let off = base + i * stride;
                for c in 0..num_comp {
                    out[i * num_comp + c] = read_component_f32(buf, off + c * comp_size, comp_type, normalized);
                }
            }
        }
        // Apply optional sparse accessor overrides (glTF 2.0 §3.6.2.3) with full checked bounds
        if let Some(sparse) = acc.get("sparse") {
            let scount = usize::try_from(sparse.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "sparse count overflow")?;
            if scount > count {
                return Err(format!("glTF sparse count {scount} exceeds accessor count {count}"));
            }
            if scount > 0 {
                let s_idx = sparse.get("indices").ok_or("sparse missing indices")?;
                let s_val = sparse.get("values").ok_or("sparse missing values")?;
                let idx_bv = s_idx.get("bufferView").and_then(|v| v.as_u64()).ok_or("sparse indices missing bufferView")? as usize;
                let idx_off = usize::try_from(s_idx.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                    .map_err(|_| "sparse indices byteOffset overflow")?;
                let idx_ct = s_idx.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5123) as u32;
                let val_bv = s_val.get("bufferView").and_then(|v| v.as_u64()).ok_or("sparse values missing bufferView")? as usize;
                let val_off = usize::try_from(s_val.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                    .map_err(|_| "sparse values byteOffset overflow")?;

                let bv_i = self.json.get("bufferViews").and_then(|v| v.get(idx_bv)).ok_or("sparse idx bufferView OOB")?;
                let buf_i = self.buffers.get(bv_i.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize).ok_or("sparse idx buffer OOB")?;
                let bvi_off = usize::try_from(bv_i.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0)).map_err(|_| "sparse idx bv offset overflow")?;
                let bvi_len = usize::try_from(bv_i.get("byteLength").and_then(|v| v.as_u64()).unwrap_or((buf_i.len().saturating_sub(bvi_off)) as u64)).map_err(|_| "sparse idx bv len overflow")?;
                let bvi_end = bvi_off.checked_add(bvi_len).filter(|&e| e <= buf_i.len()).ok_or("sparse idx bufferView OOB")?;
                let bi_base = bvi_off.checked_add(idx_off).ok_or("sparse idx base overflow")?;
                let idx_cs = gltf_component_size(idx_ct);
                let idx_end = bi_base.checked_add(scount.checked_mul(idx_cs).ok_or("sparse idx size overflow")?).ok_or("sparse idx end overflow")?;
                if idx_end > bvi_end {
                    return Err("sparse indices out of bufferView bounds".into());
                }

                let bv_v = self.json.get("bufferViews").and_then(|v| v.get(val_bv)).ok_or("sparse val bufferView OOB")?;
                let buf_v = self.buffers.get(bv_v.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize).ok_or("sparse val buffer OOB")?;
                let bvv_off = usize::try_from(bv_v.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0)).map_err(|_| "sparse val bv offset overflow")?;
                let bvv_len = usize::try_from(bv_v.get("byteLength").and_then(|v| v.as_u64()).unwrap_or((buf_v.len().saturating_sub(bvv_off)) as u64)).map_err(|_| "sparse val bv len overflow")?;
                let bvv_end = bvv_off.checked_add(bvv_len).filter(|&e| e <= buf_v.len()).ok_or("sparse val bufferView OOB")?;
                let bv_base = bvv_off.checked_add(val_off).ok_or("sparse val base overflow")?;
                let comp_size = gltf_component_size(comp_type);
                let elem_size = comp_size.checked_mul(num_comp).ok_or("sparse elem size overflow")?;
                let val_end = bv_base.checked_add(scount.checked_mul(elem_size).ok_or("sparse val size overflow")?).ok_or("sparse val end overflow")?;
                if val_end > bvv_end {
                    return Err("sparse values out of bufferView bounds".into());
                }

                for k in 0..scount {
                    let ioff = bi_base + k * idx_cs;
                    let voff = bv_base + k * elem_size;
                    let dst_i = read_component_u32(buf_i, ioff, idx_ct) as usize;
                    if dst_i < count {
                        for c in 0..num_comp {
                            out[dst_i * num_comp + c] = read_component_f32(buf_v, voff + c * comp_size, comp_type, normalized);
                        }
                    }
                }
            }
        }
        Ok((out, num_comp))
    }

    fn read_accessor_u32(&self, acc_idx: usize) -> Result<Vec<u32>, String> {
        let acc = self.json.get("accessors").and_then(|v| v.get(acc_idx))
            .ok_or_else(|| format!("missing glTF accessor {acc_idx}"))?;
        let count_u64 = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
        let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5123) as u32;
        let num_comp = gltf_type_components(acc.get("type").and_then(|v| v.as_str()).unwrap_or("SCALAR"));
        let count = usize::try_from(count_u64).map_err(|_| "glTF index accessor count overflow")?;
        let total_elems = count.checked_mul(num_comp).ok_or("glTF index element count overflow")?;
        if count > 20_000_000 || total_elems > 20_000_000 {
            return Err(format!("glTF index accessor {acc_idx} count {count} exceeds safety limit"));
        }

        let bv_idx_opt = acc.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize);
        if bv_idx_opt.is_none() && total_elems > 1_000_000 {
            return Err(format!("glTF zero-initialized index accessor {acc_idx} exceeds safety limit"));
        }

        let mut src_spec: Option<(&[u8], usize, usize, usize)> = None;
        if let Some(bv_idx) = bv_idx_opt {
            let bv = self.json.get("bufferViews").and_then(|v| v.get(bv_idx))
                .ok_or_else(|| format!("missing glTF bufferView {bv_idx}"))?;
            let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let buf = self.buffers.get(buf_idx)
                .ok_or_else(|| format!("missing glTF buffer {buf_idx}"))?;
            let bv_off = usize::try_from(bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "bufferView byteOffset overflow")?;
            let bv_len = usize::try_from(bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or((buf.len().saturating_sub(bv_off)) as u64))
                .map_err(|_| "bufferView byteLength overflow")?;
            let bv_end = bv_off.checked_add(bv_len).filter(|&e| e <= buf.len())
                .ok_or_else(|| format!("glTF bufferView {bv_idx} exceeds buffer bounds"))?;
            let acc_off = usize::try_from(acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "accessor byteOffset overflow")?;
            let comp_size = gltf_component_size(comp_type);
            let elem_size = comp_size.checked_mul(num_comp).ok_or("element size overflow")?;
            let stride = match bv.get("byteStride").and_then(|v| v.as_u64()) {
                Some(s) => usize::try_from(s).map_err(|_| "byteStride overflow")?.max(elem_size),
                None => elem_size,
            };
            let base = bv_off.checked_add(acc_off).ok_or("buffer offset overflow")?;
            if count > 0 {
                let last_off = base
                    .checked_add((count - 1).checked_mul(stride).ok_or("accessor stride overflow")?)
                    .ok_or("accessor last offset overflow")?;
                let end = last_off.checked_add(elem_size).ok_or("accessor end offset overflow")?;
                if end > bv_end {
                    return Err(format!("glTF accessor {acc_idx} out of bufferView bounds"));
                }
            }
            src_spec = Some((buf.as_slice(), base, stride, comp_size));
        }
        let mut out = vec![0u32; total_elems];
        if let Some((buf, base, stride, comp_size)) = src_spec {
            for i in 0..count {
                let off = base + i * stride;
                for c in 0..num_comp {
                    out[i * num_comp + c] = read_component_u32(buf, off + c * comp_size, comp_type);
                }
            }
        }
        Ok(out)
    }

    fn read_image_bytes(&self, state: &ProjectState, img_idx: usize) -> Result<(Vec<u8>, String), String> {
        let img = self.json.get("images").and_then(|v| v.get(img_idx))
            .ok_or_else(|| format!("missing glTF image {img_idx}"))?;
        let mime = img.get("mimeType").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if let Some(bv_idx) = img.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) {
            let bv = self.json.get("bufferViews").and_then(|v| v.get(bv_idx))
                .ok_or_else(|| format!("missing image bufferView {bv_idx}"))?;
            let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let buf = self.buffers.get(buf_idx).ok_or("missing image buffer")?;
            let off = usize::try_from(bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "image bufferView byteOffset overflow")?;
            let len = usize::try_from(bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "image bufferView byteLength overflow")?;
            let end = off.checked_add(len).filter(|&e| e <= buf.len())
                .ok_or_else(|| format!("image {img_idx} bufferView out of bounds"))?;
            return Ok((buf[off..end].to_vec(), mime));
        }
        if let Some(uri) = img.get("uri").and_then(|v| v.as_str()) {
            let bytes = self.resolve_uri_bytes(state, uri)?;
            let hint = if !mime.is_empty() { mime } else { uri.to_string() };
            return Ok((bytes, hint));
        }
        Err(format!("glTF image {img_idx} has neither bufferView nor uri"))
    }
}

fn gltf_type_components(t: &str) -> usize {
    match t {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" | "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => 1,
    }
}

fn gltf_component_size(ct: u32) -> usize {
    match ct {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => 4,
    }
}

#[inline]
fn read_component_f32(buf: &[u8], off: usize, ct: u32, normalized: bool) -> f32 {
    match ct {
        5126 => f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]),
        5120 => {
            let v = buf[off] as i8 as f32;
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5121 => {
            let v = buf[off] as f32;
            if normalized { v / 255.0 } else { v }
        }
        5122 => {
            let v = i16::from_le_bytes([buf[off], buf[off + 1]]) as f32;
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        5123 => {
            let v = u16::from_le_bytes([buf[off], buf[off + 1]]) as f32;
            if normalized { v / 65535.0 } else { v }
        }
        5125 => u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as f32,
        _ => 0.0,
    }
}

#[inline]
fn read_component_u32(buf: &[u8], off: usize, ct: u32) -> u32 {
    match ct {
        5121 => buf[off] as u32,
        5120 => (buf[off] as i8).max(0) as u32,
        5123 => u16::from_le_bytes([buf[off], buf[off + 1]]) as u32,
        5122 => i16::from_le_bytes([buf[off], buf[off + 1]]).max(0) as u32,
        5125 => u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]),
        5126 => f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]).max(0.0) as u32,
        _ => 0,
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ============================================================================
// Import Options & Main Dispatch (`import_mesh`)
// ============================================================================

struct ImportOpts {
    prefix: String,
    group: String,
    replace: bool,
    merge_primitives: bool,
    normalize_height: Option<f32>,
    scale: f32,
    ground: bool,
    center: bool,
    rotate_deg: [f32; 3],
    import_rig: bool,
    import_animations: bool,
    import_textures: bool,
    bake_vertex_colors: bool,
    split_islands: bool,
}

struct ImportReport {
    format: String,
    imported_parts: Vec<String>,
    textures_imported: usize,
    bones_imported: usize,
    animations_imported: Vec<String>,
    morphs_imported: usize,
    warnings: Vec<String>,
}

pub fn cmd_import_mesh(state: &mut ProjectState, cmd: &Value) -> Result<Value, String> {
    let raw_path = cmd.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
    if raw_path.is_empty() {
        return Err("import_mesh requires 'path' (.glb, .gltf, .obj, or .stl)".into());
    }
    let path = crate::engine::resolve_read_path(state, raw_path)?;
    let bytes = std::fs::read(&path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("file '{}' is empty", path.display()));
    }

    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(sanitize_ident)
        .unwrap_or_else(|| "imported".into());
    let prefix = cmd
        .get("name")
        .or_else(|| cmd.get("prefix"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(sanitize_ident)
        .unwrap_or_else(|| stem.clone());
    let group = cmd
        .get("group")
        .and_then(|v| v.as_str())
        .map(sanitize_ident)
        .unwrap_or_else(|| prefix.clone());
    let replace = cmd.get("replace").and_then(|v| v.as_bool()).unwrap_or(false);
    let merge_primitives = cmd.get("merge_primitives").and_then(|v| v.as_bool()).unwrap_or(false);
    let normalize_height = cmd
        .get("normalize_height")
        .or_else(|| cmd.get("height"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v.is_finite() && v > 1e-4);
    let scale = match cmd.get("scale").filter(|v| !v.is_null()) {
        None => 1.0f32,
        Some(v) => {
            let s = v.as_f64().ok_or("import_mesh 'scale' must be a finite positive number")? as f32;
            if !s.is_finite() || s <= 1e-6 {
                return Err(format!("import_mesh 'scale' must be > 0 (got {s})"));
            }
            s
        }
    };
    let ground = cmd.get("ground").and_then(|v| v.as_bool()).unwrap_or(false);
    let center = cmd.get("center").and_then(|v| v.as_bool()).unwrap_or(false);
    let rotate_deg = cmd
        .get("rotate_deg")
        .or_else(|| cmd.get("rot"))
        .and_then(|v| v.as_array())
        .filter(|a| a.len() >= 3)
        .map(|a| [
            a[0].as_f64().unwrap_or(0.0) as f32,
            a[1].as_f64().unwrap_or(0.0) as f32,
            a[2].as_f64().unwrap_or(0.0) as f32,
        ])
        .unwrap_or([0.0, 0.0, 0.0]);
    let import_rig = cmd.get("import_rig").and_then(|v| v.as_bool()).unwrap_or(true);
    let import_animations = cmd.get("import_animations").and_then(|v| v.as_bool()).unwrap_or(true);
    let import_textures = cmd.get("import_textures").and_then(|v| v.as_bool()).unwrap_or(true);
    let bake_vertex_colors = cmd.get("bake_vertex_colors").and_then(|v| v.as_bool()).unwrap_or(false);
    let split_islands_opt = cmd.get("split_islands").and_then(|v| v.as_bool()).unwrap_or(false);

    let opts = ImportOpts {
        prefix: prefix.clone(),
        group,
        replace,
        merge_primitives,
        normalize_height,
        scale,
        ground,
        center,
        rotate_deg,
        import_rig,
        import_animations,
        import_textures,
        bake_vertex_colors,
        split_islands: split_islands_opt,
    };

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // Detect format by magic bytes first, then extension (give clear error for truncated/corrupt .glb!)
    let has_glb_magic = bytes.len() >= 12 && &bytes[0..4] == b"glTF";
    if ext == "glb" && !has_glb_magic {
        return Err("invalid or truncated GLB file (missing valid 12-byte 'glTF' binary header)".into());
    }
    let is_glb = has_glb_magic;
    let is_gltf = !is_glb && (ext == "gltf" || (ext != "obj" && ext != "stl" && bytes.iter().find(|&&b| !b.is_ascii_whitespace()) == Some(&b'{')));
    let is_stl = !is_glb && !is_gltf && (ext == "stl" || is_likely_stl(&bytes));
    let is_obj = !is_glb && !is_gltf && !is_stl && ext == "obj";

    if !is_glb && !is_gltf && !is_stl && !is_obj {
        return Err(format!(
            "unsupported 3D format '{}' (supported: .glb, .gltf, .obj, .stl)",
            path.display()
        ));
    }

    if opts.replace {
        state.scene.parts.clear();
        state.scene.textures.clear();
        state.scene.rig = None;
        state.scene.active_pose.clear();
        state.scene.animations.clear();
        state.scene.approved_parts.clear();
        state.scene.name = prefix.clone();
    }

    let mut report = if is_glb || is_gltf {
        import_gltf_or_glb(state, &path, &bytes, is_glb, &opts)?
    } else if is_obj {
        import_obj(state, &path, &bytes, &opts)?
    } else {
        import_stl(state, &bytes, &opts)?
    };

    if report.imported_parts.is_empty() {
        return Err(format!("no geometry found in '{}'", path.display()));
    }
    if opts.bake_vertex_colors && !opts.import_textures {
        report.warnings.push("bake_vertex_colors=true had no effect because import_textures=false".into());
    }

    // Apply optional post-import transform (rotation, scale / normalize_height, center XZ, ground Y=0)
    // Consistently transforms BOTH imported parts (preserving custom smooth normals!) AND any newly imported rig bones + animation translations!
    let mut bb = Aabb::empty();
    for pn in &report.imported_parts {
        if let Some(p) = state.scene.parts.get(pn) {
            bb = bb.union(&p.mesh.bbox());
        }
    }
    let has_rot = opts.rotate_deg[0].abs() > 1e-4 || opts.rotate_deg[1].abs() > 1e-4 || opts.rotate_deg[2].abs() > 1e-4;
    let rot_q = if has_rot { Quat::from_euler_xyz_deg(opts.rotate_deg) } else { Quat::IDENTITY };

    // Rotate first around bbox center if requested
    if has_rot && bb.is_valid() {
        let pivot = bb.center();
        for pn in &report.imported_parts {
            if let Some(p) = state.scene.parts.get_mut(pn) {
                let saved_n = if !p.mesh.flat_shading && p.mesh.normals.len() == p.mesh.positions.len() {
                    Some(p.mesh.normals.iter().map(|&n| rot_q.rot_vec(n).norm_or(Vec3::Y)).collect::<Vec<_>>())
                } else {
                    None
                };
                for v in &mut p.mesh.positions {
                    *v = pivot + rot_q.rot_vec(*v - pivot);
                }
                for deltas in p.mesh.morph_targets.values_mut() {
                    for d in deltas.iter_mut() {
                        let rv = rot_q.rot_vec(Vec3::from_arr(*d));
                        *d = rv.to_arr();
                    }
                }
                p.mesh.compute_normals();
                if let Some(sn) = saved_n {
                    p.mesh.normals = sn;
                }
            }
        }
        if report.bones_imported > 0 {
            if let Some(ref mut rig) = state.scene.rig {
                let start_b = rig.bones.len().saturating_sub(report.bones_imported);
                let mut moved_bones: HashSet<String> = HashSet::new();
                for b in &mut rig.bones[start_b..] {
                    moved_bones.insert(b.name.clone());
                    b.head = (pivot + rot_q.rot_vec(Vec3::from_arr(b.head) - pivot)).to_arr();
                    b.tail = (pivot + rot_q.rot_vec(Vec3::from_arr(b.tail) - pivot)).to_arr();
                }
                for s in &mut rig.sockets {
                    if moved_bones.contains(&s.bone) {
                        s.offset = rot_q.rot_vec(Vec3::from_arr(s.offset)).to_arr();
                        let sq = Quat::from_euler_xyz_deg(s.rot_deg);
                        s.rot_deg = quat_to_euler_xyz_deg(rot_q.mul(sq));
                    }
                }
            }
            for aname in &report.animations_imported {
                if let Some(clip) = state.scene.animations.get_mut(aname) {
                    for kf in &mut clip.keyframes {
                        let qk = Quat::from_euler_xyz_deg(kf.rot_deg);
                        let qnew = rot_q.mul(qk).mul(quat_inv(rot_q));
                        kf.rot_deg = quat_to_euler_xyz_deg(qnew);
                        if let Some(ref mut tp) = kf.pos {
                            *tp = rot_q.rot_vec(Vec3::from_arr(*tp)).to_arr();
                        }
                    }
                }
            }
        }
        bb = Aabb::empty();
        for pn in &report.imported_parts {
            if let Some(p) = state.scene.parts.get(pn) {
                bb = bb.union(&p.mesh.bbox());
            }
        }
    }

    let mut eff_scale = opts.scale;
    if let Some(target_h) = opts.normalize_height {
        let cur_h = bb.size().y;
        if cur_h > 1e-6 {
            eff_scale *= target_h / cur_h;
        }
    }

    if (eff_scale - 1.0).abs() > 1e-6 || opts.center || opts.ground {
        let c0 = bb.center();
        let shift = Vec3::new(
            if opts.center { -c0.x * eff_scale } else { 0.0 },
            if opts.ground { -bb.min.y * eff_scale } else { 0.0 },
            if opts.center { -c0.z * eff_scale } else { 0.0 },
        );
        for pn in &report.imported_parts {
            if let Some(p) = state.scene.parts.get_mut(pn) {
                let saved_n = if !p.mesh.flat_shading && p.mesh.normals.len() == p.mesh.positions.len() {
                    Some(p.mesh.normals.clone())
                } else {
                    None
                };
                for v in &mut p.mesh.positions {
                    *v = *v * eff_scale + shift;
                }
                for deltas in p.mesh.morph_targets.values_mut() {
                    for d in deltas.iter_mut() {
                        d[0] *= eff_scale;
                        d[1] *= eff_scale;
                        d[2] *= eff_scale;
                    }
                }
                p.mesh.compute_normals();
                if let Some(sn) = saved_n {
                    p.mesh.normals = sn;
                }
            }
        }
        if report.bones_imported > 0 {
            if let Some(ref mut rig) = state.scene.rig {
                let start_b = rig.bones.len().saturating_sub(report.bones_imported);
                let mut scaled_bones: HashSet<String> = HashSet::new();
                for b in &mut rig.bones[start_b..] {
                    scaled_bones.insert(b.name.clone());
                    b.head = (Vec3::from_arr(b.head) * eff_scale + shift).to_arr();
                    b.tail = (Vec3::from_arr(b.tail) * eff_scale + shift).to_arr();
                }
                for s in &mut rig.sockets {
                    if scaled_bones.contains(&s.bone) {
                        s.offset = (Vec3::from_arr(s.offset) * eff_scale).to_arr();
                    }
                }
            }
            for aname in &report.animations_imported {
                if let Some(clip) = state.scene.animations.get_mut(aname) {
                    for kf in &mut clip.keyframes {
                        if let Some(ref mut tp) = kf.pos {
                            tp[0] *= eff_scale;
                            tp[1] *= eff_scale;
                            tp[2] *= eff_scale;
                        }
                    }
                }
            }
        }
    }

    // Optional automatic island splitting on import
    if opts.split_islands {
        let orig_list = report.imported_parts.clone();
        let mut new_list = Vec::new();
        for pn in orig_list {
            let split_res = split_part_islands_inner(state, &pn, 1, None, None, true, true)?;
            if split_res.is_empty() {
                new_list.push(pn);
            } else {
                new_list.extend(split_res);
            }
        }
        report.imported_parts = new_list;
    }

    // Compute final stats across imported parts
    let mut final_bb = Aabb::empty();
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    for pn in &report.imported_parts {
        if let Some(p) = state.scene.parts.get(pn) {
            final_bb = final_bb.union(&p.mesh.bbox());
            total_verts += p.mesh.positions.len();
            total_tris += p.mesh.indices.len();
        }
    }

    Ok(json!({
        "ok": true,
        "cmd": "import_mesh",
        "format": report.format,
        "path": path.display().to_string(),
        "parts": report.imported_parts,
        "part_count": report.imported_parts.len(),
        "verts": total_verts,
        "tris": total_tris,
        "textures_imported": report.textures_imported,
        "bones_imported": report.bones_imported,
        "animations_imported": report.animations_imported,
        "morphs_imported": report.morphs_imported,
        "bbox_min": final_bb.min.to_arr(),
        "bbox_max": final_bb.max.to_arr(),
        "size": final_bb.size().to_arr(),
        "warnings": report.warnings,
    }))
}

// ============================================================================
// glTF 2.0 & Binary GLB Importer
// ============================================================================

fn import_gltf_or_glb(
    state: &mut ProjectState,
    path: &Path,
    bytes: &[u8],
    is_glb: bool,
    opts: &ImportOpts,
) -> Result<ImportReport, String> {
    let base_dir = path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    let (json_val, glb_bin): (Value, Option<Vec<u8>>) = if is_glb {
        if bytes.len() < 20 {
            return Err("truncated GLB header".into());
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != 2 {
            return Err(format!("unsupported GLB version {version} (only glTF 2.0 is supported)"));
        }
        let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let end = total_len.min(bytes.len());
        let mut off = 12usize;
        let mut json_chunk: Option<&[u8]> = None;
        let mut bin_chunk: Option<Vec<u8>> = None;
        while off + 8 <= end {
            let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
            let ctype = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
            off += 8;
            if off + clen > end {
                return Err("truncated GLB chunk".into());
            }
            let slice = &bytes[off..off + clen];
            if ctype == 0x4E4F534A && json_chunk.is_none() {
                json_chunk = Some(slice);
            } else if ctype == 0x004E4942 && bin_chunk.is_none() {
                bin_chunk = Some(slice.to_vec());
            }
            off += clen;
        }
        let jc = json_chunk.ok_or("GLB missing JSON chunk")?;
        let v: Value = serde_json::from_slice(jc).map_err(|e| format!("invalid GLB JSON chunk: {e}"))?;
        (v, bin_chunk)
    } else {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("invalid glTF JSON: {e}"))?;
        (v, None)
    };

    // Load all buffers
    let mut doc = GltfDoc {
        json: json_val,
        buffers: Vec::new(),
        base_dir,
    };
    let mut warnings: Vec<String> = Vec::new();
    let buf_defs = doc.json.get("buffers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    for (bi, bdef) in buf_defs.iter().enumerate() {
        if let Some(uri) = bdef.get("uri").and_then(|v| v.as_str()) {
            let data = doc.resolve_uri_bytes(state, uri)?;
            doc.buffers.push(data);
        } else if bi == 0 {
            if let Some(ref b) = glb_bin {
                doc.buffers.push(b.clone());
            } else {
                doc.buffers.push(Vec::new());
            }
        } else {
            doc.buffers.push(Vec::new());
        }
    }
    if doc.buffers.is_empty() {
        if let Some(b) = glb_bin {
            doc.buffers.push(b);
        }
    }

    // Warn on unsupported mesh compression extensions (Draco / Meshopt)
    if let Some(exts) = doc.json.get("extensionsRequired").and_then(|v| v.as_array()) {
        for e in exts {
            if let Some(s) = e.as_str() {
                if s == "KHR_draco_mesh_compression" || s == "EXT_meshopt_compression" {
                    return Err(format!("glTF uses unsupported required compression extension '{s}' — decompress with gltf-transform/Blender first"));
                }
            }
        }
    }

    // Decode & embed textures (deduplicated by image index AND underlying bufferView/URI, with 256 MB total pixel budget!)
    let mut img_idx_to_tex_key: HashMap<usize, String> = HashMap::new();
    let mut src_sig_to_tex_key: HashMap<String, String> = HashMap::new();
    let mut total_tex_bytes: usize = 0;
    const MAX_TOTAL_TEX_BYTES: usize = 256 * 1024 * 1024;
    let mut textures_imported = 0usize;
    let tex_defs = doc.json.get("textures").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut resolve_gltf_tex = |tex_idx: usize,
                                state: &mut ProjectState,
                                warnings: &mut Vec<String>|
     -> Option<String> {
        if !opts.import_textures {
            return None;
        }
        let tdef = tex_defs.get(tex_idx)?;
        let src_img = tdef.get("source").and_then(|v| v.as_u64())? as usize;
        if let Some(k) = img_idx_to_tex_key.get(&src_img) {
            return Some(k.clone());
        }
        let sig = doc.json.get("images").and_then(|v| v.get(src_img)).and_then(|im| {
            if let Some(bv) = im.get("bufferView").and_then(|v| v.as_u64()) {
                Some(format!("bv:{bv}"))
            } else {
                im.get("uri").and_then(|v| v.as_str()).map(|u| format!("uri:{u}"))
            }
        });
        if let Some(ref s) = sig {
            if let Some(k) = src_sig_to_tex_key.get(s) {
                img_idx_to_tex_key.insert(src_img, k.clone());
                return Some(k.clone());
            }
        }
        match doc.read_image_bytes(state, src_img) {
            Ok((raw, hint)) => match EmbeddedTexture::from_encoded_bytes(&raw, &hint) {
                Ok(tex) => {
                    let dec_bytes = tex.rgba.len();
                    if total_tex_bytes.saturating_add(dec_bytes) > MAX_TOTAL_TEX_BYTES {
                        warnings.push(format!("skipped texture image {src_img}: total decoded texture memory budget (256 MB) exceeded"));
                        return None;
                    }
                    total_tex_bytes = total_tex_bytes.saturating_add(dec_bytes);
                    let img_name = doc
                        .json
                        .get("images")
                        .and_then(|v| v.get(src_img))
                        .and_then(|v| v.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("tex");
                    let key = unique_tex_name(&state.scene.textures, &format!("{}_{}_{}", opts.prefix, img_name, src_img));
                    state.scene.textures.insert(key.clone(), tex);
                    img_idx_to_tex_key.insert(src_img, key.clone());
                    if let Some(s) = sig {
                        src_sig_to_tex_key.insert(s, key.clone());
                    }
                    textures_imported += 1;
                    Some(key)
                }
                Err(e) => {
                    warnings.push(format!("skipped texture image {src_img}: {e}"));
                    None
                }
            },
            Err(e) => {
                warnings.push(format!("failed to load image {src_img}: {e}"));
                None
            }
        }
    };

    // Parse KHR_texture_transform helper: returns (offset[2], rotation_rad, scale[2]) if present
    fn parse_khr_tex_xform(tex_info: Option<&Value>) -> Option<([f32; 2], f32, [f32; 2])> {
        let xf = tex_info?.get("extensions")?.get("KHR_texture_transform")?;
        let off = xf.get("offset").and_then(|v| v.as_array()).filter(|a| a.len() >= 2).map(|a| [
            a[0].as_f64().unwrap_or(0.0) as f32,
            a[1].as_f64().unwrap_or(0.0) as f32,
        ]).unwrap_or([0.0, 0.0]);
        let rot = xf.get("rotation").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let sc = xf.get("scale").and_then(|v| v.as_array()).filter(|a| a.len() >= 2).map(|a| [
            a[0].as_f64().unwrap_or(1.0) as f32,
            a[1].as_f64().unwrap_or(1.0) as f32,
        ]).unwrap_or([1.0, 1.0]);
        if off[0].abs() < 1e-6 && off[1].abs() < 1e-6 && rot.abs() < 1e-6 && (sc[0] - 1.0).abs() < 1e-6 && (sc[1] - 1.0).abs() < 1e-6 {
            None
        } else {
            Some((off, rot, sc))
        }
    }
    fn parse_tex_coord(tex_info: Option<&Value>) -> Option<usize> {
        let ti = tex_info?;
        if let Some(tc) = ti.get("extensions").and_then(|e| e.get("KHR_texture_transform")).and_then(|x| x.get("texCoord")).and_then(|v| v.as_u64()) {
            return Some(tc as usize);
        }
        ti.get("texCoord").and_then(|v| v.as_u64()).map(|v| v as usize)
    }

    // Parse all materials
    struct ParsedMat {
        mat: Material,
        base_color_srgb: [f32; 3],
        uv_xform: Option<([f32; 2], f32, [f32; 2])>,
        tex_coord: usize,
    }
    let mat_defs = doc.json.get("materials").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut parsed_mats: Vec<ParsedMat> = Vec::with_capacity(mat_defs.len());
    let mut warned_unsupported: HashSet<String> = HashSet::new();
    for mdef in &mat_defs {
        let mut mat = Material::default();
        mat.preset = mdef.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("pbr").to_string();
        mat.double_sided = mdef.get("doubleSided").and_then(|v| v.as_bool()).unwrap_or(false);
        mat.alpha_mode = mdef.get("alphaMode").and_then(|v| v.as_str()).unwrap_or("OPAQUE").to_string();
        mat.alpha_cutoff = mdef.get("alphaCutoff").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;

        let mut base_lin = [1.0f32, 1.0, 1.0, 1.0];
        let mut uv_xform: Option<([f32; 2], f32, [f32; 2])> = None;
        let mut tex_coord_opt: Option<usize> = None;
        let mut record_uv_xf = |slot: &str, ti: Option<&Value>, warnings: &mut Vec<String>| {
            if tex_coord_opt.is_none() {
                if let Some(tc) = parse_tex_coord(ti) {
                    tex_coord_opt = Some(tc);
                }
            }
            if let Some(xf) = parse_khr_tex_xform(ti) {
                if let Some(prev) = uv_xform {
                    let same = (prev.0[0] - xf.0[0]).abs() < 1e-4
                        && (prev.0[1] - xf.0[1]).abs() < 1e-4
                        && (prev.1 - xf.1).abs() < 1e-4
                        && (prev.2[0] - xf.2[0]).abs() < 1e-4
                        && (prev.2[1] - xf.2[1]).abs() < 1e-4;
                    if !same {
                        warnings.push(format!("material '{}': per-slot KHR_texture_transform on {slot} differs from primary transform; using primary UV transform", mat.preset));
                    }
                } else {
                    uv_xform = Some(xf);
                }
            }
        };
        if let Some(pbr) = mdef.get("pbrMetallicRoughness") {
            if let Some(arr) = pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
                for k in 0..arr.len().min(4) {
                    base_lin[k] = arr[k].as_f64().unwrap_or(1.0) as f32;
                }
            }
            mat.metallic = pbr.get("metallicFactor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            mat.roughness = pbr.get("roughnessFactor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let bc_ti = pbr.get("baseColorTexture");
            record_uv_xf("baseColorTexture", bc_ti, &mut warnings);
            if let Some(ti) = bc_ti.and_then(|v| v.get("index")).and_then(|v| v.as_u64()) {
                mat.albedo_tex = resolve_gltf_tex(ti as usize, state, &mut warnings);
            }
            let mr_ti = pbr.get("metallicRoughnessTexture");
            record_uv_xf("metallicRoughnessTexture", mr_ti, &mut warnings);
            if let Some(ti) = mr_ti.and_then(|v| v.get("index")).and_then(|v| v.as_u64()) {
                mat.mr_tex = resolve_gltf_tex(ti as usize, state, &mut warnings);
            }
        }
        if mat.alpha_mode == "BLEND" {
            mat.opacity = base_lin[3].clamp(0.0, 1.0);
        } else {
            mat.opacity = 1.0;
        }
        let nrm_ti = mdef.get("normalTexture");
        record_uv_xf("normalTexture", nrm_ti, &mut warnings);
        if let Some(ti) = nrm_ti.and_then(|v| v.get("index")).and_then(|v| v.as_u64()) {
            mat.normal_tex = resolve_gltf_tex(ti as usize, state, &mut warnings);
        }
        let em_ti = mdef.get("emissiveTexture");
        record_uv_xf("emissiveTexture", em_ti, &mut warnings);
        if let Some(ti) = em_ti.and_then(|v| v.get("index")).and_then(|v| v.as_u64()) {
            mat.emissive_tex = resolve_gltf_tex(ti as usize, state, &mut warnings);
        }
        if mdef.get("occlusionTexture").is_some() && warned_unsupported.insert("occlusionTexture".into()) {
            warnings.push("glTF occlusionTexture is not sampled separately (studio mode computes real raytraced AO)".into());
        }
        if let Some(ef) = mdef.get("emissiveFactor").and_then(|v| v.as_array()) {
            if ef.len() >= 3 {
                let er = linear_to_srgb_f32(ef[0].as_f64().unwrap_or(0.0) as f32);
                let eg = linear_to_srgb_f32(ef[1].as_f64().unwrap_or(0.0) as f32);
                let eb = linear_to_srgb_f32(ef[2].as_f64().unwrap_or(0.0) as f32);
                if er > 1e-4 || eg > 1e-4 || eb > 1e-4 {
                    mat.emissive = [er, eg, eb];
                    mat.emissive_strength = 1.0;
                }
            }
        }
        if let Some(exts) = mdef.get("extensions").and_then(|v| v.as_object()) {
            if let Some(es) = exts.get("KHR_materials_emissive_strength").and_then(|v| v.get("emissiveStrength")).and_then(|v| v.as_f64()) {
                mat.emissive_strength = (es as f32).max(0.0);
            }
            if let Some(ior) = exts.get("KHR_materials_ior").and_then(|v| v.get("ior")).and_then(|v| v.as_f64()) {
                mat.ior = (ior as f32).clamp(1.0, 2.6);
            }
            if let Some(tr) = exts.get("KHR_materials_transmission").and_then(|v| v.get("transmissionFactor")).and_then(|v| v.as_f64()) {
                let t = (tr as f32).clamp(0.0, 1.0);
                if t > 0.05 {
                    // Map transmissionFactor=1.0 -> clear ~0.12 opacity so automotive/architectural glass stays crystal clear!
                    mat.opacity = (1.0 - t * 0.88).clamp(0.10, 0.95);
                }
            }
            if let Some(cc) = exts.get("KHR_materials_clearcoat") {
                mat.clearcoat = cc.get("clearcoatFactor").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                mat.clearcoat_roughness = cc.get("clearcoatRoughnessFactor").and_then(|v| v.as_f64()).unwrap_or(0.08) as f32;
                if cc.get("clearcoatTexture").is_some() && warned_unsupported.insert("clearcoatTexture".into()) {
                    warnings.push("glTF KHR_materials_clearcoat clearcoatTexture map is approximated by scalar clearcoatFactor".into());
                }
            }
            if let Some(sh) = exts.get("KHR_materials_sheen") {
                if let Some(sc) = sh.get("sheenColorFactor").and_then(|v| v.as_array()) {
                    let avg = (sc.first().and_then(|v| v.as_f64()).unwrap_or(0.0)
                        + sc.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0)
                        + sc.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0)) as f32 / 3.0;
                    mat.sheen = avg.clamp(0.0, 1.0);
                }
                if sh.get("sheenColorTexture").is_some() && warned_unsupported.insert("sheenColorTexture".into()) {
                    warnings.push("glTF KHR_materials_sheen sheenColorTexture map is approximated by scalar sheen".into());
                }
            }
            if let Some(an) = exts.get("KHR_materials_anisotropy") {
                if let Some(st) = an.get("anisotropyStrength").and_then(|v| v.as_f64()) {
                    mat.anisotropy = (st as f32).clamp(0.0, 0.95);
                }
                if let Some(rot) = an.get("anisotropyRotation").and_then(|v| v.as_f64()) {
                    mat.anisotropy_rotation = (rot as f32).to_degrees().rem_euclid(360.0);
                }
                if an.get("anisotropyTexture").is_some() && warned_unsupported.insert("anisotropyTexture".into()) {
                    warnings.push("glTF KHR_materials_anisotropy anisotropyTexture map is approximated by scalar anisotropy".into());
                }
            }
        }
        let base_srgb = [
            linear_to_srgb_f32(base_lin[0]),
            linear_to_srgb_f32(base_lin[1]),
            linear_to_srgb_f32(base_lin[2]),
        ];
        parsed_mats.push(ParsedMat { mat, base_color_srgb: base_srgb, uv_xform, tex_coord: tex_coord_opt.unwrap_or(0) });
    }

    // Build full node hierarchy & world rest transforms (cycle-safe!)
    let nodes = doc.json.get("nodes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let n_nodes = nodes.len();
    let mut node_local_t = vec![[0.0f32; 3]; n_nodes];
    let mut node_local_r = vec![Quat::IDENTITY; n_nodes];
    let mut node_local_s = vec![[1.0f32, 1.0, 1.0]; n_nodes];
    let mut node_local_mat = vec![Mat4::identity(); n_nodes];
    let mut node_parent: Vec<Option<usize>> = vec![None; n_nodes];
    let mut node_children: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];

    for (ni, nd) in nodes.iter().enumerate() {
        if let Some(m_arr) = nd.get("matrix").and_then(|v| v.as_array()) {
            let mf: Vec<f32> = m_arr.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
            let lm = mat4_from_slice(&mf);
            let (t, r, s) = mat4_decompose_trs(&lm);
            node_local_t[ni] = t;
            node_local_r[ni] = r;
            node_local_s[ni] = s;
            node_local_mat[ni] = lm;
        } else {
            let t = nd.get("translation").and_then(|v| v.as_array()).filter(|a| a.len() >= 3).map(|a| [
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            ]).unwrap_or([0.0, 0.0, 0.0]);
            let r = nd.get("rotation").and_then(|v| v.as_array()).filter(|a| a.len() >= 4).map(|a| [
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
                a[3].as_f64().unwrap_or(1.0) as f32,
            ]).unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let s = nd.get("scale").and_then(|v| v.as_array()).filter(|a| a.len() >= 3).map(|a| [
                a[0].as_f64().unwrap_or(1.0) as f32,
                a[1].as_f64().unwrap_or(1.0) as f32,
                a[2].as_f64().unwrap_or(1.0) as f32,
            ]).unwrap_or([1.0, 1.0, 1.0]);
            node_local_t[ni] = t;
            node_local_r[ni] = Quat(r).norm();
            node_local_s[ni] = s;
            node_local_mat[ni] = mat4_from_trs(t, r, s);
        }
        if let Some(ch) = nd.get("children").and_then(|v| v.as_array()) {
            for c in ch {
                if let Some(ci) = c.as_u64().map(|x| x as usize) {
                    if ci < n_nodes && ci != ni {
                        node_children[ni].push(ci);
                        node_parent[ci] = Some(ni);
                    }
                }
            }
        }
    }

    // Determine active scene roots
    let default_scene = doc.json.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let scene_roots: Vec<usize> = doc
        .json
        .get("scenes")
        .and_then(|v| v.get(default_scene))
        .and_then(|s| s.get("nodes"))
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).filter(|&i| i < n_nodes).collect())
        .unwrap_or_else(|| (0..n_nodes).filter(|&i| node_parent[i].is_none()).collect());

    let mut node_world = vec![Mat4::identity(); n_nodes];
    let mut visited = vec![false; n_nodes];
    fn compute_world(
        ni: usize,
        parent_m: &Mat4,
        local: &[Mat4],
        children: &[Vec<usize>],
        world: &mut [Mat4],
        visited: &mut [bool],
    ) {
        if visited[ni] {
            return;
        }
        visited[ni] = true;
        let wm = parent_m.mul_mat(&local[ni]);
        world[ni] = wm;
        for &ci in &children[ni] {
            compute_world(ci, &wm, local, children, world, visited);
        }
    }
    for &ri in &scene_roots {
        compute_world(ri, &Mat4::identity(), &node_local_mat, &node_children, &mut node_world, &mut visited);
    }
    let has_explicit_scenes = doc.json.get("scenes").and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
    let in_active_scene = visited.clone();
    for ni in 0..n_nodes {
        if !visited[ni] && node_parent[ni].is_none() {
            compute_world(ni, &Mat4::identity(), &node_local_mat, &node_children, &mut node_world, &mut visited);
        }
    }

    // Import Skins -> RigData bones + per-skin inverseBindMatrices
    let skins = doc.json.get("skins").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut node_to_bone_idx: HashMap<usize, usize> = HashMap::new();
    let mut skin_joint_to_karv_bone: Vec<Vec<u16>> = Vec::new();
    let mut skin_rest_mats: Vec<Vec<Mat4>> = Vec::new();
    let mut bones_imported = 0usize;

    // Also collect animated non-skin nodes so rigid node animations (like BrainStem!) work!
    let anims_json = doc.json.get("animations").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut anim_nodes: HashSet<usize> = HashSet::new();
    if opts.import_rig && opts.import_animations {
        for adef in &anims_json {
            if let Some(chs) = adef.get("channels").and_then(|v| v.as_array()) {
                for ch in chs {
                    if let Some(tn) = ch.get("target").and_then(|t| t.get("node")).and_then(|v| v.as_u64()) {
                        anim_nodes.insert(tn as usize);
                    }
                }
            }
        }
    }

    if opts.import_rig && (!skins.is_empty() || !anim_nodes.is_empty()) {
        // Collect all nodes that should become bones (all skin joints + any animated transform nodes)
        let mut bone_nodes_ordered: Vec<usize> = Vec::new();
        let mut bone_node_set: HashSet<usize> = HashSet::new();
        for sdef in &skins {
            if let Some(jarr) = sdef.get("joints").and_then(|v| v.as_array()) {
                for jv in jarr {
                    if let Some(jn) = jv.as_u64().map(|x| x as usize) {
                        if jn < n_nodes && bone_node_set.insert(jn) {
                            bone_nodes_ordered.push(jn);
                        }
                    }
                }
            }
        }
        // Also include animated non-skin nodes (e.g. animated root Armature or rigid props alongside a skinned character)
        for ni in 0..n_nodes {
            if anim_nodes.contains(&ni) && bone_node_set.insert(ni) {
                bone_nodes_ordered.push(ni);
            }
        }

        if !bone_nodes_ordered.is_empty() {
            // Topologically sort bone nodes so parents always precede children
            let mut topo: Vec<usize> = Vec::with_capacity(bone_nodes_ordered.len());
            let mut added: HashSet<usize> = HashSet::new();
            fn visit_bone(
                ni: usize,
                set: &HashSet<usize>,
                parent: &[Option<usize>],
                added: &mut HashSet<usize>,
                topo: &mut Vec<usize>,
                depth: usize,
            ) {
                if added.contains(&ni) || depth > 256 {
                    return;
                }
                let mut cur = parent[ni];
                while let Some(p) = cur {
                    if set.contains(&p) {
                        visit_bone(p, set, parent, added, topo, depth + 1);
                        break;
                    }
                    cur = parent[p];
                }
                if added.insert(ni) {
                    topo.push(ni);
                }
            }
            for &ni in &bone_nodes_ordered {
                visit_bone(ni, &bone_node_set, &node_parent, &mut added, &mut topo, 0);
            }

            let rig = state.scene.rig.get_or_insert_with(RigData::default);
            let mut used_names: HashSet<String> = rig.bones.iter().map(|b| b.name.clone()).collect();
            let mut node_to_bname: HashMap<usize, String> = HashMap::new();

            // Estimate average bone spacing for leaf bone tails
            let mut bone_positions: Vec<Vec3> = Vec::with_capacity(topo.len());
            for &ni in &topo {
                bone_positions.push(mat4_transform_pos(&node_world[ni], Vec3::ZERO));
            }
            let mut b_aabb = Aabb::empty();
            for &p in &bone_positions { b_aabb.expand(p); }
            let default_tail_len = (b_aabb.size().len() * 0.06).max(0.05);

            for &ni in &topo {
                let raw_name = nodes[ni]
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("bone_{ni}"));
                let mut bname = sanitize_ident(&raw_name);
                if used_names.contains(&bname) {
                    for k in 1..10_000 {
                        let c = format!("{bname}_{k}");
                        if !used_names.contains(&c) {
                            bname = c;
                            break;
                        }
                    }
                }
                used_names.insert(bname.clone());
                node_to_bname.insert(ni, bname.clone());
                let bi = rig.bones.len();
                node_to_bone_idx.insert(ni, bi);

                // Nearest ancestor that is also a bone
                let mut parent_name = None;
                let mut cur = node_parent[ni];
                while let Some(p) = cur {
                    if let Some(pn) = node_to_bname.get(&p) {
                        parent_name = Some(pn.clone());
                        break;
                    }
                    cur = node_parent[p];
                }

                let head = mat4_transform_pos(&node_world[ni], Vec3::ZERO);
                // Tail points toward average child bone head, or extends from parent direction!
                let child_bones: Vec<Vec3> = node_children[ni]
                    .iter()
                    .filter(|c| bone_node_set.contains(c))
                    .map(|&c| mat4_transform_pos(&node_world[c], Vec3::ZERO))
                    .collect();
                let tail = if !child_bones.is_empty() {
                    let mut sum = Vec3::ZERO;
                    for p in &child_bones { sum = sum + *p; }
                    let avg = sum * (1.0 / child_bones.len() as f32);
                    if avg.dist(head) > 1e-5 { avg } else { head + Vec3::new(0.0, default_tail_len, 0.0) }
                } else if let Some(p) = node_parent[ni].filter(|p| bone_node_set.contains(p)) {
                    let phead = mat4_transform_pos(&node_world[p], Vec3::ZERO);
                    let dir = (head - phead).norm_or(Vec3::Y);
                    head + dir * (head.dist(phead) * 0.5).clamp(default_tail_len * 0.4, default_tail_len * 1.5)
                } else {
                    head + Vec3::new(0.0, default_tail_len, 0.0)
                };

                rig.bones.push(Bone {
                    name: bname.clone(),
                    parent: parent_name,
                    head: head.to_arr(),
                    tail: tail.to_arr(),
                    roll_deg: 0.0,
                });
                bones_imported += 1;

                // Import attachment sockets parented to this bone (empty non-bone child nodes marked karvSocket or named socket_*/grip)
                for &ci in &node_children[ni] {
                    if bone_node_set.contains(&ci) || nodes[ci].get("mesh").is_some() {
                        continue;
                    }
                    let is_tagged = nodes[ci].get("extras").and_then(|e| e.get("karvSocket")).and_then(|v| v.as_bool()) == Some(true);
                    let cname_raw = nodes[ci].get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let clc = cname_raw.to_ascii_lowercase();
                    let is_named_sock = !cname_raw.is_empty() && (clc.starts_with("socket") || clc.ends_with("_socket") || clc.ends_with("_grip") || clc == "grip");
                    if is_tagged || is_named_sock {
                        let base_sname = sanitize_ident(if cname_raw.is_empty() { "socket" } else { cname_raw });
                        let mut sname = base_sname.clone();
                        if rig.sockets.iter().any(|s| s.name == sname) || rig.bones.iter().any(|b| b.name == sname) {
                            sname = format!("{bname}_{base_sname}");
                            let mut k = 2usize;
                            while rig.sockets.iter().any(|s| s.name == sname) || rig.bones.iter().any(|b| b.name == sname) {
                                sname = format!("{bname}_{base_sname}_{k}");
                                k += 1;
                            }
                        }
                        let s_world = mat4_transform_pos(&node_world[ci], Vec3::ZERO);
                        let s_off = (s_world - head).to_arr();
                        let s_rot = quat_to_euler_xyz_deg(mat4_extract_rotation_quat(&node_world[ci]));
                        rig.sockets.push(crate::scene::RigSocket {
                            name: sname,
                            bone: bname.clone(),
                            offset: s_off,
                            rot_deg: s_rot,
                        });
                    }
                }
            }
        }

        // Precompute per-skin joint mapping & rest-pose skin matrices (`W_joint_rest[j] * IBM[j]`)
        for sdef in &skins {
            let joints: Vec<usize> = sdef
                .get("joints")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect())
                .unwrap_or_default();
            let ibms: Vec<Mat4> = if let Some(ibm_acc) = sdef.get("inverseBindMatrices").and_then(|v| v.as_u64()) {
                match doc.read_accessor_f32(ibm_acc as usize) {
                    Ok((vals, 16)) => (0..joints.len())
                        .map(|j| {
                            if (j + 1) * 16 <= vals.len() {
                                mat4_from_slice(&vals[j * 16..(j + 1) * 16])
                            } else {
                                Mat4::identity()
                            }
                        })
                        .collect(),
                    _ => vec![Mat4::identity(); joints.len()],
                }
            } else {
                vec![Mat4::identity(); joints.len()]
            };

            let mut jmap = Vec::with_capacity(joints.len());
            let mut rmats = Vec::with_capacity(joints.len());
            for (j, &jn) in joints.iter().enumerate() {
                let bi = node_to_bone_idx.get(&jn).copied().unwrap_or(0) as u16;
                jmap.push(bi);
                let wj = if jn < n_nodes { node_world[jn] } else { Mat4::identity() };
                rmats.push(wj.mul_mat(&ibms[j]));
            }
            skin_joint_to_karv_bone.push(jmap);
            skin_rest_mats.push(rmats);
        }
    }

    // Import Meshes referenced by scene nodes
    let meshes_json = doc.json.get("meshes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut imported_parts: Vec<String> = Vec::new();
    let mut morphs_imported = 0usize;

    for (ni, nd) in nodes.iter().enumerate() {
        if has_explicit_scenes && !in_active_scene[ni] {
            continue;
        }
        let Some(mi) = nd.get("mesh").and_then(|v| v.as_u64()).map(|x| x as usize) else {
            continue;
        };
        let Some(mdef) = meshes_json.get(mi) else { continue };
        let Some(prims) = mdef.get("primitives").and_then(|v| v.as_array()) else { continue };

        let node_name = nd
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| mdef.get("name").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()))
            .unwrap_or(&opts.prefix);
        let skin_idx = if opts.import_rig {
            nd.get("skin").and_then(|v| v.as_u64()).map(|x| x as usize).filter(|&s| s < skin_rest_mats.len())
        } else {
            None
        };
        let target_names: Vec<String> = mdef
            .get("extras")
            .and_then(|e| e.get("targetNames"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().enumerate().map(|(i, x)| x.as_str().map(sanitize_ident).unwrap_or_else(|| format!("morph_{i}"))).collect())
            .unwrap_or_default();
        let default_weights: Vec<f32> = nd
            .get("weights")
            .or_else(|| mdef.get("weights"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_default();

        let world_m = node_world[ni];
        let flip_winding = skin_idx.is_none() && mat4_det3(&world_m) < 0.0;

        // If node has no skin, check if it or an ancestor is an animated bone -> rigid binding!
        let rigid_bone_name: Option<String> = if skin_idx.is_none() && !node_to_bone_idx.is_empty() {
            let mut cur = Some(ni);
            let mut found = None;
            while let Some(cn) = cur {
                if let Some(&bi) = node_to_bone_idx.get(&cn) {
                    if let Some(ref rig) = state.scene.rig {
                        found = rig.bones.get(bi).map(|b| b.name.clone());
                    }
                    break;
                }
                cur = node_parent[cn];
            }
            found
        } else {
            None
        };

        let mut merged_mesh: Option<Mesh> = None;
        let mut merged_mat: Option<Material> = None;

        for (pi, prim) in prims.iter().enumerate() {
            let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
            if !matches!(mode, 4 | 5 | 6) {
                warnings.push(format!("skipped non-triangle primitive mode {mode} in mesh '{node_name}'"));
                continue;
            }
            let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) else { continue };
            let Some(pos_acc) = attrs.get("POSITION").and_then(|v| v.as_u64()).map(|x| x as usize) else { continue };
            let (pos_raw, pos_c) = doc.read_accessor_f32(pos_acc)?;
            if pos_c < 3 || pos_raw.is_empty() {
                continue;
            }
            let vcount = pos_raw.len() / pos_c;

            // Material (resolved first so we pick the right TEXCOORD_{n} channel!)
            let (mut mat, base_col, mat_uv_xf, mat_tc) = if let Some(mi_idx) = prim.get("material").and_then(|v| v.as_u64()).map(|x| x as usize) {
                if let Some(pm) = parsed_mats.get(mi_idx) {
                    (pm.mat.clone(), pm.base_color_srgb, pm.uv_xform, pm.tex_coord)
                } else {
                    (Material::default(), [0.80, 0.80, 0.80], None, 0)
                }
            } else {
                (Material::default(), [0.80, 0.80, 0.80], None, 0)
            };

            let nrm_raw = attrs
                .get("NORMAL")
                .and_then(|v| v.as_u64())
                .and_then(|a| doc.read_accessor_f32(a as usize).ok())
                .filter(|(v, c)| *c >= 3 && v.len() / *c == vcount);
            let tc_key = format!("TEXCOORD_{mat_tc}");
            let uv_raw = attrs
                .get(&tc_key)
                .or_else(|| attrs.get("TEXCOORD_0"))
                .and_then(|v| v.as_u64())
                .and_then(|a| doc.read_accessor_f32(a as usize).ok())
                .filter(|(v, c)| *c >= 2 && v.len() / *c == vcount);
            let col_raw = attrs
                .get("COLOR_0")
                .and_then(|v| v.as_u64())
                .and_then(|a| doc.read_accessor_f32(a as usize).ok())
                .filter(|(v, c)| (*c == 3 || *c == 4) && v.len() / *c == vcount);
            let joints_raw = if skin_idx.is_some() {
                attrs.get("JOINTS_0").and_then(|v| v.as_u64()).and_then(|a| doc.read_accessor_u32(a as usize).ok())
                    .filter(|v| v.len() == vcount * 4)
            } else {
                None
            };
            let weights_raw = if skin_idx.is_some() {
                attrs.get("WEIGHTS_0").and_then(|v| v.as_u64()).and_then(|a| doc.read_accessor_f32(a as usize).ok())
                    .filter(|(v, c)| *c == 4 && v.len() == vcount * 4)
            } else {
                None
            };

            let raw_idx: Vec<u32> = if let Some(ia) = prim.get("indices").and_then(|v| v.as_u64()) {
                doc.read_accessor_u32(ia as usize)?
            } else {
                (0..vcount as u32).collect()
            };

            let mut mesh = Mesh::new();
            mesh.flat_shading = nrm_raw.is_none();
            mesh.positions.reserve(vcount);
            mesh.colors.reserve(vcount);

            let has_skin_data = skin_idx.is_some() && joints_raw.is_some() && weights_raw.is_some();
            if has_skin_data {
                mesh.skin_joints.reserve(vcount);
                mesh.skin_weights.reserve(vcount);
            }
            if uv_raw.is_some() {
                mesh.uvs.reserve(vcount);
            }

            let mut any_flip_skin = false;
            let mut non_finite_verts = 0usize;
            for i in 0..vcount {
                let p_local = Vec3::new(pos_raw[i * pos_c], pos_raw[i * pos_c + 1], pos_raw[i * pos_c + 2]);
                let p_world = if has_skin_data {
                    let si = skin_idx.unwrap();
                    let jarr = joints_raw.as_ref().unwrap();
                    let warr = &weights_raw.as_ref().unwrap().0;
                    let rmats = &skin_rest_mats[si];
                    let jmap = &skin_joint_to_karv_bone[si];
                    let mut js = [0u16; 4];
                    let mut ws = [0.0f32; 4];
                    let mut wsum = 0.0f32;
                    for k in 0..4 {
                        let ji = jarr[i * 4 + k] as usize;
                        let wk = warr[i * 4 + k];
                        if ji < jmap.len() && wk.is_finite() && wk > 0.0 {
                            js[k] = jmap[ji];
                            ws[k] = wk;
                            wsum += wk;
                        }
                    }
                    if wsum > 1e-6 {
                        for k in 0..4 { ws[k] /= wsum; }
                    } else {
                        js = [jmap.first().copied().unwrap_or(0), 0, 0, 0];
                        ws = [1.0, 0.0, 0.0, 0.0];
                    }
                    mesh.skin_joints.push(js);
                    mesh.skin_weights.push(ws);

                    let mut pw = Vec3::ZERO;
                    for k in 0..4 {
                        if ws[k] > 1e-6 {
                            let ji = jarr[i * 4 + k] as usize;
                            let sm = if ji < rmats.len() { &rmats[ji] } else { &world_m };
                            if i == 0 && k == 0 && mat4_det3(sm) < 0.0 {
                                any_flip_skin = true;
                            }
                            pw = pw + mat4_transform_pos(sm, p_local) * ws[k];
                        }
                    }
                    pw
                } else {
                    mat4_transform_pos(&world_m, p_local)
                };
                if p_world.x.is_finite() && p_world.y.is_finite() && p_world.z.is_finite() {
                    mesh.positions.push(p_world);
                } else {
                    non_finite_verts += 1;
                    mesh.positions.push(Vec3::ZERO);
                }

                let mut vc = base_col;
                if let Some((ref cv, cc)) = col_raw {
                    let cr = linear_to_srgb_f32(cv[i * cc]);
                    let cg = linear_to_srgb_f32(cv[i * cc + 1]);
                    let cb = linear_to_srgb_f32(cv[i * cc + 2]);
                    vc = [vc[0] * cr, vc[1] * cg, vc[2] * cb];
                }
                if let Some((ref uvv, uvc)) = uv_raw {
                    let mut u = uvv[i * uvc];
                    let mut v = uvv[i * uvc + 1];
                    if !u.is_finite() { u = 0.0; }
                    if !v.is_finite() { v = 0.0; }
                    if let Some((off, rot, sc)) = mat_uv_xf {
                        let su = u * sc[0];
                        let sv = v * sc[1];
                        let (sr, cr) = rot.sin_cos();
                        u = cr * su + sr * sv + off[0];
                        v = -sr * su + cr * sv + off[1];
                    }
                    mesh.uvs.push([u, v]);
                }
                mesh.colors.push(vc);
            }
            if non_finite_verts > 0 {
                warnings.push(format!("sanitized {non_finite_verts} non-finite vertex position(s) in '{node_name}'"));
            }

            // Build triangle indices according to glTF primitive mode
            let do_flip = flip_winding || any_flip_skin;
            let mut oob_tris = 0usize;
            let mut push_tri = |a: u32, b: u32, c: u32| {
                if (a as usize) >= vcount || (b as usize) >= vcount || (c as usize) >= vcount {
                    oob_tris += 1;
                    return;
                }
                if a != b && b != c && a != c {
                    if do_flip {
                        mesh.indices.push([a, c, b]);
                    } else {
                        mesh.indices.push([a, b, c]);
                    }
                }
            };
            match mode {
                4 => {
                    for tri in raw_idx.chunks_exact(3) {
                        push_tri(tri[0], tri[1], tri[2]);
                    }
                }
                5 => {
                    for k in 0..raw_idx.len().saturating_sub(2) {
                        if k % 2 == 0 {
                            push_tri(raw_idx[k], raw_idx[k + 1], raw_idx[k + 2]);
                        } else {
                            push_tri(raw_idx[k], raw_idx[k + 2], raw_idx[k + 1]);
                        }
                    }
                }
                6 => {
                    for k in 1..raw_idx.len().saturating_sub(1) {
                        push_tri(raw_idx[0], raw_idx[k], raw_idx[k + 1]);
                    }
                }
                _ => {}
            }
            if oob_tris > 0 {
                warnings.push(format!("skipped {oob_tris} triangle(s) with out-of-bounds vertex indices in '{node_name}'"));
            }
            if mesh.indices.is_empty() {
                continue;
            }

            // Import Morph Targets (`primitive.targets`), respecting glTF 2.0 §3.7.3.2 skinning order!
            if let Some(targets) = prim.get("targets").and_then(|v| v.as_array()) {
                for (ti, tdef) in targets.iter().enumerate() {
                    if let Some(tp_acc) = tdef.get("POSITION").and_then(|v| v.as_u64()) {
                        if let Ok((dvals, dc)) = doc.read_accessor_f32(tp_acc as usize) {
                            if dc >= 3 && dvals.len() / dc == vcount {
                                let mname = target_names.get(ti).cloned().unwrap_or_else(|| format!("morph_{ti}"));
                                let mut deltas = Vec::with_capacity(vcount);
                                for i in 0..vcount {
                                    let dv = Vec3::new(dvals[i * dc], dvals[i * dc + 1], dvals[i * dc + 2]);
                                    let dw = if has_skin_data {
                                        let si = skin_idx.unwrap();
                                        let jarr = joints_raw.as_ref().unwrap();
                                        let ws = mesh.skin_weights[i];
                                        let rmats = &skin_rest_mats[si];
                                        let mut acc = Vec3::ZERO;
                                        for k in 0..4 {
                                            if ws[k] > 1e-6 {
                                                let ji = jarr[i * 4 + k] as usize;
                                                let sm = if ji < rmats.len() { &rmats[ji] } else { &world_m };
                                                acc = acc + mat4_transform_vec(sm, dv) * ws[k];
                                            }
                                        }
                                        acc
                                    } else {
                                        mat4_transform_vec(&world_m, dv)
                                    };
                                    deltas.push([
                                        if dw.x.is_finite() { dw.x } else { 0.0 },
                                        if dw.y.is_finite() { dw.y } else { 0.0 },
                                        if dw.z.is_finite() { dw.z } else { 0.0 },
                                    ]);
                                }
                                mesh.morph_targets.insert(mname.clone(), deltas);
                                if let Some(&w) = default_weights.get(ti) {
                                    if w.is_finite() && w.abs() > 1e-6 {
                                        mesh.morph_weights.insert(mname, w);
                                    }
                                }
                                morphs_imported += 1;
                            }
                        }
                    }
                }
            }

            // Optionally bake albedo_tex straight into vertex colors
            if opts.bake_vertex_colors {
                if let Some(ref tk) = mat.albedo_tex {
                    if let Some(tex) = state.scene.textures.get(tk) {
                        bake_tex_into_mesh(&mut mesh, tex);
                    }
                }
                mat.albedo_tex = None;
            }

            // Preserve smooth imported normals (transformed into world space!) when present
            mesh.compute_normals();
            if let Some((ref nv, nc)) = nrm_raw {
                if !mesh.flat_shading {
                    let mut smooth_n = Vec::with_capacity(vcount);
                    for i in 0..vcount {
                        let nl = Vec3::new(nv[i * nc], nv[i * nc + 1], nv[i * nc + 2]);
                        let nw = if has_skin_data {
                            let si = skin_idx.unwrap();
                            let jarr = joints_raw.as_ref().unwrap();
                            let warr = &weights_raw.as_ref().unwrap().0;
                            let rmats = &skin_rest_mats[si];
                            let mut acc = Vec3::ZERO;
                            for k in 0..4 {
                                let wk = warr[i * 4 + k];
                                let ji = jarr[i * 4 + k] as usize;
                                if wk > 1e-6 && ji < rmats.len() {
                                    acc = acc + mat4_transform_normal(&rmats[ji], nl) * wk;
                                }
                            }
                            acc.norm_or(mesh.normals[i])
                        } else {
                            mat4_transform_normal(&world_m, nl)
                        };
                        smooth_n.push(nw);
                    }
                    mesh.normals = smooth_n;
                }
            }

            if opts.merge_primitives {
                if let Some(ref mut mm) = merged_mesh {
                    if !mm.morph_targets.is_empty() || !mesh.morph_targets.is_empty() {
                        warnings.push(format!("merge_primitives=true cleared morph targets on '{node_name}'"));
                        morphs_imported = morphs_imported.saturating_sub(mesh.morph_targets.len());
                    }
                    mm.merge(&mesh);
                } else {
                    merged_mesh = Some(mesh);
                    merged_mat = Some(mat);
                }
            } else {
                let base_pname = if prims.len() > 1 {
                    format!("{node_name}_{pi}")
                } else {
                    node_name.to_string()
                };
                let pname = unique_part_name(&state.scene.parts, &base_pname);
                let mut part = Part::new(pname.clone(), mesh, "imported");
                part.group = opts.group.clone();
                part.material = mat;
                state.scene.parts.insert(pname.clone(), part);
                if let Some(ref rbn) = rigid_bone_name {
                    if let Some(ref mut rig) = state.scene.rig {
                        rig.part_bindings.insert(pname.clone(), rbn.clone());
                    }
                }
                imported_parts.push(pname);
            }
        }

        if let Some(mut mm) = merged_mesh {
            mm.compute_normals();
            let pname = unique_part_name(&state.scene.parts, node_name);
            let mut part = Part::new(pname.clone(), mm, "imported");
            part.group = opts.group.clone();
            if let Some(m) = merged_mat {
                part.material = m;
            }
            state.scene.parts.insert(pname.clone(), part);
            if let Some(ref rbn) = rigid_bone_name {
                if let Some(ref mut rig) = state.scene.rig {
                    rig.part_bindings.insert(pname.clone(), rbn.clone());
                }
            }
            imported_parts.push(pname);
        }
    }

    // Import Animations (`animations` -> `AnimClip` with exact world-frame bone delta rotations,
    // full STEP hold-keyframe preservation, and true CUBICSPLINE Hermite evaluation!)
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TrackInterp { Linear, Step, Cubic }
    struct Vec3Key { t: f32, v: [f32; 3], in_t: [f32; 3], out_t: [f32; 3] }
    struct QuatKey { t: f32, v: [f32; 4], in_t: [f32; 4], out_t: [f32; 4] }
    struct BoneTrack {
        t_interp: TrackInterp,
        r_interp: TrackInterp,
        s_interp: TrackInterp,
        t_keys: Vec<Vec3Key>,
        r_keys: Vec<QuatKey>,
        s_keys: Vec<Vec3Key>,
    }
    fn eval_vec3_track(keys: &[Vec3Key], interp: TrackInterp, t: f32) -> [f32; 3] {
        if keys.is_empty() { return [0.0, 0.0, 0.0]; }
        if t <= keys[0].t { return keys[0].v; }
        if t >= keys[keys.len() - 1].t { return keys[keys.len() - 1].v; }
        for w in keys.windows(2) {
            if t >= w[0].t && t < w[1].t {
                if interp == TrackInterp::Step {
                    return w[0].v;
                }
                let dt = (w[1].t - w[0].t).max(1e-6);
                let s = ((t - w[0].t) / dt).clamp(0.0, 1.0);
                if interp == TrackInterp::Cubic {
                    let s2 = s * s;
                    let s3 = s2 * s;
                    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                    let h10 = s3 - 2.0 * s2 + s;
                    let h01 = -2.0 * s3 + 3.0 * s2;
                    let h11 = s3 - s2;
                    return [
                        h00 * w[0].v[0] + h10 * dt * w[0].out_t[0] + h01 * w[1].v[0] + h11 * dt * w[1].in_t[0],
                        h00 * w[0].v[1] + h10 * dt * w[0].out_t[1] + h01 * w[1].v[1] + h11 * dt * w[1].in_t[1],
                        h00 * w[0].v[2] + h10 * dt * w[0].out_t[2] + h01 * w[1].v[2] + h11 * dt * w[1].in_t[2],
                    ];
                }
                return [
                    w[0].v[0] + (w[1].v[0] - w[0].v[0]) * s,
                    w[0].v[1] + (w[1].v[1] - w[0].v[1]) * s,
                    w[0].v[2] + (w[1].v[2] - w[0].v[2]) * s,
                ];
            }
        }
        keys[keys.len() - 1].v
    }
    fn eval_quat_track(keys: &[QuatKey], interp: TrackInterp, t: f32) -> Quat {
        if keys.is_empty() { return Quat::IDENTITY; }
        if t <= keys[0].t { return Quat(keys[0].v).norm(); }
        if t >= keys[keys.len() - 1].t { return Quat(keys[keys.len() - 1].v).norm(); }
        for w in keys.windows(2) {
            if t >= w[0].t && t < w[1].t {
                if interp == TrackInterp::Step {
                    return Quat(w[0].v).norm();
                }
                let dt = (w[1].t - w[0].t).max(1e-6);
                let s = ((t - w[0].t) / dt).clamp(0.0, 1.0);
                if interp == TrackInterp::Cubic {
                    let s2 = s * s;
                    let s3 = s2 * s;
                    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                    let h10 = s3 - 2.0 * s2 + s;
                    let h01 = -2.0 * s3 + 3.0 * s2;
                    let h11 = s3 - s2;
                    let mut q = [0.0f32; 4];
                    for c in 0..4 {
                        q[c] = h00 * w[0].v[c] + h10 * dt * w[0].out_t[c] + h01 * w[1].v[c] + h11 * dt * w[1].in_t[c];
                    }
                    return Quat(q).norm();
                }
                return Quat(w[0].v).norm().slerp(Quat(w[1].v).norm(), s);
            }
        }
        Quat(keys[keys.len() - 1].v).norm()
    }

    let mut animations_imported: Vec<String> = Vec::new();
    let mut warned_step = false;
    let mut warned_cubic = false;
    if opts.import_rig && opts.import_animations && !node_to_bone_idx.is_empty() {
        let bone_names: Vec<String> = state
            .scene
            .rig
            .as_ref()
            .map(|r| r.bones.iter().map(|b| b.name.clone()).collect())
            .unwrap_or_default();

        for (ai, adef) in anims_json.iter().enumerate() {
            let raw_aname = adef
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(sanitize_ident)
                .unwrap_or_else(|| format!("{}_anim_{ai}", opts.prefix));
            let samplers = adef.get("samplers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            let channels = adef.get("channels").and_then(|v| v.as_array()).cloned().unwrap_or_default();

            let mut tracks: BTreeMap<usize, BoneTrack> = BTreeMap::new();
            let mut duration = 0.0f32;

            for ch in &channels {
                let Some(samp_i) = ch.get("sampler").and_then(|v| v.as_u64()).map(|x| x as usize) else { continue };
                let Some(samp) = samplers.get(samp_i) else { continue };
                let Some(target) = ch.get("target") else { continue };
                let Some(tnode) = target.get("node").and_then(|v| v.as_u64()).map(|x| x as usize) else { continue };
                if !node_to_bone_idx.contains_key(&tnode) {
                    continue;
                }
                let path_str = target.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let interp_str = samp.get("interpolation").and_then(|v| v.as_str()).unwrap_or("LINEAR");
                let interp = match interp_str {
                    "STEP" => { warned_step = true; TrackInterp::Step }
                    "CUBICSPLINE" => { warned_cubic = true; TrackInterp::Cubic }
                    _ => TrackInterp::Linear,
                };
                let is_cubic = interp == TrackInterp::Cubic;
                let Some(in_acc) = samp.get("input").and_then(|v| v.as_u64()).map(|x| x as usize) else { continue };
                let Some(out_acc) = samp.get("output").and_then(|v| v.as_u64()).map(|x| x as usize) else { continue };
                let Ok((times, _)) = doc.read_accessor_f32(in_acc) else { continue };
                let Ok((vals, vcomp)) = doc.read_accessor_f32(out_acc) else { continue };
                if times.is_empty() {
                    continue;
                }
                for &tm in &times {
                    if tm.is_finite() {
                        duration = duration.max(tm);
                    }
                }
                let tr = tracks.entry(tnode).or_insert_with(|| BoneTrack {
                    t_interp: TrackInterp::Linear,
                    r_interp: TrackInterp::Linear,
                    s_interp: TrackInterp::Linear,
                    t_keys: Vec::new(),
                    r_keys: Vec::new(),
                    s_keys: Vec::new(),
                });
                match path_str {
                    "translation" if vcomp >= 3 => {
                        tr.t_interp = interp;
                        for (k, &tm) in times.iter().enumerate() {
                            if is_cubic {
                                let base = k * 3 * vcomp;
                                if base + 2 * vcomp + 2 < vals.len() {
                                    tr.t_keys.push(Vec3Key {
                                        t: tm,
                                        in_t: [vals[base], vals[base + 1], vals[base + 2]],
                                        v: [vals[base + vcomp], vals[base + vcomp + 1], vals[base + vcomp + 2]],
                                        out_t: [vals[base + 2 * vcomp], vals[base + 2 * vcomp + 1], vals[base + 2 * vcomp + 2]],
                                    });
                                }
                            } else {
                                let idx = k * vcomp;
                                if idx + 2 < vals.len() {
                                    tr.t_keys.push(Vec3Key { t: tm, v: [vals[idx], vals[idx + 1], vals[idx + 2]], in_t: [0.0; 3], out_t: [0.0; 3] });
                                }
                            }
                        }
                    }
                    "rotation" if vcomp >= 4 => {
                        tr.r_interp = interp;
                        for (k, &tm) in times.iter().enumerate() {
                            if is_cubic {
                                let base = k * 3 * vcomp;
                                if base + 2 * vcomp + 3 < vals.len() {
                                    tr.r_keys.push(QuatKey {
                                        t: tm,
                                        in_t: [vals[base], vals[base + 1], vals[base + 2], vals[base + 3]],
                                        v: [vals[base + vcomp], vals[base + vcomp + 1], vals[base + vcomp + 2], vals[base + vcomp + 3]],
                                        out_t: [vals[base + 2 * vcomp], vals[base + 2 * vcomp + 1], vals[base + 2 * vcomp + 2], vals[base + 2 * vcomp + 3]],
                                    });
                                }
                            } else {
                                let idx = k * vcomp;
                                if idx + 3 < vals.len() {
                                    tr.r_keys.push(QuatKey { t: tm, v: [vals[idx], vals[idx + 1], vals[idx + 2], vals[idx + 3]], in_t: [0.0; 4], out_t: [0.0; 4] });
                                }
                            }
                        }
                    }
                    "scale" if vcomp >= 3 => {
                        tr.s_interp = interp;
                        for (k, &tm) in times.iter().enumerate() {
                            if is_cubic {
                                let base = k * 3 * vcomp;
                                if base + 2 * vcomp + 2 < vals.len() {
                                    tr.s_keys.push(Vec3Key {
                                        t: tm,
                                        in_t: [vals[base], vals[base + 1], vals[base + 2]],
                                        v: [vals[base + vcomp], vals[base + vcomp + 1], vals[base + vcomp + 2]],
                                        out_t: [vals[base + 2 * vcomp], vals[base + 2 * vcomp + 1], vals[base + 2 * vcomp + 2]],
                                    });
                                }
                            } else {
                                let idx = k * vcomp;
                                if idx + 2 < vals.len() {
                                    tr.s_keys.push(Vec3Key { t: tm, v: [vals[idx], vals[idx + 1], vals[idx + 2]], in_t: [0.0; 3], out_t: [0.0; 3] });
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            if tracks.is_empty() || duration <= 1e-5 {
                continue;
            }

            // Convert each glTF node track into Karv world-frame delta Keyframes!
            let mut keyframes: Vec<Keyframe> = Vec::new();
            for (tnode, tr) in tracks {
                let Some(&bi) = node_to_bone_idx.get(&tnode) else { continue };
                let Some(bname) = bone_names.get(bi) else { continue };

                let parent_w = node_parent[tnode].map(|p| node_world[p]).unwrap_or_else(Mat4::identity);
                let r_parent_w = mat4_extract_rotation_quat(&parent_w);
                let r_parent_w_inv = quat_inv(r_parent_w);
                let r_rest_local_inv = quat_inv(node_local_r[tnode]);
                let t_rest_local = Vec3::from_arr(node_local_t[tnode]);
                let s_rest_local = node_local_s[tnode];

                let has_step = tr.t_interp == TrackInterp::Step || tr.r_interp == TrackInterp::Step || tr.s_interp == TrackInterp::Step;
                let has_cubic = tr.t_interp == TrackInterp::Cubic || tr.r_interp == TrackInterp::Cubic || tr.s_interp == TrackInterp::Cubic;

                // Gather sample timestamps:
                // - For CUBICSPLINE, densely sample intervals so Bezier/Hermite motion is baked accurately!
                // - For STEP, insert paired pre-step hold anchors at `t_next - 2e-4` so playback holds flat and jumps crisply!
                let mut ts: Vec<f32> = Vec::new();
                for k in &tr.t_keys { ts.push(k.t); }
                for k in &tr.r_keys { ts.push(k.t); }
                for k in &tr.s_keys { ts.push(k.t); }
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                ts.dedup_by(|a, b| (*a - *b).abs() < 1e-4);

                if has_cubic && ts.len() >= 2 {
                    let n_sub = (duration * 24.0).ceil().clamp(12.0, 48.0) as usize;
                    let t0 = ts[0];
                    let t1 = *ts.last().unwrap();
                    let mut dense = Vec::with_capacity(n_sub + 1);
                    for i in 0..=n_sub {
                        dense.push(t0 + (t1 - t0) * (i as f32 / n_sub as f32));
                    }
                    ts = dense;
                } else if has_step && ts.len() >= 2 {
                    let mut stepped = Vec::with_capacity(ts.len() * 2);
                    for (idx, &tm) in ts.iter().enumerate() {
                        if idx > 0 {
                            let prev = ts[idx - 1];
                            let hold = tm - 2e-4;
                            if hold > prev + 1e-5 {
                                stepped.push(hold);
                            }
                        }
                        stepped.push(tm);
                    }
                    ts = stepped;
                } else if ts.len() > 48 {
                    let step = (ts.len() - 1) as f32 / 47.0;
                    let mut sub = Vec::with_capacity(48);
                    for i in 0..48 {
                        sub.push(ts[(i as f32 * step).round() as usize]);
                    }
                    ts = sub;
                }

                for tm in ts {
                    let rot_deg = if !tr.r_keys.is_empty() {
                        let r_anim = eval_quat_track(&tr.r_keys, tr.r_interp, tm);
                        let q_local_delta = r_anim.mul(r_rest_local_inv);
                        let q_world_delta = r_parent_w.mul(q_local_delta).mul(r_parent_w_inv);
                        quat_to_euler_xyz_deg(q_world_delta)
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    // Always emit `Some(pos)` / `Some(scale)` on every keyframe when a bone has a T/S track so t=0 anchors are never dropped!
                    let pos = if !tr.t_keys.is_empty() {
                        let t_anim = Vec3::from_arr(eval_vec3_track(&tr.t_keys, tr.t_interp, tm));
                        let dt_world = mat4_transform_vec(&parent_w, t_anim - t_rest_local);
                        Some(dt_world.to_arr())
                    } else {
                        None
                    };
                    let scale = if !tr.s_keys.is_empty() {
                        let s_anim = eval_vec3_track(&tr.s_keys, tr.s_interp, tm);
                        Some([
                            if s_rest_local[0].abs() > 1e-5 { s_anim[0] / s_rest_local[0] } else { 1.0 },
                            if s_rest_local[1].abs() > 1e-5 { s_anim[1] / s_rest_local[1] } else { 1.0 },
                            if s_rest_local[2].abs() > 1e-5 { s_anim[2] / s_rest_local[2] } else { 1.0 },
                        ])
                    } else {
                        None
                    };
                    keyframes.push(Keyframe {
                        time: tm,
                        bone: bname.clone(),
                        rot_deg,
                        pos,
                        scale,
                    });
                }
            }

            if !keyframes.is_empty() {
                let mut clip_name = raw_aname;
                if state.scene.animations.contains_key(&clip_name) {
                    for k in 1..1000 {
                        let cand = format!("{clip_name}_{k}");
                        if !state.scene.animations.contains_key(&cand) {
                            clip_name = cand;
                            break;
                        }
                    }
                }
                state.scene.animations.insert(
                    clip_name.clone(),
                    AnimClip {
                        name: clip_name.clone(),
                        duration: duration.max(0.05),
                        fps: 24.0,
                        looping: true,
                        keyframes,
                    },
                );
                animations_imported.push(clip_name);
            }
        }
    }
    if warned_step {
        warnings.push("glTF STEP animation tracks resampled with paired hold keyframes for crisp stepped transitions".into());
    }
    if warned_cubic {
        warnings.push("glTF CUBICSPLINE animation tracks evaluated via Hermite spline and baked to dense keyframes".into());
    }

    Ok(ImportReport {
        format: if is_glb { "glb".into() } else { "gltf".into() },
        imported_parts,
        textures_imported,
        bones_imported,
        animations_imported,
        morphs_imported,
        warnings,
    })
}

// ============================================================================
// Wavefront OBJ (+ optional MTL & map_Kd) Importer
// ============================================================================

struct MtlEntry {
    mat: Material,
    color: [f32; 3],
}

fn parse_mtl(
    state: &mut ProjectState,
    base_dir: &Path,
    mtl_rel: &str,
    opts: &ImportOpts,
    out: &mut HashMap<String, MtlEntry>,
    textures_imported: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let rel_mtl = match validate_rel_subresource(mtl_rel) {
        Ok(r) => r,
        Err(msg) => {
            if state.strict_sandbox {
                return Err(msg);
            }
            warnings.push(msg);
            return Ok(());
        }
    };
    let safe = match resolve_subresource_in_dir(state, base_dir, base_dir, &rel_mtl, mtl_rel) {
        Ok(p) => p,
        Err(e) => {
            if state.strict_sandbox {
                return Err(format!("mtllib '{mtl_rel}' blocked: {e}"));
            }
            warnings.push(format!("MTL file not loaded ('{mtl_rel}'): {e}"));
            return Ok(());
        }
    };
    let mtl_dir = safe.parent().unwrap_or(base_dir);
    let Ok(text) = std::fs::read_to_string(&safe) else {
        warnings.push(format!("MTL file unreadable: '{mtl_rel}'"));
        return Ok(());
    };
    let mut cur_name: Option<String> = None;
    let mut cur_mat = Material::default();
    let mut cur_col = [0.78f32, 0.78, 0.78];

    let flush = |name: &mut Option<String>, mat: &mut Material, col: &mut [f32; 3], out: &mut HashMap<String, MtlEntry>| {
        if let Some(n) = name.take() {
            out.insert(n, MtlEntry { mat: mat.clone(), color: *col });
        }
        *mat = Material::default();
        *col = [0.78, 0.78, 0.78];
    };

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let mut sp = line.split_whitespace();
        let Some(tok) = sp.next() else { continue };
        match tok {
            "newmtl" => {
                flush(&mut cur_name, &mut cur_mat, &mut cur_col, out);
                cur_name = Some(line[6..].trim().to_string());
                cur_mat.preset = cur_name.clone().unwrap_or_else(|| "mtl".into());
            }
            "Kd" => {
                let r = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.78).clamp(0.0, 1.0);
                let g = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.78).clamp(0.0, 1.0);
                let b = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.78).clamp(0.0, 1.0);
                cur_col = [r, g, b];
            }
            "Ke" => {
                let r = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0).clamp(0.0, 1.0);
                let g = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0).clamp(0.0, 1.0);
                let b = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0).clamp(0.0, 1.0);
                if r > 1e-4 || g > 1e-4 || b > 1e-4 {
                    cur_mat.emissive = [r, g, b];
                    cur_mat.emissive_strength = 1.0;
                }
            }
            "d" => {
                if let Some(d) = sp.next().and_then(|s| s.parse::<f32>().ok()) {
                    cur_mat.opacity = d.clamp(0.05, 1.0);
                    if cur_mat.opacity < 0.99 { cur_mat.alpha_mode = "BLEND".into(); }
                }
            }
            "Tr" => {
                if let Some(tr) = sp.next().and_then(|s| s.parse::<f32>().ok()) {
                    cur_mat.opacity = (1.0 - tr).clamp(0.05, 1.0);
                    if cur_mat.opacity < 0.99 { cur_mat.alpha_mode = "BLEND".into(); }
                }
            }
            "Ns" => {
                if let Some(ns) = sp.next().and_then(|s| s.parse::<f32>().ok()) {
                    cur_mat.roughness = (1.0 - (ns.clamp(0.0, 1000.0) / 1000.0).sqrt()).clamp(0.05, 0.96);
                }
            }
            "Pm" => {
                if let Some(pm) = sp.next().and_then(|s| s.parse::<f32>().ok()) {
                    cur_mat.metallic = pm.clamp(0.0, 1.0);
                }
            }
            "Pr" => {
                if let Some(pr) = sp.next().and_then(|s| s.parse::<f32>().ok()) {
                    cur_mat.roughness = pr.clamp(0.04, 1.0);
                }
            }
            "map_Kd" if opts.import_textures => {
                let tex_rel = line[6..].trim();
                let rel_tex = match validate_rel_subresource(tex_rel) {
                    Ok(r) => r,
                    Err(msg) => {
                        if state.strict_sandbox {
                            return Err(msg);
                        }
                        warnings.push(msg);
                        continue;
                    }
                };
                // Check relative to .mtl subfolder first, then .obj base_dir (both jailed inside base_dir!)
                let resolved = resolve_subresource_in_dir(state, base_dir, mtl_dir, &rel_tex, tex_rel)
                    .or_else(|_| resolve_subresource_in_dir(state, base_dir, base_dir, &rel_tex, tex_rel));
                match resolved {
                    Ok(safe_t) => match std::fs::read(&safe_t) {
                        Ok(tbytes) => match EmbeddedTexture::from_encoded_bytes(&tbytes, tex_rel) {
                            Ok(tex) => {
                                let key = unique_tex_name(&state.scene.textures, &format!("{}_{}", opts.prefix, sanitize_ident(tex_rel)));
                                state.scene.textures.insert(key.clone(), tex);
                                cur_mat.albedo_tex = Some(key);
                                *textures_imported += 1;
                            }
                            Err(e) => warnings.push(format!("failed to decode map_Kd '{tex_rel}': {e}")),
                        },
                        Err(e) => warnings.push(format!("failed to read map_Kd '{tex_rel}': {e}")),
                    },
                    Err(e) => {
                        if state.strict_sandbox {
                            return Err(format!("map_Kd '{tex_rel}' blocked: {e}"));
                        }
                        warnings.push(format!("map_Kd texture not loaded ('{tex_rel}'): {e}"));
                    }
                }
            }
            _ => {}
        }
    }
    flush(&mut cur_name, &mut cur_mat, &mut cur_col, out);
    Ok(())
}

fn import_obj(
    state: &mut ProjectState,
    path: &Path,
    bytes: &[u8],
    opts: &ImportOpts,
) -> Result<ImportReport, String> {
    let text = String::from_utf8_lossy(bytes);
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut positions: Vec<Vec3> = Vec::new();
    let mut valid_pos: Vec<bool> = Vec::new();
    let mut vert_colors: Vec<Option<[f32; 3]>> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut mtls: HashMap<String, MtlEntry> = HashMap::new();
    let mut textures_imported = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    let mut non_finite_verts = 0usize;
    let mut skipped_nan_faces = 0usize;
    let mut oob_face_verts = 0usize;

    struct ObjBucket {
        name: String,
        mtl: Option<String>,
        mesh: Mesh,
        vmap: HashMap<(usize, usize, usize), u32>,
        has_nrm: bool,
        has_uv: bool,
        has_vcol: bool,
        custom_normals: Vec<Vec3>,
    }
    let mut buckets: Vec<ObjBucket> = Vec::new();
    let mut cur_obj = opts.prefix.clone();
    let mut cur_mtl: Option<String> = None;
    let mut cur_bucket: Option<usize> = None;
    let mut bucket_lookup: HashMap<(String, Option<String>), usize> = HashMap::new();

    let resolve_idx = |raw: i64, len: usize| -> Option<usize> {
        if raw > 0 {
            let i = (raw - 1) as usize;
            if i < len { Some(i) } else { None }
        } else if raw < 0 {
            let back = (-raw) as usize;
            if back <= len { Some(len - back) } else { None }
        } else {
            None
        }
    };

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let mut sp = line.split_whitespace();
        let Some(tok) = sp.next() else { continue };
        match tok {
            "mtllib" => {
                let mrel = line[6..].trim();
                parse_mtl(state, base_dir, mrel, opts, &mut mtls, &mut textures_imported, &mut warnings)?;
            }
            "o" | "g" => {
                if !opts.merge_primitives {
                    let n = line[tok.len()..].trim();
                    if !n.is_empty() {
                        cur_obj = sanitize_ident(n);
                        cur_bucket = None;
                    }
                }
            }
            "usemtl" => {
                let mn = line[6..].trim();
                cur_mtl = if mn.is_empty() { None } else { Some(mn.to_string()) };
                cur_bucket = None;
            }
            "v" => {
                let x = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN);
                let y = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN);
                let z = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN);
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    positions.push(Vec3::new(x, y, z));
                    valid_pos.push(true);
                } else {
                    non_finite_verts += 1;
                    positions.push(Vec3::ZERO);
                    valid_pos.push(false);
                }
                let vc = match (
                    sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()),
                    sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()),
                    sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()),
                ) {
                    (Some(r), Some(g), Some(b)) => Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]),
                    _ => None,
                };
                vert_colors.push(vc);
            }
            "vt" => {
                let u = sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(0.0);
                let v = sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(0.0);
                // OBJ V=0 is bottom; flip to top-left origin matching Karv/glTF textures!
                uvs.push([u, 1.0 - v]);
            }
            "vn" => {
                let x = sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(0.0);
                let y = sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(1.0);
                let z = sp.next().and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(0.0);
                normals.push(Vec3::new(x, y, z).norm_or(Vec3::Y));
            }
            "f" => {
                let bi = if let Some(i) = cur_bucket {
                    i
                } else {
                    let key = (cur_obj.clone(), if opts.merge_primitives { None } else { cur_mtl.clone() });
                    if let Some(&i) = bucket_lookup.get(&key) {
                        cur_bucket = Some(i);
                        i
                    } else {
                        let i = buckets.len();
                        let bname = match &cur_mtl {
                            Some(m) if !opts.merge_primitives && cur_obj == opts.prefix => format!("{}_{}", cur_obj, sanitize_ident(m)),
                            _ => cur_obj.clone(),
                        };
                        buckets.push(ObjBucket {
                            name: bname,
                            mtl: cur_mtl.clone(),
                            mesh: Mesh::new(),
                            vmap: HashMap::new(),
                            has_nrm: false,
                            has_uv: false,
                            has_vcol: false,
                            custom_normals: Vec::new(),
                        });
                        bucket_lookup.insert(key, i);
                        cur_bucket = Some(i);
                        i
                    }
                };
                let b = &mut buckets[bi];
                let default_col = b.mtl.as_ref().and_then(|m| mtls.get(m)).map(|e| e.color).unwrap_or([0.78, 0.78, 0.78]);
                let mut parsed_face: Vec<(usize, Option<usize>, Option<usize>)> = Vec::new();
                let mut face_invalid = false;
                for vert_tok in sp {
                    let mut parts = vert_tok.split('/');
                    let Some(vi) = parts.next().and_then(|s| s.parse::<i64>().ok()).and_then(|i| resolve_idx(i, positions.len())) else {
                        oob_face_verts += 1;
                        face_invalid = true;
                        continue;
                    };
                    if !valid_pos[vi] {
                        face_invalid = true;
                        continue;
                    }
                    let ti = parts.next().and_then(|s| if s.is_empty() { None } else { s.parse::<i64>().ok() }).and_then(|i| resolve_idx(i, uvs.len()));
                    let ni = parts.next().and_then(|s| if s.is_empty() { None } else { s.parse::<i64>().ok() }).and_then(|i| resolve_idx(i, normals.len()));
                    parsed_face.push((vi, ti, ni));
                }
                if face_invalid || parsed_face.len() < 3 {
                    if face_invalid && !parsed_face.is_empty() {
                        skipped_nan_faces += 1;
                    }
                    continue;
                }
                let mut poly: Vec<u32> = Vec::with_capacity(parsed_face.len());
                for (vi, ti, ni) in parsed_face {
                    let key = (vi, ti.map(|x| x + 1).unwrap_or(0), ni.map(|x| x + 1).unwrap_or(0));
                    let out_vi = if let Some(&idx) = b.vmap.get(&key) {
                        idx
                    } else {
                        let idx = b.mesh.positions.len() as u32;
                        b.mesh.positions.push(positions[vi]);
                        if let Some(vc) = vert_colors[vi] {
                            b.has_vcol = true;
                            b.mesh.colors.push(vc);
                        } else {
                            b.mesh.colors.push(default_col);
                        }
                        if let Some(t_idx) = ti {
                            b.has_uv = true;
                            b.mesh.uvs.resize(idx as usize, [0.0, 0.0]);
                            b.mesh.uvs.push(uvs[t_idx]);
                        } else if b.has_uv {
                            b.mesh.uvs.push([0.0, 0.0]);
                        }
                        if let Some(n_idx) = ni {
                            b.has_nrm = true;
                            b.custom_normals.resize(idx as usize, Vec3::Y);
                            b.custom_normals.push(normals[n_idx]);
                        } else if b.has_nrm {
                            b.custom_normals.push(Vec3::Y);
                        }
                        b.vmap.insert(key, idx);
                        idx
                    };
                    poly.push(out_vi);
                }
                for k in 1..poly.len().saturating_sub(1) {
                    b.mesh.add_tri(poly[0], poly[k], poly[k + 1]);
                }
            }
            _ => {}
        }
    }
    if non_finite_verts > 0 {
        warnings.push(format!("skipped {non_finite_verts} non-finite vertex position(s) (NaN/inf) and {skipped_nan_faces} invalid face(s)"));
    }
    if oob_face_verts > 0 {
        warnings.push(format!("skipped {oob_face_verts} out-of-bounds vertex index reference(s) in OBJ faces"));
    }

    let mut imported_parts = Vec::new();
    for mut b in buckets {
        if b.mesh.indices.is_empty() { continue; }
        let mut mat = b.mtl.as_ref().and_then(|m| mtls.get(m)).map(|e| e.mat.clone()).unwrap_or_default();
        // Smooth-interpolate inline vertex-color gradients even when `vn` normals are omitted!
        b.mesh.flat_shading = !b.has_nrm && !b.has_vcol;
        if opts.bake_vertex_colors {
            if let Some(ref tk) = mat.albedo_tex {
                if let Some(tex) = state.scene.textures.get(tk) {
                    bake_tex_into_mesh(&mut b.mesh, tex);
                }
            }
            mat.albedo_tex = None;
        }
        b.mesh.compute_normals();
        if b.has_nrm && b.custom_normals.len() == b.mesh.positions.len() {
            b.mesh.normals = b.custom_normals;
        }
        let pname = unique_part_name(&state.scene.parts, &b.name);
        let mut part = Part::new(pname.clone(), b.mesh, "imported");
        part.group = opts.group.clone();
        part.material = mat;
        state.scene.parts.insert(pname.clone(), part);
        imported_parts.push(pname);
    }

    Ok(ImportReport {
        format: "obj".into(),
        imported_parts,
        textures_imported,
        bones_imported: 0,
        animations_imported: Vec::new(),
        morphs_imported: 0,
        warnings,
    })
}

// ============================================================================
// Binary & ASCII STL Importer
// ============================================================================

fn is_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected = 84usize.saturating_add(tri_count.saturating_mul(50));
    tri_count > 0 && expected == bytes.len()
}

fn is_likely_stl(bytes: &[u8]) -> bool {
    if is_binary_stl(bytes) {
        return true;
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(256)]);
    head.trim_start().starts_with("solid") && head.contains("facet")
}

fn import_stl(
    state: &mut ProjectState,
    bytes: &[u8],
    opts: &ImportOpts,
) -> Result<ImportReport, String> {
    let mut mesh = Mesh::new();
    mesh.flat_shading = true;
    let mut vmap: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let default_col = [0.76f32, 0.78, 0.80];

    let mut add_welded = |mesh: &mut Mesh, p: Vec3| -> u32 {
        let k = (
            (p.x * 1e5).round() as i64,
            (p.y * 1e5).round() as i64,
            (p.z * 1e5).round() as i64,
        );
        if let Some(&id) = vmap.get(&k) {
            id
        } else {
            let id = mesh.add_vert(p, default_col);
            vmap.insert(k, id);
            id
        }
    };

    let mut warnings: Vec<String> = Vec::new();
    let mut skipped_non_finite = 0usize;
    let is_vec_finite = |p: Vec3| p.x.is_finite() && p.y.is_finite() && p.z.is_finite();

    if is_binary_stl(bytes) {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if tri_count > 5_000_000 {
            return Err(format!("STL triangle count {tri_count} exceeds safety limit"));
        }
        let read_v = |off: usize| -> Vec3 {
            Vec3::new(
                f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]),
                f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]),
                f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]),
            )
        };
        for i in 0..tri_count {
            let off = 84 + i * 50;
            let va = read_v(off + 12);
            let vb = read_v(off + 24);
            let vc = read_v(off + 36);
            if !is_vec_finite(va) || !is_vec_finite(vb) || !is_vec_finite(vc) {
                skipped_non_finite += 1;
                continue;
            }
            let a = add_welded(&mut mesh, va);
            let b = add_welded(&mut mesh, vb);
            let c = add_welded(&mut mesh, vc);
            mesh.add_tri(a, b, c);
        }
    } else {
        // ASCII STL
        let text = String::from_utf8_lossy(bytes);
        let mut tri_pts: Vec<Vec3> = Vec::with_capacity(3);
        let mut facet_bad = false;
        for raw in text.lines() {
            let l = raw.trim();
            if let Some(rest) = l.strip_prefix("vertex") {
                let mut sp = rest.split_whitespace();
                let x = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN);
                let y = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN);
                let z = sp.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN);
                let p = Vec3::new(x, y, z);
                if is_vec_finite(p) {
                    tri_pts.push(p);
                } else {
                    facet_bad = true;
                }
                if tri_pts.len() == 3 && !facet_bad {
                    let a = add_welded(&mut mesh, tri_pts[0]);
                    let b = add_welded(&mut mesh, tri_pts[1]);
                    let c = add_welded(&mut mesh, tri_pts[2]);
                    mesh.add_tri(a, b, c);
                    tri_pts.clear();
                }
            } else if l.starts_with("endfacet") {
                if facet_bad {
                    skipped_non_finite += 1;
                }
                tri_pts.clear();
                facet_bad = false;
            }
        }
    }
    if skipped_non_finite > 0 {
        warnings.push(format!("skipped {skipped_non_finite} STL triangle(s) containing non-finite coordinates"));
    }

    if mesh.indices.is_empty() {
        return Err("STL file contained no valid triangles".into());
    }
    mesh.compute_normals();
    let pname = unique_part_name(&state.scene.parts, &opts.prefix);
    let mut part = Part::new(pname.clone(), mesh, "imported");
    part.group = opts.group.clone();
    state.scene.parts.insert(pname.clone(), part);

    Ok(ImportReport {
        format: "stl".into(),
        imported_parts: vec![pname],
        textures_imported: 0,
        bones_imported: 0,
        animations_imported: Vec::new(),
        morphs_imported: 0,
        warnings,
    })
}

// ============================================================================
// Bake Embedded Albedo Texture -> Vertex & Face Colors (`bake_textures`)
// ============================================================================

pub(crate) fn bake_tex_into_mesh(mesh: &mut Mesh, tex: &EmbeddedTexture) {
    if mesh.uvs.len() != mesh.positions.len() || tex.rgba.is_empty() {
        return;
    }
    for i in 0..mesh.positions.len() {
        let uv = mesh.uvs[i];
        let s = tex.sample_bilinear(uv[0], uv[1]);
        let vc = mesh.colors[i];
        mesh.colors[i] = [
            (vc[0] * s[0]).clamp(0.0, 1.0),
            (vc[1] * s[1]).clamp(0.0, 1.0),
            (vc[2] * s[2]).clamp(0.0, 1.0),
        ];
    }
    mesh.face_colors.clear();
}

pub fn cmd_bake_textures(state: &mut ProjectState, cmd: &Value) -> Result<Value, String> {
    let target_part = cmd.get("part").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
    let clear_all = cmd.get("clear_all_maps").and_then(|v| v.as_bool()).unwrap_or(false);
    let part_names: Vec<String> = if let Some(pn) = target_part {
        if !state.scene.parts.contains_key(pn) {
            return Err(format!("part '{pn}' not found"));
        }
        vec![pn.to_string()]
    } else {
        state.scene.parts.keys().cloned().collect()
    };

    let mut baked = Vec::new();
    for pn in part_names {
        let (locked, tex_key) = {
            let p = &state.scene.parts[&pn];
            (p.locked, p.material.albedo_tex.clone())
        };
        if locked {
            if target_part.is_some() {
                return Err(format!("part '{pn}' is locked"));
            }
            continue;
        }
        if let Some(tk) = tex_key {
            if let Some(tex) = state.scene.textures.get(&tk).cloned() {
                if let Some(p) = state.scene.parts.get_mut(&pn) {
                    bake_tex_into_mesh(&mut p.mesh, &tex);
                    p.material.albedo_tex = None;
                    if clear_all {
                        p.material.clear_textures();
                    }
                    baked.push(pn);
                }
            }
        } else if clear_all {
            if let Some(p) = state.scene.parts.get_mut(&pn) {
                if p.material.has_textures() {
                    p.material.clear_textures();
                    baked.push(pn);
                }
            }
        }
    }
    Ok(json!({
        "ok": true,
        "cmd": "bake_textures",
        "baked_parts": baked,
        "count": baked.len(),
    }))
}

// ============================================================================
// Mesh Topology Diagnostics (`mesh_diagnose`)
// ============================================================================

fn quantized_key(p: Vec3, eps: f32) -> (i64, i64, i64) {
    let inv = 1.0 / eps.max(1e-7);
    (
        (p.x * inv).round() as i64,
        (p.y * inv).round() as i64,
        (p.z * inv).round() as i64,
    )
}

fn find_mesh_islands(mesh: &Mesh, weld_check: bool, weld_eps: f32) -> Vec<Vec<usize>> {
    let n_tris = mesh.indices.len();
    if n_tris == 0 {
        return Vec::new();
    }
    let n_verts = mesh.positions.len();
    let mut v_canon: Vec<usize> = (0..n_verts).collect();
    if weld_check {
        let mut qmap: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(n_verts);
        for (i, &p) in mesh.positions.iter().enumerate() {
            let k = quantized_key(p, weld_eps);
            let cid = *qmap.entry(k).or_insert(i);
            v_canon[i] = cid;
        }
    }
    let mut vert_tris: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
        for v in [a as usize, b as usize, c as usize] {
            if v < n_verts {
                vert_tris.entry(v_canon[v]).or_default().push(ti);
            }
        }
    }
    let mut visited = vec![false; n_tris];
    let mut islands: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..n_tris {
        if visited[start] { continue; }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(ti) = queue.pop_front() {
            comp.push(ti);
            let [a, b, c] = mesh.indices[ti];
            for v in [a as usize, b as usize, c as usize] {
                if v < n_verts {
                    if let Some(nbrs) = vert_tris.get(&v_canon[v]) {
                        for &nt in nbrs {
                            if !visited[nt] {
                                visited[nt] = true;
                                queue.push_back(nt);
                            }
                        }
                    }
                }
            }
        }
        islands.push(comp);
    }
    islands.sort_by(|a, b| b.len().cmp(&a.len()));
    islands
}

fn diagnose_single_mesh(name: &str, part: &Part) -> Value {
    let m = &part.mesh;
    let n_v = m.positions.len();
    let n_t = m.indices.len();
    let bb = m.bbox();
    let sz_f64 = [
        (bb.max.x as f64 - bb.min.x as f64),
        (bb.max.y as f64 - bb.min.y as f64),
        (bb.max.z as f64 - bb.min.z as f64),
    ];
    let diag_f64 = (sz_f64[0] * sz_f64[0] + sz_f64[1] * sz_f64[1] + sz_f64[2] * sz_f64[2]).sqrt().max(1e-4);
    let weld_eps = ((diag_f64 * 1e-5).clamp(1e-6, 1e-4)) as f32;
    let area_eps_f64 = diag_f64 * diag_f64 * 1e-11;

    // Count duplicate coincident vertices
    let mut qmap: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(n_v);
    let mut dup_verts = 0usize;
    let mut v_canon = vec![0usize; n_v];
    for (i, &p) in m.positions.iter().enumerate() {
        let k = quantized_key(p, weld_eps);
        if let Some(&first) = qmap.get(&k) {
            dup_verts += 1;
            v_canon[i] = first;
        } else {
            qmap.insert(k, i);
            v_canon[i] = i;
        }
    }

    // Edge topology (using welded vertex IDs so UV-seam splits don't falsely look like holes!)
    let mut undir_edges: HashMap<(usize, usize), u32> = HashMap::new();
    let mut dir_edges: HashMap<(usize, usize), u32> = HashMap::new();
    let mut degen_tris = 0usize;
    let mut signed_vol6 = 0.0f64;

    for &[a, b, c] in &m.indices {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= n_v || ib >= n_v || ic >= n_v || ia == ib || ib == ic || ia == ic {
            degen_tris += 1;
            continue;
        }
        let pa = m.positions[ia];
        let pb = m.positions[ib];
        let pc = m.positions[ic];
        let e1 = [pb.x as f64 - pa.x as f64, pb.y as f64 - pa.y as f64, pb.z as f64 - pa.z as f64];
        let e2 = [pc.x as f64 - pa.x as f64, pc.y as f64 - pa.y as f64, pc.z as f64 - pa.z as f64];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let area2 = (cx * cx + cy * cy + cz * cz).sqrt();
        if area2 < area_eps_f64 || !area2.is_finite() {
            degen_tris += 1;
        }
        signed_vol6 += (pa.x as f64) * ((pb.y as f64) * (pc.z as f64) - (pb.z as f64) * (pc.y as f64))
            + (pa.y as f64) * ((pb.z as f64) * (pc.x as f64) - (pb.x as f64) * (pc.z as f64))
            + (pa.z as f64) * ((pb.x as f64) * (pc.y as f64) - (pb.y as f64) * (pc.x as f64));

        let ca = v_canon[ia];
        let cb = v_canon[ib];
        let cc = v_canon[ic];
        for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
            if u == v { continue; }
            let key = if u < v { (u, v) } else { (v, u) };
            *undir_edges.entry(key).or_insert(0) += 1;
            *dir_edges.entry((u, v)).or_insert(0) += 1;
        }
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut winding_conflicts = 0usize;
    for (&(u, v), &cnt) in &undir_edges {
        if cnt == 1 {
            boundary_edges += 1;
        } else if cnt > 2 {
            non_manifold_edges += 1;
        } else if cnt == 2 {
            let fwd = dir_edges.get(&(u, v)).copied().unwrap_or(0);
            let rev = dir_edges.get(&(v, u)).copied().unwrap_or(0);
            if fwd != 1 || rev != 1 {
                winding_conflicts += 1;
            }
        }
    }

    let islands = find_mesh_islands(m, true, weld_eps);
    let signed_volume = signed_vol6 / 6.0;
    let is_watertight = boundary_edges == 0 && non_manifold_edges == 0 && n_t > 0;
    let inside_out = is_watertight && signed_volume < -1e-9;

    let mut warnings: Vec<String> = Vec::new();
    if islands.len() > 1 {
        warnings.push(format!("{} disconnected islands -> run split_islands(part='{}') to separate into editable parts", islands.len(), name));
    }
    if boundary_edges > 0 {
        warnings.push(format!("{boundary_edges} open boundary edges (holes) -> run mesh_repair(part='{name}', fill_holes=true)"));
    }
    if non_manifold_edges > 0 {
        warnings.push(format!("{non_manifold_edges} non-manifold edges detected"));
    }
    if winding_conflicts > 0 {
        warnings.push(format!("{winding_conflicts} inconsistent face-winding edges -> run mesh_repair(part='{name}', fix_normals=true)"));
    }
    if inside_out {
        warnings.push(format!("negative signed volume ({signed_volume:.5}) indicates inside-out normals -> run mesh_repair(part='{name}', fix_normals=true)"));
    }
    if degen_tris > 0 {
        warnings.push(format!("{degen_tris} degenerate/zero-area triangles -> run mesh_repair(part='{name}')"));
    }

    json!({
        "part": name,
        "verts": n_v,
        "tris": n_t,
        "islands": islands.len(),
        "island_tris": islands.iter().take(12).map(|c| c.len()).collect::<Vec<_>>(),
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "winding_conflicts": winding_conflicts,
        "degenerate_tris": degen_tris,
        "duplicate_verts": dup_verts,
        "watertight": is_watertight,
        "inside_out": inside_out,
        "signed_volume": (signed_volume * 1e6).round() / 1e6,
        "has_uvs": m.uvs.len() == n_v && n_v > 0,
        "has_textures": part.material.has_textures(),
        "has_skin": m.skin_joints.len() == n_v && n_v > 0,
        "morph_count": m.morph_targets.len(),
        "bbox_min": bb.min.to_arr(),
        "bbox_max": bb.max.to_arr(),
        "size": bb.size().to_arr(),
        "warnings": warnings,
    })
}

pub fn cmd_mesh_diagnose(state: &ProjectState, cmd: &Value) -> Result<Value, String> {
    if let Some(pn) = cmd.get("part").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        let part = state.scene.parts.get(pn).ok_or_else(|| format!("part '{pn}' not found"))?;
        let mut rep = diagnose_single_mesh(pn, part);
        rep["ok"] = json!(true);
        rep["cmd"] = json!("mesh_diagnose");
        return Ok(rep);
    }
    let mut reports = Vec::new();
    let mut total_warnings = 0usize;
    for (name, part) in &state.scene.parts {
        if !part.visible || part.mesh.is_empty() { continue; }
        let r = diagnose_single_mesh(name, part);
        total_warnings += r.get("warnings").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
        reports.push(r);
    }
    Ok(json!({
        "ok": true,
        "cmd": "mesh_diagnose",
        "part_count": reports.len(),
        "total_warnings": total_warnings,
        "parts": reports,
    }))
}

// ============================================================================
// Mesh Repair (`mesh_repair`: weld, clean degenerate, fix winding, fill holes)
// ============================================================================

pub fn cmd_mesh_repair(state: &mut ProjectState, cmd: &Value) -> Result<Value, String> {
    let target_part = cmd.get("part").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
    let weld = cmd.get("weld").and_then(|v| v.as_bool()).unwrap_or(true);
    let weld_eps_opt = cmd.get("weld_eps").and_then(|v| v.as_f64()).map(|v| v as f32).filter(|&v| v > 0.0);
    let remove_degen = cmd.get("remove_degenerate").and_then(|v| v.as_bool()).unwrap_or(true);
    let fix_normals = cmd.get("fix_normals").and_then(|v| v.as_bool()).unwrap_or(true);
    let fill_holes = cmd.get("fill_holes").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_hole_edges = cmd.get("max_hole_edges").and_then(|v| v.as_u64()).unwrap_or(64).clamp(3, 512) as usize;
    let ground = cmd.get("ground").and_then(|v| v.as_bool()).unwrap_or(false);
    let recenter = cmd.get("recenter").and_then(|v| v.as_bool()).unwrap_or(false);

    let names: Vec<String> = if let Some(pn) = target_part {
        if !state.scene.parts.contains_key(pn) {
            return Err(format!("part '{pn}' not found"));
        }
        vec![pn.to_string()]
    } else {
        state.scene.parts.keys().cloned().collect()
    };

    let mut total_welded = 0usize;
    let mut total_degen = 0usize;
    let mut total_flipped = 0usize;
    let mut total_filled_holes = 0usize;
    let mut total_added_tris = 0usize;
    let mut non_planar_holes = 0usize;
    let mut repaired_parts = Vec::new();
    let mut repair_warnings: Vec<String> = Vec::new();

    for pn in names {
        let part = state.scene.parts.get_mut(&pn).unwrap();
        if part.locked {
            if target_part.is_some() {
                return Err(format!("part '{pn}' is locked"));
            }
            continue;
        }
        if part.mesh.is_empty() { continue; }
        let m = &mut part.mesh;
        let bb0 = m.bbox();
        let sz0 = [
            bb0.max.x as f64 - bb0.min.x as f64,
            bb0.max.y as f64 - bb0.min.y as f64,
            bb0.max.z as f64 - bb0.min.z as f64,
        ];
        let diag_f64 = (sz0[0] * sz0[0] + sz0[1] * sz0[1] + sz0[2] * sz0[2]).sqrt().max(1e-4);
        let area_eps_f64 = diag_f64 * diag_f64 * 1e-11;
        let eps = weld_eps_opt.unwrap_or_else(|| ((diag_f64 * 1e-5).clamp(1e-6, 1e-4)) as f32);

        // 0) Strip any out-of-bounds triangle indices BEFORE welding so `remap[tri[k]]` can never panic!
        {
            let nv0 = m.positions.len();
            let had_fc0 = m.face_colors.len() == m.indices.len();
            if m.indices.iter().any(|&[a, b, c]| (a as usize) >= nv0 || (b as usize) >= nv0 || (c as usize) >= nv0) {
                let mut clean_idx = Vec::with_capacity(m.indices.len());
                let mut clean_fc = Vec::new();
                for (ti, &[a, b, c]) in m.indices.iter().enumerate() {
                    if (a as usize) < nv0 && (b as usize) < nv0 && (c as usize) < nv0 {
                        clean_idx.push([a, b, c]);
                        if had_fc0 { clean_fc.push(m.face_colors[ti]); }
                    } else {
                        total_degen += 1;
                    }
                }
                m.indices = clean_idx;
                if had_fc0 { m.face_colors = clean_fc; }
            }
        }

        // 1) Weld coincident vertices — ALWAYS preserve UV seams whenever UVs exist so UVs are never lost!
        let has_uv = m.uvs.len() == m.positions.len() && !m.uvs.is_empty();
        if weld && !m.positions.is_empty() {
            let had_fc = m.face_colors.len() == m.indices.len();
            let had_skin = m.skin_joints.len() == m.positions.len() && m.skin_weights.len() == m.positions.len();
            let old_n = m.positions.len();
            m.morph_targets.retain(|_, md| md.len() == old_n);
            let had_morphs = !m.morph_targets.is_empty();
            let mut map: HashMap<(i64, i64, i64, i64, i64), u32> = HashMap::with_capacity(old_n);
            let mut remap = vec![0u32; old_n];
            let mut new_pos = Vec::with_capacity(old_n);
            let mut new_col = Vec::with_capacity(old_n);
            let mut new_uv = Vec::new();
            let mut new_sj = Vec::new();
            let mut new_sw = Vec::new();
            let mut new_morphs: BTreeMap<String, Vec<[f32; 3]>> = m.morph_targets.keys().map(|k| (k.clone(), Vec::new())).collect();

            for i in 0..old_n {
                let (qx, qy, qz) = quantized_key(m.positions[i], eps);
                let (qu, qv) = if has_uv {
                    ((m.uvs[i][0] * 1e4).round() as i64, (m.uvs[i][1] * 1e4).round() as i64)
                } else {
                    (0, 0)
                };
                let key = (qx, qy, qz, qu, qv);
                if let Some(&ni) = map.get(&key) {
                    remap[i] = ni;
                } else {
                    let ni = new_pos.len() as u32;
                    map.insert(key, ni);
                    remap[i] = ni;
                    new_pos.push(m.positions[i]);
                    new_col.push(m.colors[i]);
                    if has_uv { new_uv.push(m.uvs[i]); }
                    if had_skin {
                        new_sj.push(m.skin_joints[i]);
                        new_sw.push(m.skin_weights[i]);
                    }
                    if had_morphs {
                        for (mk, md) in &m.morph_targets {
                            new_morphs.get_mut(mk).unwrap().push(md[i]);
                        }
                    }
                }
            }
            if new_pos.len() < old_n {
                total_welded += old_n - new_pos.len();
                m.positions = new_pos;
                m.colors = new_col;
                if has_uv { m.uvs = new_uv; }
                if had_skin { m.skin_joints = new_sj; m.skin_weights = new_sw; }
                if had_morphs { m.morph_targets = new_morphs; }
                for tri in &mut m.indices {
                    tri[0] = remap[tri[0] as usize];
                    tri[1] = remap[tri[1] as usize];
                    tri[2] = remap[tri[2] as usize];
                }
                if !had_fc { m.face_colors.clear(); }
            }
        }

        // 2) Remove degenerate, zero-area, and exact duplicate triangles (f64 area check avoids huge-coord overflow)
        if remove_degen {
            let had_fc = m.face_colors.len() == m.indices.len();
            let mut seen_tris: HashSet<(u32, u32, u32)> = HashSet::with_capacity(m.indices.len());
            let mut new_idx = Vec::with_capacity(m.indices.len());
            let mut new_fc = Vec::new();
            for (ti, &[a, b, c]) in m.indices.iter().enumerate() {
                if a == b || b == c || a == c
                    || (a as usize) >= m.positions.len()
                    || (b as usize) >= m.positions.len()
                    || (c as usize) >= m.positions.len()
                {
                    total_degen += 1;
                    continue;
                }
                let pa = m.positions[a as usize];
                let pb = m.positions[b as usize];
                let pc = m.positions[c as usize];
                let e1 = [pb.x as f64 - pa.x as f64, pb.y as f64 - pa.y as f64, pb.z as f64 - pa.z as f64];
                let e2 = [pc.x as f64 - pa.x as f64, pc.y as f64 - pa.y as f64, pc.z as f64 - pa.z as f64];
                let cx = e1[1] * e2[2] - e1[2] * e2[1];
                let cy = e1[2] * e2[0] - e1[0] * e2[2];
                let cz = e1[0] * e2[1] - e1[1] * e2[0];
                let area2 = (cx * cx + cy * cy + cz * cz).sqrt();
                if area2 < area_eps_f64 || !area2.is_finite() {
                    total_degen += 1;
                    continue;
                }
                let mut sorted = [a, b, c];
                sorted.sort_unstable();
                if !seen_tris.insert((sorted[0], sorted[1], sorted[2])) {
                    total_degen += 1;
                    continue;
                }
                new_idx.push([a, b, c]);
                if had_fc {
                    new_fc.push(m.face_colors[ti]);
                }
            }
            m.indices = new_idx;
            if had_fc { m.face_colors = new_fc; }
        }

        // Helper: 3D position-canonical vertex IDs so UV-seam splits NEVER fool fix_normals or fill_holes!
        let build_pos_canon = |mesh: &Mesh| -> Vec<u32> {
            let mut qmap: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(mesh.positions.len());
            let mut canon = vec![0u32; mesh.positions.len()];
            for (i, &p) in mesh.positions.iter().enumerate() {
                let k = quantized_key(p, eps);
                let id = *qmap.entry(k).or_insert(i as u32);
                canon[i] = id;
            }
            canon
        };

        // Helper: fix winding consistency via BFS + orient closed watertight components outward (positive signed volume)
        let fix_winding_pass = |mesh: &mut Mesh, flipped_acc: &mut usize| {
            if mesh.indices.is_empty() { return; }
            let pos_canon = build_pos_canon(mesh);
            let n_t = mesh.indices.len();
            let mut edge_adj: HashMap<(u32, u32), Vec<(usize, u32, u32)>> = HashMap::new();
            for (ti, &[a, b, c]) in mesh.indices.iter().enumerate() {
                let (ca, cb, cc) = (pos_canon[a as usize], pos_canon[b as usize], pos_canon[c as usize]);
                for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
                    if u == v { continue; }
                    let k = if u < v { (u, v) } else { (v, u) };
                    edge_adj.entry(k).or_default().push((ti, u, v));
                }
            }
            let mut visited = vec![false; n_t];
            let mut queue = VecDeque::new();
            for start in 0..n_t {
                if visited[start] { continue; }
                visited[start] = true;
                queue.push_back(start);
                let mut comp = Vec::new();
                while let Some(ti) = queue.pop_front() {
                    comp.push(ti);
                    let [a, b, c] = mesh.indices[ti];
                    let (ca, cb, cc) = (pos_canon[a as usize], pos_canon[b as usize], pos_canon[c as usize]);
                    for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
                        if u == v { continue; }
                        let k = if u < v { (u, v) } else { (v, u) };
                        if let Some(adj) = edge_adj.get(&k) {
                            if adj.len() == 2 {
                                for &(nt, nu, nv) in adj {
                                    if !visited[nt] {
                                        if nu == u && nv == v {
                                            mesh.indices[nt].swap(1, 2);
                                            *flipped_acc += 1;
                                        }
                                        visited[nt] = true;
                                        queue.push_back(nt);
                                    }
                                }
                            }
                        }
                    }
                }
                let mut vol6 = 0.0f64;
                let mut boundary_in_comp = 0usize;
                for &ti in &comp {
                    let [a, b, c] = mesh.indices[ti];
                    let pa = mesh.positions[a as usize];
                    let pb = mesh.positions[b as usize];
                    let pc = mesh.positions[c as usize];
                    vol6 += (pa.x as f64) * ((pb.y as f64) * (pc.z as f64) - (pb.z as f64) * (pc.y as f64))
                        + (pa.y as f64) * ((pb.z as f64) * (pc.x as f64) - (pb.x as f64) * (pc.z as f64))
                        + (pa.z as f64) * ((pb.x as f64) * (pc.y as f64) - (pb.y as f64) * (pc.x as f64));
                    let (ca, cb, cc) = (pos_canon[a as usize], pos_canon[b as usize], pos_canon[c as usize]);
                    for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
                        if u == v { continue; }
                        let k = if u < v { (u, v) } else { (v, u) };
                        if edge_adj.get(&k).map(|x| x.len()).unwrap_or(0) == 1 {
                            boundary_in_comp += 1;
                        }
                    }
                }
                if boundary_in_comp == 0 && vol6 < -1e-9 {
                    for &ti in &comp {
                        mesh.indices[ti].swap(1, 2);
                    }
                    *flipped_acc += comp.len();
                }
            }
        };

        // 3) Fix inconsistent face winding via position-canonical BFS + orient closed components outward
        if fix_normals && !m.indices.is_empty() {
            fix_winding_pass(m, &mut total_flipped);
        }

        // 4) Fill true geometric open boundary holes (position-canonical edge counts so UV seams are NEVER filled!)
        let added_before = total_added_tris;
        if fill_holes && !m.indices.is_empty() {
            let pos_canon = build_pos_canon(m);
            let mut undir_cnt: HashMap<(u32, u32), u32> = HashMap::new();
            for &[a, b, c] in &m.indices {
                let (ca, cb, cc) = (pos_canon[a as usize], pos_canon[b as usize], pos_canon[c as usize]);
                for (u, v) in [(ca, cb), (cb, cc), (cc, ca)] {
                    if u == v { continue; }
                    let k = if u < v { (u, v) } else { (v, u) };
                    *undir_cnt.entry(k).or_insert(0) += 1;
                }
            }
            // Hole boundary edge runs OPPOSITE to the existing face's directed edge: (cv -> cu), carrying representative vertex IDs!
            let mut next_map: HashMap<u32, Vec<(u32, u32, u32)>> = HashMap::new();
            for &[a, b, c] in &m.indices {
                let verts = [(a, b), (b, c), (c, a)];
                for (u, v) in verts {
                    let (cu, cv) = (pos_canon[u as usize], pos_canon[v as usize]);
                    if cu == cv { continue; }
                    let k = if cu < cv { (cu, cv) } else { (cv, cu) };
                    if undir_cnt.get(&k).copied().unwrap_or(0) == 1 {
                        next_map.entry(cv).or_default().push((cu, v, u));
                    }
                }
            }
            let mut used_edges: HashSet<(u32, u32)> = HashSet::new();
            let had_fc = m.face_colors.len() == m.indices.len();
            let had_uv = m.uvs.len() == m.positions.len();
            let had_skin = m.skin_joints.len() == m.positions.len() && m.skin_weights.len() == m.positions.len();
            let starts: Vec<u32> = next_map.keys().copied().collect();
            for s in starts {
                let cands = next_map.get(&s).cloned().unwrap_or_default();
                for (nxt_c, rep_v, _rep_u) in cands {
                    if used_edges.contains(&(s, nxt_c)) { continue; }
                    let mut lp_c: Vec<u32> = vec![s];
                    let mut lp_v: Vec<u32> = vec![rep_v];
                    let mut cur = s;
                    let mut step_c = nxt_c;
                    let mut closed = false;
                    for _ in 0..=max_hole_edges {
                        used_edges.insert((cur, step_c));
                        if step_c == s {
                            closed = true;
                            break;
                        }
                        if lp_c.contains(&step_c) {
                            break;
                        }
                        let Some(ns) = next_map.get(&step_c) else { break };
                        let Some(&(nn_c, nn_rep_v, _)) = ns.iter().find(|&&(cand_c, _, _)| !used_edges.contains(&(step_c, cand_c))) else { break };
                        lp_c.push(step_c);
                        lp_v.push(nn_rep_v);
                        cur = step_c;
                        step_c = nn_c;
                    }
                    if closed && lp_v.len() >= 3 && lp_v.len() <= max_hole_edges {
                        if lp_v.len() == 3 {
                            m.indices.push([lp_v[0], lp_v[1], lp_v[2]]);
                            if had_fc {
                                let c0 = m.colors[lp_v[0] as usize];
                                let c1 = m.colors[lp_v[1] as usize];
                                let c2 = m.colors[lp_v[2] as usize];
                                m.face_colors.push([(c0[0] + c1[0] + c2[0]) / 3.0, (c0[1] + c1[1] + c2[1]) / 3.0, (c0[2] + c1[2] + c2[2]) / 3.0]);
                            }
                            total_added_tris += 1;
                        } else {
                            let inv = 1.0 / lp_v.len() as f32;
                            let mut cp = Vec3::ZERO;
                            let mut cc = [0.0f32; 3];
                            let mut cuv = [0.0f32; 2];
                            for &vi in &lp_v {
                                cp = cp + m.positions[vi as usize] * inv;
                                let col = m.colors[vi as usize];
                                cc[0] += col[0] * inv;
                                cc[1] += col[1] * inv;
                                cc[2] += col[2] * inv;
                                if had_uv {
                                    cuv[0] += m.uvs[vi as usize][0] * inv;
                                    cuv[1] += m.uvs[vi as usize][1] * inv;
                                }
                            }
                            let mut newell = Vec3::ZERO;
                            let mut loop_rad = 0.0f32;
                            for k in 0..lp_v.len() {
                                let p0 = m.positions[lp_v[k] as usize] - cp;
                                let p1 = m.positions[lp_v[(k + 1) % lp_v.len()] as usize] - cp;
                                newell = newell + p0.cross(p1);
                                loop_rad = loop_rad.max(p0.len());
                            }
                            if loop_rad > 1e-6 && newell.len_sq() > 1e-12 {
                                let n_plane = newell.norm();
                                let max_dev = lp_v.iter()
                                    .map(|&vi| (m.positions[vi as usize] - cp).dot(n_plane).abs())
                                    .fold(0.0f32, f32::max);
                                if max_dev > loop_rad * 0.22 {
                                    non_planar_holes += 1;
                                }
                            }
                            let cid = m.add_vert(cp, cc);
                            if had_uv { m.uvs.push(cuv); }
                            if had_skin {
                                m.skin_joints.push(m.skin_joints[lp_v[0] as usize]);
                                m.skin_weights.push(m.skin_weights[lp_v[0] as usize]);
                            }
                            for deltas in m.morph_targets.values_mut() {
                                if deltas.len() == cid as usize {
                                    deltas.push([0.0, 0.0, 0.0]);
                                }
                            }
                            for k in 0..lp_v.len() {
                                let a = lp_v[k];
                                let b = lp_v[(k + 1) % lp_v.len()];
                                m.indices.push([a, b, cid]);
                                if had_fc { m.face_colors.push(cc); }
                                total_added_tris += 1;
                            }
                        }
                        total_filled_holes += 1;
                    }
                }
            }
            // Re-run signed-volume outward orientation check if hole filling closed any previously open shell!
            if fix_normals && total_added_tris > added_before {
                fix_winding_pass(m, &mut total_flipped);
            }
        }

        // 5) Optional ground / recenter
        if ground || recenter {
            let bb = m.bbox();
            let c = bb.center();
            let shift = Vec3::new(
                if recenter { -c.x } else { 0.0 },
                if ground { -bb.min.y } else { 0.0 },
                if recenter { -c.z } else { 0.0 },
            );
            for p in &mut m.positions {
                *p = *p + shift;
            }
        }

        m.compute_normals();
        repaired_parts.push(pn);
    }

    if non_planar_holes > 0 {
        repair_warnings.push(format!(
            "filled {non_planar_holes} non-planar hole loop(s) with centroid fan — inspect result if the gap spans a sharp corner or curved bend"
        ));
    }
    Ok(json!({
        "ok": true,
        "cmd": "mesh_repair",
        "repaired_parts": repaired_parts,
        "welded_verts": total_welded,
        "removed_degenerate_tris": total_degen,
        "flipped_tris": total_flipped,
        "filled_holes": total_filled_holes,
        "added_tris": total_added_tris,
        "warnings": repair_warnings,
    }))
}

// ============================================================================
// Connected-Component Island Splitter (`split_islands`)
// ============================================================================

fn split_part_islands_inner(
    state: &mut ProjectState,
    part_name: &str,
    min_tris: usize,
    prefix: Option<&str>,
    group: Option<&str>,
    delete_source: bool,
    weld_check: bool,
) -> Result<Vec<String>, String> {
    let part = state
        .scene
        .parts
        .get(part_name)
        .ok_or_else(|| format!("part '{part_name}' not found"))?
        .clone();
    if part.locked {
        return Err(format!("part '{part_name}' is locked"));
    }
    let m = &part.mesh;
    let diag = m.bbox().size().len().max(1e-4);
    let weld_eps = (diag * 1e-5).clamp(1e-6, 1e-4);
    let islands: Vec<Vec<usize>> = find_mesh_islands(m, weld_check, weld_eps)
        .into_iter()
        .filter(|c| c.len() >= min_tris)
        .collect();
    if islands.len() <= 1 {
        return Ok(Vec::new());
    }

    let had_uv = m.uvs.len() == m.positions.len();
    let had_fc = m.face_colors.len() == m.indices.len();
    let had_custom_n = !m.flat_shading && m.normals.len() == m.positions.len();
    let had_skin = m.skin_joints.len() == m.positions.len() && m.skin_weights.len() == m.positions.len();
    let base_prefix = prefix.map(sanitize_ident).unwrap_or_else(|| sanitize_ident(part_name));
    let out_group = group.map(sanitize_ident).unwrap_or_else(|| {
        if part.group.is_empty() { base_prefix.clone() } else { part.group.clone() }
    });
    let orig_binding = state.scene.rig.as_ref().and_then(|r| r.part_bindings.get(part_name).cloned());

    if delete_source {
        state.scene.parts.remove(part_name);
        if let Some(ref mut rig) = state.scene.rig {
            rig.part_bindings.remove(part_name);
        }
    }

    let mut created = Vec::with_capacity(islands.len());
    for (ii, tri_list) in islands.iter().enumerate() {
        let mut sub = Mesh::new();
        sub.flat_shading = m.flat_shading;
        let mut vremap: HashMap<u32, u32> = HashMap::new();
        let mut sub_n: Vec<Vec3> = Vec::new();
        let mut morph_vecs: BTreeMap<String, Vec<[f32; 3]>> = m
            .morph_targets
            .iter()
            .filter(|(_, d)| d.len() == m.positions.len())
            .map(|(k, _)| (k.clone(), Vec::new()))
            .collect();

        for &ti in tri_list {
            let [a, b, c] = m.indices[ti];
            let mut out_tri = [0u32; 3];
            for (k, old_v) in [a, b, c].iter().enumerate() {
                let nv = if let Some(&id) = vremap.get(old_v) {
                    id
                } else {
                    let oi = *old_v as usize;
                    let id = sub.add_vert(m.positions[oi], m.colors[oi]);
                    if had_uv { sub.uvs.push(m.uvs[oi]); }
                    if had_custom_n { sub_n.push(m.normals[oi]); }
                    if had_skin {
                        sub.skin_joints.push(m.skin_joints[oi]);
                        sub.skin_weights.push(m.skin_weights[oi]);
                    }
                    for (mk, mv) in morph_vecs.iter_mut() {
                        mv.push(m.morph_targets[mk][oi]);
                    }
                    vremap.insert(*old_v, id);
                    id
                };
                out_tri[k] = nv;
            }
            sub.indices.push(out_tri);
            if had_fc {
                sub.face_colors.push(m.face_colors[ti]);
            }
        }
        sub.morph_targets = morph_vecs;
        sub.morph_weights = m.morph_weights.clone();
        sub.compute_normals();
        if had_custom_n && sub_n.len() == sub.positions.len() {
            sub.normals = sub_n;
        }

        let pname = unique_part_name(&state.scene.parts, &format!("{base_prefix}_{ii}"));
        let mut new_part = Part::new(pname.clone(), sub, part.tag.clone());
        new_part.group = out_group.clone();
        new_part.material = part.material.clone();
        state.scene.parts.insert(pname.clone(), new_part);
        if let Some(ref bn) = orig_binding {
            if let Some(ref mut rig) = state.scene.rig {
                rig.part_bindings.insert(pname.clone(), bn.clone());
            }
        }
        created.push(pname);
    }
    Ok(created)
}

pub fn cmd_split_islands(state: &mut ProjectState, cmd: &Value) -> Result<Value, String> {
    let part_name = cmd.get("part").and_then(|v| v.as_str()).unwrap_or("");
    if part_name.is_empty() {
        return Err("split_islands requires 'part'".into());
    }
    let min_tris = cmd.get("min_tris").and_then(|v| v.as_u64()).unwrap_or(1).max(1) as usize;
    let prefix = cmd.get("prefix").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
    let group = cmd.get("group").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
    let delete_source = cmd.get("delete_source").and_then(|v| v.as_bool()).unwrap_or(true);
    let weld_check = cmd.get("weld_check").and_then(|v| v.as_bool()).unwrap_or(true);

    let created = split_part_islands_inner(state, part_name, min_tris, prefix, group, delete_source, weld_check)?;
    if created.is_empty() {
        return Ok(json!({
            "ok": true,
            "cmd": "split_islands",
            "part": part_name,
            "split": false,
            "island_count": 1,
            "parts": [part_name],
        }));
    }
    Ok(json!({
        "ok": true,
        "cmd": "split_islands",
        "source": part_name,
        "split": true,
        "island_count": created.len(),
        "parts": created,
    }))
}
