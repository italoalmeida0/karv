use crate::scene::{CachedImage, SceneData};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Encode RGBA8 pixel buffer to PNG bytes in memory (fast, used for both disk save and inline MCP base64!).
pub fn encode_png_bytes(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((width * height) as usize);
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Ensure inline MCP PNG payloads stay well under transport frame limits (~720 KB raw / ~960 KB b64).
/// Returns original bytes untouched when already compact; otherwise downscales cleanly and uses Best compression.
pub fn shrink_png_for_mcp(png_bytes: &[u8], max_bytes: usize) -> Vec<u8> {
    if png_bytes.len() <= max_bytes {
        return png_bytes.to_vec();
    }
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let Ok(mut reader) = decoder.read_info() else {
        return png_bytes.to_vec();
    };
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let Ok(info) = reader.next_frame(&mut buf) else {
        return png_bytes.to_vec();
    };
    let data = &buf[..info.buffer_size()];
    let mut cur_w = info.width;
    let mut cur_h = info.height;
    let mut cur_rgba = match info.color_type {
        png::ColorType::Rgba => data.to_vec(),
        png::ColorType::Rgb => {
            let mut v = Vec::with_capacity((cur_w * cur_h * 4) as usize);
            for c in data.chunks_exact(3) { v.extend_from_slice(&[c[0], c[1], c[2], 255]); }
            v
        }
        png::ColorType::GrayscaleAlpha => {
            let mut v = Vec::with_capacity((cur_w * cur_h * 4) as usize);
            for c in data.chunks_exact(2) { v.extend_from_slice(&[c[0], c[0], c[0], c[1]]); }
            v
        }
        png::ColorType::Grayscale => {
            let mut v = Vec::with_capacity((cur_w * cur_h * 4) as usize);
            for &g in data { v.extend_from_slice(&[g, g, g, 255]); }
            v
        }
        _ => return png_bytes.to_vec(),
    };

    let encode_best = |w: u32, h: u32, rgba: &[u8]| -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity((w * h) as usize);
        {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_compression(png::Compression::Balanced);
            let mut writer = enc.write_header().ok()?;
            writer.write_image_data(rgba).ok()?;
        }
        Some(out)
    };

    let downscale = |w: u32, h: u32, src: &[u8], nw: u32, nh: u32| -> Vec<u8> {
        let mut dst = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            let sy_f = (y as f32 + 0.5) * (h as f32 / nh as f32) - 0.5;
            let sy0 = sy_f.floor().clamp(0.0, (h - 1) as f32) as u32;
            let sy1 = (sy0 + 1).min(h - 1);
            let fy = (sy_f - sy0 as f32).clamp(0.0, 1.0);
            for x in 0..nw {
                let sx_f = (x as f32 + 0.5) * (w as f32 / nw as f32) - 0.5;
                let sx0 = sx_f.floor().clamp(0.0, (w - 1) as f32) as u32;
                let sx1 = (sx0 + 1).min(w - 1);
                let fx = (sx_f - sx0 as f32).clamp(0.0, 1.0);
                let p00 = ((sy0 * w + sx0) * 4) as usize;
                let p10 = ((sy0 * w + sx1) * 4) as usize;
                let p01 = ((sy1 * w + sx0) * 4) as usize;
                let p11 = ((sy1 * w + sx1) * 4) as usize;
                let dp = ((y * nw + x) * 4) as usize;
                for c in 0..4 {
                    let top = src[p00 + c] as f32 * (1.0 - fx) + src[p10 + c] as f32 * fx;
                    let bot = src[p01 + c] as f32 * (1.0 - fx) + src[p11 + c] as f32 * fx;
                    dst[dp + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        dst
    };

    if let Some(best) = encode_best(cur_w, cur_h, &cur_rgba) {
        if best.len() <= max_bytes {
            return best;
        }
    }
    let mut best_so_far = png_bytes.to_vec();
    for _ in 0..4 {
        let scale = if cur_w.max(cur_h) > 1280 {
            1280.0 / cur_w.max(cur_h) as f32
        } else {
            0.78
        };
        let nw = ((cur_w as f32 * scale).round() as u32).max(240);
        let nh = ((cur_h as f32 * scale).round() as u32).max(180);
        if nw == cur_w && nh == cur_h {
            break;
        }
        cur_rgba = downscale(cur_w, cur_h, &cur_rgba, nw, nh);
        cur_w = nw;
        cur_h = nh;
        if let Some(enc) = encode_best(cur_w, cur_h, &cur_rgba) {
            best_so_far = enc;
            if best_so_far.len() <= max_bytes {
                return best_so_far;
            }
        }
    }
    best_so_far
}

#[allow(dead_code)]
pub fn save_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let bytes = encode_png_bytes(width, height, rgba)?;
    std::fs::write(path, bytes).map_err(|e| e.to_string())
}

/// Decode PNG or JPEG bytes into `(width, height, rgba8)` with magic-byte sniffing & pixel-budget safety cap.
pub fn decode_image_bytes(bytes: &[u8], hint: &str) -> Result<(u32, u32, Vec<u8>), String> {
    const MAX_DIM: u32 = 4096;
    const MAX_PIXELS: u64 = 4096 * 4096;
    // Sniff magic bytes first (never let a directory/filename substring like "png_textures/brick.jpg" misroute JPEG!)
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
        let hdr = reader.info();
        let (w, h) = (hdr.width, hdr.height);
        if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM || (w as u64).saturating_mul(h as u64) > MAX_PIXELS {
            return Err(format!("PNG dimensions {w}x{h} exceed safety limit ({MAX_DIM}x{MAX_DIM})"));
        }
        let buf_sz = reader.output_buffer_size().unwrap_or(0);
        if buf_sz > (MAX_PIXELS as usize).saturating_mul(4) {
            return Err(format!("PNG decoded buffer ({buf_sz} bytes) exceeds safety limit"));
        }
        let mut buf = vec![0u8; buf_sz];
        let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
        let data = &buf[..info.buffer_size()];
        let w = info.width;
        let h = info.height;
        let mut rgba = Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(4));
        match info.color_type {
            png::ColorType::Rgba => rgba.extend_from_slice(data),
            png::ColorType::Rgb => {
                for c in data.chunks_exact(3) {
                    rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
                }
            }
            png::ColorType::GrayscaleAlpha => {
                for c in data.chunks_exact(2) {
                    rgba.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
                }
            }
            png::ColorType::Grayscale => {
                for &g in data {
                    rgba.extend_from_slice(&[g, g, g, 255]);
                }
            }
            _ => return Err("unsupported PNG color type".into()),
        }
        return Ok((w, h, rgba));
    }
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return Err(format!(
            "unrecognized image format for '{}' (expected PNG or JPEG)",
            hint
        ));
    }
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    let mut decoder = JpegDecoder::new(ZCursor::new(bytes));
    decoder.decode_headers().map_err(|e| format!("jpeg header decode failed: {e:?}"))?;
    let info = decoder.info().ok_or("missing jpeg info")?;
    let w = info.width as u32;
    let h = info.height as u32;
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM || (w as u64).saturating_mul(h as u64) > MAX_PIXELS {
        return Err(format!("JPEG dimensions {w}x{h} exceed safety limit ({MAX_DIM}x{MAX_DIM})"));
    }
    let pixels = decoder.decode().map_err(|e| format!("jpeg decode failed: {e:?}"))?;
    let mut rgba = Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(4));
    let expected_rgb = (w as usize) * (h as usize) * 3;
    let expected_gray = (w as usize) * (h as usize);
    if pixels.len() == expected_rgb {
        for c in pixels.chunks_exact(3) {
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    } else if pixels.len() == expected_gray {
        for &g in &pixels {
            rgba.extend_from_slice(&[g, g, g, 255]);
        }
    } else {
        for c in pixels.chunks_exact(4) {
            rgba.extend_from_slice(c);
        }
    }
    Ok((w, h, rgba))
}

/// Decode PNG or JPEG reference image into RGBA8.
pub fn load_image_rgba(path: &Path) -> Result<CachedImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let (w, h, rgba) = decode_image_bytes(&bytes, &path.display().to_string())?;
    Ok(CachedImage::new(path.display().to_string(), w, h, rgba))
}

/// Pure-Rust Base64 decoder (ignores ASCII whitespace; supports standard and URL-safe alphabets).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' => vals.push(b - b'A'),
            b'a'..=b'z' => vals.push(b - b'a' + 26),
            b'0'..=b'9' => vals.push(b - b'0' + 52),
            b'+' | b'-' => vals.push(62),
            b'/' | b'_' => vals.push(63),
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => {}
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        }
    }
    let mut out = Vec::with_capacity(vals.len() * 3 / 4);
    for chunk in vals.chunks(4) {
        if chunk.len() < 2 {
            break;
        }
        out.push((chunk[0] << 2) | (chunk[1] >> 4));
        if chunk.len() >= 3 {
            out.push((chunk[1] << 4) | (chunk[2] >> 2));
        }
        if chunk.len() == 4 {
            out.push((chunk[2] << 6) | chunk[3]);
        }
    }
    Ok(out)
}

#[inline]
pub fn linear_to_srgb_f32(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Pure-Rust Base64 encoder (for inline MCP image responses).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

pub fn save_project(path: &Path, scene: &SceneData) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let json = serde_json::to_vec(scene).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())
}

pub fn load_project(path: &Path) -> Result<SceneData, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut scene: SceneData = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    scene.decode_textures();
    for (pname, p) in scene.parts.iter_mut() {
        p.mesh.validate_and_sanitize(pname)?;
        p.mesh.compute_normals();
    }
    Ok(scene)
}

/// Export scene as Wavefront OBJ with per-vertex RGB colors, UVs (`vt`), and normals (`vn`)!
/// Evaluates active morphs & skeletal pose while preserving 100% manifold shared topology.
pub fn export_obj(path: &Path, raw_scene: &SceneData) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let deformed = crate::rig::evaluate_scene_deforms(raw_scene);
    let scene = deformed.as_ref().unwrap_or(raw_scene);
    let mut f = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    writeln!(f, "# Exported by karv").map_err(|e| e.to_string())?;
    let mut v_off = 1usize;
    let mut vt_off = 1usize;
    let mut vn_off = 1usize;
    for (name, part) in &scene.parts {
        if !part.visible || part.mesh.is_empty() {
            continue;
        }
        writeln!(f, "o {name}").map_err(|e| e.to_string())?;
        let has_fc = part.mesh.face_colors.len() == part.mesh.indices.len();
        let nv = part.mesh.positions.len();
        let has_uv = part.mesh.uvs.len() == nv;
        let has_vn = part.mesh.normals.len() == nv;
        // Always emit exact shared mesh topology (0 open edges / 100% manifold on closed meshes, even across color seams!),
        // deriving per-vertex OBJ RGB from incident face_colors when present.
        let vert_cols: Vec<[f32; 3]> = if has_fc {
            let mut acc = vec![[0.0f32; 3]; nv];
            let mut cnt = vec![0u32; nv];
            for (ti, &[a, b, c]) in part.mesh.indices.iter().enumerate() {
                let fc = part.mesh.face_colors[ti];
                for vi in [a as usize, b as usize, c as usize] {
                    if vi < nv {
                        acc[vi][0] += fc[0];
                        acc[vi][1] += fc[1];
                        acc[vi][2] += fc[2];
                        cnt[vi] += 1;
                    }
                }
            }
            (0..nv)
                .map(|i| {
                    if cnt[i] > 0 {
                        let inv = 1.0 / cnt[i] as f32;
                        [acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv]
                    } else {
                        part.mesh.colors.get(i).copied().unwrap_or([0.8, 0.8, 0.8])
                    }
                })
                .collect()
        } else {
            (0..nv).map(|i| part.mesh.colors.get(i).copied().unwrap_or([0.8, 0.8, 0.8])).collect()
        };
        for (i, p) in part.mesh.positions.iter().enumerate() {
            let c = vert_cols[i];
            writeln!(f, "v {:.5} {:.5} {:.5} {:.4} {:.4} {:.4}", p.x, p.y, p.z, c[0], c[1], c[2]).map_err(|e| e.to_string())?;
        }
        // Build seam-unwrapped VT table when mesh has periodic parametric UVs (preserves 100% manifold `v`/`vn`!)
        let mut custom_vts: Vec<[f32; 2]> = Vec::new();
        let mut tri_vt_idx: Vec<[usize; 3]> = Vec::new();
        let use_periodic_vt = has_uv && (part.mesh.uv_periodic_u || part.mesh.uv_periodic_v);
        if use_periodic_vt {
            let mut vt_map: std::collections::HashMap<(i64, i64), usize> = std::collections::HashMap::with_capacity(nv * 2);
            tri_vt_idx.reserve(part.mesh.indices.len());
            for &[a, b, c] in &part.mesh.indices {
                let uvs = part.mesh.tri_uvs(a, b, c);
                let mut idx3 = [0usize; 3];
                for k in 0..3 {
                    let u = if uvs[k][0].is_finite() { uvs[k][0] } else { 0.0 };
                    let v = if uvs[k][1].is_finite() { uvs[k][1] } else { 0.0 };
                    let key = ((u as f64 * 100000.0).round() as i64, (v as f64 * 100000.0).round() as i64);
                    let id = *vt_map.entry(key).or_insert_with(|| {
                        let new_id = custom_vts.len();
                        custom_vts.push([u, v]);
                        new_id
                    });
                    idx3[k] = id;
                }
                tri_vt_idx.push(idx3);
            }
            for &[u, v] in &custom_vts {
                writeln!(f, "vt {:.5} {:.5}", u, 1.0 - v).map_err(|e| e.to_string())?;
            }
        } else if has_uv {
            for &[u, v] in &part.mesh.uvs {
                // OBJ V=0 is bottom-left; flip back from Karv/glTF top-left origin so OBJ round-trips identically!
                writeln!(f, "vt {:.5} {:.5}", u, 1.0 - v).map_err(|e| e.to_string())?;
            }
        }
        if has_vn {
            for n in &part.mesh.normals {
                writeln!(f, "vn {:.5} {:.5} {:.5}", n.x, n.y, n.z).map_err(|e| e.to_string())?;
            }
        }
        for (ti, &[a, b, c]) in part.mesh.indices.iter().enumerate() {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            let (ta, tb, tc) = if use_periodic_vt {
                (tri_vt_idx[ti][0], tri_vt_idx[ti][1], tri_vt_idx[ti][2])
            } else {
                (ia, ib, ic)
            };
            match (has_uv, has_vn) {
                (true, true) => writeln!(
                    f,
                    "f {}/{}/{} {}/{}/{} {}/{}/{}",
                    ia + v_off, ta + vt_off, ia + vn_off,
                    ib + v_off, tb + vt_off, ib + vn_off,
                    ic + v_off, tc + vt_off, ic + vn_off,
                ).map_err(|e| e.to_string())?,
                (true, false) => writeln!(
                    f,
                    "f {}/{} {}/{} {}/{}",
                    ia + v_off, ta + vt_off,
                    ib + v_off, tb + vt_off,
                    ic + v_off, tc + vt_off,
                ).map_err(|e| e.to_string())?,
                (false, true) => writeln!(
                    f,
                    "f {}//{} {}//{} {}//{}",
                    ia + v_off, ia + vn_off,
                    ib + v_off, ib + vn_off,
                    ic + v_off, ic + vn_off,
                ).map_err(|e| e.to_string())?,
                (false, false) => writeln!(
                    f,
                    "f {} {} {}",
                    ia + v_off, ib + v_off, ic + v_off,
                ).map_err(|e| e.to_string())?,
            }
        }
        v_off += nv;
        if has_uv { vt_off += if use_periodic_vt { custom_vts.len() } else { nv }; }
        if has_vn { vn_off += nv; }
    }
    Ok(())
}

/// Export scene as binary STL (evaluates active morphs & skeletal pose!).
pub fn export_stl(path: &Path, raw_scene: &SceneData) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let deformed = crate::rig::evaluate_scene_deforms(raw_scene);
    let scene = deformed.as_ref().unwrap_or(raw_scene);
    let mut f = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    let mut header = [0u8; 80];
    let title = b"karv binary STL export";
    header[..title.len()].copy_from_slice(title);
    f.write_all(&header).map_err(|e| e.to_string())?;
    let total_tris: u32 = scene.total_tris() as u32;
    f.write_all(&total_tris.to_le_bytes()).map_err(|e| e.to_string())?;
    for part in scene.parts.values() {
        if !part.visible || part.mesh.is_empty() {
            continue;
        }
        let m = &part.mesh;
        let nv = m.positions.len();
        for &[a, b, c] in &m.indices {
            if a as usize >= nv || b as usize >= nv || c as usize >= nv {
                continue;
            }
            let pa = m.positions[a as usize];
            let pb = m.positions[b as usize];
            let pc = m.positions[c as usize];
            let n = (pb - pa).cross(pc - pa).norm_or(crate::math::Vec3::Y);
            for v in [n, pa, pb, pc] {
                f.write_all(&v.x.to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&v.y.to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&v.z.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            f.write_all(&0u16.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Export scene as glTF 2.0 binary (`.glb`) with per-part nodes, vertex colors (`COLOR_0`), and crisp flat/smooth normals!
/// Opens cleanly in Blender, Godot, Unity, Three.js, Windows 3D Viewer, etc.
#[inline]
fn srgb_to_linear_f32(v: f32) -> f32 {
    let s = v.clamp(0.0, 1.0);
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

fn srgb_to_linear_u8(c: [f32; 3]) -> [u8; 3] {
    [
        (srgb_to_linear_f32(c[0]).clamp(0.0, 1.0) * 255.0).round() as u8,
        (srgb_to_linear_f32(c[1]).clamp(0.0, 1.0) * 255.0).round() as u8,
        (srgb_to_linear_f32(c[2]).clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// Bake a tileable isotropic 256x256 tangent-space Normal Map PNG + Metallic-Roughness PNG (zero torus stretch!)
fn bake_procedural_pbr_maps(mat: &crate::scene::Material) -> Result<(Vec<u8>, Vec<u8>), String> {
    let sz = 256u32;
    let mut nrm_rgba = vec![0u8; (sz * sz * 4) as usize];
    let mut mr_rgba = vec![0u8; (sz * sz * 4) as usize];
    let kind = if mat.bump_type.is_empty() || mat.bump_type == "none" { "concrete" } else { mat.bump_type.as_str() };
    let scale = (mat.bump_scale * 0.16).clamp(1.0, 24.0);
    let mut heights = vec![0.0f32; (sz * sz) as usize];
    // Seamless isotropic 4-corner planar tile blend (preserves straight bricks/wood/brushed_metal with zero stretch!)
    for y in 0..sz {
        let v = y as f32 / sz as f32;
        let wy = 0.5 - 0.5 * (v * std::f32::consts::PI).cos();
        for x in 0..sz {
            let u = x as f32 / sz as f32;
            let wx = 0.5 - 0.5 * (u * std::f32::consts::PI).cos();
            let h00 = crate::modeling::eval_procedural_height(kind, crate::math::Vec3::new(u * scale, v * scale, 0.25), 1.0);
            let h10 = crate::modeling::eval_procedural_height(kind, crate::math::Vec3::new((u - 1.0) * scale, v * scale, 0.25), 1.0);
            let h01 = crate::modeling::eval_procedural_height(kind, crate::math::Vec3::new(u * scale, (v - 1.0) * scale, 0.25), 1.0);
            let h11 = crate::modeling::eval_procedural_height(kind, crate::math::Vec3::new((u - 1.0) * scale, (v - 1.0) * scale, 0.25), 1.0);
            let hx0 = h00 * (1.0 - wx) + h10 * wx;
            let hx1 = h01 * (1.0 - wx) + h11 * wx;
            heights[(y * sz + x) as usize] = hx0 * (1.0 - wy) + hx1 * wy;
        }
    }
    let str_n = (mat.bump_strength * 2.6).clamp(0.0, 4.0);
    let m_u8 = (mat.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
    for y in 0..sz {
        let ym = (y + sz - 1) % sz;
        let yp = (y + 1) % sz;
        for x in 0..sz {
            let xm = (x + sz - 1) % sz;
            let xp = (x + 1) % sz;
            let h0 = heights[(y * sz + x) as usize];
            let dx = (heights[(y * sz + xp) as usize] - heights[(y * sz + xm) as usize]) * str_n;
            let dy = (heights[(yp * sz + x) as usize] - heights[(ym * sz + x) as usize]) * str_n;
            // glTF 2.0 OpenGL tangent-space normal map (+Y points up = -V = decreasing row y)
            let n = crate::math::Vec3::new(-dx, dy, 1.0).norm();
            let p = ((y * sz + x) * 4) as usize;
            nrm_rgba[p] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            nrm_rgba[p + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            nrm_rgba[p + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            nrm_rgba[p + 3] = 255;

            let r_val = (mat.roughness + (h0 - 0.5) * 2.0 * mat.roughness_var).clamp(0.04, 1.0);
            let r_u8 = (r_val * 255.0).round() as u8;
            // glTF metallicRoughnessTexture: G = roughness, B = metallic
            mr_rgba[p] = 255;
            mr_rgba[p + 1] = r_u8;
            mr_rgba[p + 2] = m_u8;
            mr_rgba[p + 3] = 255;
        }
    }
    let nrm_png = encode_png_bytes(sz, sz, &nrm_rgba)?;
    let mr_png = encode_png_bytes(sz, sz, &mr_rgba)?;
    Ok((nrm_png, mr_png))
}

pub fn export_glb(path: &Path, scene: &SceneData) -> Result<(), String> {
    export_glb_ex(path, scene, None).map(|_| ())
}

fn downsample_rgba_box(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let swu = sw.max(1) as usize;
    let shu = sh.max(1) as usize;
    let dwu = dw.max(1) as usize;
    let dhu = dh.max(1) as usize;
    let mut out = vec![0u8; dwu * dhu * 4];
    for dy in 0..dhu {
        let sy0 = dy * shu / dhu;
        let sy1 = (((dy + 1) * shu + dhu - 1) / dhu).max(sy0 + 1).min(shu);
        for dx in 0..dwu {
            let sx0 = dx * swu / dwu;
            let sx1 = (((dx + 1) * swu + dwu - 1) / dwu).max(sx0 + 1).min(swu);
            let mut sum_rgb = [0u64; 3];
            let mut sum_a = 0u64;
            let mut cnt = 0u64;
            for sy in sy0..sy1 {
                let row = sy * swu;
                for sx in sx0..sx1 {
                    let o = (row + sx) * 4;
                    let a = src[o + 3] as u64;
                    sum_rgb[0] += src[o] as u64 * a;
                    sum_rgb[1] += src[o + 1] as u64 * a;
                    sum_rgb[2] += src[o + 2] as u64 * a;
                    sum_a += a;
                    cnt += 1;
                }
            }
            let cnt = cnt.max(1);
            let oo = (dy * dwu + dx) * 4;
            if sum_a == 0 {
                out[oo] = 0; out[oo + 1] = 0; out[oo + 2] = 0; out[oo + 3] = 0;
            } else {
                // Alpha-weighted RGB box filter avoids bleeding transparent-black halo into cutout/BLEND edges!
                for c in 0..3 {
                    out[oo + c] = ((sum_rgb[c] + sum_a / 2) / sum_a).min(255) as u8;
                }
                out[oo + 3] = ((sum_a + cnt / 2) / cnt).min(255) as u8;
            }
        }
    }
    out
}

/// Export glTF 2.0 binary (`.glb`) with optional maximum texture dimension downscaling (ideal for game LODs!).
/// Returns total GLB file size in bytes.
pub fn export_glb_ex(path: &Path, scene: &SceneData, max_tex_dim: Option<u32>) -> Result<u64, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes_json = Vec::new();
    let mut nodes_json = Vec::new();
    let mut scene_nodes = Vec::new();
    let mut materials_json = Vec::new();
    let mut images_json = Vec::new();
    let mut textures_json = Vec::new();
    let mut extensions_used: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut mat_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut emb_tex_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

    let push_bytes = |bin: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        (off, bytes.len())
    };

    // 1) Optional Skeletal Rig -> Bone Node Hierarchy + Skin (glTF 2.0 standard!)
    let mut bone_node_indices: Vec<usize> = Vec::new();
    let mut bone_name_to_joint: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut has_skin = false;
    let mut skin_root_node: Option<usize> = None;

    if let Some(ref rig) = scene.rig {
        if !rig.bones.is_empty() {
            has_skin = true;
            // Collect visible mesh part names so bone nodes NEVER collide with mesh node names in GLB!
            let mesh_names: std::collections::HashSet<&str> = scene.parts.iter()
                .filter(|(_, p)| p.visible && !p.mesh.is_empty())
                .map(|(n, _)| n.as_str())
                .collect();
            let bone_name_to_idx: std::collections::HashMap<&str, usize> =
                rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
            let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); rig.bones.len()];
            let mut root_bones: Vec<usize> = Vec::new();
            for (i, b) in rig.bones.iter().enumerate() {
                bone_name_to_joint.insert(b.name.clone(), i);
                if let Some(ref pn) = b.parent {
                    if let Some(&pi) = bone_name_to_idx.get(pn.as_str()) {
                        children_map[pi].push(i);
                    } else {
                        root_bones.push(i);
                    }
                } else {
                    root_bones.push(i);
                }
            }
            let base_node = nodes_json.len();
            for i in 0..rig.bones.len() {
                bone_node_indices.push(base_node + i);
            }
            let mut used_node_names: std::collections::HashSet<String> = mesh_names.iter().map(|s| (*s).to_string()).collect();
            for (i, b) in rig.bones.iter().enumerate() {
                let local_t = if let Some(ref pn) = b.parent {
                    if let Some(&pi) = bone_name_to_idx.get(pn.as_str()) {
                        let ph = rig.bones[pi].head;
                        [b.head[0] - ph[0], b.head[1] - ph[1], b.head[2] - ph[2]]
                    } else {
                        b.head
                    }
                } else {
                    b.head
                };
                let node_name = if used_node_names.contains(&b.name) {
                    format!("bone_{}", b.name)
                } else {
                    b.name.clone()
                };
                used_node_names.insert(node_name.clone());
                let mut node = serde_json::json!({
                    "name": node_name,
                    "translation": local_t,
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "scale": [1.0, 1.0, 1.0],
                });
                if !children_map[i].is_empty() {
                    let ch_nodes: Vec<usize> = children_map[i].iter().map(|&ci| bone_node_indices[ci]).collect();
                    node["children"] = serde_json::json!(ch_nodes);
                }
                nodes_json.push(node);
            }
            // Emit named attachment sockets as empty child nodes under their parent bone nodes!
            for sock in &rig.sockets {
                if let Some(&pi) = bone_name_to_idx.get(sock.bone.as_str()) {
                    let s_node_idx = nodes_json.len();
                    let mut sock_node_name = sock.name.clone();
                    if used_node_names.contains(&sock_node_name) {
                        sock_node_name = format!("socket_{}", sock.name);
                        let mut k = 2usize;
                        while used_node_names.contains(&sock_node_name) {
                            sock_node_name = format!("socket_{}_{}", sock.name, k);
                            k += 1;
                        }
                    }
                    used_node_names.insert(sock_node_name.clone());
                    let q = crate::rig::Quat::from_euler_xyz_deg(sock.rot_deg).0;
                    nodes_json.push(serde_json::json!({
                        "name": sock_node_name,
                        "translation": sock.offset,
                        "rotation": q,
                        "scale": [1.0, 1.0, 1.0],
                        "extras": { "karvSocket": true },
                    }));
                    let parent_node_idx = bone_node_indices[pi];
                    if let Some(ch) = nodes_json[parent_node_idx].get_mut("children").and_then(|v| v.as_array_mut()) {
                        ch.push(serde_json::json!(s_node_idx));
                    } else {
                        nodes_json[parent_node_idx]["children"] = serde_json::json!([s_node_idx]);
                    }
                }
            }
            for &ri in &root_bones {
                let rn = bone_node_indices[ri];
                scene_nodes.push(rn);
            }
            // Per glTF 2.0 §5.28.3, `skin.skeleton` MUST be a common ancestor of all joints:
            // emit it ONLY when there is a single root bone!
            if root_bones.len() == 1 {
                skin_root_node = Some(bone_node_indices[root_bones[0]]);
            }
        }
    }

    // Helper: get or create glTF PBR material (preserving imported embedded textures OR baking procedural maps!)
    let mut get_or_add_mat = |mat: &crate::scene::Material,
                              bin: &mut Vec<u8>,
                              buffer_views: &mut Vec<serde_json::Value>,
                              images_json: &mut Vec<serde_json::Value>,
                              textures_json: &mut Vec<serde_json::Value>,
                              materials_json: &mut Vec<serde_json::Value>,
                              extensions_used: &mut std::collections::BTreeSet<String>|
     -> Result<(usize, bool), String> {
        let key = mat.signature_key();
        let has_emb_tex = mat.has_textures();
        let has_proc_tex = !has_emb_tex
            && ((!mat.bump_type.is_empty() && mat.bump_type != "none" && mat.bump_strength > 1e-4)
                || mat.roughness_var > 1e-4);
        let need_uvs = has_emb_tex || has_proc_tex;
        if let Some(&idx) = mat_map.get(&key) {
            return Ok((idx, need_uvs));
        }
        let idx = materials_json.len();
        let mut pbr = serde_json::json!({
            "baseColorFactor": [1.0, 1.0, 1.0, mat.opacity.clamp(0.02, 1.0)],
            "metallicFactor": mat.metallic.clamp(0.0, 1.0),
            "roughnessFactor": mat.roughness.clamp(0.04, 1.0),
        });
        let mut m_obj = serde_json::json!({
            "name": format!("mat_{}_{}", idx, mat.preset),
            "doubleSided": mat.double_sided,
        });
        let mut add_embedded_tex = |tex_key: &str,
                                    bin: &mut Vec<u8>,
                                    buffer_views: &mut Vec<serde_json::Value>,
                                    images_json: &mut Vec<serde_json::Value>,
                                    textures_json: &mut Vec<serde_json::Value>|
         -> Option<usize> {
            if let Some(&ti) = emb_tex_map.get(tex_key) {
                return Some(ti);
            }
            let tex = scene.textures.get(tex_key)?;
            let mut raw = tex.encoded_bytes()?;
            let mut mime = if tex.mime_type.is_empty() { "image/png" } else { tex.mime_type.as_str() };
            if let Some(max_d) = max_tex_dim {
                let cap = max_d.clamp(16, 4096);
                let (tw, th, rgba_cow): (u32, u32, std::borrow::Cow<[u8]>) = if tex.width > 0 && tex.height > 0 && tex.rgba.len() == (tex.width as usize * tex.height as usize * 4) {
                    (tex.width, tex.height, std::borrow::Cow::Borrowed(tex.rgba.as_slice()))
                } else if let Ok((dw, dh, buf)) = decode_image_bytes(&raw, mime) {
                    (dw, dh, std::borrow::Cow::Owned(buf))
                } else {
                    (0, 0, std::borrow::Cow::Borrowed(&[]))
                };
                let max_wh = tw.max(th);
                if max_wh > cap && tw > 0 && th > 0 {
                    let nw = ((tw as u64 * cap as u64 + (max_wh as u64 / 2)) / max_wh as u64).clamp(1, tw.min(cap) as u64) as u32;
                    let nh = ((th as u64 * cap as u64 + (max_wh as u64 / 2)) / max_wh as u64).clamp(1, th.min(cap) as u64) as u32;
                    let scaled = downsample_rgba_box(&rgba_cow, tw, th, nw, nh);
                    if let Ok(png_bytes) = encode_png_bytes(nw, nh, &scaled) {
                        raw = png_bytes;
                        mime = "image/png";
                    }
                }
            }
            let (off, len) = push_bytes(bin, &raw);
            let bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": off, "byteLength": len }));
            let img_i = images_json.len();
            images_json.push(serde_json::json!({ "bufferView": bv, "mimeType": mime }));
            let tex_i = textures_json.len();
            textures_json.push(serde_json::json!({ "sampler": 0, "source": img_i }));
            emb_tex_map.insert(tex_key.to_string(), tex_i);
            Some(tex_i)
        };
        if let Some(ref k) = mat.albedo_tex {
            if let Some(ti) = add_embedded_tex(k, bin, buffer_views, images_json, textures_json) {
                pbr["baseColorTexture"] = serde_json::json!({ "index": ti });
            }
        }
        if let Some(ref k) = mat.mr_tex {
            if let Some(ti) = add_embedded_tex(k, bin, buffer_views, images_json, textures_json) {
                pbr["metallicRoughnessTexture"] = serde_json::json!({ "index": ti });
            }
        }
        if let Some(ref k) = mat.normal_tex {
            if let Some(ti) = add_embedded_tex(k, bin, buffer_views, images_json, textures_json) {
                m_obj["normalTexture"] = serde_json::json!({ "index": ti, "scale": mat.normal_scale.clamp(0.0, 4.0) });
            }
        }
        if let Some(ref k) = mat.emissive_tex {
            if let Some(ti) = add_embedded_tex(k, bin, buffer_views, images_json, textures_json) {
                m_obj["emissiveTexture"] = serde_json::json!({ "index": ti });
            }
        }
        if has_proc_tex {
            let (nrm_png, mr_png) = bake_procedural_pbr_maps(mat)?;
            let (no, nl) = push_bytes(bin, &nrm_png);
            let nbv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": no, "byteLength": nl }));
            let nimg = images_json.len();
            images_json.push(serde_json::json!({ "bufferView": nbv, "mimeType": "image/png" }));
            let ntex = textures_json.len();
            textures_json.push(serde_json::json!({ "sampler": 0, "source": nimg }));
            m_obj["normalTexture"] = serde_json::json!({ "index": ntex, "scale": 1.0 });

            let (mo, ml) = push_bytes(bin, &mr_png);
            let mbv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": mo, "byteLength": ml }));
            let mimg = images_json.len();
            images_json.push(serde_json::json!({ "bufferView": mbv, "mimeType": "image/png" }));
            let mtex = textures_json.len();
            textures_json.push(serde_json::json!({ "sampler": 0, "source": mimg }));
            pbr["metallicRoughnessTexture"] = serde_json::json!({ "index": mtex });
            // Multipliers = 1.0 because actual metallic & roughness values are encoded in the baked texture!
            pbr["metallicFactor"] = serde_json::json!(1.0);
            pbr["roughnessFactor"] = serde_json::json!(1.0);
        }
        m_obj["pbrMetallicRoughness"] = pbr;

        if mat.alpha_mode == "MASK" {
            m_obj["alphaMode"] = serde_json::json!("MASK");
            m_obj["alphaCutoff"] = serde_json::json!(mat.alpha_cutoff.clamp(0.0, 1.0));
        } else if mat.alpha_mode == "BLEND" || mat.opacity < 0.99 {
            m_obj["alphaMode"] = serde_json::json!("BLEND");
        }
        if mat.emissive_strength > 1e-4 {
            // Convert sRGB emissive color to linear RGB as mandated by glTF 2.0 Section 5.22!
            let lin = [
                srgb_to_linear_f32(mat.emissive[0]),
                srgb_to_linear_f32(mat.emissive[1]),
                srgb_to_linear_f32(mat.emissive[2]),
            ];
            let s = mat.emissive_strength.min(1.0);
            let ef = [
                (lin[0] * s).clamp(0.0, 1.0),
                (lin[1] * s).clamp(0.0, 1.0),
                (lin[2] * s).clamp(0.0, 1.0),
            ];
            m_obj["emissiveFactor"] = serde_json::json!(ef);
        }

        let mut exts = serde_json::Map::new();
        if mat.clearcoat > 0.01 {
            extensions_used.insert("KHR_materials_clearcoat".into());
            exts.insert("KHR_materials_clearcoat".into(), serde_json::json!({
                "clearcoatFactor": mat.clearcoat.clamp(0.0, 1.0),
                "clearcoatRoughnessFactor": mat.clearcoat_roughness.clamp(0.02, 1.0),
            }));
        }
        if mat.sheen > 0.01 {
            let sh = mat.sheen.clamp(0.0, 1.0);
            extensions_used.insert("KHR_materials_sheen".into());
            exts.insert("KHR_materials_sheen".into(), serde_json::json!({
                "sheenColorFactor": [sh, sh, sh],
                "sheenRoughnessFactor": 0.65,
            }));
        }
        if (mat.ior - 1.5).abs() > 0.01 {
            extensions_used.insert("KHR_materials_ior".into());
            exts.insert("KHR_materials_ior".into(), serde_json::json!({ "ior": mat.ior.clamp(1.0, 2.6) }));
        }
        if mat.emissive_strength > 1.01 {
            extensions_used.insert("KHR_materials_emissive_strength".into());
            exts.insert("KHR_materials_emissive_strength".into(), serde_json::json!({ "emissiveStrength": mat.emissive_strength }));
        }
        if mat.anisotropy.abs() > 0.01 {
            extensions_used.insert("KHR_materials_anisotropy".into());
            let mut rot_rad = mat.anisotropy_rotation.to_radians();
            // Negative anisotropy in Karv stretches along bitangent (= +90 deg rotation in glTF KHR_materials_anisotropy!)
            if mat.anisotropy < 0.0 {
                rot_rad += std::f32::consts::FRAC_PI_2;
            }
            rot_rad = rot_rad.rem_euclid(std::f32::consts::TAU);
            exts.insert("KHR_materials_anisotropy".into(), serde_json::json!({
                "anisotropyStrength": mat.anisotropy.abs().clamp(0.0, 1.0),
                "anisotropyRotation": rot_rad,
            }));
        }
        if !exts.is_empty() {
            m_obj["extensions"] = serde_json::Value::Object(exts);
        }
        materials_json.push(m_obj);
        mat_map.insert(key, idx);
        // Only auto-box-unwrap for procedural maps or anisotropic materials lacking UVs (never scramble UV-authored textures!)
        Ok((idx, has_proc_tex || mat.anisotropy.abs() > 0.01))
    };

    // 2) Export all visible parts with PBR materials, UVs, Morph Targets, and Skeletal Skinning!
    for (name, part) in &scene.parts {
        if !part.visible || part.mesh.is_empty() {
            continue;
        }
        let (mat_idx, need_proc_uvs) = get_or_add_mat(
            &part.material,
            &mut bin,
            &mut buffer_views,
            &mut images_json,
            &mut textures_json,
            &mut materials_json,
            &mut extensions_used,
        )?;

        let mut mm = part.mesh.clone();
        mm.ensure_normals();
        if need_proc_uvs && mm.uvs.len() != mm.positions.len() {
            crate::modeling::uv_unwrap_mesh(&mut mm, "box", 1.0);
        }
        mm.resolve_periodic_uvs();
        let has_uvs = mm.uvs.len() == mm.positions.len();
        let has_fc = mm.face_colors.len() == mm.indices.len();

        // Check skinning (per-vertex weights OR rigid binding to a bone!)
        let part_has_vert_skin = has_skin && mm.skin_joints.len() == mm.positions.len() && mm.skin_weights.len() == mm.positions.len();
        let rigid_joint: Option<u16> = if has_skin && !part_has_vert_skin {
            scene.rig.as_ref()
                .and_then(|r| r.part_bindings.get(name))
                .and_then(|bn| bone_name_to_joint.get(bn))
                .map(|&ji| ji as u16)
        } else {
            None
        };
        let part_skinned = part_has_vert_skin || rigid_joint.is_some();

        // Morph target names in deterministic order
        let morph_names: Vec<String> = mm.morph_targets.iter()
            .filter(|(_, d)| d.len() == mm.positions.len())
            .map(|(k, _)| k.clone())
            .collect();

        let mut pos_bytes = Vec::new();
        let mut nrm_bytes = Vec::new();
        let mut col_bytes = Vec::new();
        let mut uv_bytes = Vec::new();
        let mut jnt_bytes = Vec::new();
        let mut wgt_bytes = Vec::new();
        let mut idx_bytes = Vec::new();
        let mut morph_pos_bytes: Vec<Vec<u8>> = vec![Vec::new(); morph_names.len()];
        let mut morph_mins: Vec<[f32; 3]> = vec![[f32::INFINITY; 3]; morph_names.len()];
        let mut morph_maxs: Vec<[f32; 3]> = vec![[f32::NEG_INFINITY; 3]; morph_names.len()];
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        let vert_count: usize;
        let idx_count: usize = mm.indices.len() * 3;

        // Expand corners if flat-shaded OR if smooth mesh has distinct per-face colors (`face_colors`)!
        let expand_corners = mm.flat_shading || has_fc;
        if expand_corners {
            vert_count = mm.indices.len() * 3;
            pos_bytes.reserve(vert_count * 12);
            nrm_bytes.reserve(vert_count * 12);
            col_bytes.reserve(vert_count * 4);
            if has_uvs { uv_bytes.reserve(vert_count * 8); }
            if part_skinned {
                jnt_bytes.reserve(vert_count * 8);
                wgt_bytes.reserve(vert_count * 16);
            }
            idx_bytes.reserve(idx_count * 4);
            let mut vi = 0u32;
            for (ti, &[a, b, c]) in mm.indices.iter().enumerate() {
                let pa = mm.positions[a as usize];
                let pb = mm.positions[b as usize];
                let pc = mm.positions[c as usize];
                let fnrm = (pb - pa).cross(pc - pa).norm_or(crate::math::Vec3::Y);
                let avg = if has_fc {
                    mm.face_colors[ti]
                } else {
                    let ca = mm.colors.get(a as usize).copied().unwrap_or([0.78, 0.72, 0.66]);
                    let cb = mm.colors.get(b as usize).copied().unwrap_or([0.78, 0.72, 0.66]);
                    let cc = mm.colors.get(c as usize).copied().unwrap_or([0.78, 0.72, 0.66]);
                    [(ca[0] + cb[0] + cc[0]) / 3.0, (ca[1] + cb[1] + cc[1]) / 3.0, (ca[2] + cb[2] + cc[2]) / 3.0]
                };
                let ucol = srgb_to_linear_u8(avg);
                for orig_vi in [a as usize, b as usize, c as usize] {
                    let raw_arr = mm.positions[orig_vi].to_arr();
                    let arr = [
                        if raw_arr[0].is_finite() { raw_arr[0] } else { 0.0 },
                        if raw_arr[1].is_finite() { raw_arr[1] } else { 0.0 },
                        if raw_arr[2].is_finite() { raw_arr[2] } else { 0.0 },
                    ];
                    let raw_nrm = if mm.flat_shading { fnrm.to_arr() } else { mm.normals.get(orig_vi).copied().unwrap_or(fnrm).to_arr() };
                    let nrm = [
                        if raw_nrm[0].is_finite() { raw_nrm[0] } else { 0.0 },
                        if raw_nrm[1].is_finite() { raw_nrm[1] } else { 1.0 },
                        if raw_nrm[2].is_finite() { raw_nrm[2] } else { 0.0 },
                    ];
                    for k in 0..3 {
                        min_p[k] = min_p[k].min(arr[k]);
                        max_p[k] = max_p[k].max(arr[k]);
                        pos_bytes.extend_from_slice(&arr[k].to_le_bytes());
                        nrm_bytes.extend_from_slice(&nrm[k].to_le_bytes());
                    }
                    col_bytes.extend_from_slice(&[ucol[0], ucol[1], ucol[2], 255]);
                    if has_uvs {
                        uv_bytes.extend_from_slice(&mm.uvs[orig_vi][0].to_le_bytes());
                        uv_bytes.extend_from_slice(&mm.uvs[orig_vi][1].to_le_bytes());
                    }
                    if part_skinned {
                        let (mut js, mut ws) = if part_has_vert_skin {
                            (mm.skin_joints[orig_vi], mm.skin_weights[orig_vi])
                        } else {
                            ([rigid_joint.unwrap_or(0), 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                        };
                        let max_j = bone_node_indices.len().saturating_sub(1) as u16;
                        let mut wsum = 0.0f32;
                        for k in 0..4 {
                            if js[k] > max_j || !ws[k].is_finite() { js[k] = 0; ws[k] = 0.0; }
                            wsum += ws[k];
                        }
                        if wsum > 1e-6 {
                            for k in 0..4 { ws[k] /= wsum; }
                        } else {
                            js = [0, 0, 0, 0]; ws = [1.0, 0.0, 0.0, 0.0];
                        }
                        for k in 0..4 { jnt_bytes.extend_from_slice(&js[k].to_le_bytes()); }
                        for k in 0..4 { wgt_bytes.extend_from_slice(&ws[k].to_le_bytes()); }
                    }
                    for (mi, mn) in morph_names.iter().enumerate() {
                        let raw_d = mm.morph_targets[mn][orig_vi];
                        for k in 0..3 {
                            let dv = if raw_d[k].is_finite() { raw_d[k] } else { 0.0 };
                            morph_mins[mi][k] = morph_mins[mi][k].min(dv);
                            morph_maxs[mi][k] = morph_maxs[mi][k].max(dv);
                            morph_pos_bytes[mi].extend_from_slice(&dv.to_le_bytes());
                        }
                    }
                    idx_bytes.extend_from_slice(&vi.to_le_bytes());
                    vi += 1;
                }
            }
        } else {
            vert_count = mm.positions.len();
            for i in 0..vert_count {
                let raw_p = mm.positions[i].to_arr();
                let p = [
                    if raw_p[0].is_finite() { raw_p[0] } else { 0.0 },
                    if raw_p[1].is_finite() { raw_p[1] } else { 0.0 },
                    if raw_p[2].is_finite() { raw_p[2] } else { 0.0 },
                ];
                let raw_n = mm.normals.get(i).copied().unwrap_or(crate::math::Vec3::Y).to_arr();
                let n = [
                    if raw_n[0].is_finite() { raw_n[0] } else { 0.0 },
                    if raw_n[1].is_finite() { raw_n[1] } else { 1.0 },
                    if raw_n[2].is_finite() { raw_n[2] } else { 0.0 },
                ];
                let ucol = srgb_to_linear_u8(mm.colors.get(i).copied().unwrap_or([0.78, 0.72, 0.66]));
                for k in 0..3 {
                    min_p[k] = min_p[k].min(p[k]);
                    max_p[k] = max_p[k].max(p[k]);
                    pos_bytes.extend_from_slice(&p[k].to_le_bytes());
                    nrm_bytes.extend_from_slice(&n[k].to_le_bytes());
                }
                col_bytes.extend_from_slice(&[ucol[0], ucol[1], ucol[2], 255]);
                if has_uvs {
                    uv_bytes.extend_from_slice(&mm.uvs[i][0].to_le_bytes());
                    uv_bytes.extend_from_slice(&mm.uvs[i][1].to_le_bytes());
                }
                if part_skinned {
                    let (mut js, mut ws) = if part_has_vert_skin {
                        (mm.skin_joints[i], mm.skin_weights[i])
                    } else {
                        ([rigid_joint.unwrap_or(0), 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                    };
                    let max_j = bone_node_indices.len().saturating_sub(1) as u16;
                    let mut wsum = 0.0f32;
                    for k in 0..4 {
                        if js[k] > max_j || !ws[k].is_finite() { js[k] = 0; ws[k] = 0.0; }
                        wsum += ws[k];
                    }
                    if wsum > 1e-6 {
                        for k in 0..4 { ws[k] /= wsum; }
                    } else {
                        js = [0, 0, 0, 0]; ws = [1.0, 0.0, 0.0, 0.0];
                    }
                    for k in 0..4 { jnt_bytes.extend_from_slice(&js[k].to_le_bytes()); }
                    for k in 0..4 { wgt_bytes.extend_from_slice(&ws[k].to_le_bytes()); }
                }
                for (mi, mn) in morph_names.iter().enumerate() {
                    let raw_d = mm.morph_targets[mn][i];
                    for k in 0..3 {
                        let dv = if raw_d[k].is_finite() { raw_d[k] } else { 0.0 };
                        morph_mins[mi][k] = morph_mins[mi][k].min(dv);
                        morph_maxs[mi][k] = morph_maxs[mi][k].max(dv);
                        morph_pos_bytes[mi].extend_from_slice(&dv.to_le_bytes());
                    }
                }
            }
            for &[a, b, c] in &mm.indices {
                idx_bytes.extend_from_slice(&a.to_le_bytes());
                idx_bytes.extend_from_slice(&b.to_le_bytes());
                idx_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }

        let (po, pl) = push_bytes(&mut bin, &pos_bytes);
        let pos_bv = buffer_views.len();
        buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": po, "byteLength": pl, "target": 34962 }));
        let pos_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": pos_bv, "componentType": 5126, "count": vert_count, "type": "VEC3",
            "min": min_p, "max": max_p
        }));

        let (no, nl) = push_bytes(&mut bin, &nrm_bytes);
        let nrm_bv = buffer_views.len();
        buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": no, "byteLength": nl, "target": 34962 }));
        let nrm_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": nrm_bv, "componentType": 5126, "count": vert_count, "type": "VEC3"
        }));

        let (co, cl) = push_bytes(&mut bin, &col_bytes);
        let col_bv = buffer_views.len();
        buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": co, "byteLength": cl, "target": 34962 }));
        let col_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": col_bv, "componentType": 5121, "normalized": true, "count": vert_count, "type": "VEC4"
        }));

        let mut attrs = serde_json::json!({ "POSITION": pos_acc, "NORMAL": nrm_acc, "COLOR_0": col_acc });

        if has_uvs {
            let (uo, ul) = push_bytes(&mut bin, &uv_bytes);
            let uv_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": uo, "byteLength": ul, "target": 34962 }));
            let uv_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": uv_bv, "componentType": 5126, "count": vert_count, "type": "VEC2"
            }));
            attrs["TEXCOORD_0"] = serde_json::json!(uv_acc);
        }

        if part_skinned {
            let (jo, jl) = push_bytes(&mut bin, &jnt_bytes);
            let jnt_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": jo, "byteLength": jl, "target": 34962 }));
            let jnt_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": jnt_bv, "componentType": 5123, "count": vert_count, "type": "VEC4"
            }));
            let (wo, wl) = push_bytes(&mut bin, &wgt_bytes);
            let wgt_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": wo, "byteLength": wl, "target": 34962 }));
            let wgt_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": wgt_bv, "componentType": 5126, "count": vert_count, "type": "VEC4"
            }));
            attrs["JOINTS_0"] = serde_json::json!(jnt_acc);
            attrs["WEIGHTS_0"] = serde_json::json!(wgt_acc);
        }

        let (io, il) = push_bytes(&mut bin, &idx_bytes);
        let idx_bv = buffer_views.len();
        buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": io, "byteLength": il, "target": 34963 }));
        let idx_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": idx_bv, "componentType": 5125, "count": idx_count, "type": "SCALAR"
        }));

        let mut prim = serde_json::json!({
            "attributes": attrs,
            "indices": idx_acc,
            "material": mat_idx
        });

        let mut mesh_obj = serde_json::json!({ "name": name });
        if !morph_names.is_empty() {
            let mut targets_json = Vec::with_capacity(morph_names.len());
            let mut weights_json = Vec::with_capacity(morph_names.len());
            for (mi, mn) in morph_names.iter().enumerate() {
                let (mo, ml) = push_bytes(&mut bin, &morph_pos_bytes[mi]);
                let mbv = buffer_views.len();
                buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": mo, "byteLength": ml, "target": 34962 }));
                let macc = accessors.len();
                accessors.push(serde_json::json!({
                    "bufferView": mbv, "componentType": 5126, "count": vert_count, "type": "VEC3",
                    "min": morph_mins[mi], "max": morph_maxs[mi]
                }));
                targets_json.push(serde_json::json!({ "POSITION": macc }));
                weights_json.push(mm.morph_weights.get(mn).copied().unwrap_or(0.0));
            }
            prim["targets"] = serde_json::json!(targets_json);
            mesh_obj["weights"] = serde_json::json!(weights_json);
            mesh_obj["extras"] = serde_json::json!({ "targetNames": morph_names });
        }
        mesh_obj["primitives"] = serde_json::json!([prim]);

        let mesh_idx = meshes_json.len();
        meshes_json.push(mesh_obj);
        let node_idx = nodes_json.len();
        let mut node_obj = serde_json::json!({ "name": name, "mesh": mesh_idx });
        if part_skinned {
            node_obj["skin"] = serde_json::json!(0);
        }
        nodes_json.push(node_obj);
        scene_nodes.push(node_idx);
    }

    // 3) Emit glTF `skins` (column-major inverseBindMatrices: translate(-bone.head))!
    let mut skins_json = Vec::new();
    if let Some(ref rig) = scene.rig {
        if !rig.bones.is_empty() {
            let mut ibm_bytes = Vec::with_capacity(rig.bones.len() * 64);
            for b in &rig.bones {
                // Column-major 4x4 translation matrix for -b.head
                let m: [f32; 16] = [
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    -b.head[0], -b.head[1], -b.head[2], 1.0,
                ];
                for v in m {
                    ibm_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            let (ibo, ibl) = push_bytes(&mut bin, &ibm_bytes);
            let ibm_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": ibo, "byteLength": ibl }));
            let ibm_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": ibm_bv, "componentType": 5126, "count": rig.bones.len(), "type": "MAT4"
            }));
            let mut sk = serde_json::json!({
                "name": "armature",
                "joints": bone_node_indices,
                "inverseBindMatrices": ibm_acc,
            });
            if let Some(rn) = skin_root_node {
                sk["skeleton"] = serde_json::json!(rn);
            }
            skins_json.push(sk);
        }
    }

    // 4) Emit glTF `animations` (LINEAR samplers for rotation quaternion, translation, scale)!
    let mut anims_json = Vec::new();
    if let Some(ref rig) = scene.rig {
        if !rig.bones.is_empty() && !scene.animations.is_empty() {
            let bone_name_to_idx: std::collections::HashMap<&str, usize> =
                rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
            for clip in scene.animations.values() {
                let mut by_bone: std::collections::BTreeMap<&str, Vec<&crate::scene::Keyframe>> = std::collections::BTreeMap::new();
                for kf in &clip.keyframes {
                    if bone_name_to_idx.contains_key(kf.bone.as_str()) {
                        by_bone.entry(kf.bone.as_str()).or_default().push(kf);
                    }
                }
                let mut channels = Vec::new();
                let mut samplers = Vec::new();
                for (bname, mut kfs) in by_bone {
                    kfs.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(std::cmp::Ordering::Equal));
                    if kfs.is_empty() { continue; }
                    let bi = bone_name_to_idx[bname];
                    let node_id = bone_node_indices[bi];
                    let rest_local = if let Some(ref pn) = rig.bones[bi].parent {
                        if let Some(&pi) = bone_name_to_idx.get(pn.as_str()) {
                            let ph = rig.bones[pi].head;
                            [rig.bones[bi].head[0] - ph[0], rig.bones[bi].head[1] - ph[1], rig.bones[bi].head[2] - ph[2]]
                        } else { rig.bones[bi].head }
                    } else { rig.bones[bi].head };

                    // Synthesize matching t=0 and t=clip.duration boundary keyframes for looping clips
                    // so glTF players loop seamlessly without a seam pop when kfs[0].time > 0!
                    let mut owned_kfs: Vec<crate::scene::Keyframe> = kfs.into_iter().cloned().collect();
                    if clip.looping && owned_kfs.last().unwrap().time < clip.duration - 1e-4 {
                        if owned_kfs[0].time > 1e-4 {
                            let pose0 = crate::rig::sample_clip_pose(clip, 0.0);
                            if let Some(bp0) = pose0.get(bname) {
                                let bkf = crate::scene::Keyframe {
                                    time: 0.0,
                                    bone: bname.to_string(),
                                    rot_deg: bp0.rot_deg,
                                    pos: if bp0.pos.iter().any(|&v| v.abs() > 1e-6) { Some(bp0.pos) } else { None },
                                    scale: if bp0.scale.iter().any(|&v| (v - 1.0).abs() > 1e-6) { Some(bp0.scale) } else { None },
                                };
                                owned_kfs.insert(0, bkf.clone());
                                let mut closing = bkf;
                                closing.time = clip.duration;
                                owned_kfs.push(closing);
                            }
                        } else {
                            let mut closing = owned_kfs[0].clone();
                            closing.time = clip.duration;
                            owned_kfs.push(closing);
                        }
                    }
                    let mut t_bytes = Vec::with_capacity(owned_kfs.len() * 4);
                    let mut r_bytes = Vec::with_capacity(owned_kfs.len() * 16);
                    let mut p_bytes = Vec::with_capacity(owned_kfs.len() * 12);
                    let mut s_bytes = Vec::with_capacity(owned_kfs.len() * 12);
                    let mut has_pos = false;
                    let mut has_scl = false;
                    let mut t_min = f32::INFINITY;
                    let mut t_max = f32::NEG_INFINITY;
                    let mut prev_q: Option<[f32; 4]> = None;
                    for kf in &owned_kfs {
                        t_min = t_min.min(kf.time);
                        t_max = t_max.max(kf.time);
                        t_bytes.extend_from_slice(&kf.time.to_le_bytes());
                        let mut q = crate::rig::Quat::from_euler_xyz_deg(kf.rot_deg).0;
                        // Enforce shortest-arc quaternion hemisphere sign continuity for NLERP glTF players!
                        if let Some(pq) = prev_q {
                            if pq[0]*q[0] + pq[1]*q[1] + pq[2]*q[2] + pq[3]*q[3] < 0.0 {
                                q = [-q[0], -q[1], -q[2], -q[3]];
                            }
                        }
                        prev_q = Some(q);
                        for v in q { r_bytes.extend_from_slice(&v.to_le_bytes()); }
                        let dp = kf.pos.unwrap_or([0.0; 3]);
                        if dp[0].abs() + dp[1].abs() + dp[2].abs() > 1e-6 { has_pos = true; }
                        for k in 0..3 { p_bytes.extend_from_slice(&(rest_local[k] + dp[k]).to_le_bytes()); }
                        let sc = kf.scale.unwrap_or([1.0; 3]);
                        if (sc[0] - 1.0).abs() + (sc[1] - 1.0).abs() + (sc[2] - 1.0).abs() > 1e-6 { has_scl = true; }
                        for v in sc { s_bytes.extend_from_slice(&v.to_le_bytes()); }
                    }
                    let kf_len = owned_kfs.len();
                    let (to, tl) = push_bytes(&mut bin, &t_bytes);
                    let tbv = buffer_views.len();
                    buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": to, "byteLength": tl }));
                    let tacc = accessors.len();
                    accessors.push(serde_json::json!({
                        "bufferView": tbv, "componentType": 5126, "count": kf_len, "type": "SCALAR",
                        "min": [t_min], "max": [t_max]
                    }));

                    let (ro, rl) = push_bytes(&mut bin, &r_bytes);
                    let rbv = buffer_views.len();
                    buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": ro, "byteLength": rl }));
                    let racc = accessors.len();
                    accessors.push(serde_json::json!({
                        "bufferView": rbv, "componentType": 5126, "count": kf_len, "type": "VEC4"
                    }));
                    let rsmp = samplers.len();
                    samplers.push(serde_json::json!({ "input": tacc, "interpolation": "LINEAR", "output": racc }));
                    channels.push(serde_json::json!({ "sampler": rsmp, "target": { "node": node_id, "path": "rotation" } }));

                    if has_pos {
                        let (po, pl) = push_bytes(&mut bin, &p_bytes);
                        let pbv = buffer_views.len();
                        buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": po, "byteLength": pl }));
                        let pacc = accessors.len();
                        accessors.push(serde_json::json!({
                            "bufferView": pbv, "componentType": 5126, "count": kf_len, "type": "VEC3"
                        }));
                        let psmp = samplers.len();
                        samplers.push(serde_json::json!({ "input": tacc, "interpolation": "LINEAR", "output": pacc }));
                        channels.push(serde_json::json!({ "sampler": psmp, "target": { "node": node_id, "path": "translation" } }));
                    }
                    if has_scl {
                        let (so, sl) = push_bytes(&mut bin, &s_bytes);
                        let sbv = buffer_views.len();
                        buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": so, "byteLength": sl }));
                        let sacc = accessors.len();
                        accessors.push(serde_json::json!({
                            "bufferView": sbv, "componentType": 5126, "count": kf_len, "type": "VEC3"
                        }));
                        let ssmp = samplers.len();
                        samplers.push(serde_json::json!({ "input": tacc, "interpolation": "LINEAR", "output": sacc }));
                        channels.push(serde_json::json!({ "sampler": ssmp, "target": { "node": node_id, "path": "scale" } }));
                    }
                }
                if !channels.is_empty() {
                    anims_json.push(serde_json::json!({
                        "name": clip.name,
                        "channels": channels,
                        "samplers": samplers,
                    }));
                }
            }
        }
    }

    if materials_json.is_empty() && !meshes_json.is_empty() {
        materials_json.push(serde_json::json!({
            "name": "default_pbr",
            "doubleSided": true,
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.02, "roughnessFactor": 0.72 }
        }));
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut scene_obj = serde_json::json!({ "name": scene.name });
    if !scene_nodes.is_empty() {
        scene_obj["nodes"] = serde_json::json!(scene_nodes);
    }
    let mut gltf = serde_json::json!({
        "asset": { "version": "2.0", "generator": concat!("karv v", env!("CARGO_PKG_VERSION")) },
        "scene": 0,
        "scenes": [scene_obj]
    });
    if !nodes_json.is_empty() {
        gltf["nodes"] = serde_json::json!(nodes_json);
    }
    if !meshes_json.is_empty() {
        gltf["meshes"] = serde_json::json!(meshes_json);
    }
    if !materials_json.is_empty() {
        gltf["materials"] = serde_json::json!(materials_json);
    }
    if !accessors.is_empty() {
        gltf["accessors"] = serde_json::json!(accessors);
    }
    if !buffer_views.is_empty() {
        gltf["bufferViews"] = serde_json::json!(buffer_views);
    }
    if !bin.is_empty() {
        gltf["buffers"] = serde_json::json!([{ "byteLength": bin.len() }]);
    }
    if !images_json.is_empty() {
        gltf["samplers"] = serde_json::json!([{
            "magFilter": 9729,
            "minFilter": 9987,
            "wrapS": 10497,
            "wrapT": 10497
        }]);
        gltf["images"] = serde_json::json!(images_json);
        gltf["textures"] = serde_json::json!(textures_json);
    }
    if !skins_json.is_empty() {
        gltf["skins"] = serde_json::json!(skins_json);
    }
    if !anims_json.is_empty() {
        gltf["animations"] = serde_json::json!(anims_json);
    }
    if !extensions_used.is_empty() {
        let exts: Vec<String> = extensions_used.into_iter().collect();
        gltf["extensionsUsed"] = serde_json::json!(exts);
    }

    let mut json_bytes = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let bin_chunk_len = if bin.is_empty() { 0 } else { 8 + bin.len() };
    let total_len = 12 + 8 + json_bytes.len() + bin_chunk_len;
    let mut f = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    f.write_all(&0x46546C67u32.to_le_bytes()).map_err(|e| e.to_string())?; // "glTF"
    f.write_all(&2u32.to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&(total_len as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    // JSON chunk
    f.write_all(&(json_bytes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&0x4E4F534Au32.to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&json_bytes).map_err(|e| e.to_string())?;
    // BIN chunk (omitted for empty scenes to stay 100% glTF 2.0 spec-compliant!)
    if !bin.is_empty() {
        f.write_all(&(bin.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&0x004E4942u32.to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&bin).map_err(|e| e.to_string())?;
    }
    Ok(total_len as u64)
}
