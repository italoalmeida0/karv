//! Pure-Rust Multi-Channel PBR Texture & 2D Image Studio for Karv.
//!
//! Powered by `tiny-skia` (anti-aliased 2D Canvas paths, curves, gradients, masks, blend modes)
//! with synchronized Albedo (RGBA8) + Height (F32) + Roughness (F32) + Metallic (F32) +
//! Emissive (RGB F32) + AO (F32), automatic 3x3 periodic tiling, ZBrush-style concentric bevels,
//! tapered V-groove cracks, painterly brushstrokes, wind-swept scatter, periodic noise,
//! fast per-pixel formula shader (`tex_expr`), Scharr Normal Map baking (OpenGL/DirectX),
//! multi-radius Height-to-AO, glTF ORM packing, live 3D lit inspection sheet, and PNG export.

use crate::io::encode_png_bytes;
use crate::mesh::Mesh;
use crate::scene::{EmbeddedTexture, SceneData};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use tiny_skia::{
    BlendMode, Color, FillRule, FilterQuality, GradientStop, LineCap, LineJoin, LinearGradient,
    Mask, Paint, Path as SkPath, PathBuilder, Pixmap, PixmapPaint, Point, PremultipliedColorU8,
    RadialGradient, Shader, SpreadMode, Stroke, StrokeDash, Transform,
};

pub const MIN_TEX_SIZE: u32 = 16;
pub const MAX_TEX_SIZE: u32 = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalFormat {
    OpenGL,
    DirectX,
}

impl NormalFormat {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "directx" | "dx" | "dx11" | "dx12" | "unreal" | "roblox" | "-y" => Self::DirectX,
            _ => Self::OpenGL,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OpenGL => "opengl",
            Self::DirectX => "directx",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarBlend {
    Replace,
    Add,
    Sub,
    Mul,
    Max,
    Min,
}

impl ScalarBlend {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "add" | "plus" => Self::Add,
            "sub" | "subtract" | "minus" => Self::Sub,
            "mul" | "multiply" => Self::Mul,
            "max" | "lighten" => Self::Max,
            "min" | "darken" => Self::Min,
            _ => Self::Replace,
        }
    }
    #[inline]
    pub fn apply(self, dst: f32, src: f32, cov: f32) -> f32 {
        let c = cov.clamp(0.0, 1.0);
        match self {
            Self::Replace => dst + (src - dst) * c,
            Self::Add => (dst + src * c).clamp(0.0, 1.0),
            Self::Sub => (dst - src * c).clamp(0.0, 1.0),
            Self::Mul => (dst * (1.0 - c + src * c)).clamp(0.0, 1.0),
            Self::Max => dst.max(dst + (src - dst) * c),
            Self::Min => dst.min(dst + (src - dst) * c),
        }
    }
}

pub fn parse_blend_mode(s: &str) -> BlendMode {
    match s.trim().to_ascii_lowercase().as_str() {
        "multiply" | "mul" => BlendMode::Multiply,
        "screen" => BlendMode::Screen,
        "overlay" => BlendMode::Overlay,
        "darken" | "min" => BlendMode::Darken,
        "lighten" | "max" => BlendMode::Lighten,
        "color_dodge" | "dodge" => BlendMode::ColorDodge,
        "color_burn" | "burn" => BlendMode::ColorBurn,
        "hard_light" => BlendMode::HardLight,
        "soft_light" => BlendMode::SoftLight,
        "add" | "plus" | "lighter" => BlendMode::Plus,
        "erase" | "dst_out" | "destination_out" => BlendMode::DestinationOut,
        "source_atop" | "atop" => BlendMode::SourceAtop,
        "src" | "copy" | "replace" => BlendMode::Source,
        _ => BlendMode::SourceOver,
    }
}

// ============================================================================
// 1. COLOR PARSING (Hex, CSS hsl/hsla/rgb/rgba, JSON [r,g,b(,a)])
// ============================================================================

#[inline]
pub fn hsl_to_rgb(h_deg: f32, s_pct: f32, l_pct: f32) -> [f32; 3] {
    let h = (h_deg.rem_euclid(360.0)) / 360.0;
    let s = (s_pct / 100.0).clamp(0.0, 1.0);
    let l = (l_pct / 100.0).clamp(0.0, 1.0);
    if s < 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    let hue2rgb = |mut t: f32| -> f32 {
        if t < 0.0 { t += 1.0; }
        if t > 1.0 { t -= 1.0; }
        if t < 1.0 / 6.0 { return p + (q - p) * 6.0 * t; }
        if t < 0.5 { return q; }
        if t < 2.0 / 3.0 { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
        p
    };
    [hue2rgb(h + 1.0 / 3.0), hue2rgb(h), hue2rgb(h - 1.0 / 3.0)]
}

#[inline]
pub fn rgb_to_hsl(r: f32, g: f32, b: f32) -> [f32; 3] {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let l = (mx + mn) * 0.5;
    let d = mx - mn;
    if d < 1e-6 {
        return [0.0, 0.0, l * 100.0];
    }
    let s = if l > 0.5 { d / (2.0 - mx - mn) } else { d / (mx + mn) };
    let mut h = if mx == r {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h *= 60.0;
    [h, s * 100.0, l * 100.0]
}

pub fn parse_color_str(raw: &str) -> Option<[f32; 4]> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("transparent") || s.eq_ignore_ascii_case("none") {
        return Some([0.0, 0.0, 0.0, 0.0]);
    }
    if let Some(hex) = s.strip_prefix('#') {
        let bytes = hex.as_bytes();
        let hex_u8 = |hi: u8, lo: u8| -> Option<u8> {
            let d = |c: u8| -> Option<u8> {
                match c {
                    b'0'..=b'9' => Some(c - b'0'),
                    b'a'..=b'f' => Some(c - b'a' + 10),
                    b'A'..=b'F' => Some(c - b'A' + 10),
                    _ => None,
                }
            };
            Some((d(hi)? << 4) | d(lo)?)
        };
        return match bytes.len() {
            3 => {
                let r = hex_u8(bytes[0], bytes[0])? as f32 / 255.0;
                let g = hex_u8(bytes[1], bytes[1])? as f32 / 255.0;
                let b = hex_u8(bytes[2], bytes[2])? as f32 / 255.0;
                Some([r, g, b, 1.0])
            }
            4 => {
                let r = hex_u8(bytes[0], bytes[0])? as f32 / 255.0;
                let g = hex_u8(bytes[1], bytes[1])? as f32 / 255.0;
                let b = hex_u8(bytes[2], bytes[2])? as f32 / 255.0;
                let a = hex_u8(bytes[3], bytes[3])? as f32 / 255.0;
                Some([r, g, b, a])
            }
            6 => {
                let r = hex_u8(bytes[0], bytes[1])? as f32 / 255.0;
                let g = hex_u8(bytes[2], bytes[3])? as f32 / 255.0;
                let b = hex_u8(bytes[4], bytes[5])? as f32 / 255.0;
                Some([r, g, b, 1.0])
            }
            8 => {
                let r = hex_u8(bytes[0], bytes[1])? as f32 / 255.0;
                let g = hex_u8(bytes[2], bytes[3])? as f32 / 255.0;
                let b = hex_u8(bytes[4], bytes[5])? as f32 / 255.0;
                let a = hex_u8(bytes[6], bytes[7])? as f32 / 255.0;
                Some([r, g, b, a])
            }
            _ => None,
        };
    }
    let lower = s.to_ascii_lowercase();
    if let Some(inner) = lower
        .strip_prefix("hsla(")
        .or_else(|| lower.strip_prefix("hsl("))
        .and_then(|x| x.strip_suffix(')'))
    {
        let nums: Vec<f32> = inner
            .replace('/', " ")
            .replace(',', " ")
            .split_whitespace()
            .filter_map(|tok| tok.trim_end_matches('%').trim_end_matches("deg").parse::<f32>().ok())
            .collect();
        if nums.len() >= 3 {
            let rgb = hsl_to_rgb(nums[0], nums[1], nums[2]);
            let a = nums.get(3).copied().unwrap_or(1.0).clamp(0.0, 1.0);
            return Some([rgb[0], rgb[1], rgb[2], a]);
        }
    }
    if let Some(inner) = lower
        .strip_prefix("rgba(")
        .or_else(|| lower.strip_prefix("rgb("))
        .and_then(|x| x.strip_suffix(')'))
    {
        let nums: Vec<f32> = inner
            .replace('/', " ")
            .replace(',', " ")
            .split_whitespace()
            .filter_map(|tok| tok.parse::<f32>().ok())
            .collect();
        if nums.len() >= 3 {
            let is_255 = nums[0] > 1.0 || nums[1] > 1.0 || nums[2] > 1.0;
            let div = if is_255 { 255.0 } else { 1.0 };
            let a = nums.get(3).copied().unwrap_or(1.0).clamp(0.0, 1.0);
            return Some([
                (nums[0] / div).clamp(0.0, 1.0),
                (nums[1] / div).clamp(0.0, 1.0),
                (nums[2] / div).clamp(0.0, 1.0),
                a,
            ]);
        }
    }
    // Support standard CSS & Karv English color names in 2D textures too!
    match lower.as_str() {
        "white" => return Some([1.0, 1.0, 1.0, 1.0]),
        "black" => return Some([0.0, 0.0, 0.0, 1.0]),
        _ => {}
    }
    if !lower.starts_with("rgb") && !lower.starts_with("hsl") {
        if let Ok([r, g, b]) = crate::math::parse_color_strict(&lower) {
            return Some([r, g, b, 1.0]);
        }
    }
    None
}

pub fn parse_color_val(val: Option<&Value>) -> Option<[f32; 4]> {
    let v = val?;
    if v.is_null() {
        return None;
    }
    if let Some(s) = v.as_str() {
        return parse_color_str(s);
    }
    if let Some(arr) = v.as_array() {
        if arr.len() >= 3 {
            let r = arr[0].as_f64()? as f32;
            let g = arr[1].as_f64()? as f32;
            let b = arr[2].as_f64()? as f32;
            let is_255 = r > 1.0 || g > 1.0 || b > 1.0;
            let div = if is_255 { 255.0 } else { 1.0 };
            let a = arr
                .get(3)
                .and_then(|x| x.as_f64())
                .map(|x| {
                    let xf = x as f32;
                    if xf > 1.0 { (xf / 255.0).clamp(0.0, 1.0) } else { xf.clamp(0.0, 1.0) }
                })
                .unwrap_or(1.0);
            return Some([
                (r / div).clamp(0.0, 1.0),
                (g / div).clamp(0.0, 1.0),
                (b / div).clamp(0.0, 1.0),
                a,
            ]);
        }
    }
    None
}

#[inline]
fn to_sk_color(c: [f32; 4], alpha_mul: f32) -> Color {
    Color::from_rgba(
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
        (c[3] * alpha_mul).clamp(0.0, 1.0),
    )
    .unwrap_or(Color::TRANSPARENT)
}

#[inline]
fn to_premul_u8(r: f32, g: f32, b: f32, a: f32) -> PremultipliedColorU8 {
    let a = a.clamp(0.0, 1.0);
    let au = (a * 255.0 + 0.5) as u8;
    let ru = (r.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u8;
    let gu = (g.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u8;
    let bu = (b.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u8;
    PremultipliedColorU8::from_rgba(ru.min(au), gu.min(au), bu.min(au), au)
        .unwrap_or(PremultipliedColorU8::TRANSPARENT)
}

// ============================================================================
// 2. DETERMINISTIC PERIODIC TILEABLE NOISE & PATTERNS
// ============================================================================

#[inline]
fn hash2i(ix: i32, iy: i32, seed: u32) -> u32 {
    let mut h = (ix as u32).wrapping_mul(374761393)
        ^ (iy as u32).wrapping_mul(668265263)
        ^ seed.wrapping_mul(2246822519);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^ (h >> 16)
}

#[inline]
fn hash2f(ix: i32, iy: i32, seed: u32) -> f32 {
    (hash2i(ix, iy, seed) & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
pub fn p_noise(x: f32, y: f32, per: i32, seed: u32) -> f32 {
    let p = per.max(1);
    let fx = x.floor();
    let fy = y.floor();
    let xi = (fx as i32).rem_euclid(p);
    let yi = (fy as i32).rem_euclid(p);
    let xi1 = (xi + 1) % p;
    let yi1 = (yi + 1) % p;
    let xf = x - fx;
    let yf = y - fy;
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    let a00 = hash2f(xi, yi, seed);
    let a10 = hash2f(xi1, yi, seed);
    let a01 = hash2f(xi, yi1, seed);
    let a11 = hash2f(xi1, yi1, seed);
    let x0 = a00 + (a10 - a00) * u;
    let x1 = a01 + (a11 - a01) * u;
    x0 + (x1 - x0) * v
}

pub fn fbm_tile(u: f32, v: f32, base_freq: f32, octaves: u32, seed: u32) -> f32 {
    let oct = octaves.clamp(1, 8);
    let mut freq = base_freq.round().max(1.0) as i32;
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for i in 0..oct {
        let ff = freq as f32;
        sum += p_noise(u * ff, v * ff, freq, seed.wrapping_add(i.wrapping_mul(1013))) * amp;
        norm += amp;
        amp *= 0.5;
        freq = freq.saturating_mul(2).min(4096);
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

pub fn ridged_tile(u: f32, v: f32, base_freq: f32, octaves: u32, seed: u32) -> f32 {
    let oct = octaves.clamp(1, 8);
    let mut freq = base_freq.round().max(1.0) as i32;
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for i in 0..oct {
        let ff = freq as f32;
        let n = p_noise(u * ff, v * ff, freq, seed.wrapping_add(i.wrapping_mul(1601)));
        let r = 1.0 - (n * 2.0 - 1.0).abs();
        sum += r * r * amp;
        norm += amp;
        amp *= 0.5;
        freq = freq.saturating_mul(2).min(4096);
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Periodic 2D Voronoi returning `(f1_dist, f2_minus_f1_edge, cell_hash)`.
pub fn voronoi_tile(u: f32, v: f32, freq_f: f32, jitter: f32, seed: u32) -> (f32, f32, f32) {
    let per = freq_f.round().max(1.0) as i32;
    let px = u * per as f32;
    let py = v * per as f32;
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let jit = jitter.clamp(0.0, 1.0);
    let mut f1 = 1e9f32;
    let mut f2 = 1e9f32;
    let mut best_cell = 0.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let wx = cx.rem_euclid(per);
            let wy = cy.rem_euclid(per);
            let rx = 0.5 + (hash2f(wx, wy, seed) - 0.5) * jit;
            let ry = 0.5 + (hash2f(wx, wy, seed.wrapping_add(7919)) - 0.5) * jit;
            let ddx = (cx as f32 + rx) - px;
            let ddy = (cy as f32 + ry) - py;
            let d = (ddx * ddx + ddy * ddy).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
                best_cell = hash2f(wx, wy, seed.wrapping_add(15485863));
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1.clamp(0.0, 1.414), (f2 - f1).clamp(0.0, 1.414), best_cell)
}

pub fn wood_tile(u: f32, v: f32, freq: f32, rings: f32, warp: f32, seed: u32) -> f32 {
    let w = (fbm_tile(u, v, freq.max(1.0), 4, seed) - 0.5) * warp;
    let fine = (fbm_tile(u, v, (freq * 4.0).max(2.0), 3, seed.wrapping_add(313)) - 0.5) * 0.25;
    let ph = ((u + w) * rings.max(1.0) * std::f32::consts::TAU).sin() * 0.5 + 0.5;
    (ph * 0.8 + fine + 0.1).clamp(0.0, 1.0)
}

pub fn weave_tile(u: f32, v: f32, freq: f32) -> f32 {
    let n = freq.round().max(2.0);
    let gx = (u * n).floor() as i32;
    let gy = (v * n).floor() as i32;
    let fx = (u * n).fract();
    let fy = (v * n).fract();
    let over_x = (gx + gy) & 1 == 0;
    let sx = (fx * std::f32::consts::PI).sin();
    let sy = (fy * std::f32::consts::PI).sin();
    if over_x {
        (0.35 + 0.65 * sx * (0.45 + 0.55 * sy)).clamp(0.0, 1.0)
    } else {
        (0.35 + 0.65 * sy * (0.45 + 0.55 * sx)).clamp(0.0, 1.0)
    }
}

pub fn bricks_tile(u: f32, v: f32, cols: f32, rows: f32, mortar: f32, stagger: f32) -> f32 {
    let mut r = rows.round().max(1.0);
    if stagger.abs() > 1e-3 && (r as i32) & 1 != 0 && r >= 3.0 {
        r = ((r * 0.5).round().max(1.0)) * 2.0;
    }
    let c = cols.round().max(1.0);
    let ry = (v * r).floor() as i32;
    let fy = (v * r).fract();
    let shift = if ry & 1 != 0 { stagger } else { 0.0 };
    let fx = (u * c + shift).fract();
    let m = mortar.clamp(0.005, 0.35);
    let mx = (fx.min(1.0 - fx) / m).clamp(0.0, 1.0);
    let my = (fy.min(1.0 - fy) / m).clamp(0.0, 1.0);
    let s = mx.min(my);
    s * s * (3.0 - 2.0 * s)
}

// ============================================================================
// 3. FAST SEPARABLE GAUSSIAN BLUR (PERIODIC WHEN tile=true!)
// ============================================================================

fn build_gauss_kernel(radius: f32) -> Vec<f32> {
    let r = radius.clamp(0.0, 24.0);
    let half = (r * 2.2).ceil() as usize;
    if half == 0 {
        return vec![1.0];
    }
    let sigma = (r * 0.65).max(0.4);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut k = vec![0.0f32; half * 2 + 1];
    let mut sum = 0.0f32;
    for i in 0..=half {
        let d = i as f32;
        let w = (-d * d * inv2s2).exp();
        k[half + i] = w;
        k[half - i] = w;
        sum += if i == 0 { w } else { 2.0 * w };
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

#[inline]
fn sample_idx(i: isize, n: usize, tile: bool) -> usize {
    if tile {
        i.rem_euclid(n as isize) as usize
    } else {
        i.clamp(0, (n - 1) as isize) as usize
    }
}

pub fn blur_f32(buf: &mut [f32], w: u32, h: u32, radius: f32, tile: bool) {
    if radius <= 0.15 || w == 0 || h == 0 {
        return;
    }
    let kernel = build_gauss_kernel(radius);
    let half = (kernel.len() / 2) as isize;
    let wu = w as usize;
    let hu = h as usize;
    let mut tmp = vec![0.0f32; wu * hu];
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = sample_idx(x as isize + ki as isize - half, wu, tile);
                acc += buf[row + sx] * kw;
            }
            tmp[row + x] = acc;
        }
    }
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = sample_idx(y as isize + ki as isize - half, hu, tile);
                acc += tmp[sy * wu + x] * kw;
            }
            buf[row + x] = acc;
        }
    }
}

pub fn blur_pixmap(pm: &mut Pixmap, radius: f32, tile: bool) {
    if radius <= 0.15 {
        return;
    }
    let w = pm.width() as usize;
    let h = pm.height() as usize;
    let kernel = build_gauss_kernel(radius);
    let half = (kernel.len() / 2) as isize;
    let src = pm.data();
    let mut tmp = vec![0.0f32; w * h * 4];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = sample_idx(x as isize + ki as isize - half, w, tile);
                let o = (row + sx) * 4;
                acc[0] += src[o] as f32 * kw;
                acc[1] += src[o + 1] as f32 * kw;
                acc[2] += src[o + 2] as f32 * kw;
                acc[3] += src[o + 3] as f32 * kw;
            }
            let d = (row + x) * 4;
            tmp[d..d + 4].copy_from_slice(&acc);
        }
    }
    let dst = pm.data_mut();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = sample_idx(y as isize + ki as isize - half, h, tile);
                let o = (sy * w + x) * 4;
                acc[0] += tmp[o] * kw;
                acc[1] += tmp[o + 1] * kw;
                acc[2] += tmp[o + 2] * kw;
                acc[3] += tmp[o + 3] * kw;
            }
            let d = (row + x) * 4;
            let a = acc[3].round().clamp(0.0, 255.0) as u8;
            dst[d] = (acc[0].round().clamp(0.0, 255.0) as u8).min(a);
            dst[d + 1] = (acc[1].round().clamp(0.0, 255.0) as u8).min(a);
            dst[d + 2] = (acc[2].round().clamp(0.0, 255.0) as u8).min(a);
            dst[d + 3] = a;
        }
    }
}

// ============================================================================
// 4. SVG PATH PARSER + BUILT-IN PURE-RUST VECTOR FONT
// ============================================================================

pub fn parse_svg_path(d: &str) -> Result<SkPath, String> {
    let mut pb = PathBuilder::new();
    let bytes = d.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut cmd = b' ';
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut last_ctrl: Option<(f32, f32)> = None;
    let mut last_cmd = b' ';

    let skip_ws = |i: &mut usize| {
        while *i < n && (bytes[*i].is_ascii_whitespace() || bytes[*i] == b',') {
            *i += 1;
        }
    };
    let read_num = |i: &mut usize| -> Option<f32> {
        skip_ws(i);
        if *i >= n {
            return None;
        }
        let start = *i;
        if bytes[*i] == b'+' || bytes[*i] == b'-' {
            *i += 1;
        }
        let mut saw_dot = false;
        let mut saw_digit = false;
        while *i < n {
            let b = bytes[*i];
            if b.is_ascii_digit() {
                saw_digit = true;
                *i += 1;
            } else if b == b'.' && !saw_dot {
                saw_dot = true;
                *i += 1;
            } else if (b == b'e' || b == b'E') && saw_digit {
                *i += 1;
                if *i < n && (bytes[*i] == b'+' || bytes[*i] == b'-') {
                    *i += 1;
                }
            } else {
                break;
            }
        }
        if !saw_digit {
            *i = start;
            return None;
        }
        std::str::from_utf8(&bytes[start..*i]).ok()?.parse::<f32>().ok()
    };

    loop {
        skip_ws(&mut i);
        if i >= n {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
        } else if cmd == b' ' {
            return Err(format!("unexpected token in SVG path at byte {i}"));
        }
        match cmd {
            b'M' | b'm' => {
                let x = read_num(&mut i).ok_or("SVG M missing x")?;
                let y = read_num(&mut i).ok_or("SVG M missing y")?;
                if cmd == b'm' { cx += x; cy += y; } else { cx = x; cy = y; }
                sx = cx; sy = cy;
                pb.move_to(cx, cy);
                last_ctrl = None;
                last_cmd = cmd;
                // Subsequent coordinate pairs after M/m are implicit L/l
                cmd = if cmd == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let x = read_num(&mut i).ok_or("SVG L missing x")?;
                let y = read_num(&mut i).ok_or("SVG L missing y")?;
                if cmd == b'l' { cx += x; cy += y; } else { cx = x; cy = y; }
                pb.line_to(cx, cy);
                last_ctrl = None;
                last_cmd = cmd;
            }
            b'H' | b'h' => {
                let x = read_num(&mut i).ok_or("SVG H missing x")?;
                if cmd == b'h' { cx += x; } else { cx = x; }
                pb.line_to(cx, cy);
                last_ctrl = None;
                last_cmd = cmd;
            }
            b'V' | b'v' => {
                let y = read_num(&mut i).ok_or("SVG V missing y")?;
                if cmd == b'v' { cy += y; } else { cy = y; }
                pb.line_to(cx, cy);
                last_ctrl = None;
                last_cmd = cmd;
            }
            b'Q' | b'q' => {
                let x1 = read_num(&mut i).ok_or("SVG Q missing x1")?;
                let y1 = read_num(&mut i).ok_or("SVG Q missing y1")?;
                let x = read_num(&mut i).ok_or("SVG Q missing x")?;
                let y = read_num(&mut i).ok_or("SVG Q missing y")?;
                let (ax1, ay1, ax, ay) = if cmd == b'q' {
                    (cx + x1, cy + y1, cx + x, cy + y)
                } else {
                    (x1, y1, x, y)
                };
                pb.quad_to(ax1, ay1, ax, ay);
                last_ctrl = Some((ax1, ay1));
                cx = ax; cy = ay;
                last_cmd = cmd;
            }
            b'T' | b't' => {
                let x = read_num(&mut i).ok_or("SVG T missing x")?;
                let y = read_num(&mut i).ok_or("SVG T missing y")?;
                let (ax1, ay1) = if matches!(last_cmd, b'Q' | b'q' | b'T' | b't') {
                    if let Some((lx, ly)) = last_ctrl { (2.0 * cx - lx, 2.0 * cy - ly) } else { (cx, cy) }
                } else {
                    (cx, cy)
                };
                let (ax, ay) = if cmd == b't' { (cx + x, cy + y) } else { (x, y) };
                pb.quad_to(ax1, ay1, ax, ay);
                last_ctrl = Some((ax1, ay1));
                cx = ax; cy = ay;
                last_cmd = cmd;
            }
            b'C' | b'c' => {
                let x1 = read_num(&mut i).ok_or("SVG C missing x1")?;
                let y1 = read_num(&mut i).ok_or("SVG C missing y1")?;
                let x2 = read_num(&mut i).ok_or("SVG C missing x2")?;
                let y2 = read_num(&mut i).ok_or("SVG C missing y2")?;
                let x = read_num(&mut i).ok_or("SVG C missing x")?;
                let y = read_num(&mut i).ok_or("SVG C missing y")?;
                let (ax1, ay1, ax2, ay2, ax, ay) = if cmd == b'c' {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x1, y1, x2, y2, x, y)
                };
                pb.cubic_to(ax1, ay1, ax2, ay2, ax, ay);
                last_ctrl = Some((ax2, ay2));
                cx = ax; cy = ay;
                last_cmd = cmd;
            }
            b'S' | b's' => {
                let x2 = read_num(&mut i).ok_or("SVG S missing x2")?;
                let y2 = read_num(&mut i).ok_or("SVG S missing y2")?;
                let x = read_num(&mut i).ok_or("SVG S missing x")?;
                let y = read_num(&mut i).ok_or("SVG S missing y")?;
                let (ax1, ay1) = if matches!(last_cmd, b'C' | b'c' | b'S' | b's') {
                    if let Some((lx, ly)) = last_ctrl { (2.0 * cx - lx, 2.0 * cy - ly) } else { (cx, cy) }
                } else {
                    (cx, cy)
                };
                let (ax2, ay2, ax, ay) = if cmd == b's' {
                    (cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x2, y2, x, y)
                };
                pb.cubic_to(ax1, ay1, ax2, ay2, ax, ay);
                last_ctrl = Some((ax2, ay2));
                cx = ax; cy = ay;
                last_cmd = cmd;
            }
            b'Z' | b'z' => {
                pb.close();
                cx = sx; cy = sy;
                last_ctrl = None;
                last_cmd = cmd;
                cmd = b' ';
            }
            other => {
                return Err(format!("unsupported SVG path command '{}'", other as char));
            }
        }
    }
    pb.finish().ok_or_else(|| "empty SVG path".to_string())
}

/// Pure-Rust geometric stroke vector font (normalized cell width 0..10, height 0..14, y=0 top).
fn glyph_strokes(ch: char) -> &'static [&'static [(f32, f32)]] {
    match ch.to_ascii_uppercase() {
        'A' => &[&[(0.5, 14.0), (5.0, 0.5), (9.5, 14.0)], &[(2.0, 9.5), (8.0, 9.5)]],
        'B' => &[&[(1.0, 14.0), (1.0, 0.5), (6.5, 0.5), (8.5, 2.0), (8.5, 5.2), (6.5, 6.8), (1.0, 6.8)], &[(6.5, 6.8), (9.0, 8.4), (9.0, 12.2), (6.8, 14.0), (1.0, 14.0)]],
        'C' => &[&[(9.0, 3.0), (7.2, 0.8), (3.4, 0.8), (1.2, 3.2), (1.2, 11.2), (3.4, 13.8), (7.2, 13.8), (9.0, 11.5)]],
        'D' => &[&[(1.0, 14.0), (1.0, 0.5), (5.8, 0.5), (8.8, 3.0), (8.8, 11.4), (5.8, 14.0), (1.0, 14.0)]],
        'E' => &[&[(8.8, 0.5), (1.2, 0.5), (1.2, 14.0), (8.8, 14.0)], &[(1.2, 7.0), (7.2, 7.0)]],
        'F' => &[&[(8.8, 0.5), (1.2, 0.5), (1.2, 14.0)], &[(1.2, 7.0), (7.2, 7.0)]],
        'G' => &[&[(9.0, 3.0), (7.2, 0.8), (3.2, 0.8), (1.0, 3.2), (1.0, 11.2), (3.2, 13.8), (7.4, 13.8), (9.0, 11.5), (9.0, 7.6), (5.4, 7.6)]],
        'H' => &[&[(1.2, 0.5), (1.2, 14.0)], &[(8.8, 0.5), (8.8, 14.0)], &[(1.2, 7.0), (8.8, 7.0)]],
        'I' => &[&[(2.2, 0.5), (7.8, 0.5)], &[(5.0, 0.5), (5.0, 14.0)], &[(2.2, 14.0), (7.8, 14.0)]],
        'J' => &[&[(2.5, 0.5), (8.2, 0.5)], &[(6.8, 0.5), (6.8, 11.2), (5.0, 13.8), (2.4, 13.8), (1.0, 11.6)]],
        'K' => &[&[(1.2, 0.5), (1.2, 14.0)], &[(8.8, 0.5), (1.5, 7.6)], &[(3.8, 5.5), (9.0, 14.0)]],
        'L' => &[&[(1.4, 0.5), (1.4, 14.0), (8.8, 14.0)]],
        'M' => &[&[(0.8, 14.0), (0.8, 0.5), (5.0, 8.2), (9.2, 0.5), (9.2, 14.0)]],
        'N' => &[&[(1.2, 14.0), (1.2, 0.5), (8.8, 14.0), (8.8, 0.5)]],
        'O' => &[&[(3.2, 0.6), (6.8, 0.6), (9.0, 3.0), (9.0, 11.4), (6.8, 13.8), (3.2, 13.8), (1.0, 11.4), (1.0, 3.0), (3.2, 0.6)]],
        'P' => &[&[(1.2, 14.0), (1.2, 0.5), (6.6, 0.5), (8.8, 2.2), (8.8, 6.0), (6.6, 7.6), (1.2, 7.6)]],
        'Q' => &[&[(3.2, 0.6), (6.8, 0.6), (9.0, 3.0), (9.0, 11.4), (6.8, 13.8), (3.2, 13.8), (1.0, 11.4), (1.0, 3.0), (3.2, 0.6)], &[(5.8, 10.4), (9.4, 14.4)]],
        'R' => &[&[(1.2, 14.0), (1.2, 0.5), (6.6, 0.5), (8.8, 2.2), (8.8, 5.8), (6.6, 7.4), (1.2, 7.4)], &[(5.2, 7.4), (9.0, 14.0)]],
        'S' => &[&[(8.8, 2.6), (7.0, 0.6), (3.2, 0.6), (1.2, 2.4), (1.2, 5.0), (3.2, 6.6), (7.0, 7.4), (9.0, 9.2), (9.0, 11.8), (7.0, 13.8), (3.0, 13.8), (1.0, 11.8)]],
        'T' => &[&[(0.6, 0.5), (9.4, 0.5)], &[(5.0, 0.5), (5.0, 14.0)]],
        'U' => &[&[(1.2, 0.5), (1.2, 11.2), (3.2, 13.8), (6.8, 13.8), (8.8, 11.2), (8.8, 0.5)]],
        'V' => &[&[(0.8, 0.5), (5.0, 14.0), (9.2, 0.5)]],
        'W' => &[&[(0.6, 0.5), (2.6, 14.0), (5.0, 6.2), (7.4, 14.0), (9.4, 0.5)]],
        'X' => &[&[(1.0, 0.5), (9.0, 14.0)], &[(9.0, 0.5), (1.0, 14.0)]],
        'Y' => &[&[(0.8, 0.5), (5.0, 7.2), (9.2, 0.5)], &[(5.0, 7.2), (5.0, 14.0)]],
        'Z' => &[&[(1.0, 0.5), (9.0, 0.5), (1.0, 14.0), (9.0, 14.0)]],
        '0' => &[&[(3.2, 0.6), (6.8, 0.6), (8.8, 3.0), (8.8, 11.4), (6.8, 13.8), (3.2, 13.8), (1.2, 11.4), (1.2, 3.0), (3.2, 0.6)], &[(2.4, 11.6), (7.6, 2.8)]],
        '1' => &[&[(2.4, 3.2), (5.2, 0.5), (5.2, 14.0)], &[(2.2, 14.0), (8.2, 14.0)]],
        '2' => &[&[(1.2, 3.4), (3.0, 0.6), (7.0, 0.6), (8.8, 2.8), (8.8, 5.4), (1.2, 14.0), (9.0, 14.0)]],
        '3' => &[&[(1.4, 2.4), (3.2, 0.6), (7.0, 0.6), (8.8, 2.4), (8.8, 5.2), (6.6, 6.8), (4.2, 6.8)], &[(6.6, 6.8), (9.0, 8.6), (9.0, 11.8), (7.0, 13.8), (3.0, 13.8), (1.2, 12.0)]],
        '4' => &[&[(7.2, 14.0), (7.2, 0.5), (1.0, 9.6), (9.4, 9.6)]],
        '5' => &[&[(8.6, 0.5), (1.6, 0.5), (1.4, 6.2), (6.8, 6.2), (8.8, 8.0), (8.8, 11.8), (6.8, 13.8), (2.8, 13.8), (1.2, 12.0)]],
        '6' => &[&[(8.4, 2.2), (6.6, 0.6), (3.4, 0.6), (1.2, 3.4), (1.2, 11.4), (3.4, 13.8), (7.0, 13.8), (8.8, 11.6), (8.8, 8.4), (6.8, 6.6), (1.4, 6.6)]],
        '7' => &[&[(1.0, 0.5), (9.0, 0.5), (3.6, 14.0)]],
        '8' => &[&[(3.0, 6.8), (1.4, 5.2), (1.4, 2.4), (3.2, 0.6), (6.8, 0.6), (8.6, 2.4), (8.6, 5.2), (7.0, 6.8), (3.0, 6.8), (1.0, 8.6), (1.0, 11.8), (3.0, 13.8), (7.0, 13.8), (9.0, 11.8), (9.0, 8.6), (7.0, 6.8)]],
        '9' => &[&[(8.6, 7.6), (3.2, 7.6), (1.2, 5.8), (1.2, 2.4), (3.2, 0.6), (6.8, 0.6), (8.8, 2.8), (8.8, 11.2), (6.6, 13.8), (2.8, 13.8), (1.6, 12.6)]],
        '-' => &[&[(1.8, 7.2), (8.2, 7.2)]],
        '_' => &[&[(0.8, 14.0), (9.2, 14.0)]],
        '+' => &[&[(1.6, 7.2), (8.4, 7.2)], &[(5.0, 3.4), (5.0, 11.0)]],
        '/' => &[&[(8.4, 0.5), (1.6, 14.0)]],
        ':' => &[&[(4.8, 4.2), (5.2, 4.6)], &[(4.8, 10.6), (5.2, 11.0)]],
        '.' => &[&[(4.6, 13.2), (5.4, 13.8)]],
        ',' => &[&[(5.4, 12.8), (4.2, 15.2)]],
        '!' => &[&[(5.0, 0.5), (5.0, 10.0)], &[(4.8, 13.0), (5.2, 13.6)]],
        '?' => &[&[(1.8, 3.2), (3.4, 0.8), (7.0, 0.8), (8.6, 2.6), (8.6, 5.0), (5.0, 7.6), (5.0, 10.0)], &[(4.8, 13.0), (5.2, 13.6)]],
        '(' => &[&[(7.0, 0.5), (3.6, 4.0), (3.6, 10.5), (7.0, 14.0)]],
        ')' => &[&[(3.0, 0.5), (6.4, 4.0), (6.4, 10.5), (3.0, 14.0)]],
        '#' => &[&[(3.2, 1.0), (2.2, 13.5)], &[(7.8, 1.0), (6.8, 13.5)], &[(0.8, 5.0), (9.2, 5.0)], &[(0.6, 9.6), (9.0, 9.6)]],
        '%' => &[&[(8.6, 1.0), (1.4, 13.5)], &[(2.2, 2.0), (3.4, 2.0), (3.4, 3.4), (2.2, 3.4), (2.2, 2.0)], &[(6.6, 10.8), (7.8, 10.8), (7.8, 12.2), (6.6, 12.2), (6.6, 10.8)]],
        '=' => &[&[(1.4, 5.2), (8.6, 5.2)], &[(1.4, 9.2), (8.6, 9.2)]],
        '*' => &[&[(5.0, 2.4), (5.0, 11.4)], &[(1.4, 4.6), (8.6, 9.2)], &[(8.6, 4.6), (1.4, 9.2)]],
        _ => &[],
    }
}

pub fn build_text_path(text: &str, x: f32, y: f32, size: f32, align: &str, letter_spacing: f32) -> Option<SkPath> {
    let sc = size.max(4.0) / 14.0;
    let adv = (11.5 + letter_spacing) * sc;
    let lines: Vec<&str> = text.split('\n').collect();
    let line_h = size * 1.32;
    let mut pb = PathBuilder::new();
    for (li, line) in lines.iter().enumerate() {
        let chars: Vec<char> = line.chars().collect();
        let line_w = if chars.is_empty() { 0.0 } else { (chars.len() as f32) * adv - letter_spacing * sc };
        let ox = match align.trim().to_ascii_lowercase().as_str() {
            "center" | "middle" => x - line_w * 0.5,
            "right" | "end" => x - line_w,
            _ => x,
        };
        let oy = y + li as f32 * line_h;
        for (ci, &ch) in chars.iter().enumerate() {
            let cx = ox + ci as f32 * adv;
            for stroke in glyph_strokes(ch) {
                if stroke.len() >= 2 {
                    pb.move_to(cx + stroke[0].0 * sc, oy + stroke[0].1 * sc);
                    for &(px, py) in &stroke[1..] {
                        pb.line_to(cx + px * sc, oy + py * sc);
                    }
                }
            }
        }
    }
    pb.finish()
}

// ============================================================================
// 5. FAST PER-PIXEL EXPRESSION COMPILER & EVALUATOR (`tex_expr`)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum EvalVal {
    Scalar(f32),
    Vec4([f32; 4]),
}

impl EvalVal {
    #[inline]
    fn as_f32(self) -> f32 {
        match self {
            Self::Scalar(v) => v,
            Self::Vec4(c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2],
        }
    }
    #[inline]
    fn as_vec4(self) -> [f32; 4] {
        match self {
            Self::Scalar(v) => [v, v, v, 1.0],
            Self::Vec4(c) => c,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum VarId {
    U, V, X, Y, W, H, R, G, B, A, Height, Rough, Metallic, Ao, Curv, GradY, Thick, ZoneMask, Pi, Tau,
}

#[derive(Clone, Copy, Debug)]
enum BinOp { Add, Sub, Mul, Div, Mod, Pow, Eq, Ne, Lt, Le, Gt, Ge, And, Or }

#[derive(Clone, Copy, Debug)]
enum FnId {
    Sin, Cos, Tan, Atan2, Abs, Sqrt, Pow, Exp, Floor, Ceil, Round, Fract, Mod,
    Min, Max, Clamp, Mix, Smoothstep, Step, Hypot, Hash,
    Noise, Fbm, Ridged, VoronoiDist, VoronoiEdge, VoronoiCell,
    SdCircle, SdBox, SdRoundBox, SdSegment,
    Rgb, Rgba, Hsl,
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f32),
    Col([f32; 4]),
    Var(VarId),
    Zone(String),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(FnId, Vec<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f32),
    Col([f32; 4]),
    Ident(String),
    Str(String),
    LParen, RParen, Comma, Question, Colon,
    Plus, Minus, Star, Slash, Percent, Caret, Bang,
    EqEq, Ne, Lt, Le, Gt, Ge, AndAnd, OrOr,
    Eof,
}

fn tokenize_expr(src: &str) -> Result<Vec<Tok>, String> {
    if src.len() > 4096 {
        return Err("tex_expr exceeds 4096-byte length limit".into());
    }
    let b = src.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut toks = Vec::new();
    while i < n {
        if toks.len() > 1024 {
            return Err("tex_expr exceeds 1024-token limit".into());
        }
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i] == b'"' || b[i] == b'\'' {
            let quote = b[i];
            i += 1;
            let start = i;
            while i < n && b[i] != quote {
                i += 1;
            }
            if i >= n {
                return Err("unterminated string literal in tex_expr".into());
            }
            let s = std::str::from_utf8(&b[start..i]).unwrap_or("").to_string();
            i += 1;
            toks.push(Tok::Str(s));
            continue;
        }
        if b[i] == b'#' {
            let start = i;
            i += 1;
            while i < n && b[i].is_ascii_hexdigit() {
                i += 1;
            }
            let s = &src[start..i];
            let c = parse_color_str(s).ok_or_else(|| format!("invalid hex color '{s}' in tex_expr"))?;
            toks.push(Tok::Col(c));
            continue;
        }
        if b[i].is_ascii_digit() || (b[i] == b'.' && i + 1 < n && b[i + 1].is_ascii_digit()) {
            let start = i;
            while i < n && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < n && (b[i] == b'e' || b[i] == b'E') {
                i += 1;
                if i < n && (b[i] == b'+' || b[i] == b'-') { i += 1; }
                while i < n && b[i].is_ascii_digit() { i += 1; }
            }
            let v = src[start..i].parse::<f32>().map_err(|_| format!("invalid number '{}'", &src[start..i]))?;
            toks.push(Tok::Num(v));
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Ident(src[start..i].to_ascii_lowercase()));
            continue;
        }
        match b.get(i..i + 2) {
            Some(b"==") => { toks.push(Tok::EqEq); i += 2; continue; }
            Some(b"!=") => { toks.push(Tok::Ne); i += 2; continue; }
            Some(b"<=") => { toks.push(Tok::Le); i += 2; continue; }
            Some(b">=") => { toks.push(Tok::Ge); i += 2; continue; }
            Some(b"&&") => { toks.push(Tok::AndAnd); i += 2; continue; }
            Some(b"||") => { toks.push(Tok::OrOr); i += 2; continue; }
            Some(b"**") => { toks.push(Tok::Caret); i += 2; continue; }
            _ => {}
        }
        let tok = match b[i] {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b',' => Tok::Comma,
            b'?' => Tok::Question,
            b':' => Tok::Colon,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'^' => Tok::Caret,
            b'!' => Tok::Bang,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            _ => {
                let ch = src[i..].chars().next().unwrap_or('?');
                return Err(format!("unexpected character '{ch}' in tex_expr"));
            }
        };
        toks.push(tok);
        i += 1;
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

struct ExprParser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl ExprParser {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }
    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() { self.pos += 1; }
        t
    }
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > 64 {
            return Err("tex_expr nesting exceeds max recursion depth (64)".into());
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn parse_ternary(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let res = (|| {
            let c = self.parse_or()?;
            if *self.peek() == Tok::Question {
                self.next();
                let t = self.parse_ternary()?;
                if *self.peek() != Tok::Colon {
                    return Err("expected ':' in ternary expression".into());
                }
                self.next();
                let f = self.parse_ternary()?;
                return Ok(Expr::Ternary(Box::new(c), Box::new(t), Box::new(f)));
            }
            Ok(c)
        })();
        self.leave();
        res
    }
    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while *self.peek() == Tok::OrOr {
            self.next();
            let rhs = self.parse_and()?;
            lhs = Expr::Bin(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_cmp()?;
        while *self.peek() == Tok::AndAnd {
            self.next();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Bin(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::Ne => BinOp::Ne,
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.next();
            let rhs = self.parse_add()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_unary(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let res = match self.peek() {
            Tok::Minus => { self.next(); Ok(Expr::Neg(Box::new(self.parse_unary()?))) }
            Tok::Plus => { self.next(); self.parse_unary() }
            Tok::Bang => { self.next(); Ok(Expr::Not(Box::new(self.parse_unary()?))) }
            _ => self.parse_pow(),
        };
        self.leave();
        res
    }
    fn parse_pow(&mut self) -> Result<Expr, String> {
        let lhs = self.parse_primary()?;
        if *self.peek() == Tok::Caret {
            self.next();
            let rhs = self.parse_unary()?;
            return Ok(Expr::Bin(BinOp::Pow, Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::Col(c) => Ok(Expr::Col(c)),
            Tok::LParen => {
                let e = self.parse_ternary()?;
                if *self.peek() != Tok::RParen {
                    return Err("missing closing ')' in tex_expr".into());
                }
                self.next();
                Ok(e)
            }
            Tok::Ident(name) => {
                if *self.peek() == Tok::LParen {
                    self.next();
                    if name == "zone" {
                        let zname = match self.next() {
                            Tok::Str(s) | Tok::Ident(s) => s,
                            other => return Err(format!("zone(...) expects a zone name string, got {:?}", other)),
                        };
                        if *self.peek() != Tok::RParen {
                            return Err("missing ')' after zone(...)".into());
                        }
                        self.next();
                        return Ok(Expr::Zone(zname));
                    }
                    let mut args = Vec::new();
                    if *self.peek() != Tok::RParen {
                        loop {
                            args.push(self.parse_ternary()?);
                            if *self.peek() == Tok::Comma {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if *self.peek() != Tok::RParen {
                        return Err(format!("missing ')' after call to '{name}'"));
                    }
                    self.next();
                    let fid = match name.as_str() {
                        "sin" => FnId::Sin,
                        "cos" => FnId::Cos,
                        "tan" => FnId::Tan,
                        "atan2" => FnId::Atan2,
                        "abs" => FnId::Abs,
                        "sqrt" => FnId::Sqrt,
                        "pow" => FnId::Pow,
                        "exp" => FnId::Exp,
                        "floor" => FnId::Floor,
                        "ceil" => FnId::Ceil,
                        "round" => FnId::Round,
                        "fract" => FnId::Fract,
                        "mod" => FnId::Mod,
                        "min" => FnId::Min,
                        "max" => FnId::Max,
                        "clamp" => FnId::Clamp,
                        "mix" | "lerp" => FnId::Mix,
                        "smoothstep" => FnId::Smoothstep,
                        "step" => FnId::Step,
                        "hypot" | "length" => FnId::Hypot,
                        "hash" => FnId::Hash,
                        "noise" => FnId::Noise,
                        "fbm" => FnId::Fbm,
                        "ridged" => FnId::Ridged,
                        "voronoi_dist" | "voronoi" => FnId::VoronoiDist,
                        "voronoi_edge" => FnId::VoronoiEdge,
                        "voronoi_cell" => FnId::VoronoiCell,
                        "sd_circle" => FnId::SdCircle,
                        "sd_box" => FnId::SdBox,
                        "sd_round_box" => FnId::SdRoundBox,
                        "sd_segment" => FnId::SdSegment,
                        "rgb" => FnId::Rgb,
                        "rgba" => FnId::Rgba,
                        "hsl" => FnId::Hsl,
                        _ => return Err(format!("unknown function '{name}' in tex_expr")),
                    };
                    Ok(Expr::Call(fid, args))
                } else {
                    let vid = match name.as_str() {
                        "u" => VarId::U,
                        "v" => VarId::V,
                        "x" => VarId::X,
                        "y" => VarId::Y,
                        "w" => VarId::W,
                        "h" => VarId::H,
                        "r" => VarId::R,
                        "g" => VarId::G,
                        "b" => VarId::B,
                        "a" => VarId::A,
                        "height" => VarId::Height,
                        "rough" | "roughness" => VarId::Rough,
                        "metallic" | "metal" => VarId::Metallic,
                        "ao" => VarId::Ao,
                        "curv" | "curvature" => VarId::Curv,
                        "grad_y" | "world_y" => VarId::GradY,
                        "thick" | "thickness" => VarId::Thick,
                        "zmask" | "zone_mask" => VarId::ZoneMask,
                        "pi" => VarId::Pi,
                        "tau" => VarId::Tau,
                        _ => return Err(format!("unknown variable '{name}' in tex_expr")),
                    };
                    Ok(Expr::Var(vid))
                }
            }
            other => Err(format!("unexpected token {:?} in tex_expr", other)),
        }
    }
}

fn compile_expr(src: &str) -> Result<Expr, String> {
    let toks = tokenize_expr(src)?;
    let mut p = ExprParser { toks, pos: 0, depth: 0 };
    let e = p.parse_ternary()?;
    if *p.peek() != Tok::Eof {
        return Err(format!("unexpected trailing token {:?} in tex_expr", p.peek()));
    }
    Ok(e)
}

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_val(v: EvalVal) -> EvalVal {
    match v {
        EvalVal::Scalar(x) => EvalVal::Scalar(finite_or_zero(x)),
        EvalVal::Vec4(c) => EvalVal::Vec4([
            finite_or_zero(c[0]),
            finite_or_zero(c[1]),
            finite_or_zero(c[2]),
            finite_or_zero(c[3]),
        ]),
    }
}

#[derive(Clone, Copy)]
struct PixelEnv<'a> {
    u: f32, v: f32, x: f32, y: f32, w: f32, h: f32,
    r: f32, g: f32, b: f32, a: f32,
    height: f32, rough: f32, metallic: f32, ao: f32, curv: f32, grad_y: f32,
    thick: f32, zmask: f32,
    px_idx: usize,
    zone_masks: &'a std::collections::BTreeMap<String, Vec<f32>>,
}

fn eval_expr(e: &Expr, env: &PixelEnv<'_>) -> EvalVal {
    match e {
        Expr::Num(v) => EvalVal::Scalar(*v),
        Expr::Col(c) => EvalVal::Vec4(*c),
        Expr::Zone(zn) => EvalVal::Scalar(
            env.zone_masks.get(zn).and_then(|buf| buf.get(env.px_idx).copied()).unwrap_or(0.0)
        ),
        Expr::Var(id) => EvalVal::Scalar(match id {
            VarId::U => env.u,
            VarId::V => env.v,
            VarId::X => env.x,
            VarId::Y => env.y,
            VarId::W => env.w,
            VarId::H => env.h,
            VarId::R => env.r,
            VarId::G => env.g,
            VarId::B => env.b,
            VarId::A => env.a,
            VarId::Height => env.height,
            VarId::Rough => env.rough,
            VarId::Metallic => env.metallic,
            VarId::Ao => env.ao,
            VarId::Curv => env.curv,
            VarId::GradY => env.grad_y,
            VarId::Thick => env.thick,
            VarId::ZoneMask => env.zmask,
            VarId::Pi => std::f32::consts::PI,
            VarId::Tau => std::f32::consts::TAU,
        }),
        Expr::Neg(a) => match eval_expr(a, env) {
            EvalVal::Scalar(v) => EvalVal::Scalar(-v),
            EvalVal::Vec4(c) => EvalVal::Vec4([-c[0], -c[1], -c[2], c[3]]),
        },
        Expr::Not(a) => EvalVal::Scalar(if eval_expr(a, env).as_f32() == 0.0 { 1.0 } else { 0.0 }),
        Expr::Ternary(c, t, f) => {
            if eval_expr(c, env).as_f32() != 0.0 { eval_expr(t, env) } else { eval_expr(f, env) }
        }
        Expr::Bin(op, a, b) => {
            if matches!(op, BinOp::And) {
                let lhs = eval_expr(a, env).as_f32();
                return EvalVal::Scalar(if lhs != 0.0 && eval_expr(b, env).as_f32() != 0.0 { 1.0 } else { 0.0 });
            }
            if matches!(op, BinOp::Or) {
                let lhs = eval_expr(a, env).as_f32();
                return EvalVal::Scalar(if lhs != 0.0 || eval_expr(b, env).as_f32() != 0.0 { 1.0 } else { 0.0 });
            }
            let va = eval_expr(a, env);
            let vb = eval_expr(b, env);
            sanitize_val(match (va, vb) {
                (EvalVal::Scalar(x), EvalVal::Scalar(y)) => EvalVal::Scalar(match op {
                    BinOp::Add => x + y,
                    BinOp::Sub => x - y,
                    BinOp::Mul => x * y,
                    BinOp::Div => if y.abs() > 1e-12 { x / y } else { 0.0 },
                    BinOp::Mod => if y.abs() > 1e-12 { x.rem_euclid(y) } else { 0.0 },
                    BinOp::Pow => x.powf(y),
                    BinOp::Eq => if (x - y).abs() < 1e-6 { 1.0 } else { 0.0 },
                    BinOp::Ne => if (x - y).abs() >= 1e-6 { 1.0 } else { 0.0 },
                    BinOp::Lt => if x < y { 1.0 } else { 0.0 },
                    BinOp::Le => if x <= y { 1.0 } else { 0.0 },
                    BinOp::Gt => if x > y { 1.0 } else { 0.0 },
                    BinOp::Ge => if x >= y { 1.0 } else { 0.0 },
                    BinOp::And | BinOp::Or => unreachable!(),
                }),
                _ => {
                    let ca = va.as_vec4();
                    let cb = vb.as_vec4();
                    let out_a = match (va, vb) {
                        (EvalVal::Scalar(_), EvalVal::Vec4(c)) => c[3],
                        (EvalVal::Vec4(c), EvalVal::Scalar(_)) => c[3],
                        (EvalVal::Vec4(c1), EvalVal::Vec4(c2)) => match op {
                            BinOp::Mul => c1[3] * c2[3],
                            _ => c1[3].max(c2[3]),
                        },
                        _ => 1.0,
                    };
                    let apply = |x: f32, y: f32| match op {
                        BinOp::Add => x + y,
                        BinOp::Sub => x - y,
                        BinOp::Mul => x * y,
                        BinOp::Div => if y.abs() > 1e-12 { x / y } else { 0.0 },
                        BinOp::Mod => if y.abs() > 1e-12 { x.rem_euclid(y) } else { 0.0 },
                        BinOp::Pow => x.max(0.0).powf(y),
                        _ => x,
                    };
                    EvalVal::Vec4([apply(ca[0], cb[0]), apply(ca[1], cb[1]), apply(ca[2], cb[2]), out_a])
                }
            })
        }
        Expr::Call(fid, args) => {
            let arg = |idx: usize, def: f32| -> f32 {
                finite_or_zero(args.get(idx).map(|e| eval_expr(e, env).as_f32()).unwrap_or(def))
            };
            sanitize_val(match fid {
                FnId::Sin => EvalVal::Scalar(arg(0, 0.0).sin()),
                FnId::Cos => EvalVal::Scalar(arg(0, 0.0).cos()),
                FnId::Tan => EvalVal::Scalar(arg(0, 0.0).tan()),
                FnId::Atan2 => EvalVal::Scalar(arg(0, 0.0).atan2(arg(1, 1.0))),
                FnId::Abs => EvalVal::Scalar(arg(0, 0.0).abs()),
                FnId::Sqrt => EvalVal::Scalar(arg(0, 0.0).max(0.0).sqrt()),
                FnId::Pow => EvalVal::Scalar(arg(0, 0.0).powf(arg(1, 1.0))),
                FnId::Exp => EvalVal::Scalar(arg(0, 0.0).clamp(-40.0, 40.0).exp()),
                FnId::Floor => EvalVal::Scalar(arg(0, 0.0).floor()),
                FnId::Ceil => EvalVal::Scalar(arg(0, 0.0).ceil()),
                FnId::Round => EvalVal::Scalar(arg(0, 0.0).round()),
                FnId::Fract => EvalVal::Scalar(arg(0, 0.0).rem_euclid(1.0)),
                FnId::Mod => {
                    let b = arg(1, 1.0);
                    EvalVal::Scalar(if b.abs() > 1e-12 { arg(0, 0.0).rem_euclid(b) } else { 0.0 })
                }
                FnId::Min => EvalVal::Scalar(arg(0, 0.0).min(arg(1, 0.0))),
                FnId::Max => EvalVal::Scalar(arg(0, 0.0).max(arg(1, 0.0))),
                FnId::Clamp => {
                    let x = arg(0, 0.0);
                    let a0 = arg(1, 0.0);
                    let a1 = arg(2, 1.0);
                    let (lo, hi) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
                    EvalVal::Scalar(x.clamp(lo, hi))
                }
                FnId::Mix => {
                    let a = args.first().map(|e| eval_expr(e, env)).unwrap_or(EvalVal::Scalar(0.0));
                    let b = args.get(1).map(|e| eval_expr(e, env)).unwrap_or(EvalVal::Scalar(1.0));
                    let t = arg(2, 0.5).clamp(0.0, 1.0);
                    match (a, b) {
                        (EvalVal::Scalar(x), EvalVal::Scalar(y)) => EvalVal::Scalar(x + (y - x) * t),
                        _ => {
                            let ca = a.as_vec4();
                            let cb = b.as_vec4();
                            EvalVal::Vec4([
                                ca[0] + (cb[0] - ca[0]) * t,
                                ca[1] + (cb[1] - ca[1]) * t,
                                ca[2] + (cb[2] - ca[2]) * t,
                                ca[3] + (cb[3] - ca[3]) * t,
                            ])
                        }
                    }
                }
                FnId::Smoothstep => {
                    let e0 = arg(0, 0.0);
                    let e1 = arg(1, 1.0);
                    let x = arg(2, 0.0);
                    let t = if (e1 - e0).abs() > 1e-9 { ((x - e0) / (e1 - e0)).clamp(0.0, 1.0) } else { 0.0 };
                    EvalVal::Scalar(t * t * (3.0 - 2.0 * t))
                }
                FnId::Step => EvalVal::Scalar(if arg(1, 0.0) >= arg(0, 0.0) { 1.0 } else { 0.0 }),
                FnId::Hypot => EvalVal::Scalar(arg(0, 0.0).hypot(arg(1, 0.0))),
                FnId::Hash => EvalVal::Scalar(hash2f(arg(0, 0.0).floor() as i32, arg(1, 0.0).floor() as i32, arg(2, 1.0) as u32)),
                FnId::Noise => {
                    let u = arg(0, env.u);
                    let v = arg(1, env.v);
                    let f = arg(2, 8.0).round().max(1.0) as i32;
                    let s = arg(3, 1.0) as u32;
                    EvalVal::Scalar(p_noise(u * f as f32, v * f as f32, f, s))
                }
                FnId::Fbm => EvalVal::Scalar(fbm_tile(arg(0, env.u), arg(1, env.v), arg(2, 6.0), arg(3, 4.0) as u32, arg(4, 1.0) as u32)),
                FnId::Ridged => EvalVal::Scalar(ridged_tile(arg(0, env.u), arg(1, env.v), arg(2, 6.0), arg(3, 4.0) as u32, arg(4, 1.0) as u32)),
                FnId::VoronoiDist => EvalVal::Scalar(voronoi_tile(arg(0, env.u), arg(1, env.v), arg(2, 6.0), 0.9, arg(3, 1.0) as u32).0),
                FnId::VoronoiEdge => EvalVal::Scalar(voronoi_tile(arg(0, env.u), arg(1, env.v), arg(2, 6.0), 0.9, arg(3, 1.0) as u32).1),
                FnId::VoronoiCell => EvalVal::Scalar(voronoi_tile(arg(0, env.u), arg(1, env.v), arg(2, 6.0), 0.9, arg(3, 1.0) as u32).2),
                FnId::SdCircle => {
                    let dx = arg(0, env.u) - arg(2, 0.5);
                    let dy = arg(1, env.v) - arg(3, 0.5);
                    EvalVal::Scalar(dx.hypot(dy) - arg(4, 0.25))
                }
                FnId::SdBox => {
                    let dx = (arg(0, env.u) - arg(2, 0.5)).abs() - arg(4, 0.25);
                    let dy = (arg(1, env.v) - arg(3, 0.5)).abs() - arg(5, 0.25);
                    EvalVal::Scalar(dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0))
                }
                FnId::SdRoundBox => {
                    let r = arg(6, 0.04);
                    let dx = (arg(0, env.u) - arg(2, 0.5)).abs() - (arg(4, 0.25) - r).max(0.0);
                    let dy = (arg(1, env.v) - arg(3, 0.5)).abs() - (arg(5, 0.25) - r).max(0.0);
                    EvalVal::Scalar(dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - r)
                }
                FnId::SdSegment => {
                    let px = arg(0, env.u); let py = arg(1, env.v);
                    let ax = arg(2, 0.2); let ay = arg(3, 0.5);
                    let bx = arg(4, 0.8); let by = arg(5, 0.5);
                    let pax = px - ax; let pay = py - ay;
                    let bax = bx - ax; let bay = by - ay;
                    let denom = (bax * bax + bay * bay).max(1e-9);
                    let h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0);
                    EvalVal::Scalar((pax - bax * h).hypot(pay - bay * h))
                }
                FnId::Rgb => {
                    let r = arg(0, 0.0); let g = arg(1, 0.0); let b = arg(2, 0.0);
                    let d = if r > 1.0 || g > 1.0 || b > 1.0 { 255.0 } else { 1.0 };
                    EvalVal::Vec4([(r / d).clamp(0.0, 1.0), (g / d).clamp(0.0, 1.0), (b / d).clamp(0.0, 1.0), 1.0])
                }
                FnId::Rgba => {
                    let r = arg(0, 0.0); let g = arg(1, 0.0); let b = arg(2, 0.0); let a = arg(3, 1.0);
                    let d = if r > 1.0 || g > 1.0 || b > 1.0 { 255.0 } else { 1.0 };
                    EvalVal::Vec4([(r / d).clamp(0.0, 1.0), (g / d).clamp(0.0, 1.0), (b / d).clamp(0.0, 1.0), a.clamp(0.0, 1.0)])
                }
                FnId::Hsl => {
                    let c = hsl_to_rgb(arg(0, 0.0), arg(1, 50.0), arg(2, 50.0));
                    EvalVal::Vec4([c[0], c[1], c[2], 1.0])
                }
            })
        }
    }
}

/// Returns true if an expression explicitly constructs alpha (via `rgba(...)` or `#rrggbbaa` color literal).
fn expr_writes_alpha(e: &Expr) -> bool {
    match e {
        Expr::Col(c) => c[3] < 0.999,
        Expr::Call(FnId::Rgba, _) => true,
        Expr::Call(_, args) => args.iter().any(expr_writes_alpha),
        Expr::Neg(x) | Expr::Not(x) => expr_writes_alpha(x),
        Expr::Bin(_, a, b) => expr_writes_alpha(a) || expr_writes_alpha(b),
        Expr::Ternary(c, t, f) => expr_writes_alpha(c) || expr_writes_alpha(t) || expr_writes_alpha(f),
        Expr::Num(_) | Expr::Var(_) | Expr::Zone(_) => false,
    }
}

/// Proper Porter-Duff straight-color compositing onto premultiplied RGBA8 (avoids alpha^2 darkening!).
#[inline]
fn composite_straight_rgba(dst: &mut [u8], o: usize, src: [f32; 4], cov: f32, blend: ScalarBlend) {
    let da = dst[o + 3] as f32 / 255.0;
    let (dr, dg, db) = if da > 1e-4 {
        (dst[o] as f32 / 255.0 / da, dst[o + 1] as f32 / 255.0 / da, dst[o + 2] as f32 / 255.0 / da)
    } else {
        (0.0, 0.0, 0.0)
    };
    let sc = (cov * src[3]).clamp(0.0, 1.0);
    let na = (sc + da * (1.0 - sc)).clamp(0.0, 1.0);
    let (nr, ng, nb) = if matches!(blend, ScalarBlend::Replace) {
        if na > 1e-5 {
            let inv = 1.0 / na;
            (
                (src[0] * sc + dr * da * (1.0 - sc)) * inv,
                (src[1] * sc + dg * da * (1.0 - sc)) * inv,
                (src[2] * sc + db * da * (1.0 - sc)) * inv,
            )
        } else {
            (0.0, 0.0, 0.0)
        }
    } else if da > 1e-4 {
        (
            blend.apply(dr, src[0], sc),
            blend.apply(dg, src[1], sc),
            blend.apply(db, src[2], sc),
        )
    } else {
        (src[0], src[1], src[2])
    };
    let pm = to_premul_u8(nr, ng, nb, na);
    dst[o] = pm.red();
    dst[o + 1] = pm.green();
    dst[o + 2] = pm.blue();
    dst[o + 3] = pm.alpha();
}

// ============================================================================
// 6. MULTI-CHANNEL PBR LAYER & CANVAS DATA STRUCTURES
// ============================================================================

#[derive(Clone)]
pub struct TexLayer {
    pub albedo: Pixmap,
    pub height: Vec<f32>,
    pub rough: Vec<f32>,
    pub metallic: Vec<f32>,
    pub emissive: Vec<[f32; 3]>,
    pub ao: Vec<f32>,
    /// Per-channel write coverage masks on temporary layers (prevents cross-channel hole-punching!)
    pub h_mask: Vec<f32>,
    pub r_mask: Vec<f32>,
    pub m_mask: Vec<f32>,
    pub e_mask: Vec<f32>,
    pub ao_mask: Vec<f32>,
}

impl TexLayer {
    fn new(w: u32, h: u32, bg: [f32; 4], height: f32, rough: f32, metallic: f32, emissive: [f32; 3], ao: f32) -> Result<Self, String> {
        let mut albedo = Pixmap::new(w, h).ok_or_else(|| format!("invalid texture dimensions {w}x{h}"))?;
        albedo.fill(to_sk_color(bg, 1.0));
        let n = (w as usize) * (h as usize);
        Ok(Self {
            albedo,
            height: vec![height.clamp(0.0, 1.0); n],
            rough: vec![rough.clamp(0.0, 1.0); n],
            metallic: vec![metallic.clamp(0.0, 1.0); n],
            emissive: vec![emissive; n],
            ao: vec![ao.clamp(0.0, 1.0); n],
            h_mask: vec![0.0; n],
            r_mask: vec![0.0; n],
            m_mask: vec![0.0; n],
            e_mask: vec![0.0; n],
            ao_mask: vec![0.0; n],
        })
    }
}

#[derive(Clone)]
pub struct TexCanvas {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub tile: bool,
    pub base: TexLayer,
    layer_stack: Vec<TexLayer>,
    transform_stack: Vec<Transform>,
    clip_stack: Vec<Mask>,
    pub dirty: bool,
    pub bake_gen: u64,
    pub registered_gen: u64,
    pub has_external_normal: bool,
    pub normal_strength: f32,
    pub normal_format: NormalFormat,
    pub last_smooth_height: u32,
    pub last_ao_strength: f32,
    pub last_ao_radius: u32,
    pub last_ao_to_albedo: f32,
    pub last_micro_grain: f32,
    pub last_alpha_bleed: u32,
    pub baked_albedo: Vec<u8>,
    pub baked_normal: Vec<u8>,
    pub baked_normal_xyz: Vec<[f32; 3]>,
    pub baked_height: Vec<f32>,
    pub baked_ao: Vec<f32>,
    pub baked_orm: Vec<u8>,
    pub baked_emissive: Vec<u8>,
    pub has_emissive: bool,
    pub has_alpha: bool,
    pub seam_error_albedo: f32,
    pub seam_error_height: f32,
    /// Optional 3D mesh-baked curvature map (`0.5` = flat, `>0.5` = convex edge, `<0.5` = concave crevice).
    pub mesh_curvature: Vec<f32>,
    /// Optional 3D mesh-baked vertical height gradient (`0.0` = bottom of bbox, `1.0` = top of bbox).
    pub mesh_grad_y: Vec<f32>,
    /// Optional 3D mesh-baked raytraced thickness map (`0.0` = thin ears/nostrils/leaves, `1.0` = thick core) for SSS!
    pub mesh_thickness: Vec<f32>,
    /// Named UV-space semantic zone masks baked via `tex_zone_mask` (accessible in `tex_expr` via `zone("name")` or `zmask`!).
    pub zone_masks: std::collections::BTreeMap<String, Vec<f32>>,
    /// Most recently baked zone mask name (exposed as `zmask` / `zone_mask` in `tex_expr`).
    pub active_zone_mask: String,
    pub has_mesh_bake: bool,
}

#[derive(Clone, Debug)]
pub enum ColorFill {
    Solid([f32; 4]),
    Linear {
        /// Either explicit pixel coords `[x0, y0, x1, y1]` or relative box mode (`"v"`, `"h"`, `"diag"`, `"diag2"`)
        coords: Option<[f32; 4]>,
        dir: String,
        stops: Vec<(f32, [f32; 4])>,
    },
    Radial {
        /// Optional explicit `[cx, cy, r]`; if None uses shape bbox center & radius
        center_r: Option<[f32; 3]>,
        stops: Vec<(f32, [f32; 4])>,
    },
}

#[derive(Clone, Debug)]
pub enum ScalarFill {
    Const(f32),
    Linear {
        coords: Option<[f32; 4]>,
        dir: String,
        stops: Vec<(f32, f32)>,
    },
    Radial {
        center_r: Option<[f32; 3]>,
        stops: Vec<(f32, f32)>,
    },
}

#[derive(Clone, Debug)]
pub struct ShadowSpec {
    pub dx: f32,
    pub dy: f32,
    pub blur: f32,
    pub color: [f32; 4],
    pub alpha: f32,
}

#[derive(Clone, Debug)]
pub struct StrokeSpec {
    pub color: [f32; 4],
    pub width: f32,
    pub cap: LineCap,
    pub join: LineJoin,
    pub dash: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct DrawStyle {
    pub fill: Option<ColorFill>,
    pub alpha: f32,
    pub blend: Option<BlendMode>,
    pub stroke: Option<StrokeSpec>,
    pub shadow: Option<ShadowSpec>,
    pub blur: f32,
    pub height: Option<ScalarFill>,
    pub height_blend: Option<ScalarBlend>,
    pub height_alpha: f32,
    pub rough: Option<ScalarFill>,
    pub rough_alpha: f32,
    pub metallic: Option<ScalarFill>,
    pub metallic_alpha: f32,
    pub emissive: Option<[f32; 3]>,
    pub emissive_alpha: f32,
    pub ao: Option<ScalarFill>,
    pub ao_alpha: f32,
    pub stroke_only: bool,
}

impl DrawStyle {
    pub fn from_json(cmd: &Value) -> Self {
        let alpha = cmd.get("alpha").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let blend = cmd.get("blend").and_then(|v| v.as_str()).map(parse_blend_mode);
        let blur = cmd.get("blur").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0) as f32;

        // Parse fill: grad / gradient takes priority over solid color
        let fill = if let Some(g) = cmd.get("grad").or_else(|| cmd.get("gradient")).filter(|v| !v.is_null()) {
            parse_color_grad(g)
        } else {
            parse_color_val(cmd.get("color").or_else(|| cmd.get("fill"))).map(ColorFill::Solid)
        };

        // Parse stroke
        let stroke = parse_stroke_spec(cmd);
        let shadow = parse_shadow_spec(cmd.get("shadow"));

        let height = if let Some(hg) = cmd.get("height_grad").filter(|v| !v.is_null()) {
            parse_scalar_grad(hg)
        } else {
            cmd.get("pbr_height")
                .filter(|v| !v.is_null())
                .or_else(|| cmd.get("elevation").filter(|v| !v.is_null()))
                .or_else(|| cmd.get("height"))
                .and_then(|v| v.as_f64())
                .map(|v| ScalarFill::Const((v as f32).clamp(0.0, 1.0)))
        };
        let height_blend = cmd.get("height_blend").and_then(|v| v.as_str()).map(ScalarBlend::from_str);
        let height_alpha = cmd.get("height_alpha").and_then(|v| v.as_f64()).unwrap_or(alpha as f64) as f32;

        let rough = if let Some(rg) = cmd.get("rough_grad").or_else(|| cmd.get("roughness_grad")).filter(|v| !v.is_null()) {
            parse_scalar_grad(rg)
        } else {
            cmd.get("rough").or_else(|| cmd.get("roughness")).and_then(|v| v.as_f64()).map(|v| ScalarFill::Const((v as f32).clamp(0.0, 1.0)))
        };
        let rough_alpha = cmd.get("rough_alpha").and_then(|v| v.as_f64()).unwrap_or(alpha as f64) as f32;

        let metallic = if let Some(mg) = cmd.get("metallic_grad").filter(|v| !v.is_null()) {
            parse_scalar_grad(mg)
        } else {
            cmd.get("metallic").or_else(|| cmd.get("metal")).and_then(|v| v.as_f64()).map(|v| ScalarFill::Const((v as f32).clamp(0.0, 1.0)))
        };
        let metallic_alpha = cmd.get("metallic_alpha").and_then(|v| v.as_f64()).unwrap_or(alpha as f64) as f32;

        let emissive = parse_color_val(cmd.get("emissive")).map(|c| {
            let s = cmd.get("emissive_strength").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            [c[0] * s, c[1] * s, c[2] * s]
        });
        let emissive_alpha = cmd.get("emissive_alpha").and_then(|v| v.as_f64()).unwrap_or(alpha as f64) as f32;

        let ao = cmd.get("ao").and_then(|v| v.as_f64()).map(|v| ScalarFill::Const((v as f32).clamp(0.0, 1.0)));
        let ao_alpha = cmd.get("ao_alpha").and_then(|v| v.as_f64()).unwrap_or(alpha as f64) as f32;

        Self {
            fill,
            alpha: alpha.clamp(0.0, 1.0),
            blend,
            stroke,
            shadow,
            blur,
            height,
            height_blend,
            height_alpha: height_alpha.clamp(0.0, 1.0),
            rough,
            rough_alpha: rough_alpha.clamp(0.0, 1.0),
            metallic,
            metallic_alpha: metallic_alpha.clamp(0.0, 1.0),
            emissive,
            emissive_alpha: emissive_alpha.clamp(0.0, 1.0),
            ao,
            ao_alpha: ao_alpha.clamp(0.0, 1.0),
            stroke_only: false,
        }
    }
}

fn parse_color_stops(arr: &[Value]) -> Vec<(f32, [f32; 4])> {
    let mut stops = Vec::new();
    let n = arr.len();
    for (idx, item) in arr.iter().enumerate() {
        if let Some(pair) = item.as_array() {
            if pair.len() == 2 {
                if let (Some(c), Some(t)) = (parse_color_val(Some(&pair[0])), pair[1].as_f64()) {
                    stops.push(((t as f32).clamp(0.0, 1.0), c));
                    continue;
                }
                if let (Some(t), Some(c)) = (pair[0].as_f64(), parse_color_val(Some(&pair[1]))) {
                    stops.push(((t as f32).clamp(0.0, 1.0), c));
                    continue;
                }
            }
        }
        if let Some(c) = parse_color_val(Some(item)) {
            let t = if n > 1 { idx as f32 / (n - 1) as f32 } else { 0.0 };
            stops.push((t, c));
        }
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    stops
}

fn parse_color_grad(v: &Value) -> Option<ColorFill> {
    if let Some(arr) = v.as_array() {
        // Shorthand: ["#col1", "#col2"] or ["#col1", "#col2", "v"|"h"|"radial"|"diag"]
        // or ["#col1", "#col2", "#col3", "v"]
        if arr.len() >= 2 {
            let last_str = arr.last().and_then(|x| x.as_str()).map(|s| s.to_ascii_lowercase());
            let is_mode = matches!(
                last_str.as_deref(),
                Some("v" | "vertical" | "h" | "horizontal" | "diag" | "diag2" | "radial" | "r")
            );
            let slice = if is_mode { &arr[..arr.len() - 1] } else { arr.as_slice() };
            let stops = parse_color_stops(slice);
            if stops.len() >= 2 {
                if matches!(last_str.as_deref(), Some("radial" | "r")) {
                    return Some(ColorFill::Radial { center_r: None, stops });
                }
                return Some(ColorFill::Linear {
                    coords: None,
                    dir: last_str.unwrap_or_else(|| "v".into()),
                    stops,
                });
            }
        }
    }
    if let Some(obj) = v.as_object() {
        let kind = obj.get("type").or_else(|| obj.get("kind")).and_then(|x| x.as_str()).unwrap_or("linear").to_ascii_lowercase();
        let stops = obj.get("stops").or_else(|| obj.get("colors")).and_then(|x| x.as_array()).map(|a| parse_color_stops(a)).unwrap_or_default();
        if stops.len() < 2 {
            return None;
        }
        if kind == "radial" || kind == "r" {
            let center_r = match (obj.get("cx").and_then(|x| x.as_f64()), obj.get("cy").and_then(|x| x.as_f64()), obj.get("r").or_else(|| obj.get("radius")).and_then(|x| x.as_f64())) {
                (Some(cx), Some(cy), Some(r)) => Some([cx as f32, cy as f32, r as f32]),
                _ => obj.get("center").and_then(|x| x.as_array()).and_then(|a| {
                    let r = obj.get("r").or_else(|| obj.get("radius")).and_then(|x| x.as_f64())?;
                    Some([a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32, r as f32])
                }),
            };
            return Some(ColorFill::Radial { center_r, stops });
        }
        let coords = if let (Some(f), Some(t)) = (
            obj.get("from").and_then(|x| x.as_array()),
            obj.get("to").and_then(|x| x.as_array()),
        ) {
            if f.len() >= 2 && t.len() >= 2 {
                Some([
                    f[0].as_f64().unwrap_or(0.0) as f32,
                    f[1].as_f64().unwrap_or(0.0) as f32,
                    t[0].as_f64().unwrap_or(0.0) as f32,
                    t[1].as_f64().unwrap_or(0.0) as f32,
                ])
            } else { None }
        } else {
            None
        };
        let dir = obj.get("dir").and_then(|x| x.as_str()).unwrap_or("v").to_ascii_lowercase();
        return Some(ColorFill::Linear { coords, dir, stops });
    }
    None
}

fn parse_scalar_stops(arr: &[Value]) -> Vec<(f32, f32)> {
    let mut stops = Vec::new();
    let n = arr.len();
    for (idx, item) in arr.iter().enumerate() {
        if let Some(pair) = item.as_array() {
            if pair.len() == 2 {
                if let (Some(a), Some(b)) = (pair[0].as_f64(), pair[1].as_f64()) {
                    stops.push(((a as f32).clamp(0.0, 1.0), (b as f32).clamp(0.0, 1.0)));
                    continue;
                }
            }
        }
        if let Some(v) = item.as_f64() {
            let t = if n > 1 { idx as f32 / (n - 1) as f32 } else { 0.0 };
            stops.push((t, (v as f32).clamp(0.0, 1.0)));
        }
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    stops
}

fn parse_scalar_grad(v: &Value) -> Option<ScalarFill> {
    if let Some(arr) = v.as_array() {
        if arr.len() >= 2 {
            let last_str = arr.last().and_then(|x| x.as_str()).map(|s| s.to_ascii_lowercase());
            let is_mode = matches!(
                last_str.as_deref(),
                Some("v" | "vertical" | "h" | "horizontal" | "diag" | "diag2" | "radial" | "r")
            );
            let slice = if is_mode { &arr[..arr.len() - 1] } else { arr.as_slice() };
            let stops = parse_scalar_stops(slice);
            if stops.len() >= 2 {
                if matches!(last_str.as_deref(), Some("radial" | "r")) {
                    return Some(ScalarFill::Radial { center_r: None, stops });
                }
                return Some(ScalarFill::Linear {
                    coords: None,
                    dir: last_str.unwrap_or_else(|| "v".into()),
                    stops,
                });
            }
        }
    }
    if let Some(obj) = v.as_object() {
        let kind = obj.get("type").or_else(|| obj.get("kind")).and_then(|x| x.as_str()).unwrap_or("linear").to_ascii_lowercase();
        let stops = obj.get("stops").or_else(|| obj.get("values")).and_then(|x| x.as_array()).map(|a| parse_scalar_stops(a)).unwrap_or_default();
        if stops.len() < 2 {
            return None;
        }
        if kind == "radial" || kind == "r" {
            let center_r = match (obj.get("cx").and_then(|x| x.as_f64()), obj.get("cy").and_then(|x| x.as_f64()), obj.get("r").or_else(|| obj.get("radius")).and_then(|x| x.as_f64())) {
                (Some(cx), Some(cy), Some(r)) => Some([cx as f32, cy as f32, r as f32]),
                _ => None,
            };
            return Some(ScalarFill::Radial { center_r, stops });
        }
        let coords = if let (Some(f), Some(t)) = (
            obj.get("from").and_then(|x| x.as_array()),
            obj.get("to").and_then(|x| x.as_array()),
        ) {
            if f.len() >= 2 && t.len() >= 2 {
                Some([
                    f[0].as_f64().unwrap_or(0.0) as f32,
                    f[1].as_f64().unwrap_or(0.0) as f32,
                    t[0].as_f64().unwrap_or(0.0) as f32,
                    t[1].as_f64().unwrap_or(0.0) as f32,
                ])
            } else { None }
        } else {
            None
        };
        let dir = obj.get("dir").and_then(|x| x.as_str()).unwrap_or("v").to_ascii_lowercase();
        return Some(ScalarFill::Linear { coords, dir, stops });
    }
    None
}

fn parse_stroke_spec(cmd: &Value) -> Option<StrokeSpec> {
    let s = cmd.get("stroke")?;
    if s.is_null() {
        return None;
    }
    let default_w = cmd.get("stroke_width").or_else(|| cmd.get("line_width")).and_then(|v| v.as_f64()).unwrap_or(1.5) as f32;
    let parse_cap = |v: Option<&Value>| match v.and_then(|x| x.as_str()).unwrap_or("round").to_ascii_lowercase().as_str() {
        "butt" => LineCap::Butt,
        "square" => LineCap::Square,
        _ => LineCap::Round,
    };
    let parse_join = |v: Option<&Value>| match v.and_then(|x| x.as_str()).unwrap_or("round").to_ascii_lowercase().as_str() {
        "miter" => LineJoin::Miter,
        "bevel" => LineJoin::Bevel,
        _ => LineJoin::Round,
    };
    let parse_dash = |v: Option<&Value>| -> Vec<f32> {
        v.and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|n| n.as_f64().map(|f| (f as f32).max(0.5))).collect())
            .unwrap_or_default()
    };

    if let Some(arr) = s.as_array() {
        // Shorthand: ["#color", width] or ["#color", width, [dash_on, dash_off]]
        let col = parse_color_val(arr.first())?;
        let w = arr.get(1).and_then(|x| x.as_f64()).unwrap_or(default_w as f64) as f32;
        let dash = parse_dash(arr.get(2).or_else(|| cmd.get("dash")));
        return Some(StrokeSpec {
            color: col,
            width: w.max(0.2),
            cap: parse_cap(cmd.get("cap")),
            join: parse_join(cmd.get("join")),
            dash,
        });
    }
    if let Some(obj) = s.as_object() {
        let col = parse_color_val(obj.get("color"))?;
        let w = obj.get("width").and_then(|x| x.as_f64()).unwrap_or(default_w as f64) as f32;
        return Some(StrokeSpec {
            color: col,
            width: w.max(0.2),
            cap: parse_cap(obj.get("cap").or_else(|| cmd.get("cap"))),
            join: parse_join(obj.get("join").or_else(|| cmd.get("join"))),
            dash: parse_dash(obj.get("dash").or_else(|| cmd.get("dash"))),
        });
    }
    let col = parse_color_val(Some(s))?;
    Some(StrokeSpec {
        color: col,
        width: default_w.max(0.2),
        cap: parse_cap(cmd.get("cap")),
        join: parse_join(cmd.get("join")),
        dash: parse_dash(cmd.get("dash")),
    })
}

fn parse_shadow_spec(v: Option<&Value>) -> Option<ShadowSpec> {
    let sv = v?;
    if sv.is_null() {
        return None;
    }
    if let Some(arr) = sv.as_array() {
        // [dx, dy, blur, color?, alpha?]
        if arr.len() >= 3 {
            let dx = arr[0].as_f64().unwrap_or(0.0) as f32;
            let dy = arr[1].as_f64().unwrap_or(4.0) as f32;
            let blur = arr[2].as_f64().unwrap_or(6.0).max(0.0) as f32;
            let color = parse_color_val(arr.get(3)).unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let alpha = arr.get(4).and_then(|x| x.as_f64()).unwrap_or(0.75) as f32;
            return Some(ShadowSpec { dx, dy, blur, color, alpha: alpha.clamp(0.0, 1.0) });
        }
    }
    if let Some(obj) = sv.as_object() {
        let dx = obj.get("dx").or_else(|| obj.get("x")).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        let dy = obj.get("dy").or_else(|| obj.get("y")).and_then(|x| x.as_f64()).unwrap_or(4.0) as f32;
        let blur = obj.get("blur").and_then(|x| x.as_f64()).unwrap_or(6.0).max(0.0) as f32;
        let color = parse_color_val(obj.get("color")).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let alpha = obj.get("alpha").and_then(|x| x.as_f64()).unwrap_or(0.75) as f32;
        return Some(ShadowSpec { dx, dy, blur, color, alpha: alpha.clamp(0.0, 1.0) });
    }
    None
}

fn dir_coords_for_rect(dir: &str, l: f32, t: f32, r: f32, b: f32) -> [f32; 4] {
    let cx = (l + r) * 0.5;
    let cy = (t + b) * 0.5;
    match dir {
        "h" | "horizontal" => [l, cy, r, cy],
        "diag" => [l, t, r, b],
        "diag2" => [r, t, l, b],
        _ => [cx, t, cx, b],
    }
}

fn eval_scalar_stops(stops: &[(f32, f32)], t: f32) -> f32 {
    if stops.is_empty() { return 0.0; }
    let t = t.clamp(0.0, 1.0);
    if t <= stops[0].0 { return stops[0].1; }
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let span = (w[1].0 - w[0].0).max(1e-6);
            let f = (t - w[0].0) / span;
            return w[0].1 + (w[1].1 - w[0].1) * f;
        }
    }
    stops.last().unwrap().1
}

fn eval_color_stops(stops: &[(f32, [f32; 4])], t: f32) -> [f32; 4] {
    if stops.is_empty() { return [1.0, 1.0, 1.0, 1.0]; }
    let t = t.clamp(0.0, 1.0);
    if t <= stops[0].0 { return stops[0].1; }
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let span = (w[1].0 - w[0].0).max(1e-6);
            let f = (t - w[0].0) / span;
            return [
                w[0].1[0] + (w[1].1[0] - w[0].1[0]) * f,
                w[0].1[1] + (w[1].1[1] - w[0].1[1]) * f,
                w[0].1[2] + (w[1].1[2] - w[0].1[2]) * f,
                w[0].1[3] + (w[1].1[3] - w[0].1[3]) * f,
            ];
        }
    }
    stops.last().unwrap().1
}

fn eval_scalar_fill(sf: &ScalarFill, px: f32, py: f32, bounds: (f32, f32, f32, f32)) -> f32 {
    match sf {
        ScalarFill::Const(v) => *v,
        ScalarFill::Linear { coords, dir, stops } => {
            let [x0, y0, x1, y1] = coords.unwrap_or_else(|| dir_coords_for_rect(dir, bounds.0, bounds.1, bounds.2, bounds.3));
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len2 = (dx * dx + dy * dy).max(1e-6);
            let t = ((px - x0) * dx + (py - y0) * dy) / len2;
            eval_scalar_stops(stops, t)
        }
        ScalarFill::Radial { center_r, stops } => {
            let [cx, cy, rad] = center_r.unwrap_or_else(|| {
                let cx = (bounds.0 + bounds.2) * 0.5;
                let cy = (bounds.1 + bounds.3) * 0.5;
                let r = ((bounds.2 - bounds.0).max(bounds.3 - bounds.1) * 0.5).max(1.0);
                [cx, cy, r]
            });
            let t = (px - cx).hypot(py - cy) / rad.max(1e-4);
            eval_scalar_stops(stops, t)
        }
    }
}

fn build_shader(cf: &ColorFill, alpha_mul: f32, bounds: (f32, f32, f32, f32), xf: Transform) -> Option<Shader<'static>> {
    match cf {
        ColorFill::Solid(_) => None,
        ColorFill::Linear { coords, dir, stops } => {
            let [x0, y0, x1, y1] = coords.unwrap_or_else(|| dir_coords_for_rect(dir, bounds.0, bounds.1, bounds.2, bounds.3));
            let sk_stops: Vec<GradientStop> = stops
                .iter()
                .map(|&(pos, col)| GradientStop::new(pos, to_sk_color(col, alpha_mul)))
                .collect();
            LinearGradient::new(
                Point::from_xy(x0, y0),
                Point::from_xy(x1, y1),
                sk_stops,
                SpreadMode::Pad,
                xf,
            )
        }
        ColorFill::Radial { center_r, stops } => {
            let [cx, cy, rad] = center_r.unwrap_or_else(|| {
                let cx = (bounds.0 + bounds.2) * 0.5;
                let cy = (bounds.1 + bounds.3) * 0.5;
                let r = ((bounds.2 - bounds.0).max(bounds.3 - bounds.1) * 0.5).max(1.0);
                [cx, cy, r]
            });
            let sk_stops: Vec<GradientStop> = stops
                .iter()
                .map(|&(pos, col)| GradientStop::new(pos, to_sk_color(col, alpha_mul)))
                .collect();
            RadialGradient::new(
                Point::from_xy(cx, cy),
                Point::from_xy(cx, cy),
                rad.max(0.5),
                sk_stops,
                SpreadMode::Pad,
                xf,
            )
        }
    }
}

// ============================================================================
// 7. TEXCANVAS IMPLEMENTATION (DRAW, BEVEL, CRACK, BRUSH, BLADE, SCATTER, BAKE)
// ============================================================================

impl TexCanvas {
    pub fn new(
        name: &str,
        width: u32,
        height: u32,
        tile: bool,
        bg: [f32; 4],
        bg_height: f32,
        bg_rough: f32,
        bg_metallic: f32,
        bg_emissive: [f32; 3],
    ) -> Result<Self, String> {
        let w = width.clamp(MIN_TEX_SIZE, MAX_TEX_SIZE);
        let h = height.clamp(MIN_TEX_SIZE, MAX_TEX_SIZE);
        let base = TexLayer::new(w, h, bg, bg_height, bg_rough, bg_metallic, bg_emissive, 1.0)?;
        let n = (w as usize) * (h as usize);
        Ok(Self {
            name: name.to_string(),
            width: w,
            height: h,
            tile,
            base,
            layer_stack: Vec::new(),
            transform_stack: vec![Transform::identity()],
            clip_stack: Vec::new(),
            dirty: true,
            bake_gen: 0,
            registered_gen: 0,
            has_external_normal: false,
            normal_strength: 2.5,
            normal_format: NormalFormat::OpenGL,
            last_smooth_height: 1,
            last_ao_strength: 0.55,
            last_ao_radius: 5,
            last_ao_to_albedo: 0.0,
            last_micro_grain: 0.0,
            last_alpha_bleed: 8,
            baked_albedo: vec![0; n * 4],
            baked_normal: vec![128; n * 4],
            baked_normal_xyz: vec![[0.0, 0.0, 1.0]; n],
            baked_height: vec![bg_height; n],
            baked_ao: vec![1.0; n],
            baked_orm: vec![255; n * 4],
            baked_emissive: vec![0; n * 4],
            has_emissive: bg_emissive[0] > 0.005 || bg_emissive[1] > 0.005 || bg_emissive[2] > 0.005,
            has_alpha: bg[3] < 0.99,
            seam_error_albedo: 0.0,
            seam_error_height: 0.0,
            mesh_curvature: vec![0.5; n],
            mesh_grad_y: vec![0.5; n],
            mesh_thickness: vec![0.5; n],
            zone_masks: std::collections::BTreeMap::new(),
            active_zone_mask: String::new(),
            has_mesh_bake: false,
        })
    }

    pub fn from_loaded_image(name: &str, w: u32, h: u32, rgba: &[u8], tile: bool, channel: &str) -> Result<Self, String> {
        let cw = w.clamp(MIN_TEX_SIZE, MAX_TEX_SIZE);
        let ch = h.clamp(MIN_TEX_SIZE, MAX_TEX_SIZE);
        let mut canvas = Self::new(name, cw, ch, tile, [0.0, 0.0, 0.0, 0.0], 0.5, 0.72, 0.0, [0.0; 3])?;
        canvas.load_channel_rgba(w, h, rgba, channel)?;
        Ok(canvas)
    }

    pub fn load_channel_rgba(&mut self, src_w: u32, src_h: u32, rgba: &[u8], channel: &str) -> Result<(), String> {
        let w = self.width as usize;
        let h = self.height as usize;
        let resized = if src_w != self.width || src_h != self.height {
            resize_rgba_bilinear(rgba, src_w, src_h, self.width, self.height)
        } else {
            rgba.to_vec()
        };
        if resized.len() < w * h * 4 {
            return Err("image buffer too small".into());
        }
        let ch = channel.trim().to_ascii_lowercase();
        let mut saw_alpha = false;
        let mut saw_emissive = false;
        let mut clear_ext_normal = false;
        if ch == "normal" {
            let mut nrm = resized;
            let mut xyz = vec![[0.0f32, 0.0, 1.0]; w * h];
            let y_sign = match self.normal_format {
                NormalFormat::OpenGL => -1.0f32,
                NormalFormat::DirectX => 1.0f32,
            };
            for i in 0..(w * h) {
                let o = i * 4;
                nrm[o + 3] = 255;
                let nx = nrm[o] as f32 / 127.5 - 1.0;
                let ny = nrm[o + 1] as f32 / 127.5 - 1.0;
                let nz = (nrm[o + 2] as f32 / 127.5 - 1.0).max(0.05);
                let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                xyz[i] = [nx * inv, ny * y_sign * inv, nz * inv];
            }
            self.baked_normal = nrm;
            self.baked_normal_xyz = xyz;
            self.has_external_normal = true;
            self.dirty = true;
            return Ok(());
        }
        {
            let layer = self.active_layer_mut();
            match ch.as_str() {
                "albedo" | "color" | "base_color" | "" => {
                    let dst = layer.albedo.data_mut();
                    for i in 0..(w * h) {
                        let o = i * 4;
                        let r = resized[o] as f32 / 255.0;
                        let g = resized[o + 1] as f32 / 255.0;
                        let b = resized[o + 2] as f32 / 255.0;
                        let a = resized[o + 3] as f32 / 255.0;
                        if resized[o + 3] < 254 { saw_alpha = true; }
                        let pm = to_premul_u8(r, g, b, a);
                        dst[o] = pm.red();
                        dst[o + 1] = pm.green();
                        dst[o + 2] = pm.blue();
                        dst[o + 3] = pm.alpha();
                    }
                }
                "height" | "bump" => {
                    for i in 0..(w * h) {
                        let o = i * 4;
                        layer.height[i] = (0.2126 * resized[o] as f32 + 0.7152 * resized[o + 1] as f32 + 0.0722 * resized[o + 2] as f32) / 255.0;
                        layer.h_mask[i] = 1.0;
                    }
                    clear_ext_normal = true;
                }
                "rough" | "roughness" => {
                    for i in 0..(w * h) {
                        layer.rough[i] = resized[i * 4 + 1] as f32 / 255.0;
                        layer.r_mask[i] = 1.0;
                    }
                }
                "metallic" | "metal" => {
                    for i in 0..(w * h) {
                        layer.metallic[i] = resized[i * 4 + 2] as f32 / 255.0;
                        layer.m_mask[i] = 1.0;
                    }
                }
                "orm" | "mr" | "metallic_roughness" => {
                    // glTF metallicRoughness maps leave R=0 when occlusion isn't packed; default all-zero R to AO=1.0!
                    let r_all_zero = (0..(w * h)).all(|i| resized[i * 4] == 0);
                    for i in 0..(w * h) {
                        let o = i * 4;
                        layer.ao[i] = if r_all_zero { 1.0 } else { resized[o] as f32 / 255.0 };
                        layer.rough[i] = resized[o + 1] as f32 / 255.0;
                        layer.metallic[i] = resized[o + 2] as f32 / 255.0;
                        layer.ao_mask[i] = 1.0;
                        layer.r_mask[i] = 1.0;
                        layer.m_mask[i] = 1.0;
                    }
                }
                "ao" => {
                    for i in 0..(w * h) {
                        layer.ao[i] = resized[i * 4] as f32 / 255.0;
                        layer.ao_mask[i] = 1.0;
                    }
                }
                "emissive" => {
                    for i in 0..(w * h) {
                        let o = i * 4;
                        let er = resized[o] as f32 / 255.0;
                        let eg = resized[o + 1] as f32 / 255.0;
                        let eb = resized[o + 2] as f32 / 255.0;
                        if er > 1e-3 || eg > 1e-3 || eb > 1e-3 { saw_emissive = true; }
                        layer.emissive[i] = [er, eg, eb];
                        layer.e_mask[i] = 1.0;
                    }
                }
                other => return Err(format!("unknown texture channel '{other}'")),
            }
        }
        if saw_alpha { self.has_alpha = true; }
        if saw_emissive { self.has_emissive = true; }
        if clear_ext_normal { self.has_external_normal = false; }
        self.dirty = true;
        Ok(())
    }

    #[inline]
    fn active_layer_mut(&mut self) -> &mut TexLayer {
        self.layer_stack.last_mut().unwrap_or(&mut self.base)
    }

    #[inline]
    fn active_layer(&self) -> &TexLayer {
        self.layer_stack.last().unwrap_or(&self.base)
    }

    #[inline]
    fn current_transform(&self) -> Transform {
        self.transform_stack.last().copied().unwrap_or_else(Transform::identity)
    }

    pub fn push_transform(&mut self, tx: f32, ty: f32, rot_deg: f32, sx: f32, sy: f32) {
        let cur = self.current_transform();
        let mut t = Transform::identity();
        if sx != 1.0 || sy != 1.0 {
            t = t.post_scale(sx, sy);
        }
        if rot_deg.abs() > 1e-6 {
            t = t.post_rotate(rot_deg);
        }
        if tx != 0.0 || ty != 0.0 {
            t = t.post_translate(tx, ty);
        }
        self.transform_stack.push(cur.pre_concat(t));
    }

    pub fn pop_transform(&mut self) {
        if self.transform_stack.len() > 1 {
            self.transform_stack.pop();
        }
    }

    pub fn reset_transform(&mut self) {
        self.transform_stack.clear();
        self.transform_stack.push(Transform::identity());
    }

    pub fn layer_begin(&mut self) -> Result<(), String> {
        if self.layer_stack.len() >= 16 {
            return Err("max layer stack depth (16) reached".into());
        }
        let parent = self.active_layer();
        let l = TexLayer::new(self.width, self.height, [0.0, 0.0, 0.0, 0.0], 0.0, 0.0, 0.0, [0.0; 3], 1.0)?;
        let _ = parent;
        self.layer_stack.push(l);
        Ok(())
    }

    pub fn layer_end(&mut self, opacity: f32, blend: BlendMode, blur: f32) -> Result<(), String> {
        let mut top = self.layer_stack.pop().ok_or_else(|| "no active layer to end".to_string())?;
        let op = opacity.clamp(0.0, 1.0);
        let tile = self.tile;
        let w = self.width;
        let h = self.height;
        let blur_masked = |vals: &mut [f32], mask: &mut [f32]| {
            if !mask.iter().any(|&m| m > 1e-4) { return; }
            for i in 0..vals.len() { vals[i] *= mask[i]; }
            blur_f32(vals, w, h, blur, tile);
            blur_f32(mask, w, h, blur, tile);
            for i in 0..vals.len() {
                if mask[i] > 1e-4 { vals[i] = (vals[i] / mask[i]).clamp(0.0, 1.0); } else { vals[i] = 0.0; }
            }
        };
        if blur > 0.15 {
            blur_pixmap(&mut top.albedo, blur, tile);
            blur_masked(&mut top.height, &mut top.h_mask);
            blur_masked(&mut top.rough, &mut top.r_mask);
            blur_masked(&mut top.metallic, &mut top.m_mask);
            blur_masked(&mut top.ao, &mut top.ao_mask);
            if top.e_mask.iter().any(|&m| m > 1e-4) {
                let n = top.emissive.len();
                let mut er = vec![0.0f32; n];
                let mut eg = vec![0.0f32; n];
                let mut eb = vec![0.0f32; n];
                for i in 0..n {
                    let m = top.e_mask[i];
                    er[i] = top.emissive[i][0] * m;
                    eg[i] = top.emissive[i][1] * m;
                    eb[i] = top.emissive[i][2] * m;
                }
                blur_f32(&mut er, w, h, blur, tile);
                blur_f32(&mut eg, w, h, blur, tile);
                blur_f32(&mut eb, w, h, blur, tile);
                blur_f32(&mut top.e_mask, w, h, blur, tile);
                for i in 0..n {
                    let m = top.e_mask[i];
                    if m > 1e-4 {
                        top.emissive[i] = [er[i] / m, eg[i] / m, eb[i] / m];
                    }
                }
            }
        }
        let clip_clone = self.clip_stack.last().cloned();
        let is_dst_temp = !self.layer_stack.is_empty();
        let mut wrote_height = false;
        let dst = self.active_layer_mut();
        dst.albedo.draw_pixmap(
            0,
            0,
            top.albedo.as_ref(),
            &PixmapPaint { opacity: op, blend_mode: blend, quality: FilterQuality::Nearest },
            Transform::identity(),
            clip_clone.as_ref(),
        );
        let mask_data = clip_clone.as_ref().map(|m| m.data());
        for i in 0..dst.height.len() {
            let cm = mask_data.map(|md| md[i] as f32 / 255.0).unwrap_or(1.0) * op;
            if cm <= 1e-4 { continue; }
            let ch = (top.h_mask[i] * cm).clamp(0.0, 1.0);
            if ch > 1e-4 {
                dst.height[i] += (top.height[i] - dst.height[i]) * ch;
                if is_dst_temp { dst.h_mask[i] = dst.h_mask[i].max(ch); }
                wrote_height = true;
            }
            let cr = (top.r_mask[i] * cm).clamp(0.0, 1.0);
            if cr > 1e-4 {
                dst.rough[i] += (top.rough[i] - dst.rough[i]) * cr;
                if is_dst_temp { dst.r_mask[i] = dst.r_mask[i].max(cr); }
            }
            let cme = (top.m_mask[i] * cm).clamp(0.0, 1.0);
            if cme > 1e-4 {
                dst.metallic[i] += (top.metallic[i] - dst.metallic[i]) * cme;
                if is_dst_temp { dst.m_mask[i] = dst.m_mask[i].max(cme); }
            }
            let cao = (top.ao_mask[i] * cm).clamp(0.0, 1.0);
            if cao > 1e-4 {
                dst.ao[i] += (top.ao[i] - dst.ao[i]) * cao;
                if is_dst_temp { dst.ao_mask[i] = dst.ao_mask[i].max(cao); }
            }
            let ce = (top.e_mask[i] * cm).clamp(0.0, 1.0);
            if ce > 1e-4 {
                dst.emissive[i][0] += (top.emissive[i][0] - dst.emissive[i][0]) * ce;
                dst.emissive[i][1] += (top.emissive[i][1] - dst.emissive[i][1]) * ce;
                dst.emissive[i][2] += (top.emissive[i][2] - dst.emissive[i][2]) * ce;
                if is_dst_temp { dst.e_mask[i] = dst.e_mask[i].max(ce); }
            }
        }
        if wrote_height { self.has_external_normal = false; }
        self.dirty = true;
        Ok(())
    }

    pub fn push_clip_path(&mut self, path: &SkPath) -> Result<(), String> {
        let mut mask = Mask::new(self.width, self.height).ok_or("failed to allocate clip mask")?;
        let xf = self.current_transform();
        let offsets = self.tile_offsets_for_path(path, xf, 2.0);
        for (ox, oy) in offsets {
            let t = xf.post_translate(ox, oy);
            mask.fill_path(path, FillRule::Winding, true, t);
        }
        if let Some(prev) = self.clip_stack.last() {
            let pdata = prev.data();
            let mdata = mask.data_mut();
            for i in 0..mdata.len() {
                mdata[i] = ((mdata[i] as u16 * pdata[i] as u16 + 127) / 255) as u8;
            }
        }
        self.clip_stack.push(mask);
        Ok(())
    }

    pub fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    pub fn clear_clip(&mut self) {
        self.clip_stack.clear();
    }

    fn tile_offsets_for_path(&self, path: &SkPath, xf: Transform, pad: f32) -> Vec<(f32, f32)> {
        if !self.tile {
            return vec![(0.0, 0.0)];
        }
        let b = path.bounds();
        let mut corners = [
            Point::from_xy(b.left(), b.top()),
            Point::from_xy(b.right(), b.top()),
            Point::from_xy(b.right(), b.bottom()),
            Point::from_xy(b.left(), b.bottom()),
        ];
        xf.map_points(&mut corners);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in corners {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        min_x -= pad; min_y -= pad;
        max_x += pad; max_y += pad;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let mut out = Vec::with_capacity(9);
        for oy_i in -1..=1 {
            let oy = oy_i as f32 * hf;
            if max_y + oy < 0.0 || min_y + oy > hf {
                continue;
            }
            for ox_i in -1..=1 {
                let ox = ox_i as f32 * wf;
                if max_x + ox < 0.0 || min_x + ox > wf {
                    continue;
                }
                out.push((ox, oy));
            }
        }
        if out.is_empty() {
            out.push((0.0, 0.0));
        }
        out
    }

    /// Unified multi-channel path rasterizer: draws shadow, albedo fill/stroke, and
    /// synchronized F32 Height/Roughness/Metallic/Emissive/AO with automatic 3x3 tiling!
    pub fn draw_path_multi(&mut self, path: &SkPath, style: &DrawStyle) {
        let xf = self.current_transform();
        let b = path.bounds();
        let local_bounds = (b.left(), b.top(), b.right(), b.bottom());
        let sw = style.stroke.as_ref().map(|s| s.width).unwrap_or(0.0);
        let shadow_pad = style.shadow.as_ref().map(|s| s.dx.abs().max(s.dy.abs()) + s.blur * 3.0).unwrap_or(0.0);
        let pad = sw + style.blur * 3.0 + shadow_pad + 2.0;
        let offsets = self.tile_offsets_for_path(path, xf, pad);
        let w = self.width;
        let h = self.height;
        let tile = self.tile;
        let clip_clone = self.clip_stack.last().cloned();
        let blend = style.blend.unwrap_or(BlendMode::SourceOver);

        let build_sk_stroke = |sp: &StrokeSpec| -> Stroke {
            let mut st = Stroke {
                width: sp.width,
                line_cap: sp.cap,
                line_join: sp.join,
                ..Stroke::default()
            };
            if sp.dash.len() >= 2 {
                st.dash = StrokeDash::new(sp.dash.clone(), 0.0);
            }
            st
        };

        // 1) Optional Drop Shadow (rendered first underneath shape on Albedo!)
        if let Some(ref sh) = style.shadow {
            if let Some(mut spm) = Pixmap::new(w, h) {
                let mut spaint = Paint::default();
                spaint.anti_alias = true;
                spaint.set_color(to_sk_color(sh.color, sh.alpha * style.alpha));
                for &(ox, oy) in &offsets {
                    let t = xf.post_translate(ox + sh.dx, oy + sh.dy);
                    if style.stroke_only {
                        if let Some(ref st) = style.stroke {
                            spm.stroke_path(path, &spaint, &build_sk_stroke(st), t, None);
                        }
                    } else {
                        spm.fill_path(path, &spaint, FillRule::Winding, t, None);
                    }
                }
                if sh.blur > 0.15 {
                    blur_pixmap(&mut spm, sh.blur, tile);
                }
                let dst = self.active_layer_mut();
                dst.albedo.draw_pixmap(
                    0,
                    0,
                    spm.as_ref(),
                    &PixmapPaint { opacity: 1.0, blend_mode: BlendMode::SourceOver, quality: FilterQuality::Nearest },
                    Transform::identity(),
                    clip_clone.as_ref(),
                );
            }
        }

        // 2) Albedo Fill + Stroke (with optional per-draw blur!)
        let has_albedo = style.fill.is_some() || style.stroke.is_some();
        if has_albedo {
            if style.blur > 0.15 {
                if let Some(mut tmp) = Pixmap::new(w, h) {
                    if let Some(ref fill) = style.fill {
                        if !style.stroke_only {
                            let mut paint = Paint::default();
                            paint.anti_alias = true;
                            for &(ox, oy) in &offsets {
                                let t = xf.post_translate(ox, oy);
                                match fill {
                                    ColorFill::Solid(c) => paint.set_color(to_sk_color(*c, style.alpha)),
                                    _ => {
                                        // tiny-skia applies `t` to paint.shader automatically inside fill_path!
                                        if let Some(sh) = build_shader(fill, style.alpha, local_bounds, Transform::identity()) {
                                            paint.shader = sh;
                                        }
                                    }
                                }
                                tmp.fill_path(path, &paint, FillRule::Winding, t, None);
                            }
                        }
                    }
                    if let Some(ref sp) = style.stroke {
                        let mut paint = Paint::default();
                        paint.anti_alias = true;
                        paint.set_color(to_sk_color(sp.color, style.alpha));
                        let st = build_sk_stroke(sp);
                        for &(ox, oy) in &offsets {
                            tmp.stroke_path(path, &paint, &st, xf.post_translate(ox, oy), None);
                        }
                    }
                    blur_pixmap(&mut tmp, style.blur, tile);
                    let dst = self.active_layer_mut();
                    dst.albedo.draw_pixmap(
                        0,
                        0,
                        tmp.as_ref(),
                        &PixmapPaint { opacity: 1.0, blend_mode: blend, quality: FilterQuality::Nearest },
                        Transform::identity(),
                        clip_clone.as_ref(),
                    );
                }
            } else {
                let dst = self.active_layer_mut();
                if let Some(ref fill) = style.fill {
                    if !style.stroke_only {
                        let mut paint = Paint::default();
                        paint.anti_alias = true;
                        paint.blend_mode = blend;
                        for &(ox, oy) in &offsets {
                            let t = xf.post_translate(ox, oy);
                            match fill {
                                ColorFill::Solid(c) => paint.set_color(to_sk_color(*c, style.alpha)),
                                _ => {
                                    // tiny-skia applies `t` to paint.shader automatically inside fill_path!
                                    if let Some(sh) = build_shader(fill, style.alpha, local_bounds, Transform::identity()) {
                                        paint.shader = sh;
                                    }
                                }
                            }
                            dst.albedo.fill_path(path, &paint, FillRule::Winding, t, clip_clone.as_ref());
                        }
                    }
                }
                if let Some(ref sp) = style.stroke {
                    let mut paint = Paint::default();
                    paint.anti_alias = true;
                    paint.blend_mode = blend;
                    paint.set_color(to_sk_color(sp.color, style.alpha));
                    let st = build_sk_stroke(sp);
                    for &(ox, oy) in &offsets {
                        dst.albedo.stroke_path(path, &paint, &st, xf.post_translate(ox, oy), clip_clone.as_ref());
                    }
                }
            }
        }

        // 3) Synchronized PBR Channels (Height F32, Roughness F32, Metallic F32, Emissive RGB, AO F32)
        let has_pbr = style.height.is_some()
            || style.rough.is_some()
            || style.metallic.is_some()
            || style.emissive.is_some()
            || style.ao.is_some();
        if has_pbr {
            if style.height.is_some() {
                self.has_external_normal = false;
            }
            let use_stroke_cov = style.stroke_only || (style.fill.is_none() && style.stroke.is_some());
            let need_grad_eval = matches!(style.height, Some(ScalarFill::Linear { .. } | ScalarFill::Radial { .. }))
                || matches!(style.rough, Some(ScalarFill::Linear { .. } | ScalarFill::Radial { .. }))
                || matches!(style.metallic, Some(ScalarFill::Linear { .. } | ScalarFill::Radial { .. }));
            let h_blend = style.height_blend.unwrap_or(ScalarBlend::Replace);

            // Rasterize coverage per tile offset if gradient-evaluated so local coords match each wrapped copy!
            let is_temp_layer = !self.layer_stack.is_empty();
            let wu = w as usize;
            let hu = h as usize;
            let iter_groups: Vec<Vec<(f32, f32)>> = if need_grad_eval {
                offsets.iter().map(|&o| vec![o]).collect()
            } else {
                vec![offsets]
            };

            for group in iter_groups {
                let Some(mut cov_pm) = Pixmap::new(w, h) else { continue };
                let mut cp = Paint::default();
                cp.anti_alias = true;
                cp.set_color(Color::WHITE);
                for &(ox, oy) in &group {
                    let t = xf.post_translate(ox, oy);
                    if use_stroke_cov {
                        if let Some(ref st) = style.stroke {
                            cov_pm.stroke_path(path, &cp, &build_sk_stroke(st), t, None);
                        }
                    } else {
                        cov_pm.fill_path(path, &cp, FillRule::Winding, t, None);
                    }
                }
                let mut cov = vec![0.0f32; wu * hu];
                let cdata = cov_pm.data();
                for i in 0..(wu * hu) {
                    cov[i] = cdata[i * 4 + 3] as f32 / 255.0;
                }
                if style.blur > 0.15 {
                    blur_f32(&mut cov, w, h, style.blur, tile);
                }
                let clip_data = clip_clone.as_ref().map(|m| m.data());
                let (ox0, oy0) = group[0];
                let inv_xf = xf.post_translate(ox0, oy0).invert().unwrap_or_else(Transform::identity);
                let dst = self.active_layer_mut();

                for py in 0..hu {
                    let row = py * wu;
                    for px in 0..wu {
                        let i = row + px;
                        let mut c = cov[i];
                        if c <= 1e-4 {
                            continue;
                        }
                        if let Some(cd) = clip_data {
                            c *= cd[i] as f32 / 255.0;
                            if c <= 1e-4 {
                                continue;
                            }
                        }
                        let (lx, ly) = if need_grad_eval {
                            let mut pt = Point::from_xy(px as f32 + 0.5, py as f32 + 0.5);
                            inv_xf.map_point(&mut pt);
                            (pt.x, pt.y)
                        } else {
                            (0.0, 0.0)
                        };
                        if let Some(ref hf) = style.height {
                            let hv = eval_scalar_fill(hf, lx, ly, local_bounds).clamp(0.0, 1.0);
                            dst.height[i] = h_blend.apply(dst.height[i], hv, c * style.height_alpha);
                            if is_temp_layer { dst.h_mask[i] = dst.h_mask[i].max(c * style.height_alpha); }
                        }
                        if let Some(ref rf) = style.rough {
                            let rv = eval_scalar_fill(rf, lx, ly, local_bounds).clamp(0.0, 1.0);
                            dst.rough[i] += (rv - dst.rough[i]) * (c * style.rough_alpha);
                            if is_temp_layer { dst.r_mask[i] = dst.r_mask[i].max(c * style.rough_alpha); }
                        }
                        if let Some(ref mf) = style.metallic {
                            let mv = eval_scalar_fill(mf, lx, ly, local_bounds).clamp(0.0, 1.0);
                            dst.metallic[i] += (mv - dst.metallic[i]) * (c * style.metallic_alpha);
                            if is_temp_layer { dst.m_mask[i] = dst.m_mask[i].max(c * style.metallic_alpha); }
                        }
                        if let Some(em) = style.emissive {
                            let ea = c * style.emissive_alpha;
                            dst.emissive[i][0] += (em[0] - dst.emissive[i][0]) * ea;
                            dst.emissive[i][1] += (em[1] - dst.emissive[i][1]) * ea;
                            dst.emissive[i][2] += (em[2] - dst.emissive[i][2]) * ea;
                            if is_temp_layer { dst.e_mask[i] = dst.e_mask[i].max(ea); }
                        }
                        if let Some(ref af) = style.ao {
                            let av = eval_scalar_fill(af, lx, ly, local_bounds).clamp(0.0, 1.0);
                            dst.ao[i] += (av - dst.ao[i]) * (c * style.ao_alpha);
                            if is_temp_layer { dst.ao_mask[i] = dst.ao_mask[i].max(c * style.ao_alpha); }
                        }
                    }
                }
            }
        }
        self.dirty = true;
    }

    /// Polygon with optional ZBrush-style smooth concentric bevel rings in F32 Height + worn-edge Albedo highlight!
    pub fn draw_poly(
        &mut self,
        pts: &[[f32; 2]],
        style: &DrawStyle,
        bevel: f32,
        bevel_steps: u32,
        bevel_edge_h: f32,
        bevel_highlight: Option<([f32; 4], f32)>,
        tilt: Option<[f32; 2]>,
    ) -> Result<(), String> {
        let path = poly_to_path(pts)?;
        if bevel <= 0.1 {
            self.draw_path_multi(&path, style);
            return Ok(());
        }
        // 1) Draw albedo, shadow, roughness, metallic, emissive without height first
        let mut no_h = style.clone();
        no_h.height = None;
        self.draw_path_multi(&path, &no_h);

        // 2) Compute centroid and render smooth convex concentric bevel rings into F32 Height!
        let (mut cx, mut cy) = (0.0f32, 0.0f32);
        for p in pts { cx += p[0]; cy += p[1]; }
        cx /= pts.len() as f32;
        cy /= pts.len() as f32;
        let steps = bevel_steps.clamp(3, 16);
        let h_top = match style.height {
            Some(ScalarFill::Const(v)) => v,
            _ => 0.85,
        };
        let h_edge = bevel_edge_h.clamp(0.0, h_top);
        let mut h_style = DrawStyle::default();
        h_style.alpha = 1.0;
        h_style.height_alpha = style.height_alpha;
        // Concentric bevel rings must never compound Add/Sub/Mul across 10 nested rings!
        h_style.height_blend = Some(if matches!(style.height_blend, Some(ScalarBlend::Max)) {
            ScalarBlend::Max
        } else {
            ScalarBlend::Replace
        });

        for st in 0..=steps {
            let t = st as f32 / steps as f32;
            let curve = 1.0 - (1.0 - t).powf(1.85);
            let hv = h_edge + (h_top - h_edge) * curve;
            let ring = shrink_poly(pts, cx, cy, t * bevel);
            if let Ok(rp) = poly_to_path(&ring) {
                h_style.height = Some(ScalarFill::Const(hv));
                self.draw_path_multi(&rp, &h_style);
            }
        }
        // Optional subtle planar tilt across inner plateau (like hand-laid stone slabs!)
        if let Some([tx, ty]) = tilt {
            let inner = shrink_poly(pts, cx, cy, bevel * 0.9);
            if let Ok(ip) = poly_to_path(&inner) {
                let b = ip.bounds();
                let w = (b.right() - b.left()).max(1.0);
                let h = (b.bottom() - b.top()).max(1.0);
                let mut t_style = DrawStyle::default();
                t_style.alpha = 1.0;
                t_style.height_alpha = 0.65;
                t_style.height = Some(ScalarFill::Linear {
                    coords: Some([cx - w * tx, cy - h * ty, cx + w * tx, cy + h * ty]),
                    dir: "v".into(),
                    stops: vec![(0.0, (h_top + 0.06).min(0.99)), (1.0, (h_top - 0.06).max(0.05))],
                });
                self.draw_path_multi(&ip, &t_style);
            }
        }
        // Optional worn-edge highlight ring on Albedo
        if let Some((col, width)) = bevel_highlight {
            let inner = shrink_poly(pts, cx, cy, bevel * 0.85);
            if let Ok(ip) = poly_to_path(&inner) {
                let mut hl = DrawStyle::default();
                hl.alpha = col[3];
                hl.blur = 1.8;
                hl.stroke_only = true;
                hl.stroke = Some(StrokeSpec {
                    color: [col[0], col[1], col[2], 1.0],
                    width: width.max(1.0),
                    cap: LineCap::Round,
                    join: LineJoin::Round,
                    dash: Vec::new(),
                });
                self.draw_path_multi(&ip, &hl);
            }
        }
        Ok(())
    }

    /// Tapered polygonal V-groove fracture (sharp tip, zero blunt sausage ends!).
    pub fn draw_crack(
        &mut self,
        pts: &[[f32; 2]],
        w_start: f32,
        w_end: f32,
        color: [f32; 4],
        depth: f32,
        rough: f32,
    ) -> Result<(), String> {
        // Deduplicate consecutive identical points so zero-length segments never pinch the crack!
        let mut clean: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
        for &p in pts {
            if clean.last().map(|&q| (p[0] - q[0]).hypot(p[1] - q[1]) > 1e-4).unwrap_or(true) {
                clean.push(p);
            }
        }
        if clean.len() < 2 {
            return Err("tex_crack requires at least 2 distinct points".into());
        }
        let pts = &clean[..];
        let build_wedge = |s_w: f32, e_w: f32| -> Vec<[f32; 2]> {
            let mut left = Vec::with_capacity(pts.len());
            let mut right = Vec::with_capacity(pts.len());
            let last = (pts.len() - 1) as f32;
            for i in 0..pts.len() {
                let t = i as f32 / last;
                let hw = (s_w + (e_w - s_w) * t.powf(0.85)) * 0.5;
                let p0 = pts[i.saturating_sub(1)];
                let p1 = pts[(i + 1).min(pts.len() - 1)];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = dx.hypot(dy).max(1e-5);
                let nx = -dy / len;
                let ny = dx / len;
                left.push([pts[i][0] + nx * hw, pts[i][1] + ny * hw]);
                right.push([pts[i][0] - nx * hw, pts[i][1] - ny * hw]);
            }
            right.reverse();
            left.extend(right);
            left
        };

        let outer = poly_to_path(&build_wedge(w_start * 2.3, w_end * 1.8))?;
        let inner = poly_to_path(&build_wedge(w_start, w_end))?;

        // 1) Outer V-wall: subtle Albedo halo + smooth blurred V slope in Height + matte Roughness
        let mut s_outer = DrawStyle::default();
        s_outer.alpha = 1.0;
        s_outer.blur = 1.4;
        s_outer.fill = Some(ColorFill::Solid([color[0], color[1], color[2], color[3] * 0.30]));
        s_outer.height = Some(ScalarFill::Const((depth * 0.55).clamp(0.0, 1.0)));
        s_outer.height_blend = Some(ScalarBlend::Sub);
        s_outer.height_alpha = 0.65;
        s_outer.rough = Some(ScalarFill::Const(rough.clamp(0.0, 1.0)));
        s_outer.rough_alpha = 0.9;
        self.draw_path_multi(&outer, &s_outer);

        // 2) Sharp inner groove
        let mut s_inner = DrawStyle::default();
        s_inner.alpha = 1.0;
        s_inner.fill = Some(ColorFill::Solid(color));
        s_inner.height = Some(ScalarFill::Const(depth.clamp(0.0, 1.0)));
        s_inner.height_blend = Some(ScalarBlend::Sub);
        s_inner.height_alpha = 0.95;
        self.draw_path_multi(&inner, &s_inner);
        Ok(())
    }

    /// Painterly tapered organic gouache brushstroke.
    pub fn draw_brush(&mut self, x: f32, y: f32, len: f32, wid: f32, angle_deg: f32, style: &DrawStyle) {
        let mut pb = PathBuilder::new();
        let hl = len * 0.5;
        let hw = wid * 0.5;
        pb.move_to(-hl, -hw * 0.72);
        pb.quad_to(0.0, -hw * 1.24, hl, -hw * 0.60);
        pb.quad_to(hl * 1.16, 0.0, hl * 0.96, hw * 0.72);
        pb.quad_to(0.0, hw * 1.16, -hl * 0.96, hw * 0.68);
        pb.quad_to(-hl * 1.12, 0.0, -hl, -hw * 0.72);
        pb.close();
        if let Some(p) = pb.finish() {
            self.push_transform(x, y, angle_deg, 1.0, 1.0);
            self.draw_path_multi(&p, style);
            self.pop_transform();
        }
    }

    /// Curved tapered grass/fur/feather blade with central 3D ridge crest.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_blade(
        &mut self,
        x: f32, y: f32, len: f32, wid: f32, angle_deg: f32, bend: f32,
        c0: [f32; 4], c1: [f32; 4], c2: [f32; 4],
        h0: f32, h1: f32, rough: f32, shadow: Option<ShadowSpec>,
    ) {
        let rad = angle_deg.to_radians();
        let ex = x + rad.cos() * len;
        let ey = y + rad.sin() * len;
        let nx = -rad.sin();
        let ny = rad.cos();
        let cx = x + rad.cos() * len * 0.52 + nx * bend;
        let cy = y + rad.sin() * len * 0.52 + ny * bend;

        let build = |w_mul: f32| -> Option<SkPath> {
            let bw = wid * 0.5 * w_mul;
            let mw = wid * 0.36 * w_mul;
            let mut pb = PathBuilder::new();
            pb.move_to(x + nx * bw, y + ny * bw);
            pb.quad_to(cx + nx * mw, cy + ny * mw, ex, ey);
            pb.quad_to(cx - nx * mw, cy - ny * mw, x - nx * bw, y - ny * bw);
            pb.close();
            pb.finish()
        };
        if let Some(p) = build(1.0) {
            let mut st = DrawStyle::default();
            st.alpha = 1.0;
            st.shadow = shadow;
            st.fill = Some(ColorFill::Linear {
                coords: Some([x, y, ex, ey]),
                dir: "v".into(),
                stops: vec![(0.0, c0), (0.52, c1), (1.0, c2)],
            });
            st.height = Some(ScalarFill::Linear {
                coords: Some([x, y, ex, ey]),
                dir: "v".into(),
                stops: vec![(0.0, h0), (0.7, h0 + (h1 - h0) * 0.82), (1.0, h1)],
            });
            st.height_alpha = 1.0;
            st.rough = Some(ScalarFill::Linear {
                coords: Some([x, y, ex, ey]),
                dir: "v".into(),
                stops: vec![(0.0, (rough + 0.14).clamp(0.1, 0.98)), (1.0, (rough - 0.10).clamp(0.1, 0.98))],
            });
            st.rough_alpha = 1.0;
            self.draw_path_multi(&p, &st);
        }
        // Central 3D ridge crest in Height
        if let Some(ridge) = build(0.45) {
            let mut rs = DrawStyle::default();
            rs.alpha = 1.0;
            rs.height = Some(ScalarFill::Linear {
                coords: Some([x, y, ex, ey]),
                dir: "v".into(),
                stops: vec![(0.0, (h0 + 0.05).min(1.0)), (1.0, (h1 + 0.06).min(1.0))],
            });
            rs.height_alpha = 0.72;
            self.draw_path_multi(&ridge, &rs);
        }
    }

    /// Periodic procedural noise generator writing directly into any channel!
    #[allow(clippy::too_many_arguments)]
    pub fn draw_noise(
        &mut self,
        kind: &str,
        channel: &str,
        freq: f32,
        octaves: u32,
        seed: u32,
        warp_amp: f32,
        warp_freq: f32,
        min_val: f32,
        max_val: f32,
        ramp: &[(f32, [f32; 4])],
        blend: ScalarBlend,
        alpha: f32,
        extra_cols: f32,
        extra_rows: f32,
        mortar: f32,
        preserve_alpha: Option<bool>,
    ) -> Result<bool, String> {
        let wu = self.width as usize;
        let hu = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let k = kind.trim().to_ascii_lowercase();
        let ch = channel.trim().to_ascii_lowercase();
        if !matches!(k.as_str(),
            "fbm" | "perlin" | "value" | "ridged" | "ridge"
            | "voronoi_dist" | "voronoi" | "worley" | "voronoi_edge" | "cellular" | "cracks"
            | "voronoi_cell" | "cells" | "wood" | "weave" | "fabric" | "waves" | "checker" | "bricks" | "brick"
        ) {
            return Err(format!("unknown noise kind '{k}' (use fbm|ridged|voronoi_dist|voronoi_edge|voronoi_cell|wood|weave|waves|checker|bricks)"));
        }
        if !matches!(ch.as_str(), "albedo" | "color" | "height" | "rough" | "roughness" | "metallic" | "metal" | "ao" | "emissive" | "alpha") {
            return Err(format!("unknown channel '{ch}'"));
        }
        if ch == "height" {
            self.has_external_normal = false;
        }
        let clip_clone = self.clip_stack.last().cloned();
        let clip_data = clip_clone.as_ref().map(|m| m.data());
        let is_temp = !self.layer_stack.is_empty();
        let dst = self.active_layer_mut();
        let wave_freq = freq.round().max(1.0);
        let alpha_c = alpha.clamp(0.0, 1.0);
        let k_str = k.as_str();

        let eval_noise = |px: usize, py: usize| -> f32 {
            let u0 = (px as f32 + 0.5) / wf;
            let v0 = (py as f32 + 0.5) / hf;
            let (u, v) = if warp_amp.abs() > 1e-5 {
                let wx = (fbm_tile(u0, v0, warp_freq.max(1.0), 3, seed.wrapping_add(97)) - 0.5) * warp_amp;
                let wy = (fbm_tile(u0, v0, warp_freq.max(1.0), 3, seed.wrapping_add(193)) - 0.5) * warp_amp;
                ((u0 + wx).rem_euclid(1.0), (v0 + wy).rem_euclid(1.0))
            } else {
                (u0, v0)
            };
            match k_str {
                "fbm" | "perlin" | "value" => fbm_tile(u, v, freq, octaves, seed),
                "ridged" | "ridge" => ridged_tile(u, v, freq, octaves, seed),
                "voronoi_dist" | "voronoi" | "worley" => (voronoi_tile(u, v, freq, 0.9, seed).0 / 0.85).clamp(0.0, 1.0),
                "voronoi_edge" | "cellular" | "cracks" => (voronoi_tile(u, v, freq, 0.9, seed).1 * 1.4).clamp(0.0, 1.0),
                "voronoi_cell" | "cells" => voronoi_tile(u, v, freq, 0.9, seed).2,
                "wood" => wood_tile(u, v, freq, extra_rows.max(6.0), warp_amp, seed),
                "weave" | "fabric" => weave_tile(u, v, freq),
                "waves" => ((u * wave_freq * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.7 + ((v * wave_freq * std::f32::consts::TAU).cos() * 0.5 + 0.5) * 0.3,
                "checker" => {
                    let gx = (u * freq.round().max(2.0)).floor() as i32;
                    let gy = (v * freq.round().max(2.0)).floor() as i32;
                    if (gx + gy) & 1 == 0 { 1.0 } else { 0.0 }
                }
                _ => bricks_tile(u, v, extra_cols.max(4.0), extra_rows.max(8.0), mortar, 0.5),
            }
        };

        let threads = tex_threads(wu, hu);
        let rows_per = (hu + threads - 1) / threads;
        let mut used_preserve_alpha = false;

        match ch.as_str() {
            "albedo" | "color" => {
                let data = dst.albedo.data_mut();
                let ramp_has_alpha = ramp.iter().any(|(_, c)| c[3] < 0.999);
                let layer_has_alpha = data.chunks_exact(4).any(|px| px[3] < 250);
                let keep_alpha = preserve_alpha.unwrap_or(layer_has_alpha && !ramp_has_alpha);
                used_preserve_alpha = keep_alpha;
                std::thread::scope(|sc| {
                    for (band_i, band) in data.chunks_mut(rows_per * wu * 4).enumerate() {
                        let y0 = band_i * rows_per;
                        let band_h = band.len() / (wu * 4);
                        sc.spawn(move || {
                            for ly in 0..band_h {
                                let py = y0 + ly;
                                let g_row = py * wu;
                                let l_row = ly * wu;
                                for px in 0..wu {
                                    let mut cov = alpha_c;
                                    if let Some(cd) = clip_data {
                                        cov *= cd[g_row + px] as f32 / 255.0;
                                        if cov <= 1e-4 { continue; }
                                    }
                                    let o = (l_row + px) * 4;
                                    if keep_alpha {
                                        let da = band[o + 3] as f32 / 255.0;
                                        if da <= 1e-4 { continue; }
                                        let n = eval_noise(px, py);
                                        let val = (min_val + (max_val - min_val) * n).clamp(0.0, 1.0);
                                        let c = if !ramp.is_empty() { eval_color_stops(ramp, n) } else { [val, val, val, 1.0] };
                                        let dr = band[o] as f32 / 255.0 / da;
                                        let dg = band[o + 1] as f32 / 255.0 / da;
                                        let db = band[o + 2] as f32 / 255.0 / da;
                                        let sc_a = (cov * c[3]).clamp(0.0, 1.0);
                                        let nr = blend.apply(dr, c[0], sc_a).clamp(0.0, 1.0);
                                        let ng = blend.apply(dg, c[1], sc_a).clamp(0.0, 1.0);
                                        let nb = blend.apply(db, c[2], sc_a).clamp(0.0, 1.0);
                                        let pm = to_premul_u8(nr, ng, nb, da);
                                        band[o] = pm.red(); band[o + 1] = pm.green(); band[o + 2] = pm.blue(); band[o + 3] = pm.alpha();
                                    } else {
                                        let n = eval_noise(px, py);
                                        let val = (min_val + (max_val - min_val) * n).clamp(0.0, 1.0);
                                        let c = if !ramp.is_empty() { eval_color_stops(ramp, n) } else { [val, val, val, 1.0] };
                                        composite_straight_rgba(band, o, c, cov, blend);
                                    }
                                }
                            }
                        });
                    }
                });
            }
            "alpha" => {
                let data = dst.albedo.data_mut();
                std::thread::scope(|sc| {
                    for (band_i, band) in data.chunks_mut(rows_per * wu * 4).enumerate() {
                        let y0 = band_i * rows_per;
                        let band_h = band.len() / (wu * 4);
                        sc.spawn(move || {
                            for ly in 0..band_h {
                                let py = y0 + ly;
                                let g_row = py * wu;
                                let l_row = ly * wu;
                                for px in 0..wu {
                                    let mut cov = alpha_c;
                                    if let Some(cd) = clip_data {
                                        cov *= cd[g_row + px] as f32 / 255.0;
                                        if cov <= 1e-4 { continue; }
                                    }
                                    let n = eval_noise(px, py);
                                    let val = (min_val + (max_val - min_val) * n).clamp(0.0, 1.0);
                                    let o = (l_row + px) * 4;
                                    let da = band[o + 3] as f32 / 255.0;
                                    let (dr, dg, db) = if da > 1e-4 {
                                        (band[o] as f32 / 255.0 / da, band[o + 1] as f32 / 255.0 / da, band[o + 2] as f32 / 255.0 / da)
                                    } else { (1.0, 1.0, 1.0) };
                                    let na = blend.apply(da, val, cov).clamp(0.0, 1.0);
                                    let pm = to_premul_u8(dr, dg, db, na);
                                    band[o] = pm.red(); band[o + 1] = pm.green(); band[o + 2] = pm.blue(); band[o + 3] = pm.alpha();
                                }
                            }
                        });
                    }
                });
            }
            "emissive" => {
                let (em_slice, mask_slice) = (&mut dst.emissive[..], &mut dst.e_mask[..]);
                std::thread::scope(|sc| {
                    for (band_i, (em_b, mk_b)) in em_slice.chunks_mut(rows_per * wu).zip(mask_slice.chunks_mut(rows_per * wu)).enumerate() {
                        let y0 = band_i * rows_per;
                        let band_h = em_b.len() / wu;
                        sc.spawn(move || {
                            for ly in 0..band_h {
                                let py = y0 + ly;
                                let g_row = py * wu;
                                let l_row = ly * wu;
                                for px in 0..wu {
                                    let mut cov = alpha_c;
                                    if let Some(cd) = clip_data {
                                        cov *= cd[g_row + px] as f32 / 255.0;
                                        if cov <= 1e-4 { continue; }
                                    }
                                    let n = eval_noise(px, py);
                                    let val = (min_val + (max_val - min_val) * n).clamp(0.0, 1.0);
                                    let c = if !ramp.is_empty() { eval_color_stops(ramp, n) } else { [val, val, val, 1.0] };
                                    let li = l_row + px;
                                    em_b[li][0] = blend.apply(em_b[li][0], c[0], cov);
                                    em_b[li][1] = blend.apply(em_b[li][1], c[1], cov);
                                    em_b[li][2] = blend.apply(em_b[li][2], c[2], cov);
                                    if is_temp { mk_b[li] = mk_b[li].max(cov); }
                                }
                            }
                        });
                    }
                });
            }
            _ => {
                let (val_slice, mask_slice): (&mut [f32], &mut [f32]) = match ch.as_str() {
                    "height" => (&mut dst.height[..], &mut dst.h_mask[..]),
                    "rough" | "roughness" => (&mut dst.rough[..], &mut dst.r_mask[..]),
                    "metallic" | "metal" => (&mut dst.metallic[..], &mut dst.m_mask[..]),
                    _ => (&mut dst.ao[..], &mut dst.ao_mask[..]),
                };
                std::thread::scope(|sc| {
                    for (band_i, (vb, mb)) in val_slice.chunks_mut(rows_per * wu).zip(mask_slice.chunks_mut(rows_per * wu)).enumerate() {
                        let y0 = band_i * rows_per;
                        let band_h = vb.len() / wu;
                        sc.spawn(move || {
                            for ly in 0..band_h {
                                let py = y0 + ly;
                                let g_row = py * wu;
                                let l_row = ly * wu;
                                for px in 0..wu {
                                    let mut cov = alpha_c;
                                    if let Some(cd) = clip_data {
                                        cov *= cd[g_row + px] as f32 / 255.0;
                                        if cov <= 1e-4 { continue; }
                                    }
                                    let n = eval_noise(px, py);
                                    let val = (min_val + (max_val - min_val) * n).clamp(0.0, 1.0);
                                    let li = l_row + px;
                                    vb[li] = blend.apply(vb[li], val, cov);
                                    if is_temp { mb[li] = mb[li].max(cov); }
                                }
                            }
                        });
                    }
                });
            }
        }
        self.dirty = true;
        Ok(used_preserve_alpha)
    }

    /// Evaluate a fast compiled per-pixel formula shader (`tex_expr`) across all pixels (multi-threaded at >=256px)!
    /// When `channel` is `"albedo"` on a canvas with transparency and `preserve_alpha` is omitted, automatically
    /// preserves existing pixel alpha unless the expression explicitly calls `rgba(...)` or uses `#rrggbbaa`.
    pub fn apply_expr(&mut self, channel: &str, expr_str: &str, blend: ScalarBlend, alpha: f32, preserve_alpha: Option<bool>) -> Result<bool, String> {
        let ast = compile_expr(expr_str)?;
        let ch = channel.trim().to_ascii_lowercase();
        if !matches!(ch.as_str(), "albedo" | "color" | "height" | "rough" | "roughness" | "metallic" | "metal" | "ao" | "emissive" | "alpha") {
            return Err(format!("unknown channel '{ch}' in tex_expr"));
        }
        if ch == "height" {
            self.has_external_normal = false;
        }
        let wu = self.width as usize;
        let hu = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let clip_clone = self.clip_stack.last().cloned();
        let clip_data = clip_clone.as_ref().map(|m| m.data());
        let is_temp = !self.layer_stack.is_empty();
        let alpha_c = alpha.clamp(0.0, 1.0);
        let curv_ref: &[f32] = &self.mesh_curvature;
        let grad_ref: &[f32] = &self.mesh_grad_y;
        let thick_ref: &[f32] = &self.mesh_thickness;
        let zmask_ref: Option<&[f32]> = self.zone_masks.get(&self.active_zone_mask).map(|v| v.as_slice());
        let zone_masks_ref = &self.zone_masks;
        let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
        let threads = tex_threads(wu, hu);
        let rows_per = (hu + threads - 1) / threads;
        let ast_ref = &ast;
        let ch_str = ch.as_str();
        let is_albedo = matches!(ch_str, "albedo" | "color");
        let keep_alpha = if is_albedo {
            preserve_alpha.unwrap_or_else(|| {
                let layer_has_alpha = dst.albedo.data().chunks_exact(4).any(|px| px[3] < 250);
                layer_has_alpha && !expr_writes_alpha(ast_ref)
            })
        } else {
            false
        };

        // Split ALL channel slices into disjoint horizontal row bands so every thread reads & writes
        // its own pixels with zero cloning, zero locks, and bit-for-bit identical output!
        let ad_all = dst.albedo.data_mut();
        let h_all = &mut dst.height[..];
        let r_all = &mut dst.rough[..];
        let m_all = &mut dst.metallic[..];
        let ao_all = &mut dst.ao[..];
        let em_all = &mut dst.emissive[..];
        let hm_all = &mut dst.h_mask[..];
        let rm_all = &mut dst.r_mask[..];
        let mm_all = &mut dst.m_mask[..];
        let aom_all = &mut dst.ao_mask[..];
        let emm_all = &mut dst.e_mask[..];

        let mut ad_it = ad_all.chunks_mut(rows_per * wu * 4);
        let mut h_it = h_all.chunks_mut(rows_per * wu);
        let mut r_it = r_all.chunks_mut(rows_per * wu);
        let mut m_it = m_all.chunks_mut(rows_per * wu);
        let mut ao_it = ao_all.chunks_mut(rows_per * wu);
        let mut em_it = em_all.chunks_mut(rows_per * wu);
        let mut hm_it = hm_all.chunks_mut(rows_per * wu);
        let mut rm_it = rm_all.chunks_mut(rows_per * wu);
        let mut mm_it = mm_all.chunks_mut(rows_per * wu);
        let mut aom_it = aom_all.chunks_mut(rows_per * wu);
        let mut emm_it = emm_all.chunks_mut(rows_per * wu);

        std::thread::scope(|sc| {
            let mut band_i = 0usize;
            while let (Some(ad_b), Some(h_b), Some(r_b), Some(m_b), Some(ao_b), Some(em_b), Some(hm_b), Some(rm_b), Some(mm_b), Some(aom_b), Some(emm_b)) = (
                ad_it.next(), h_it.next(), r_it.next(), m_it.next(), ao_it.next(), em_it.next(),
                hm_it.next(), rm_it.next(), mm_it.next(), aom_it.next(), emm_it.next(),
            ) {
                let y0 = band_i * rows_per;
                let band_h = h_b.len() / wu;
                band_i += 1;
                sc.spawn(move || {
                    for ly in 0..band_h {
                        let py = y0 + ly;
                        let v = (py as f32 + 0.5) / hf;
                        let g_row = py * wu;
                        let l_row = ly * wu;
                        for px in 0..wu {
                            let li = l_row + px;
                            let mut cov = alpha_c;
                            if let Some(cd) = clip_data {
                                cov *= cd[g_row + px] as f32 / 255.0;
                                if cov <= 1e-4 { continue; }
                            }
                            let o = li * 4;
                            let da = ad_b[o + 3] as f32 / 255.0;
                            if keep_alpha && da <= 1e-4 {
                                continue;
                            }
                            let (dr, dg, db) = if da > 1e-4 {
                                (ad_b[o] as f32 / 255.0 / da, ad_b[o + 1] as f32 / 255.0 / da, ad_b[o + 2] as f32 / 255.0 / da)
                            } else { (0.0, 0.0, 0.0) };

                            let env = PixelEnv {
                                u: (px as f32 + 0.5) / wf,
                                v,
                                x: px as f32 + 0.5,
                                y: py as f32 + 0.5,
                                w: wf,
                                h: hf,
                                r: dr, g: dg, b: db, a: da,
                                height: h_b[li],
                                rough: r_b[li],
                                metallic: m_b[li],
                                ao: ao_b[li],
                                curv: curv_ref.get(g_row + px).copied().unwrap_or(0.5),
                                grad_y: grad_ref.get(g_row + px).copied().unwrap_or(0.5),
                                thick: thick_ref.get(g_row + px).copied().unwrap_or(0.5),
                                zmask: zmask_ref.and_then(|z| z.get(g_row + px).copied()).unwrap_or(0.0),
                                px_idx: g_row + px,
                                zone_masks: zone_masks_ref,
                            };
                            let res = eval_expr(ast_ref, &env);
                            match ch_str {
                                "albedo" | "color" => {
                                    let mut c = res.as_vec4();
                                    c[0] = c[0].clamp(0.0, 1.0);
                                    c[1] = c[1].clamp(0.0, 1.0);
                                    c[2] = c[2].clamp(0.0, 1.0);
                                    c[3] = c[3].clamp(0.0, 1.0);
                                    if keep_alpha {
                                        let sc_a = (cov * c[3]).clamp(0.0, 1.0);
                                        let nr = blend.apply(dr, c[0], sc_a).clamp(0.0, 1.0);
                                        let ng = blend.apply(dg, c[1], sc_a).clamp(0.0, 1.0);
                                        let nb = blend.apply(db, c[2], sc_a).clamp(0.0, 1.0);
                                        let pm = to_premul_u8(nr, ng, nb, da);
                                        ad_b[o] = pm.red(); ad_b[o + 1] = pm.green(); ad_b[o + 2] = pm.blue(); ad_b[o + 3] = pm.alpha();
                                    } else {
                                        composite_straight_rgba(ad_b, o, c, cov, blend);
                                    }
                                }
                                "height" => {
                                    h_b[li] = blend.apply(h_b[li], res.as_f32().clamp(0.0, 1.0), cov);
                                    if is_temp { hm_b[li] = hm_b[li].max(cov); }
                                }
                                "rough" | "roughness" => {
                                    r_b[li] = blend.apply(r_b[li], res.as_f32().clamp(0.0, 1.0), cov);
                                    if is_temp { rm_b[li] = rm_b[li].max(cov); }
                                }
                                "metallic" | "metal" => {
                                    m_b[li] = blend.apply(m_b[li], res.as_f32().clamp(0.0, 1.0), cov);
                                    if is_temp { mm_b[li] = mm_b[li].max(cov); }
                                }
                                "ao" => {
                                    ao_b[li] = blend.apply(ao_b[li], res.as_f32().clamp(0.0, 1.0), cov);
                                    if is_temp { aom_b[li] = aom_b[li].max(cov); }
                                }
                                "emissive" => {
                                    let c = res.as_vec4();
                                    em_b[li][0] = blend.apply(em_b[li][0], c[0].max(0.0), cov);
                                    em_b[li][1] = blend.apply(em_b[li][1], c[1].max(0.0), cov);
                                    em_b[li][2] = blend.apply(em_b[li][2], c[2].max(0.0), cov);
                                    if is_temp { emm_b[li] = emm_b[li].max(cov); }
                                }
                                _ => {
                                    let na = blend.apply(da, res.as_f32().clamp(0.0, 1.0), cov).clamp(0.0, 1.0);
                                    let pm = to_premul_u8(dr, dg, db, na);
                                    ad_b[o] = pm.red(); ad_b[o + 1] = pm.green(); ad_b[o + 2] = pm.blue(); ad_b[o + 3] = pm.alpha();
                                }
                            }
                        }
                    }
                });
            }
        });
        self.dirty = true;
        Ok(keep_alpha)
    }

    /// Periodic channel filters: blur, sharpen, invert, levels, hsv, grain, edge_wear, cavity_tint!
    pub fn apply_filter(&mut self, cmd: &Value) -> Result<(), String> {
        let kind = cmd.get("filter").or_else(|| cmd.get("kind")).and_then(|v| v.as_str()).unwrap_or("blur").to_ascii_lowercase();
        let ch = cmd.get("channel").and_then(|v| v.as_str()).unwrap_or("albedo").to_ascii_lowercase();
        let w = self.width;
        let h = self.height;
        let wu = w as usize;
        let hu = h as usize;
        let tile = self.tile;

        match kind.as_str() {
            "blur" | "gaussian" => {
                let rad = cmd.get("radius").and_then(|v| v.as_f64()).unwrap_or(2.0) as f32;
                let dst = self.active_layer_mut();
                match ch.as_str() {
                    "albedo" | "color" => blur_pixmap(&mut dst.albedo, rad, tile),
                    "height" => blur_f32(&mut dst.height, w, h, rad, tile),
                    "rough" | "roughness" => blur_f32(&mut dst.rough, w, h, rad, tile),
                    "metallic" | "metal" => blur_f32(&mut dst.metallic, w, h, rad, tile),
                    "ao" => blur_f32(&mut dst.ao, w, h, rad, tile),
                    other => return Err(format!("unsupported blur channel '{other}'")),
                }
            }
            "invert" => {
                let dst = self.active_layer_mut();
                match ch.as_str() {
                    "height" => for v in &mut dst.height { *v = 1.0 - *v; },
                    "rough" | "roughness" => for v in &mut dst.rough { *v = 1.0 - *v; },
                    "metallic" | "metal" => for v in &mut dst.metallic { *v = 1.0 - *v; },
                    "ao" => for v in &mut dst.ao { *v = 1.0 - *v; },
                    "albedo" | "color" => {
                        let d = dst.albedo.data_mut();
                        for i in 0..(wu * hu) {
                            let o = i * 4;
                            let a = d[o + 3];
                            d[o] = a.saturating_sub(d[o]);
                            d[o + 1] = a.saturating_sub(d[o + 1]);
                            d[o + 2] = a.saturating_sub(d[o + 2]);
                        }
                    }
                    other => return Err(format!("unsupported invert channel '{other}'")),
                }
            }
            "levels" => {
                let lo = cmd.get("min").or_else(|| cmd.get("black")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let hi = cmd.get("max").or_else(|| cmd.get("white")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let gamma = cmd.get("gamma").and_then(|v| v.as_f64()).unwrap_or(1.0).max(0.05) as f32;
                let inv = 1.0 / (hi - lo).max(1e-5);
                let inv_g = 1.0 / gamma;
                let remap = |x: f32| -> f32 { ((x - lo) * inv).clamp(0.0, 1.0).powf(inv_g) };
                let dst = self.active_layer_mut();
                match ch.as_str() {
                    "height" => for v in &mut dst.height { *v = remap(*v); },
                    "rough" | "roughness" => for v in &mut dst.rough { *v = remap(*v); },
                    "metallic" | "metal" => for v in &mut dst.metallic { *v = remap(*v); },
                    "ao" => for v in &mut dst.ao { *v = remap(*v); },
                    "albedo" | "color" => {
                        let d = dst.albedo.data_mut();
                        for i in 0..(wu * hu) {
                            let o = i * 4;
                            let a = d[o + 3] as f32 / 255.0;
                            if a > 1e-4 {
                                let pm = to_premul_u8(
                                    remap(d[o] as f32 / 255.0 / a),
                                    remap(d[o + 1] as f32 / 255.0 / a),
                                    remap(d[o + 2] as f32 / 255.0 / a),
                                    a,
                                );
                                d[o] = pm.red(); d[o + 1] = pm.green(); d[o + 2] = pm.blue();
                            }
                        }
                    }
                    other => return Err(format!("unsupported levels channel '{other}'")),
                }
            }
            "hsv" | "hsl" => {
                let dh = cmd.get("hue").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let ds = cmd.get("sat").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let dl = cmd.get("light").or_else(|| cmd.get("val")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let d = self.active_layer_mut().albedo.data_mut();
                for i in 0..(wu * hu) {
                    let o = i * 4;
                    let a = d[o + 3] as f32 / 255.0;
                    if a > 1e-4 {
                        let hsl = rgb_to_hsl(d[o] as f32 / 255.0 / a, d[o + 1] as f32 / 255.0 / a, d[o + 2] as f32 / 255.0 / a);
                        let rgb = hsl_to_rgb(hsl[0] + dh, (hsl[1] + ds).clamp(0.0, 100.0), (hsl[2] + dl).clamp(0.0, 100.0));
                        let pm = to_premul_u8(rgb[0], rgb[1], rgb[2], a);
                        d[o] = pm.red(); d[o + 1] = pm.green(); d[o + 2] = pm.blue();
                    }
                }
            }
            "grain" => {
                let amp = cmd.get("strength").or_else(|| cmd.get("amp")).and_then(|v| v.as_f64()).unwrap_or(0.04) as f32;
                let freq = cmd.get("freq").and_then(|v| v.as_f64()).unwrap_or(24.0) as f32;
                let seed = cmd.get("seed").and_then(|v| v.as_u64()).unwrap_or(77) as u32;
                let dst = self.active_layer_mut();
                for py in 0..hu {
                    let vv = (py as f32 + 0.5) / hu as f32;
                    for px in 0..wu {
                        let uu = (px as f32 + 0.5) / wu as f32;
                        let n = (fbm_tile(uu, vv, freq, 3, seed) - 0.5) * 2.0 * amp;
                        let i = py * wu + px;
                        match ch.as_str() {
                            "height" => dst.height[i] = (dst.height[i] + n).clamp(0.0, 1.0),
                            "rough" | "roughness" => dst.rough[i] = (dst.rough[i] + n).clamp(0.04, 0.99),
                            "albedo" | "color" => {
                                let o = i * 4;
                                let d = dst.albedo.data_mut();
                                let a = d[o + 3] as f32 / 255.0;
                                if a > 1e-4 {
                                    let pm = to_premul_u8(
                                        (d[o] as f32 / 255.0 / a + n).clamp(0.0, 1.0),
                                        (d[o + 1] as f32 / 255.0 / a + n).clamp(0.0, 1.0),
                                        (d[o + 2] as f32 / 255.0 / a + n).clamp(0.0, 1.0),
                                        a,
                                    );
                                    d[o] = pm.red(); d[o + 1] = pm.green(); d[o + 2] = pm.blue();
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            "edge_wear" | "cavity_tint" => {
                // Curvature-based edge wear / crevice tint derived straight from Height F32!
                let strength = cmd.get("strength").and_then(|v| v.as_f64()).unwrap_or(0.35) as f32;
                let radius = cmd.get("radius").and_then(|v| v.as_f64()).unwrap_or(3.0) as f32;
                let is_wear = kind == "edge_wear";
                let tint = parse_color_val(cmd.get("color")).unwrap_or(if is_wear { [0.95, 0.90, 0.80, 1.0] } else { [0.08, 0.06, 0.04, 1.0] });
                let mut blurred_h = self.active_layer().height.clone();
                blur_f32(&mut blurred_h, w, h, radius, tile);
                let use_mesh = self.has_mesh_bake;
                let curv_ref: &[f32] = &self.mesh_curvature;
                let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
                let d = dst.albedo.data_mut();
                for i in 0..(wu * hu) {
                    let diff = dst.height[i] - blurred_h[i];
                    let mut mask = if is_wear { (diff * 6.0).clamp(0.0, 1.0) } else { (-diff * 6.0).clamp(0.0, 1.0) };
                    if use_mesh {
                        let mc = curv_ref.get(i).copied().unwrap_or(0.5);
                        if is_wear {
                            mask = mask.max(((mc - 0.5) * 2.4).clamp(0.0, 1.0));
                        } else {
                            mask = mask.max(((0.5 - mc) * 2.4).clamp(0.0, 1.0)).max((1.0 - dst.ao[i]).clamp(0.0, 1.0));
                        }
                    }
                    let w_mix = (mask * strength).clamp(0.0, 1.0);
                    if w_mix > 1e-4 {
                        let o = i * 4;
                        let a = d[o + 3] as f32 / 255.0;
                        if a > 1e-4 {
                            let r = d[o] as f32 / 255.0 / a;
                            let g = d[o + 1] as f32 / 255.0 / a;
                            let b = d[o + 2] as f32 / 255.0 / a;
                            let pm = to_premul_u8(
                                r + (tint[0] - r) * w_mix,
                                g + (tint[1] - g) * w_mix,
                                b + (tint[2] - b) * w_mix,
                                a,
                            );
                            d[o] = pm.red(); d[o + 1] = pm.green(); d[o + 2] = pm.blue();
                        }
                    }
                }
            }
            "sharpen" => {
                let amount = cmd.get("strength").or_else(|| cmd.get("amount")).and_then(|v| v.as_f64()).unwrap_or(0.6) as f32;
                let dst = self.active_layer_mut();
                let mut blurred = dst.albedo.clone();
                blur_pixmap(&mut blurred, 1.2, tile);
                let bdata = blurred.data();
                let d = dst.albedo.data_mut();
                for i in 0..(wu * hu) {
                    let o = i * 4;
                    let a = d[o + 3];
                    for c in 0..3 {
                        let orig = d[o + c] as f32;
                        let bl = bdata[o + c] as f32;
                        d[o + c] = (orig + (orig - bl) * amount).round().clamp(0.0, a as f32) as u8;
                    }
                }
            }
            other => return Err(format!("unknown filter '{other}' (use blur|sharpen|invert|levels|hsv|grain|edge_wear|cavity_tint)")),
        }
        self.dirty = true;
        Ok(())
    }

    /// Ultra-fast native Rust scattering (`blade`, `brush`, `circle`, `ellipse`, `pebble`, `leaf`, `clover`, `moss_tuft`).
    pub fn draw_scatter(&mut self, cmd: &Value) -> Result<usize, String> {
        let kind = cmd.get("kind").or_else(|| cmd.get("shape")).and_then(|v| v.as_str()).unwrap_or("brush").to_ascii_lowercase();
        let seed_in = cmd.get("seed").and_then(|v| v.as_u64()).unwrap_or(1337) as u32;
        let mut rng = seed_in.max(1);
        let mut rnd = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((rng >> 8) & 0x00ff_ffff) as f32 / 16_777_215.0
        };
        let range2 = |key: &str, d0: f32, d1: f32| -> (f32, f32) {
            match cmd.get(key) {
                Some(v) if v.is_array() => {
                    let a = v.as_array().unwrap();
                    let x0 = a.first().and_then(|x| x.as_f64()).unwrap_or(d0 as f64) as f32;
                    let x1 = a.get(1).and_then(|x| x.as_f64()).unwrap_or(x0 as f64) as f32;
                    (x0, x1)
                }
                Some(v) if v.is_number() => {
                    let x = v.as_f64().unwrap_or(d0 as f64) as f32;
                    (x, x)
                }
                _ => (d0, d1),
            }
        };

        let (len0, len1) = range2("len", 16.0, 28.0);
        let (wid0, wid1) = range2("width", 5.0, 9.0);
        let (h0, h1) = range2("height", 0.45, 0.80);
        let (r0, r1) = range2("rough", 0.65, 0.90);
        let (ang0, ang1) = range2("angle", 0.0, 360.0);
        let (a0, a1) = range2("alpha", 0.75, 0.95);
        let bend_max = cmd.get("bend").and_then(|v| v.as_f64()).unwrap_or(8.0) as f32;
        let wind_freq = cmd.get("wind_freq").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let wind_amp = cmd.get("wind_amp").and_then(|v| v.as_f64()).unwrap_or(95.0) as f32;
        let wind_base = cmd.get("wind_base_deg").and_then(|v| v.as_f64()).unwrap_or(-90.0) as f32;
        let shadow = parse_shadow_spec(cmd.get("shadow"));

        let colors: Vec<[f32; 4]> = cmd
            .get("colors")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| parse_color_val(Some(x))).collect())
            .unwrap_or_else(|| {
                parse_color_val(cmd.get("color"))
                    .map(|c| vec![c])
                    .unwrap_or_else(|| vec![[0.25, 0.50, 0.14, 1.0], [0.46, 0.72, 0.18, 1.0], [0.74, 0.85, 0.24, 1.0]])
            });
        if colors.is_empty() {
            return Err("tex_scatter 'colors' must contain at least one valid color".into());
        }

        // Build candidate positions: either cluster centers, stratified jittered grid, or random count (hard-capped <= 5000!)
        const MAX_SCATTER: usize = 5000;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let mut pts: Vec<(f32, f32, usize)> = Vec::new();
        if let Some(centers) = cmd.get("centers").and_then(|v| v.as_array()) {
            let per_c = cmd.get("count").and_then(|v| v.as_u64()).unwrap_or(28).clamp(1, 500) as usize;
            'centers_loop: for c in centers {
                if let Some(a) = c.as_array() {
                    if a.len() >= 2 {
                        let cx = a[0].as_f64().unwrap_or(0.0) as f32;
                        let cy = a[1].as_f64().unwrap_or(0.0) as f32;
                        let rx = a.get(2).and_then(|x| x.as_f64()).unwrap_or(24.0) as f32;
                        let ry = a.get(3).and_then(|x| x.as_f64()).unwrap_or(rx as f64) as f32;
                        for lvl in 0..3 {
                            let n_lvl = (per_c / 3).max(4);
                            for _ in 0..n_lvl {
                                if pts.len() >= MAX_SCATTER { break 'centers_loop; }
                                let ang = rnd() * std::f32::consts::TAU;
                                let d = rnd().powf(0.7) * if lvl == 2 { 0.72 } else { 1.0 };
                                pts.push((cx + ang.cos() * rx * d, cy + ang.sin() * ry * d - lvl as f32 * 1.2, lvl));
                            }
                        }
                    }
                }
            }
        } else if let Some(grid) = cmd.get("grid").and_then(|v| v.as_u64()) {
            let g = grid.clamp(2, 64) as usize;
            let cell_x = wf / g as f32;
            let cell_y = hf / g as f32;
            for gy in 0..g {
                for gx in 0..g {
                    pts.push(((gx as f32 + 0.1 + rnd() * 0.8) * cell_x, (gy as f32 + 0.1 + rnd() * 0.8) * cell_y, 0));
                }
            }
            // Fisher-Yates shuffle for organic overlap!
            for i in (1..pts.len()).rev() {
                let j = (rnd() * (i + 1) as f32) as usize % (i + 1);
                pts.swap(i, j);
            }
        } else {
            let count = cmd.get("count").and_then(|v| v.as_u64()).unwrap_or(100).clamp(1, 5000) as usize;
            let region = cmd.get("region").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() == 4 {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
                } else { None }
            });
            for _ in 0..count {
                let (x, y) = if let Some([rx, ry, rw, rh]) = region {
                    (rx + rnd() * rw, ry + rnd() * rh)
                } else {
                    (rnd() * wf, rnd() * hf)
                };
                pts.push((x, y, 0));
            }
        }

        let drawn = pts.len();
        for (px, py, lvl) in pts {
            let len = len0 + (len1 - len0) * rnd();
            let wid = wid0 + (wid1 - wid0) * rnd();
            let ang = if wind_freq > 0.0 {
                let wn = fbm_tile((px / wf).rem_euclid(1.0), (py / hf).rem_euclid(1.0), wind_freq, 2, seed_in.wrapping_add(41));
                wind_base + (wn - 0.5) * wind_amp + (rnd() - 0.5) * 45.0
            } else {
                ang0 + (ang1 - ang0) * rnd()
            };
            let rough = r0 + (r1 - r0) * rnd();
            let alpha = a0 + (a1 - a0) * rnd();
            match kind.as_str() {
                "blade" | "grass" => {
                    let c0 = colors.first().copied().unwrap_or([0.15, 0.35, 0.08, 1.0]);
                    let c1 = colors.get(1).copied().unwrap_or(c0);
                    let c2 = colors.get(2).copied().unwrap_or(c1);
                    let bend = (rnd() - 0.5) * 2.0 * bend_max;
                    self.draw_blade(px, py, len, wid, ang, bend, c0, c1, c2, h0, h1, rough, shadow.clone());
                }
                "moss_tuft" | "moss" => {
                    let ci = lvl.min(colors.len().saturating_sub(1));
                    let col = colors[ci];
                    let sc = 1.0 - lvl as f32 * 0.18;
                    let hv = h0 + (h1 - h0) * (lvl as f32 / 2.0);
                    let mut st = DrawStyle::default();
                    st.alpha = alpha;
                    st.fill = Some(ColorFill::Solid(col));
                    st.height = Some(ScalarFill::Const(hv));
                    st.height_alpha = 0.55;
                    st.rough = Some(ScalarFill::Const(rough));
                    st.rough_alpha = 0.92;
                    self.draw_brush(px, py, len * sc, wid * sc, ang, &st);
                }
                "circle" | "dot" => {
                    let col = colors[(rnd() * colors.len() as f32) as usize % colors.len()];
                    let hv = h0 + (h1 - h0) * rnd();
                    let mut st = DrawStyle::default();
                    st.alpha = alpha;
                    st.shadow = shadow.clone();
                    st.fill = Some(ColorFill::Solid(col));
                    st.height = Some(ScalarFill::Const(hv));
                    st.height_alpha = 0.85;
                    st.rough = Some(ScalarFill::Const(rough));
                    st.rough_alpha = 0.9;
                    if let Some(p) = circle_path(px, py, len * 0.5) {
                        self.draw_path_multi(&p, &st);
                    }
                }
                "leaf" => {
                    let s = len;
                    let mut pb = PathBuilder::new();
                    pb.move_to(0.0, 0.0);
                    pb.cubic_to(-s * 0.48, -s * 0.22, -s * 0.86, s * 0.18, -s * 0.56, s * 0.52);
                    pb.quad_to(-s * 0.26, s * 0.62, 0.0, s * 1.08);
                    pb.quad_to(s * 0.26, s * 0.62, s * 0.56, s * 0.52);
                    pb.cubic_to(s * 0.86, s * 0.18, s * 0.48, -s * 0.22, 0.0, 0.0);
                    pb.close();
                    if let Some(p) = pb.finish() {
                        let c0 = colors.first().copied().unwrap_or([0.16, 0.34, 0.08, 1.0]);
                        let c1 = colors.last().copied().unwrap_or([0.52, 0.72, 0.16, 1.0]);
                        let mut st = DrawStyle::default();
                        st.alpha = alpha;
                        st.shadow = shadow.clone();
                        st.fill = Some(ColorFill::Linear { coords: None, dir: "v".into(), stops: vec![(0.0, c0), (1.0, c1)] });
                        st.height = Some(ScalarFill::Const(h1));
                        st.height_alpha = 0.9;
                        st.rough = Some(ScalarFill::Const(rough));
                        st.rough_alpha = 0.9;
                        self.push_transform(px, py, ang, 1.0, 1.0);
                        self.draw_path_multi(&p, &st);
                        self.pop_transform();
                    }
                }
                "clover" => {
                    let sc = (len / 12.0).max(0.35);
                    let hv = h0 + (h1 - h0) * rnd();
                    for k in 0..3 {
                        let a_rad = (ang + k as f32 * 120.0).to_radians();
                        let lx = px + a_rad.cos() * 5.2 * sc;
                        let ly = py + a_rad.sin() * 5.2 * sc;
                        let r = 6.5 * sc;
                        let mut pb = PathBuilder::new();
                        pb.move_to(-r * 0.55, 0.0);
                        pb.cubic_to(-r * 0.2, -r * 0.95, r * 0.95, -r * 0.85, r * 0.65, -r * 0.1);
                        pb.quad_to(r * 0.45, 0.0, r * 0.65, r * 0.1);
                        pb.cubic_to(r * 0.95, r * 0.85, -r * 0.2, r * 0.95, -r * 0.55, 0.0);
                        pb.close();
                        if let Some(p) = pb.finish() {
                            let c0 = colors.last().copied().unwrap_or([0.60, 0.77, 0.18, 1.0]);
                            let c1 = colors.first().copied().unwrap_or([0.19, 0.35, 0.07, 1.0]);
                            let mut st = DrawStyle::default();
                            st.alpha = alpha;
                            st.shadow = shadow.clone();
                            st.fill = Some(ColorFill::Radial { center_r: None, stops: vec![(0.0, c0), (1.0, c1)] });
                            st.height = Some(ScalarFill::Const(hv));
                            st.height_alpha = 0.9;
                            st.rough = Some(ScalarFill::Const(rough));
                            st.rough_alpha = 0.9;
                            self.push_transform(lx, ly, ang + k as f32 * 120.0, 1.0, 1.0);
                            self.draw_path_multi(&p, &st);
                            self.pop_transform();
                        }
                    }
                }
                _ => {
                    // brush / pebble / ellipse
                    let col = colors[(rnd() * colors.len() as f32) as usize % colors.len()];
                    let hv = h0 + (h1 - h0) * rnd();
                    let mut st = DrawStyle::default();
                    st.alpha = alpha;
                    st.shadow = shadow.clone();
                    st.fill = Some(ColorFill::Solid(col));
                    st.height = Some(ScalarFill::Const(hv));
                    st.height_alpha = if kind == "pebble" { 0.8 } else { 0.4 };
                    st.rough = Some(ScalarFill::Const(rough));
                    st.rough_alpha = 0.85;
                    self.draw_brush(px, py, len, wid, ang, &st);
                }
            }
        }
        Ok(drawn)
    }

    /// Bake synchronized PBR maps: Normal (periodic 3x3 Scharr, OpenGL/DirectX), AO, ORM, Emissive,
    /// with AAA cutout alpha-bleed edge padding (eliminates bilinear/mipmap dark halos & cliff normals!)
    /// and multi-threaded row-band execution for fast 1K/2K textures.
    #[allow(clippy::too_many_arguments)]
    pub fn bake(
        &mut self,
        normal_strength: f32,
        normal_format: NormalFormat,
        smooth_height_passes: u32,
        ao_strength: f32,
        ao_radius: u32,
        ao_to_albedo: f32,
        micro_grain: f32,
        alpha_bleed: u32,
    ) {
        let w = self.width as usize;
        let h = self.height as usize;
        let n = w * h;
        let tile = self.tile;
        let prev_format = self.normal_format;
        self.normal_strength = if normal_strength.is_finite() { normal_strength.clamp(0.0, 12.0) } else { 2.5 };
        self.normal_format = normal_format;
        self.last_smooth_height = smooth_height_passes;
        self.last_ao_strength = if ao_strength.is_finite() { ao_strength } else { 0.55 };
        self.last_ao_radius = ao_radius;
        self.last_ao_to_albedo = if ao_to_albedo.is_finite() { ao_to_albedo } else { 0.0 };
        self.last_micro_grain = if micro_grain.is_finite() { micro_grain } else { 0.0 };
        self.last_alpha_bleed = alpha_bleed.min(32);

        // Flatten any unclosed temporary layers cleanly onto a working composite so nothing is silently lost!
        let flat_layer: TexLayer = if self.layer_stack.is_empty() {
            self.base.clone()
        } else {
            let mut acc = self.base.clone();
            for l in &self.layer_stack {
                acc.albedo.draw_pixmap(
                    0, 0, l.albedo.as_ref(),
                    &PixmapPaint { opacity: 1.0, blend_mode: BlendMode::SourceOver, quality: FilterQuality::Nearest },
                    Transform::identity(), None,
                );
                for i in 0..n {
                    if l.h_mask[i] > 1e-4 { acc.height[i] += (l.height[i] - acc.height[i]) * l.h_mask[i]; }
                    if l.r_mask[i] > 1e-4 { acc.rough[i] += (l.rough[i] - acc.rough[i]) * l.r_mask[i]; }
                    if l.m_mask[i] > 1e-4 { acc.metallic[i] += (l.metallic[i] - acc.metallic[i]) * l.m_mask[i]; }
                    if l.ao_mask[i] > 1e-4 { acc.ao[i] += (l.ao[i] - acc.ao[i]) * l.ao_mask[i]; }
                    if l.e_mask[i] > 1e-4 {
                        let c = l.e_mask[i];
                        acc.emissive[i][0] += (l.emissive[i][0] - acc.emissive[i][0]) * c;
                        acc.emissive[i][1] += (l.emissive[i][1] - acc.emissive[i][1]) * c;
                        acc.emissive[i][2] += (l.emissive[i][2] - acc.emissive[i][2]) * c;
                    }
                }
            }
            acc
        };

        let src_a = flat_layer.albedo.data();
        let has_alpha_pre = src_a.chunks_exact(4).any(|px| px[3] < 250);
        let threads = tex_threads(w, h);
        let rows_per = (h + threads - 1) / threads;

        // 1) Prepare height buffer (optional BFS alpha-edge height dilation -> micro-grain -> binomial smoothing!)
        let mut h_buf = flat_layer.height.clone();
        if has_alpha_pre && self.last_alpha_bleed > 0 {
            let h_passes = self.last_alpha_bleed.max(ao_radius.min(24)).min(32);
            dilate_height_into_alpha(&mut h_buf, src_a, w, h, tile, h_passes);
        }
        if self.last_micro_grain > 1e-4 {
            let mg = self.last_micro_grain;
            std::thread::scope(|sc| {
                for (band_i, band) in h_buf.chunks_mut(rows_per * w).enumerate() {
                    let y0 = band_i * rows_per;
                    let band_h = band.len() / w;
                    sc.spawn(move || {
                        for ly in 0..band_h {
                            let py = y0 + ly;
                            let vv = (py as f32 + 0.5) / h as f32;
                            let l_row = ly * w;
                            for px in 0..w {
                                let uu = (px as f32 + 0.5) / w as f32;
                                let g = (fbm_tile(uu, vv, 24.0, 3, 9137) - 0.5) * mg;
                                band[l_row + px] = (band[l_row + px] + g).clamp(0.0, 1.0);
                            }
                        }
                    });
                }
            });
        }
        let sp = smooth_height_passes.min(8);
        if sp > 0 {
            let mut h_tmp = vec![0.0f32; n];
            for _ in 0..sp {
                let hb_ref: &[f32] = &h_buf;
                std::thread::scope(|sc| {
                    for (band_i, band) in h_tmp.chunks_mut(rows_per * w).enumerate() {
                        let y0 = band_i * rows_per;
                        let band_h = band.len() / w;
                        sc.spawn(move || {
                            for ly in 0..band_h {
                                let py = y0 + ly;
                                let ym = sample_idx(py as isize - 1, h, tile);
                                let yp = sample_idx(py as isize + 1, h, tile);
                                let l_row = ly * w;
                                for px in 0..w {
                                    let xm = sample_idx(px as isize - 1, w, tile);
                                    let xp = sample_idx(px as isize + 1, w, tile);
                                    band[l_row + px] = (hb_ref[ym * w + xm]
                                        + 2.0 * hb_ref[ym * w + px]
                                        + hb_ref[ym * w + xp]
                                        + 2.0 * hb_ref[py * w + xm]
                                        + 4.0 * hb_ref[py * w + px]
                                        + 2.0 * hb_ref[py * w + xp]
                                        + hb_ref[yp * w + xm]
                                        + 2.0 * hb_ref[yp * w + px]
                                        + hb_ref[yp * w + xp])
                                        / 16.0;
                                }
                            }
                        });
                    }
                });
                std::mem::swap(&mut h_buf, &mut h_tmp);
            }
        }
        self.baked_height = h_buf;

        // 2) Multi-radius 8-direction Height-to-AO (multi-threaded!)
        let mut ao_buf = flat_layer.ao.clone();
        if ao_strength > 1e-4 && ao_radius > 0 {
            let dirs: [(f32, f32); 8] = [
                (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
                (0.707, 0.707), (-0.707, 0.707), (0.707, -0.707), (-0.707, -0.707),
            ];
            let r_max = ao_radius.clamp(1, 24) as f32;
            let radii = [r_max * 0.35, r_max * 0.7, r_max];
            let ao_s = ao_strength.clamp(0.0, 2.0);
            let hb_ref: &[f32] = &self.baked_height;
            std::thread::scope(|sc| {
                for (band_i, band) in ao_buf.chunks_mut(rows_per * w).enumerate() {
                    let y0 = band_i * rows_per;
                    let band_h = band.len() / w;
                    sc.spawn(move || {
                        for ly in 0..band_h {
                            let py = y0 + ly;
                            let g_row = py * w;
                            let l_row = ly * w;
                            for px in 0..w {
                                let hc = hb_ref[g_row + px];
                                let mut occ = 0.0f32;
                                for &rad in &radii {
                                    for &(dx, dy) in &dirs {
                                        let sx = sample_idx((px as f32 + dx * rad).round() as isize, w, tile);
                                        let sy = sample_idx((py as f32 + dy * rad).round() as isize, h, tile);
                                        let dh = hb_ref[sy * w + sx] - hc;
                                        if dh > 0.0 {
                                            occ += (dh * 2.2).min(1.0);
                                        }
                                    }
                                }
                                let derived = (1.0 - (occ / 24.0) * ao_s).clamp(0.18, 1.0);
                                let li = l_row + px;
                                band[li] = (band[li] * derived).clamp(0.1, 1.0);
                            }
                        }
                    });
                }
            });
        }
        self.baked_ao = ao_buf;

        // 3) Periodic 3x3 Scharr Normal Map (multi-threaded!)
        if self.has_external_normal {
            if prev_format != self.normal_format && self.baked_normal.len() == n * 4 {
                self.baked_normal = flip_normal_y(&self.baked_normal);
            }
        } else {
            let scale = self.normal_strength * 4.3;
            let flip_y = match self.normal_format {
                NormalFormat::OpenGL => 1.0f32,
                NormalFormat::DirectX => -1.0f32,
            };
            let mut n_rgba = vec![0u8; n * 4];
            let mut n_xyz = vec![[0.0f32, 0.0, 1.0]; n];
            let hb_ref: &[f32] = &self.baked_height;
            std::thread::scope(|sc| {
                for (band_i, (nr_b, nx_b)) in n_rgba.chunks_mut(rows_per * w * 4).zip(n_xyz.chunks_mut(rows_per * w)).enumerate() {
                    let y0 = band_i * rows_per;
                    let band_h = nx_b.len() / w;
                    sc.spawn(move || {
                        for ly in 0..band_h {
                            let py = y0 + ly;
                            let ym = sample_idx(py as isize - 1, h, tile);
                            let yp = sample_idx(py as isize + 1, h, tile);
                            let l_row = ly * w;
                            for px in 0..w {
                                let xm = sample_idx(px as isize - 1, w, tile);
                                let xp = sample_idx(px as isize + 1, w, tile);
                                let gx = (-3.0 * hb_ref[ym * w + xm] + 3.0 * hb_ref[ym * w + xp]
                                    - 10.0 * hb_ref[py * w + xm] + 10.0 * hb_ref[py * w + xp]
                                    - 3.0 * hb_ref[yp * w + xm] + 3.0 * hb_ref[yp * w + xp])
                                    / 32.0;
                                let gy = (-3.0 * hb_ref[ym * w + xm] - 10.0 * hb_ref[ym * w + px] - 3.0 * hb_ref[ym * w + xp]
                                    + 3.0 * hb_ref[yp * w + xm] + 10.0 * hb_ref[yp * w + px] + 3.0 * hb_ref[yp * w + xp])
                                    / 32.0;
                                let nx = -gx * scale;
                                let ny_gl = gy * scale;
                                let nz = 1.0f32;
                                let inv = 1.0 / (nx * nx + ny_gl * ny_gl + nz * nz).sqrt();
                                let li = l_row + px;
                                nx_b[li] = [nx * inv, -gy * scale * inv, nz * inv];
                                let o = li * 4;
                                nr_b[o] = ((nx * inv * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                nr_b[o + 1] = ((ny_gl * flip_y * inv * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                nr_b[o + 2] = ((nz * inv * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                nr_b[o + 3] = 255;
                            }
                        }
                    });
                }
            });
            self.baked_normal = n_rgba;
            self.baked_normal_xyz = n_xyz;
        }

        // 4) Unpremultiply Albedo (optionally multiplying subtle AO into Albedo) + ORM + Emissive (multi-threaded!)
        let mut out_a = vec![0u8; n * 4];
        let mut out_orm = vec![255u8; n * 4];
        let mut out_em = vec![0u8; n * 4];
        let has_em_atom = std::sync::atomic::AtomicBool::new(false);
        let has_alpha_atom = std::sync::atomic::AtomicBool::new(false);
        let ao_mix = ao_to_albedo.clamp(0.0, 1.0);
        let ao_ref: &[f32] = &self.baked_ao;
        let rough_ref: &[f32] = &flat_layer.rough;
        let metal_ref: &[f32] = &flat_layer.metallic;
        let em_ref: &[[f32; 3]] = &flat_layer.emissive;

        std::thread::scope(|sc| {
            let mut oa_it = out_a.chunks_mut(rows_per * w * 4);
            let mut orm_it = out_orm.chunks_mut(rows_per * w * 4);
            let mut oem_it = out_em.chunks_mut(rows_per * w * 4);
            let mut band_i = 0usize;
            while let (Some(oa_b), Some(orm_b), Some(oem_b)) = (oa_it.next(), orm_it.next(), oem_it.next()) {
                let y0 = band_i * rows_per;
                let band_px = oa_b.len() / 4;
                let g0 = y0 * w;
                band_i += 1;
                let has_em_r = &has_em_atom;
                let has_al_r = &has_alpha_atom;
                sc.spawn(move || {
                    let mut loc_em = false;
                    let mut loc_al = false;
                    for li in 0..band_px {
                        let gi = g0 + li;
                        let go = gi * 4;
                        let lo = li * 4;
                        let a = src_a[go + 3];
                        if a < 250 { loc_al = true; }
                        let ao = ao_ref[gi];
                        let ao_mul = 1.0 - ao_mix + ao_mix * ao;
                        if a > 0 {
                            let inv_a = 255.0 / a as f32;
                            oa_b[lo] = ((src_a[go] as f32 * inv_a) * ao_mul).round().clamp(0.0, 255.0) as u8;
                            oa_b[lo + 1] = ((src_a[go + 1] as f32 * inv_a) * ao_mul).round().clamp(0.0, 255.0) as u8;
                            oa_b[lo + 2] = ((src_a[go + 2] as f32 * inv_a) * ao_mul).round().clamp(0.0, 255.0) as u8;
                            oa_b[lo + 3] = a;
                        }
                        let r_u8 = (rough_ref[gi].clamp(0.04, 1.0) * 255.0 + 0.5) as u8;
                        let m_u8 = (metal_ref[gi].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        orm_b[lo] = (ao * 255.0 + 0.5) as u8;
                        orm_b[lo + 1] = r_u8;
                        orm_b[lo + 2] = m_u8;
                        orm_b[lo + 3] = 255;

                        let em = em_ref[gi];
                        if em[0] > 0.005 || em[1] > 0.005 || em[2] > 0.005 {
                            loc_em = true;
                        }
                        oem_b[lo] = (em[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        oem_b[lo + 1] = (em[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        oem_b[lo + 2] = (em[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        oem_b[lo + 3] = 255;
                    }
                    if loc_em { has_em_r.store(true, std::sync::atomic::Ordering::Relaxed); }
                    if loc_al { has_al_r.store(true, std::sync::atomic::Ordering::Relaxed); }
                });
            }
        });

        let has_alpha = has_alpha_atom.load(std::sync::atomic::Ordering::Relaxed);
        if has_alpha && self.last_alpha_bleed > 0 {
            dilate_rgb_into_alpha(&mut out_a, w, h, tile, self.last_alpha_bleed);
        }
        self.baked_albedo = out_a;
        self.baked_orm = out_orm;
        self.baked_emissive = out_em;
        self.has_emissive = has_em_atom.load(std::sync::atomic::Ordering::Relaxed);
        self.has_alpha = has_alpha;

        // 5) Compute objective edge-to-edge seam continuity score (0 = mathematically seamless!)
        let mut s_alb = 0.0f32;
        let mut s_h = 0.0f32;
        for py in 0..h {
            let l = py * w;
            let r = l + (w - 1);
            s_alb += ((self.baked_albedo[l * 4] as f32 - self.baked_albedo[r * 4] as f32).abs()
                + (self.baked_albedo[l * 4 + 1] as f32 - self.baked_albedo[r * 4 + 1] as f32).abs()
                + (self.baked_albedo[l * 4 + 2] as f32 - self.baked_albedo[r * 4 + 2] as f32).abs())
                / (3.0 * 255.0);
            s_h += (self.baked_height[l] - self.baked_height[r]).abs();
        }
        for px in 0..w {
            let t = px;
            let b = (h - 1) * w + px;
            s_alb += ((self.baked_albedo[t * 4] as f32 - self.baked_albedo[b * 4] as f32).abs()
                + (self.baked_albedo[t * 4 + 1] as f32 - self.baked_albedo[b * 4 + 1] as f32).abs()
                + (self.baked_albedo[t * 4 + 2] as f32 - self.baked_albedo[b * 4 + 2] as f32).abs())
                / (3.0 * 255.0);
            s_h += (self.baked_height[t] - self.baked_height[b]).abs();
        }
        let denom = (w + h).max(1) as f32;
        self.seam_error_albedo = s_alb / denom;
        self.seam_error_height = s_h / denom;
        self.dirty = false;
        self.bake_gen = self.bake_gen.wrapping_add(1).max(1);
    }

    pub fn rebake_preserving_params(&mut self, normal_strength: f32, normal_format: NormalFormat) {
        self.bake(
            normal_strength,
            normal_format,
            self.last_smooth_height,
            self.last_ao_strength,
            self.last_ao_radius,
            self.last_ao_to_albedo,
            self.last_micro_grain,
            self.last_alpha_bleed,
        );
    }

    pub fn ensure_baked(&mut self) {
        if self.dirty {
            self.rebake_preserving_params(self.normal_strength, self.normal_format);
        }
    }

    /// Register baked maps into `SceneData.textures` so 3D parts & `.glb` export use them directly.
    /// Always stores OpenGL normal convention in `SceneData.textures` (required by glTF 2.0 & Karv!).
    /// Skips redundant PNG + Base64 re-encoding when the canvas has not changed since last registration.
    pub fn register_into_scene(&mut self, scene: &mut SceneData) -> Result<(String, String, String, Option<String>), String> {
        self.ensure_baked();
        let k_alb = format!("tex:{}:albedo", self.name);
        let k_nrm = format!("tex:{}:normal", self.name);
        let k_orm = format!("tex:{}:orm", self.name);
        let k_em_key = format!("tex:{}:emissive", self.name);
        let already_synced = self.registered_gen == self.bake_gen
            && self.bake_gen > 0
            && scene.textures.contains_key(&k_alb)
            && scene.textures.contains_key(&k_nrm)
            && scene.textures.contains_key(&k_orm)
            && (!self.has_emissive || scene.textures.contains_key(&k_em_key));
        if already_synced {
            let k_em = if self.has_emissive { Some(k_em_key) } else { None };
            return Ok((k_alb, k_nrm, k_orm, k_em));
        }
        let make_emb = |w: u32, h: u32, rgba: &[u8]| -> Result<EmbeddedTexture, String> {
            let png = encode_png_bytes(w, h, rgba)?;
            Ok(EmbeddedTexture {
                width: w,
                height: h,
                mime_type: "image/png".into(),
                data_b64: crate::io::base64_encode(&png),
                rgba: Arc::new(rgba.to_vec()),
            })
        };
        scene.textures.insert(k_alb.clone(), make_emb(self.width, self.height, &self.baked_albedo)?);
        let nrm_gl = if self.normal_format == NormalFormat::DirectX {
            flip_normal_y(&self.baked_normal)
        } else {
            self.baked_normal.clone()
        };
        scene.textures.insert(k_nrm.clone(), make_emb(self.width, self.height, &nrm_gl)?);
        scene.textures.insert(k_orm.clone(), make_emb(self.width, self.height, &self.baked_orm)?);
        let k_em = if self.has_emissive {
            scene.textures.insert(k_em_key.clone(), make_emb(self.width, self.height, &self.baked_emissive)?);
            Some(k_em_key)
        } else {
            None
        };
        self.registered_gen = self.bake_gen;
        Ok((k_alb, k_nrm, k_orm, k_em))
    }

    /// Hydrate an editable 2D PBR `TexCanvas` from embedded `SceneData.textures` (imported GLB or saved `.karv.json`).
    pub fn from_scene_textures(
        name: &str,
        scene: &SceneData,
        albedo_key: Option<&str>,
        normal_key: Option<&str>,
        mr_key: Option<&str>,
        emissive_key: Option<&str>,
        tile: bool,
    ) -> Result<Self, String> {
        let mut ref_tex: Option<&EmbeddedTexture> = None;
        for k in [albedo_key, normal_key, mr_key, emissive_key].into_iter().flatten() {
            if let Some(t) = scene.textures.get(k) {
                if !t.rgba.is_empty() && t.width > 0 && t.height > 0 {
                    ref_tex = Some(t);
                    break;
                }
            }
        }
        let first = ref_tex.ok_or_else(|| "no decoded textures found in scene to hydrate canvas".to_string())?;
        let cw = first.width.clamp(MIN_TEX_SIZE, MAX_TEX_SIZE);
        let ch = first.height.clamp(MIN_TEX_SIZE, MAX_TEX_SIZE);
        let mut canvas = Self::new(name, cw, ch, tile, [1.0, 1.0, 1.0, 1.0], 0.5, 0.72, 0.0, [0.0; 3])?;
        if let Some(k) = albedo_key {
            if let Some(t) = scene.textures.get(k) {
                if !t.rgba.is_empty() {
                    canvas.load_channel_rgba(t.width, t.height, &t.rgba, "albedo")?;
                }
            }
        }
        if let Some(k) = normal_key {
            if let Some(t) = scene.textures.get(k) {
                if !t.rgba.is_empty() {
                    canvas.load_channel_rgba(t.width, t.height, &t.rgba, "normal")?;
                }
            }
        }
        if let Some(k) = mr_key {
            if let Some(t) = scene.textures.get(k) {
                if !t.rgba.is_empty() {
                    canvas.load_channel_rgba(t.width, t.height, &t.rgba, "orm")?;
                }
            }
        }
        if let Some(k) = emissive_key {
            if let Some(t) = scene.textures.get(k) {
                if !t.rgba.is_empty() {
                    canvas.load_channel_rgba(t.width, t.height, &t.rgba, "emissive")?;
                }
            }
        }
        Ok(canvas)
    }

    /// Bake real 3D mesh Ambient Occlusion (raytraced via SAH `SceneBvh`), welded geometric Curvature
    /// (`0.5` = flat, `>0.5` = convex edges, `<0.5` = concave crevices), and vertical height gradient
    /// (`grad_y` in `0..1`) directly into UV space with BFS island padding!
    /// Populates `base.ao`, `mesh_curvature` (`curv` in `tex_expr` + `edge_wear`/`cavity_tint`), and `mesh_grad_y` (`grad_y`).
    #[allow(clippy::too_many_arguments)]
    pub fn bake_from_mesh(
        &mut self,
        scene: &SceneData,
        target_parts: &[String],
        ao_rays: u32,
        ao_dist_opt: Option<f32>,
        self_only: bool,
        write_ao: bool,
        curv_to_channel: Option<&str>,
        grad_to_channel: Option<&str>,
        bake_thickness: bool,
        thickness_dist_opt: Option<f32>,
        thickness_to_channel: Option<&str>,
        padding: u32,
        curvature_contrast: f32,
        seed: u32,
    ) -> Result<Value, String> {
        if target_parts.is_empty() {
            return Err("tex_bake_mesh requires at least one target part".into());
        }
        let validate_ch = |ch: &str| -> Result<(), String> {
            match ch.trim().to_ascii_lowercase().as_str() {
                "ao" | "height" | "rough" | "roughness" | "metallic" | "metal" | "albedo" | "color" => Ok(()),
                other => Err(format!("unknown bake target channel '{other}'; valid: ao, height, rough, metallic, albedo")),
            }
        };
        if let Some(ch) = curv_to_channel { validate_ch(ch)?; }
        if let Some(ch) = grad_to_channel { validate_ch(ch)?; }
        if let Some(ch) = thickness_to_channel { validate_ch(ch)?; }

        let mut bounds = crate::math::Aabb::empty();
        let mut any_hidden_target = false;
        for pn in target_parts {
            let p = scene.parts.get(pn).ok_or_else(|| format!("part '{pn}' not found"))?;
            if !p.visible {
                any_hidden_target = true;
            }
            if p.mesh.is_empty() {
                continue;
            }
            if p.mesh.uvs.len() != p.mesh.positions.len() {
                return Err(format!("part '{pn}' has no UVs — run uv_unwrap or tex_apply before tex_bake_mesh"));
            }
            let pb = p.mesh.bbox();
            if pb.is_valid() {
                bounds.expand(pb.min);
                bounds.expand(pb.max);
            }
        }
        if !bounds.is_valid() {
            return Err("target parts contain no geometry to bake".into());
        }

        let diag = bounds.size().len().max(1e-4);
        let y_min = bounds.min.y;
        let y_span = (bounds.max.y - bounds.min.y).max(1e-4);
        let ao_dist = ao_dist_opt.unwrap_or(diag * 0.28).max(1e-3);
        let thick_dist = thickness_dist_opt.unwrap_or(diag * 0.22).max(1e-3);
        let do_thick = bake_thickness || thickness_to_channel.is_some();
        let rays = ao_rays.clamp(4, 128);
        let pad = padding.min(32);
        let c_contrast = curvature_contrast.clamp(0.1, 6.0);

        let bvh = if any_hidden_target {
            let mut tmp_scene = scene.clone();
            for pn in target_parts {
                if let Some(p) = tmp_scene.parts.get_mut(pn) {
                    p.visible = true;
                }
            }
            if self_only {
                crate::raytrace::SceneBvh::build(&tmp_scene, None, Some(target_parts))
            } else {
                crate::raytrace::SceneBvh::build(&tmp_scene, None, None)
            }
        } else if self_only {
            crate::raytrace::SceneBvh::build(scene, None, Some(target_parts))
        } else {
            crate::raytrace::SceneBvh::build(scene, None, None)
        };

        let wu = self.width as usize;
        let hu = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let n_px = wu * hu;

        let mut covered = vec![false; n_px];
        let mut g_pos = vec![crate::math::Vec3::ZERO; n_px];
        let mut g_gn = vec![crate::math::Vec3::Y; n_px];
        let mut g_sn = vec![crate::math::Vec3::Y; n_px];
        let mut curv_buf = vec![0.5f32; n_px];
        let mut grad_buf = vec![0.5f32; n_px];

        // 1) Compute welded vertex curvature + rasterize every triangle into UV space
        let mut parts_baked = 0usize;
        let mut overlap_hits = 0usize;
        for pn in target_parts {
            let Some(p) = scene.parts.get(pn) else { continue };
            if p.mesh.is_empty() || p.mesh.uvs.len() != p.mesh.positions.len() {
                continue;
            }
            let mut mesh = p.mesh.clone();
            mesh.resolve_periodic_uvs();
            if mesh.normals.len() != mesh.positions.len() {
                mesh.compute_normals();
            }
            let nv = mesh.positions.len();
            // Position-welded vertex graph so UV seam duplicates share neighbors & curvature cleanly
            let q_inv = 1.0 / (diag * 1e-4).max(1e-5);
            let mut gmap: std::collections::HashMap<(i64, i64, i64), usize> = std::collections::HashMap::new();
            let mut v_to_g = vec![0usize; nv];
            let mut gp: Vec<crate::math::Vec3> = Vec::new();
            let mut gn_sum: Vec<crate::math::Vec3> = Vec::new();
            for i in 0..nv {
                let vp = mesh.positions[i];
                let k = ((vp.x * q_inv).round() as i64, (vp.y * q_inv).round() as i64, (vp.z * q_inv).round() as i64);
                let gi = *gmap.entry(k).or_insert_with(|| {
                    let id = gp.len();
                    gp.push(vp);
                    gn_sum.push(crate::math::Vec3::ZERO);
                    id
                });
                v_to_g[i] = gi;
            }
            let ng = gp.len();
            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); ng];
            let mut tri_gn: Vec<crate::math::Vec3> = Vec::with_capacity(mesh.indices.len());
            for &[a, b, c] in &mesh.indices {
                let pa = mesh.positions[a as usize];
                let pb = mesh.positions[b as usize];
                let pc = mesh.positions[c as usize];
                let cr = (pb - pa).cross(pc - pa);
                let n_tri = cr.norm_or(crate::math::Vec3::Y);
                tri_gn.push(n_tri);
                let ga = v_to_g[a as usize];
                let gb = v_to_g[b as usize];
                let gc = v_to_g[c as usize];
                gn_sum[ga] = gn_sum[ga] + cr;
                gn_sum[gb] = gn_sum[gb] + cr;
                gn_sum[gc] = gn_sum[gc] + cr;
                for (u, v) in [(ga, gb), (gb, gc), (gc, ga)] {
                    if u != v {
                        if !adj[u].contains(&v) { adj[u].push(v); }
                        if !adj[v].contains(&u) { adj[v].push(u); }
                    }
                }
            }
            let mut g_norm: Vec<crate::math::Vec3> = Vec::with_capacity(ng);
            for gi in 0..ng {
                g_norm.push(gn_sum[gi].norm_or(crate::math::Vec3::Y));
            }
            let mut g_curv = vec![0.5f32; ng];
            for gi in 0..ng {
                if adj[gi].is_empty() {
                    continue;
                }
                let p0 = gp[gi];
                let n0 = g_norm[gi];
                let mut sum_signed = 0.0f32;
                let mut sum_len = 0.0f32;
                for &nb in &adj[gi] {
                    let dp = gp[nb] - p0;
                    let len = dp.len().max(1e-6);
                    // Convex ridge: neighbor lies behind tangent plane -> (-dp).dot(n0) > 0, and (n0 - n_nb).dot(-dp) > 0
                    let pos_term = (-dp).dot(n0) / len;
                    let nrm_term = (g_norm[nb] - n0).dot(dp) / len;
                    sum_signed += pos_term * 0.65 + nrm_term * 0.35;
                    sum_len += 1.0;
                }
                let mean_s = sum_signed / sum_len.max(1.0);
                g_curv[gi] = (0.5 + 0.5 * (mean_s * 2.4 * c_contrast).tanh()).clamp(0.0, 1.0);
            }

            // Rasterize triangles into UV space (supports wrapped UVs across integer cells cleanly!)
            for (ti, &[ia, ib, ic]) in mesh.indices.iter().enumerate() {
                let ua = mesh.uvs[ia as usize];
                let ub = mesh.uvs[ib as usize];
                let uc = mesh.uvs[ic as usize];
                if !(ua[0].is_finite() && ua[1].is_finite() && ub[0].is_finite() && ub[1].is_finite() && uc[0].is_finite() && uc[1].is_finite()) {
                    continue;
                }
                let pa = mesh.positions[ia as usize];
                let pb = mesh.positions[ib as usize];
                let pc = mesh.positions[ic as usize];
                let sna = mesh.normals[ia as usize].norm_or(tri_gn[ti]);
                let snb = mesh.normals[ib as usize].norm_or(tri_gn[ti]);
                let snc = mesh.normals[ic as usize].norm_or(tri_gn[ti]);
                let ca = g_curv[v_to_g[ia as usize]];
                let cb = g_curv[v_to_g[ib as usize]];
                let cc = g_curv[v_to_g[ic as usize]];
                let ga = ((pa.y - y_min) / y_span).clamp(0.0, 1.0);
                let gb = ((pb.y - y_min) / y_span).clamp(0.0, 1.0);
                let gc = ((pc.y - y_min) / y_span).clamp(0.0, 1.0);
                let tgn = tri_gn[ti];

                let min_u = ua[0].min(ub[0]).min(uc[0]);
                let max_u = ua[0].max(ub[0]).max(uc[0]);
                let min_v = ua[1].min(ub[1]).min(uc[1]);
                let max_v = ua[1].max(ub[1]).max(uc[1]);
                let cell_u0 = min_u.floor() as i32;
                let cell_u1 = (max_u - 1e-6).floor().max(min_u.floor()) as i32;
                let cell_v0 = min_v.floor() as i32;
                let cell_v1 = (max_v - 1e-6).floor().max(min_v.floor()) as i32;

                // Cap excessive tile repeats per single triangle so extreme uv_scale never stalls
                let cu0 = cell_u0;
                let cu1 = cell_u1.min(cu0.saturating_add(4));
                let cv0 = cell_v0;
                let cv1 = cell_v1.min(cv0.saturating_add(4));

                for cv in cv0..=cv1 {
                    let sv = cv as f32;
                    for cu in cu0..=cu1 {
                        let su = cu as f32;
                        let ax = (ua[0] - su) * wf;
                        let ay = (ua[1] - sv) * hf;
                        let bx = (ub[0] - su) * wf;
                        let by = (ub[1] - sv) * hf;
                        let cx = (uc[0] - su) * wf;
                        let cy = (uc[1] - sv) * hf;
                        let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                        if area.abs() < 1e-6 {
                            continue;
                        }
                        let inv_area = 1.0 / area;
                        let x0 = (ax.min(bx).min(cx).floor() as i32).max(0);
                        let x1 = (ax.max(bx).max(cx).ceil() as i32).min(wu as i32 - 1);
                        let y0 = (ay.min(by).min(cy).floor() as i32).max(0);
                        let y1 = (ay.max(by).max(cy).ceil() as i32).min(hu as i32 - 1);
                        if x0 > x1 || y0 > y1 {
                            continue;
                        }
                        for py in y0..=y1 {
                            let sy_p = py as f32 + 0.5;
                            let row = py as usize * wu;
                            for px in x0..=x1 {
                                let sx_p = px as f32 + 0.5;
                                let w0 = ((bx - sx_p) * (cy - sy_p) - (cx - sx_p) * (by - sy_p)) * inv_area;
                                let w1 = ((cx - sx_p) * (ay - sy_p) - (ax - sx_p) * (cy - sy_p)) * inv_area;
                                let w2 = 1.0 - w0 - w1;
                                if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                                    let idx = row + px as usize;
                                    let ww0 = w0.max(0.0);
                                    let ww1 = w1.max(0.0);
                                    let ww2 = w2.max(0.0);
                                    let ws = (ww0 + ww1 + ww2).max(1e-6);
                                    let (b0, b1, b2) = (ww0 / ws, ww1 / ws, ww2 / ws);
                                    if covered[idx] {
                                        overlap_hits += 1;
                                    }
                                    covered[idx] = true;
                                    g_pos[idx] = pa * b0 + pb * b1 + pc * b2;
                                    g_gn[idx] = tgn;
                                    g_sn[idx] = (sna * b0 + snb * b1 + snc * b2).norm_or(tgn);
                                    curv_buf[idx] = (ca * b0 + cb * b1 + cc * b2).clamp(0.0, 1.0);
                                    grad_buf[idx] = (ga * b0 + gb * b1 + gc * b2).clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                }
            }
            parts_baked += 1;
        }

        let covered_count = covered.iter().filter(|&&c| c).count();
        if covered_count == 0 {
            return Err("no UV pixels were covered by the target meshes (check UVs with inspect mode='uv')".into());
        }

        // 2) Multi-threaded Raytraced Ambient Occlusion + Optional Inward Thickness (SSS) over all covered texels
        let mut ao_buf = vec![1.0f32; n_px];
        let mut thick_buf = vec![1.0f32; n_px];
        let ray_eps = (diag * 0.0006).clamp(1e-5, 0.003);
        let threads = tex_threads(wu, hu);
        let rows_per = (hu + threads - 1) / threads;
        let bvh_ref = &bvh;
        let cov_ref = &covered;
        let pos_ref = &g_pos;
        let gn_ref = &g_gn;
        let sn_ref = &g_sn;
        let thick_rays = (rays / 2).clamp(4, 32);

        std::thread::scope(|sc| {
            let mut ao_it = ao_buf.chunks_mut(rows_per * wu);
            let mut th_it = thick_buf.chunks_mut(rows_per * wu);
            let mut bi = 0usize;
            while let (Some(ao_band), Some(th_band)) = (ao_it.next(), th_it.next()) {
                let y0 = bi * rows_per;
                let bh = ao_band.len() / wu;
                bi += 1;
                sc.spawn(move || {
                    for ly in 0..bh {
                        let py = y0 + ly;
                        let g_row = py * wu;
                        let l_row = ly * wu;
                        for px in 0..wu {
                            let gi = g_row + px;
                            if !cov_ref[gi] {
                                continue;
                            }
                            let gn = gn_ref[gi];
                            let mut sn = sn_ref[gi];
                            if sn.dot(gn) < 0.0 {
                                sn = -sn;
                            }
                            let orig = pos_ref[gi] + gn * ray_eps;
                            let (t1, t2) = crate::math::basis_from_tangent(sn);
                            // R2 quasi-random low-discrepancy stratified hemisphere sampling!
                            let mut h0 = (px as u32).wrapping_mul(73856093)
                                ^ (py as u32).wrapping_mul(19349663)
                                ^ seed.wrapping_mul(83492791);
                            h0 ^= h0 >> 16; h0 = h0.wrapping_mul(0x7feb352d); h0 ^= h0 >> 15;
                            let sh_x = (h0 & 0x00FF_FFFF) as f32 / 16777216.0;
                            let h1 = h0.wrapping_mul(0x846ca68b) ^ (h0 >> 13);
                            let sh_y = (h1 & 0x00FF_FFFF) as f32 / 16777216.0;
                            let mut hits = 0u32;
                            for s in 0..rays {
                                let sf = s as f32 + 0.5;
                                let u1 = (sh_x + sf * 0.7548776662).fract();
                                let u2 = (sh_y + sf * 0.5698402910).fract();
                                let r_s = u1.sqrt();
                                let phi = std::f32::consts::TAU * u2;
                                let lx = r_s * phi.cos();
                                let ly_d = r_s * phi.sin();
                                let lz = (1.0 - u1).max(0.0).sqrt();
                                let mut dir = (t1 * lx + t2 * ly_d + sn * lz).norm_or(gn);
                                if dir.dot(gn) <= 0.01 {
                                    dir = (dir + gn * 0.25).norm_or(gn);
                                }
                                if bvh_ref.occluded(orig, dir, ao_dist) {
                                    hits += 1;
                                }
                            }
                            ao_band[l_row + px] = (1.0 - hits as f32 / rays as f32).clamp(0.0, 1.0);

                            if do_thick {
                                // Raytrace inward hemisphere (-sn) to measure physical mesh thickness for SSS!
                                let orig_in = pos_ref[gi] - gn * (ray_eps * 2.5);
                                let in_n = -sn;
                                let (it1, it2) = crate::math::basis_from_tangent(in_n);
                                let mut dist_acc = 0.0f32;
                                for s in 0..thick_rays {
                                    let sf = s as f32 + 0.5;
                                    let u1 = (sh_y + sf * 0.7548776662).fract();
                                    let u2 = (sh_x + sf * 0.5698402910).fract();
                                    // Tighter inward cone (65°) focuses on opposing wall rather than grazing edges
                                    let r_s = (u1 * 0.75).sqrt();
                                    let phi = std::f32::consts::TAU * u2;
                                    let lx = r_s * phi.cos();
                                    let ly_d = r_s * phi.sin();
                                    let lz = (1.0 - r_s * r_s).max(0.0).sqrt();
                                    let dir_in = (it1 * lx + it2 * ly_d + in_n * lz).norm_or(-gn);
                                    if let Some(hit) = bvh_ref.trace(orig_in, dir_in, thick_dist) {
                                        dist_acc += (hit.dist / thick_dist).clamp(0.0, 1.0);
                                    } else {
                                        dist_acc += 1.0;
                                    }
                                }
                                th_band[l_row + px] = (dist_acc / thick_rays as f32).clamp(0.0, 1.0);
                            }
                        }
                    }
                });
            }
        });

        // 3) BFS UV-island gutter dilation (`padding` px) -> zero black seams on mipmaps/UV edges!
        if pad > 0 {
            let mut dist = vec![u16::MAX; n_px];
            let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::with_capacity(covered_count / 2 + 64);
            for i in 0..n_px {
                if covered[i] {
                    dist[i] = 0;
                    queue.push_back(i);
                }
            }
            let max_d = pad as u16;
            while let Some(idx) = queue.pop_front() {
                let d = dist[idx];
                if d >= max_d {
                    continue;
                }
                let x = (idx % wu) as isize;
                let y = (idx / wu) as isize;
                let nd = d + 1;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = if self.tile { (x + dx).rem_euclid(wu as isize) as usize } else {
                        let tx = x + dx;
                        if tx < 0 || tx >= wu as isize { continue; }
                        tx as usize
                    };
                    let ny = if self.tile { (y + dy).rem_euclid(hu as isize) as usize } else {
                        let ty = y + dy;
                        if ty < 0 || ty >= hu as isize { continue; }
                        ty as usize
                    };
                    let ni = ny * wu + nx;
                    if dist[ni] == u16::MAX {
                        dist[ni] = nd;
                        ao_buf[ni] = ao_buf[idx];
                        curv_buf[ni] = curv_buf[idx];
                        grad_buf[ni] = grad_buf[idx];
                        if do_thick { thick_buf[ni] = thick_buf[idx]; }
                        queue.push_back(ni);
                    }
                }
            }
        }

        // Compute summary statistics over covered texels
        let (mut ao_min, mut ao_max, mut ao_sum) = (1.0f32, 0.0f32, 0.0f64);
        let (mut c_min, mut c_max) = (1.0f32, 0.0f32);
        let (mut t_min, mut t_max, mut t_sum) = (1.0f32, 0.0f32, 0.0f64);
        for i in 0..n_px {
            if covered[i] {
                ao_min = ao_min.min(ao_buf[i]);
                ao_max = ao_max.max(ao_buf[i]);
                ao_sum += ao_buf[i] as f64;
                c_min = c_min.min(curv_buf[i]);
                c_max = c_max.max(curv_buf[i]);
                if do_thick {
                    t_min = t_min.min(thick_buf[i]);
                    t_max = t_max.max(thick_buf[i]);
                    t_sum += thick_buf[i] as f64;
                }
            }
        }
        let ao_mean = (ao_sum / covered_count.max(1) as f64) as f32;
        let t_mean = (t_sum / covered_count.max(1) as f64) as f32;

        // 4) Commit baked maps to TexCanvas
        self.mesh_curvature = curv_buf.clone();
        self.mesh_grad_y = grad_buf.clone();
        if do_thick {
            self.mesh_thickness = thick_buf.clone();
        }
        self.has_mesh_bake = true;

        let write_scalar_to = |layer: &mut TexLayer, ch: &str, vals: &[f32]| -> Result<(), String> {
            match ch.trim().to_ascii_lowercase().as_str() {
                "ao" => { layer.ao.copy_from_slice(vals); layer.ao_mask.fill(1.0); }
                "height" => { layer.height.copy_from_slice(vals); layer.h_mask.fill(1.0); }
                "rough" | "roughness" => { layer.rough.copy_from_slice(vals); layer.r_mask.fill(1.0); }
                "metallic" | "metal" => { layer.metallic.copy_from_slice(vals); layer.m_mask.fill(1.0); }
                "albedo" | "color" => {
                    let d = layer.albedo.data_mut();
                    for (i, &v) in vals.iter().enumerate() {
                        let u = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                        let o = i * 4;
                        d[o] = u; d[o + 1] = u; d[o + 2] = u; d[o + 3] = 255;
                    }
                }
                other => return Err(format!("unknown bake target channel '{other}'; valid: ao, height, rough, metallic, albedo")),
            }
            Ok(())
        };

        let wrote_height = curv_to_channel.map(|c| c.trim().eq_ignore_ascii_case("height")).unwrap_or(false)
            || grad_to_channel.map(|c| c.trim().eq_ignore_ascii_case("height")).unwrap_or(false)
            || thickness_to_channel.map(|c| c.trim().eq_ignore_ascii_case("height")).unwrap_or(false);
        let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
        if write_ao {
            write_scalar_to(dst, "ao", &ao_buf)?;
        }
        if let Some(ch) = curv_to_channel {
            write_scalar_to(dst, ch, &curv_buf)?;
        }
        if let Some(ch) = grad_to_channel {
            write_scalar_to(dst, ch, &grad_buf)?;
        }
        if let Some(ch) = thickness_to_channel {
            write_scalar_to(dst, ch, &thick_buf)?;
        }
        if wrote_height {
            self.has_external_normal = false;
        }
        self.dirty = true;

        let overlap_pct = ((overlap_hits as f64 / covered_count.max(1) as f64) * 1000.0).round() / 10.0;
        let mut resp = serde_json::json!({
            "ok": true,
            "cmd": "tex_bake_mesh",
            "name": self.name,
            "parts_baked": parts_baked,
            "covered_pct": ((covered_count as f64 / n_px.max(1) as f64) * 1000.0).round() / 10.0,
            "uv_overlap_pct": overlap_pct,
            "ao_rays": rays,
            "ao_dist": (ao_dist * 1000.0).round() / 1000.0,
            "ao_min": (ao_min * 1000.0).round() / 1000.0,
            "ao_mean": (ao_mean * 1000.0).round() / 1000.0,
            "ao_max": (ao_max * 1000.0).round() / 1000.0,
            "curv_min": (c_min * 1000.0).round() / 1000.0,
            "curv_max": (c_max * 1000.0).round() / 1000.0,
            "thickness_baked": do_thick,
            "thickness_min": if do_thick { (t_min * 1000.0).round() / 1000.0 } else { 0.5 },
            "thickness_mean": if do_thick { (t_mean * 1000.0).round() / 1000.0 } else { 0.5 },
            "thickness_max": if do_thick { (t_max * 1000.0).round() / 1000.0 } else { 0.5 },
            "padding": pad,
            "expr_vars": ["ao", "curv", "grad_y", "thick", "zmask"],
        });
        if overlap_pct > 15.0 {
            resp["warnings"] = serde_json::json!([format!(
                "UV overlap detected ({overlap_pct:.1}% of covered texels shared by multiple faces); run uv_unwrap(part, mode='atlas') for unique non-overlapping 3D baking"
            )]);
        }
        Ok(resp)
    }

    /// Orthographically project a source `TexCanvas` (`decal`) onto `self`'s UV space using target 3D mesh
    /// positions, normals, and UVs (for eyes, facial makeup, scars, tattoos, guild crests, armor runes, decals).
    /// Features premultiplied bilinear decal sampling, smooth grazing-angle fade (`max_angle_deg`),
    /// multi-channel PBR projection (albedo + optional height/rough/metallic/emissive), and UV-gutter BFS padding
    /// that only dilates into empty gutter texels outside UV islands!
    #[allow(clippy::too_many_arguments)]
    pub fn project_decal_from_mesh(
        &mut self,
        decal: &mut TexCanvas,
        scene: &SceneData,
        target_parts: &[String],
        origin: crate::math::Vec3,
        dir: crate::math::Vec3,
        up_hint: crate::math::Vec3,
        width: f32,
        height: f32,
        max_angle_deg: f32,
        opacity: f32,
        blend: ScalarBlend,
        project_height_opt: Option<bool>,
        project_rough_opt: Option<bool>,
        project_metallic_opt: Option<bool>,
        project_emissive_opt: Option<bool>,
        mirror_x: bool,
        padding: u32,
    ) -> Result<Value, String> {
        if target_parts.is_empty() {
            return Err("tex_project requires at least one target part".into());
        }
        if !width.is_finite() || width <= 1e-5 || !height.is_finite() || height <= 1e-5 {
            return Err("tex_project width and height must be finite and > 0".into());
        }
        let dir_len = dir.len();
        if !dir_len.is_finite() || dir_len <= 1e-6 {
            return Err("tex_project dir must be a non-zero vector".into());
        }
        let fwd = dir * (1.0 / dir_len);
        let up_ref = if up_hint.len() > 1e-5 && up_hint.norm_or(crate::math::Vec3::Y).dot(fwd).abs() < 0.995 {
            up_hint.norm_or(crate::math::Vec3::Y)
        } else if fwd.y.abs() < 0.95 {
            crate::math::Vec3::Y
        } else {
            crate::math::Vec3::new(0.0, 0.0, -1.0)
        };
        let right = fwd.cross(up_ref).norm_or(crate::math::Vec3::X);
        let up = right.cross(fwd).norm_or(crate::math::Vec3::Y);

        let mut bounds = crate::math::Aabb::empty();
        let mut any_hidden_target = false;
        for pn in target_parts {
            let p = scene.parts.get(pn).ok_or_else(|| format!("part '{pn}' not found"))?;
            if !p.visible {
                any_hidden_target = true;
            }
            if p.mesh.is_empty() {
                continue;
            }
            if p.mesh.uvs.len() != p.mesh.positions.len() {
                return Err(format!("part '{pn}' has no UVs — run uv_unwrap(mode='atlas') or tex_apply before tex_project"));
            }
            let pb = p.mesh.bbox();
            if pb.is_valid() {
                bounds.expand(pb.min);
                bounds.expand(pb.max);
            }
        }
        if !bounds.is_valid() {
            return Err("tex_project target parts have no geometry".into());
        }

        // Build BVH over target parts for real 3D visibility / occlusion rejection (prevents projecting through hollow shells or layered meshes!)
        let bvh = if any_hidden_target {
            let mut tmp_scene = scene.clone();
            for pn in target_parts {
                if let Some(p) = tmp_scene.parts.get_mut(pn) {
                    p.visible = true;
                }
            }
            crate::raytrace::SceneBvh::build(&tmp_scene, None, Some(target_parts))
        } else {
            crate::raytrace::SceneBvh::build(scene, None, Some(target_parts))
        };
        let diag = bounds.size().len().max(1e-4);
        let ray_eps = (diag * 0.0008).clamp(1e-5, 0.004);
        let occ_dist = (diag * 4.0).max(1.0);

        // Flatten any unclosed layers on a temporary clone so decal Albedo + PBR channels stay 100% synchronized!
        let mut flat_clone;
        let d_src: &mut TexCanvas = if !decal.layer_stack.is_empty() {
            flat_clone = decal.clone();
            while !flat_clone.layer_stack.is_empty() {
                let _ = flat_clone.layer_end(1.0, BlendMode::SourceOver, 0.0);
            }
            &mut flat_clone
        } else {
            decal
        };
        d_src.ensure_baked();
        let dw = d_src.width.max(1) as usize;
        let dh = d_src.height.max(1) as usize;
        let d_alb = &d_src.baked_albedo;
        let d_h = &d_src.base.height;
        let d_r = &d_src.base.rough;
        let d_m = &d_src.base.metallic;
        let d_em = &d_src.base.emissive;

        // Variation-based auto-detection: only project PBR channels when the decal actually painted variation (never let flat tex_new defaults bg_height=0.05 / rough=0.78 carve craters or chalk glossy surfaces!)
        let (mut h_min, mut h_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut r_min, mut r_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut m_max = 0.0f32;
        let mut e_max = 0.0f32;
        for i in 0..(dw * dh) {
            h_min = h_min.min(d_h[i]);
            h_max = h_max.max(d_h[i]);
            r_min = r_min.min(d_r[i]);
            r_max = r_max.max(d_r[i]);
            if d_alb[i * 4 + 3] > 16 {
                m_max = m_max.max(d_m[i]);
                let em = d_em[i];
                e_max = e_max.max(em[0].max(em[1]).max(em[2]));
            }
        }
        let project_height = project_height_opt.unwrap_or((h_max - h_min) > 0.015);
        let project_rough = project_rough_opt.unwrap_or((r_max - r_min) > 0.015);
        let project_metallic = project_metallic_opt.unwrap_or(m_max > 0.015);
        let project_emissive = project_emissive_opt.unwrap_or(e_max > 0.01);

        // Premultiplied bilinear sampling of decal albedo (eliminates dark halo at alpha borders!)
        let sample_decal_rgba = |u: f32, v: f32| -> [f32; 4] {
            let fx = (u * dw as f32 - 0.5).clamp(0.0, (dw - 1) as f32);
            let fy = (v * dh as f32 - 0.5).clamp(0.0, (dh - 1) as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(dw - 1);
            let y1 = (y0 + 1).min(dh - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let ws = [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty];
            let idxs = [y0 * dw + x0, y0 * dw + x1, y1 * dw + x0, y1 * dw + x1];
            let (mut pr, mut pg, mut pb, mut pa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..4 {
                let o = idxs[k] * 4;
                let a = d_alb[o + 3] as f32 / 255.0;
                let wa = ws[k] * a;
                pr += (d_alb[o] as f32 / 255.0) * wa;
                pg += (d_alb[o + 1] as f32 / 255.0) * wa;
                pb += (d_alb[o + 2] as f32 / 255.0) * wa;
                pa += wa;
            }
            if pa > 1e-5 {
                let inv = 1.0 / pa;
                [(pr * inv).clamp(0.0, 1.0), (pg * inv).clamp(0.0, 1.0), (pb * inv).clamp(0.0, 1.0), pa.clamp(0.0, 1.0)]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            }
        };
        // Alpha-weighted bilinear sampling for scalar PBR channels (eliminates bg_height / rough trenches at cutout rims!)
        let sample_decal_f32 = |buf: &[f32], u: f32, v: f32| -> f32 {
            let fx = (u * dw as f32 - 0.5).clamp(0.0, (dw - 1) as f32);
            let fy = (v * dh as f32 - 0.5).clamp(0.0, (dh - 1) as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(dw - 1);
            let y1 = (y0 + 1).min(dh - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let ws = [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty];
            let idxs = [y0 * dw + x0, y0 * dw + x1, y1 * dw + x0, y1 * dw + x1];
            let (mut pv, mut pa) = (0.0f32, 0.0f32);
            for k in 0..4 {
                let a = d_alb[idxs[k] * 4 + 3] as f32 / 255.0;
                let wa = ws[k] * a;
                pv += buf[idxs[k]] * wa;
                pa += wa;
            }
            if pa > 1e-5 { pv / pa } else { buf[idxs[0]] }
        };
        let sample_decal_rgb3 = |buf: &[[f32; 3]], u: f32, v: f32| -> [f32; 3] {
            let fx = (u * dw as f32 - 0.5).clamp(0.0, (dw - 1) as f32);
            let fy = (v * dh as f32 - 0.5).clamp(0.0, (dh - 1) as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(dw - 1);
            let y1 = (y0 + 1).min(dh - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let ws = [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty];
            let idxs = [y0 * dw + x0, y0 * dw + x1, y1 * dw + x0, y1 * dw + x1];
            let (mut pr, mut pg, mut pb, mut pa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..4 {
                let a = d_alb[idxs[k] * 4 + 3] as f32 / 255.0;
                let wa = ws[k] * a;
                let c = buf[idxs[k]];
                pr += c[0] * wa; pg += c[1] * wa; pb += c[2] * wa;
                pa += wa;
            }
            if pa > 1e-5 {
                let inv = 1.0 / pa;
                [pr * inv, pg * inv, pb * inv]
            } else {
                buf[idxs[0]]
            }
        };

        let max_ang = max_angle_deg.clamp(1.0, 89.5);
        let fade_span = (max_ang * 0.22).min(12.0);
        let cos_min = max_ang.to_radians().cos();
        let cos_full = (max_ang - fade_span).max(0.0).to_radians().cos();
        let op_c = opacity.clamp(0.0, 1.0);
        let pad = padding.min(24);
        let inv_w = 1.0 / width;
        let inv_h = 1.0 / height;

        let wu = self.width as usize;
        let hu = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let n_px = wu * hu;

        let mut uv_covered = vec![false; n_px];
        let mut proj_hit = vec![false; n_px];
        let mut proj_depth = vec![f32::INFINITY; n_px];
        let mut proj_score = vec![0.0f32; n_px];
        let mut proj_cov = vec![0.0f32; n_px];
        let mut proj_rgba = vec![[0.0f32; 4]; n_px];
        let mut proj_h = if project_height { vec![0.5f32; n_px] } else { Vec::new() };
        let mut proj_r = if project_rough { vec![0.5f32; n_px] } else { Vec::new() };
        let mut proj_m = if project_metallic { vec![0.0f32; n_px] } else { Vec::new() };
        let mut proj_em = if project_emissive { vec![[0.0f32; 3]; n_px] } else { Vec::new() };

        let mut parts_projected = 0usize;
        for pn in target_parts {
            let Some(p) = scene.parts.get(pn) else { continue };
            if p.mesh.is_empty() || p.mesh.uvs.len() != p.mesh.positions.len() {
                continue;
            }
            let mut mesh = p.mesh.clone();
            mesh.resolve_periodic_uvs();
            if mesh.normals.len() != mesh.positions.len() {
                mesh.compute_normals();
            }
            for &[ia, ib, ic] in &mesh.indices {
                let ua = mesh.uvs[ia as usize];
                let ub = mesh.uvs[ib as usize];
                let uc = mesh.uvs[ic as usize];
                if !(ua[0].is_finite() && ua[1].is_finite() && ub[0].is_finite() && ub[1].is_finite() && uc[0].is_finite() && uc[1].is_finite()) {
                    continue;
                }
                let pa = mesh.positions[ia as usize];
                let pb = mesh.positions[ib as usize];
                let pc = mesh.positions[ic as usize];
                let tri_n = (pb - pa).cross(pc - pa).norm_or(crate::math::Vec3::Y);
                let na = mesh.normals[ia as usize].norm_or(tri_n);
                let nb = mesh.normals[ib as usize].norm_or(tri_n);
                let nc = mesh.normals[ic as usize].norm_or(tri_n);

                let min_u = ua[0].min(ub[0]).min(uc[0]);
                let max_u = ua[0].max(ub[0]).max(uc[0]);
                let min_v = ua[1].min(ub[1]).min(uc[1]);
                let max_v = ua[1].max(ub[1]).max(uc[1]);
                let cu0 = min_u.floor() as i32;
                let cu1 = ((max_u - 1e-6).floor().max(min_u.floor()) as i32).min(cu0.saturating_add(4));
                let cv0 = min_v.floor() as i32;
                let cv1 = ((max_v - 1e-6).floor().max(min_v.floor()) as i32).min(cv0.saturating_add(4));

                for cv in cv0..=cv1 {
                    let sv = cv as f32;
                    for cu in cu0..=cu1 {
                        let su = cu as f32;
                        let ax = (ua[0] - su) * wf;
                        let ay = (ua[1] - sv) * hf;
                        let bx = (ub[0] - su) * wf;
                        let by = (ub[1] - sv) * hf;
                        let cx = (uc[0] - su) * wf;
                        let cy = (uc[1] - sv) * hf;
                        let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                        if area.abs() < 1e-6 {
                            continue;
                        }
                        let inv_area = 1.0 / area;
                        let x0 = (ax.min(bx).min(cx).floor() as i32).max(0);
                        let x1 = (ax.max(bx).max(cx).ceil() as i32).min(wu as i32 - 1);
                        let y0 = (ay.min(by).min(cy).floor() as i32).max(0);
                        let y1 = (ay.max(by).max(cy).ceil() as i32).min(hu as i32 - 1);
                        if x0 > x1 || y0 > y1 {
                            continue;
                        }
                        for py in y0..=y1 {
                            let sy_p = py as f32 + 0.5;
                            let row = py as usize * wu;
                            for px in x0..=x1 {
                                let sx_p = px as f32 + 0.5;
                                let w0 = ((bx - sx_p) * (cy - sy_p) - (cx - sx_p) * (by - sy_p)) * inv_area;
                                let w1 = ((cx - sx_p) * (ay - sy_p) - (ax - sx_p) * (cy - sy_p)) * inv_area;
                                let w2 = 1.0 - w0 - w1;
                                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                                    continue;
                                }
                                let idx = row + px as usize;
                                uv_covered[idx] = true;

                                let ww0 = w0.max(0.0);
                                let ww1 = w1.max(0.0);
                                let ww2 = w2.max(0.0);
                                let ws = (ww0 + ww1 + ww2).max(1e-6);
                                let (b0, b1, b2) = (ww0 / ws, ww1 / ws, ww2 / ws);
                                let wp = pa * b0 + pb * b1 + pc * b2;
                                // When mirror_x=true, project BOTH the primary frustum AND its X=0 mirrored twin so left+right sides match symmetrically!
                                let mut proj_passes = [(origin, fwd, right, up); 2];
                                let n_passes = if mirror_x {
                                    proj_passes[1] = (
                                        crate::math::Vec3::new(-origin.x, origin.y, origin.z),
                                        crate::math::Vec3::new(-fwd.x, fwd.y, fwd.z),
                                        crate::math::Vec3::new(-right.x, right.y, right.z),
                                        crate::math::Vec3::new(-up.x, up.y, up.z),
                                    );
                                    2
                                } else {
                                    1
                                };
                                for &(p_origin, p_fwd, p_right, p_up) in &proj_passes[..n_passes] {
                                    let rel = wp - p_origin;
                                    let du = rel.dot(p_right) * inv_w + 0.5;
                                    let dv = 0.5 - rel.dot(p_up) * inv_h;
                                    if du < 0.0 || du > 1.0 || dv < 0.0 || dv > 1.0 {
                                        continue;
                                    }
                                    // Respect flat_shading & geometric face orientation so side walls of flat meshes never catch corner bleed!
                                    if tri_n.dot(-p_fwd) <= 1e-4 {
                                        continue;
                                    }
                                    let wn = if mesh.flat_shading {
                                        tri_n
                                    } else {
                                        (na * b0 + nb * b1 + nc * b2).norm_or(tri_n)
                                    };
                                    let facing = wn.dot(-p_fwd);
                                    if facing <= cos_min {
                                        continue;
                                    }
                                    // 3D BVH occlusion test toward projector (-p_fwd): blocks projection onto hidden inner walls / rear layers!
                                    if bvh.occluded(wp + tri_n * ray_eps, -p_fwd, occ_dist) {
                                        continue;
                                    }
                                    let angle_w = if cos_full > cos_min + 1e-5 {
                                        let t = ((facing - cos_min) / (cos_full - cos_min)).clamp(0.0, 1.0);
                                        t * t * (3.0 - 2.0 * t)
                                    } else {
                                        1.0
                                    };
                                    let rgba = sample_decal_rgba(du, dv);
                                    let eff_cov = (angle_w * op_c).clamp(0.0, 1.0);
                                    let depth = rel.dot(p_fwd);
                                    let score = facing * (rgba[3] + 0.01);
                                    if rgba[3] <= 1e-4 || eff_cov <= 1e-4 {
                                        continue;
                                    }
                                    let closer = depth < proj_depth[idx] - ray_eps * 2.0;
                                    let tied_better = (depth - proj_depth[idx]).abs() <= ray_eps * 2.0 && score > proj_score[idx];
                                    if !proj_hit[idx] || closer || tied_better {
                                        proj_hit[idx] = true;
                                        proj_depth[idx] = depth;
                                        proj_score[idx] = score;
                                        proj_cov[idx] = eff_cov;
                                        proj_rgba[idx] = rgba;
                                        if project_height { proj_h[idx] = sample_decal_f32(d_h, du, dv); }
                                        if project_rough { proj_r[idx] = sample_decal_f32(d_r, du, dv); }
                                        if project_metallic { proj_m[idx] = sample_decal_f32(d_m, du, dv); }
                                        if project_emissive { proj_em[idx] = sample_decal_rgb3(d_em, du, dv); }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            parts_projected += 1;
        }

        let direct_hits = proj_hit.iter().filter(|&&h| h).count();

        // BFS gutter padding ONLY into empty UV gutter (`!uv_covered[ni]`) so decals cross UV seams cleanly without bleeding inside islands!
        if pad > 0 && direct_hits > 0 {
            let mut dist = vec![u16::MAX; n_px];
            let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::with_capacity(direct_hits.min(8192));
            for i in 0..n_px {
                if proj_hit[i] {
                    dist[i] = 0;
                    queue.push_back(i);
                }
            }
            let max_d = pad as u16;
            while let Some(idx) = queue.pop_front() {
                let d = dist[idx];
                if d >= max_d {
                    continue;
                }
                let x = (idx % wu) as isize;
                let y = (idx / wu) as isize;
                let nd = d + 1;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = if self.tile {
                        (x + dx).rem_euclid(wu as isize) as usize
                    } else {
                        let tx = x + dx;
                        if tx < 0 || tx >= wu as isize { continue; }
                        tx as usize
                    };
                    let ny = if self.tile {
                        (y + dy).rem_euclid(hu as isize) as usize
                    } else {
                        let ty = y + dy;
                        if ty < 0 || ty >= hu as isize { continue; }
                        ty as usize
                    };
                    let ni = ny * wu + nx;
                    if !uv_covered[ni] && dist[ni] == u16::MAX {
                        dist[ni] = nd;
                        proj_hit[ni] = true;
                        proj_cov[ni] = proj_cov[idx];
                        proj_rgba[ni] = proj_rgba[idx];
                        if project_height { proj_h[ni] = proj_h[idx]; }
                        if project_rough { proj_r[ni] = proj_r[idx]; }
                        if project_metallic { proj_m[ni] = proj_m[idx]; }
                        if project_emissive { proj_em[ni] = proj_em[idx]; }
                        queue.push_back(ni);
                    }
                }
            }
        }

        // Composite onto destination active layer (respecting active clip mask & temp layer masks!)
        let clip_clone = self.clip_stack.last().cloned();
        let clip_data = clip_clone.as_ref().map(|m| m.data());
        let is_temp = !self.layer_stack.is_empty();
        let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
        let alb_data = dst.albedo.data_mut();
        let mut written_px = 0usize;
        for i in 0..n_px {
            if !proj_hit[i] {
                continue;
            }
            let mut cov = proj_cov[i];
            if let Some(cd) = clip_data {
                cov *= cd[i] as f32 / 255.0;
                if cov <= 1e-4 {
                    continue;
                }
            }
            let rgba = proj_rgba[i];
            composite_straight_rgba(alb_data, i * 4, rgba, cov, blend);
            let sc = (cov * rgba[3]).clamp(0.0, 1.0);
            if project_height {
                dst.height[i] = blend.apply(dst.height[i], proj_h[i], sc).clamp(0.0, 1.0);
                if is_temp { dst.h_mask[i] = dst.h_mask[i].max(sc); }
            }
            if project_rough {
                dst.rough[i] = (dst.rough[i] + (proj_r[i] - dst.rough[i]) * sc).clamp(0.0, 1.0);
                if is_temp { dst.r_mask[i] = dst.r_mask[i].max(sc); }
            }
            if project_metallic {
                dst.metallic[i] = (dst.metallic[i] + (proj_m[i] - dst.metallic[i]) * sc).clamp(0.0, 1.0);
                if is_temp { dst.m_mask[i] = dst.m_mask[i].max(sc); }
            }
            if project_emissive {
                dst.emissive[i][0] += (proj_em[i][0] - dst.emissive[i][0]) * sc;
                dst.emissive[i][1] += (proj_em[i][1] - dst.emissive[i][1]) * sc;
                dst.emissive[i][2] += (proj_em[i][2] - dst.emissive[i][2]) * sc;
                if is_temp { dst.e_mask[i] = dst.e_mask[i].max(sc); }
            }
            written_px += 1;
        }
        if written_px > 0 {
            if project_height {
                self.has_external_normal = false;
            }
            self.dirty = true;
        }
        Ok(serde_json::json!({
            "ok": true,
            "cmd": "tex_project",
            "name": self.name,
            "decal": d_src.name,
            "parts_projected": parts_projected,
            "projected_px": direct_hits,
            "written_px": written_px,
            "covered_pct": ((direct_hits as f64 / n_px.max(1) as f64) * 1000.0).round() / 10.0,
            "channels_projected": {
                "albedo": true, "height": project_height, "rough": project_rough,
                "metallic": project_metallic, "emissive": project_emissive
            },
            "origin": origin.to_arr(),
            "dir": fwd.to_arr(),
            "size": [width, height],
            "mirror_x": mirror_x,
            "padding": pad,
        }))
    }

    /// Seamless 360° normal-weighted multi-view projection (`tex_project_multiview`, Pillar 5.2)!
    /// Accumulates multiple orthographic views (Front/Left/Right/Back/Top) weighted by `max(0, dot(N, -dir))^blend_power`
    /// in a single normalized pass so seams between front & side projections blend invisibly!
    #[allow(clippy::too_many_arguments)]
    pub fn project_multiview_from_mesh(
        &mut self,
        scene: &SceneData,
        target_parts: &[String],
        views: &mut [(TexCanvas, crate::math::Vec3, crate::math::Vec3, crate::math::Vec3, f32, f32, bool, f32)],
        blend_power: f32,
        opacity: f32,
        padding: u32,
    ) -> Result<Value, String> {
        if target_parts.is_empty() || views.is_empty() {
            return Err("tex_project_multiview requires target parts and at least 1 view".into());
        }
        let mut bounds = crate::math::Aabb::empty();
        for pn in target_parts {
            let p = scene.parts.get(pn).ok_or_else(|| format!("part '{pn}' not found"))?;
            if p.mesh.is_empty() { continue; }
            if p.mesh.uvs.len() != p.mesh.positions.len() {
                return Err(format!("part '{pn}' has no UVs — run uv_unwrap first"));
            }
            bounds = bounds.union(&p.mesh.bbox());
        }
        if !bounds.is_valid() {
            return Err("tex_project_multiview target parts have no geometry".into());
        }
        let mut bvh_scene_holder: Option<SceneData> = None;
        if target_parts.iter().any(|pn| scene.parts.get(pn).map(|p| !p.visible).unwrap_or(false)) {
            let mut sc = scene.clone();
            for pn in target_parts {
                if let Some(p) = sc.parts.get_mut(pn) { p.visible = true; }
            }
            bvh_scene_holder = Some(sc);
        }
        let bvh_scene = bvh_scene_holder.as_ref().unwrap_or(scene);
        let bvh = crate::raytrace::SceneBvh::build(bvh_scene, None, Some(target_parts));
        let diag = bounds.size().len().max(1e-4);
        let ray_eps = (diag * 0.0008).clamp(1e-5, 0.004);
        let occ_dist = (diag * 4.0).max(1.0);
        let bp = blend_power.clamp(0.5, 12.0);
        let op_c = opacity.clamp(0.0, 1.0);
        let pad = padding.min(24);

        for (vi, (dc, _, _, _, vw, vh, _, _)) in views.iter_mut().enumerate() {
            if !vw.is_finite() || *vw <= 0.0 || !vh.is_finite() || *vh <= 0.0 {
                return Err(format!("tex_project_multiview views[{vi}] width and height must be positive finite numbers"));
            }
            while !dc.layer_stack.is_empty() {
                dc.layer_end(1.0, BlendMode::SourceOver, 0.0)?;
            }
            dc.ensure_baked();
        }

        let wu = self.width as usize;
        let hu = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let n_px = wu * hu;

        let mut uv_covered = vec![false; n_px];
        let mut acc_rgba = vec![[0.0f32; 4]; n_px];
        let mut acc_w = vec![0.0f32; n_px];

        let view_frames: Vec<(crate::math::Vec3, crate::math::Vec3, crate::math::Vec3, crate::math::Vec3, f32, f32, bool, f32)> = views
            .iter()
            .map(|(_, origin, dir, up_hint, w, h, mx, v_op)| {
                let fwd = dir.norm_or(crate::math::Vec3::new(0.0, 0.0, -1.0));
                let up_ref = if up_hint.len() > 1e-5 && up_hint.norm_or(crate::math::Vec3::Y).dot(fwd).abs() < 0.995 {
                    up_hint.norm_or(crate::math::Vec3::Y)
                } else if fwd.y.abs() < 0.95 {
                    crate::math::Vec3::Y
                } else {
                    crate::math::Vec3::new(0.0, 0.0, -1.0)
                };
                let right = fwd.cross(up_ref).norm_or(crate::math::Vec3::X);
                let up = right.cross(fwd).norm_or(crate::math::Vec3::Y);
                (*origin, fwd, right, up, 1.0 / *w, 1.0 / *h, *mx, v_op.clamp(0.0, 1.0))
            })
            .collect();

        for pn in target_parts {
            let Some(p) = scene.parts.get(pn) else { continue };
            if p.mesh.is_empty() || p.mesh.uvs.len() != p.mesh.positions.len() { continue; }
            let mut mesh = p.mesh.clone();
            mesh.resolve_periodic_uvs();
            mesh.ensure_normals();
            for &[ia, ib, ic] in &mesh.indices {
                let ua = mesh.uvs[ia as usize];
                let ub = mesh.uvs[ib as usize];
                let uc = mesh.uvs[ic as usize];
                if !(ua[0].is_finite() && ua[1].is_finite() && ub[0].is_finite() && ub[1].is_finite() && uc[0].is_finite() && uc[1].is_finite()) {
                    continue;
                }
                let pa = mesh.positions[ia as usize];
                let pb = mesh.positions[ib as usize];
                let pc = mesh.positions[ic as usize];
                let tri_n = (pb - pa).cross(pc - pa).norm_or(crate::math::Vec3::Y);
                let na = mesh.normals[ia as usize].norm_or(tri_n);
                let nb = mesh.normals[ib as usize].norm_or(tri_n);
                let nc = mesh.normals[ic as usize].norm_or(tri_n);

                let min_u = ua[0].min(ub[0]).min(uc[0]);
                let max_u = ua[0].max(ub[0]).max(uc[0]);
                let min_v = ua[1].min(ub[1]).min(uc[1]);
                let max_v = ua[1].max(ub[1]).max(uc[1]);
                let cu0 = min_u.floor() as i32;
                let cu1 = ((max_u - 1e-6).floor().max(min_u.floor()) as i32).min(cu0.saturating_add(4));
                let cv0 = min_v.floor() as i32;
                let cv1 = ((max_v - 1e-6).floor().max(min_v.floor()) as i32).min(cv0.saturating_add(4));

                for cv in cv0..=cv1 {
                    let sv = cv as f32;
                    for cu in cu0..=cu1 {
                        let su = cu as f32;
                        let ax = (ua[0] - su) * wf; let ay = (ua[1] - sv) * hf;
                        let bx = (ub[0] - su) * wf; let by = (ub[1] - sv) * hf;
                        let cx = (uc[0] - su) * wf; let cy = (uc[1] - sv) * hf;
                        let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                        if area.abs() < 1e-6 { continue; }
                        let inv_area = 1.0 / area;
                        let x0 = (ax.min(bx).min(cx).floor() as i32).max(0);
                        let x1 = (ax.max(bx).max(cx).ceil() as i32).min(wu as i32 - 1);
                        let y0 = (ay.min(by).min(cy).floor() as i32).max(0);
                        let y1 = (ay.max(by).max(cy).ceil() as i32).min(hu as i32 - 1);
                        if x0 > x1 || y0 > y1 { continue; }
                        for py in y0..=y1 {
                            let sy_p = py as f32 + 0.5;
                            let row = py as usize * wu;
                            for px in x0..=x1 {
                                let sx_p = px as f32 + 0.5;
                                let w0 = ((bx - sx_p) * (cy - sy_p) - (cx - sx_p) * (by - sy_p)) * inv_area;
                                let w1 = ((cx - sx_p) * (ay - sy_p) - (ax - sx_p) * (cy - sy_p)) * inv_area;
                                let w2 = 1.0 - w0 - w1;
                                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 { continue; }
                                let idx = row + px as usize;
                                uv_covered[idx] = true;
                                let ws = (w0.max(0.0) + w1.max(0.0) + w2.max(0.0)).max(1e-6);
                                let (b0, b1, b2) = (w0.max(0.0) / ws, w1.max(0.0) / ws, w2.max(0.0) / ws);
                                let wp = pa * b0 + pb * b1 + pc * b2;
                                let wn = if mesh.flat_shading { tri_n } else { (na * b0 + nb * b1 + nc * b2).norm_or(tri_n) };
                                for (vi_idx, &(origin, fwd, right, up, inv_w, inv_h, mx, v_op)) in view_frames.iter().enumerate() {
                                    let facing = wn.dot(-fwd);
                                    if facing <= 0.08 { continue; }
                                    let rel = wp - origin;
                                    let du_raw = rel.dot(right) * inv_w + 0.5;
                                    let dv = 0.5 - rel.dot(up) * inv_h;
                                    if du_raw < 0.0 || du_raw > 1.0 || dv < 0.0 || dv > 1.0 { continue; }
                                    if bvh.occluded(wp + tri_n * ray_eps, -fwd, occ_dist) { continue; }
                                    let du = if mx { 1.0 - du_raw } else { du_raw };
                                    let dc = &views[vi_idx].0;
                                    let dw = dc.width.max(1) as usize;
                                    let dh = dc.height.max(1) as usize;
                                    let dx_i = ((du * dw as f32).floor() as usize).min(dw - 1);
                                    let dy_i = ((dv * dh as f32).floor() as usize).min(dh - 1);
                                    let o = (dy_i * dw + dx_i) * 4;
                                    let a = dc.baked_albedo[o + 3] as f32 / 255.0;
                                    if a <= 1e-4 { continue; }
                                    let w_view = facing.powf(bp) * a * v_op;
                                    acc_rgba[idx][0] += (dc.baked_albedo[o] as f32 / 255.0) * w_view;
                                    acc_rgba[idx][1] += (dc.baked_albedo[o + 1] as f32 / 255.0) * w_view;
                                    acc_rgba[idx][2] += (dc.baked_albedo[o + 2] as f32 / 255.0) * w_view;
                                    acc_rgba[idx][3] += a * w_view;
                                    acc_w[idx] += w_view;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut hit = vec![false; n_px];
        let mut out_rgba = vec![[0.0f32; 4]; n_px];
        let mut direct_hits = 0usize;
        for i in 0..n_px {
            if acc_w[i] > 1e-5 {
                let inv = 1.0 / acc_w[i];
                out_rgba[i] = [
                    (acc_rgba[i][0] * inv).clamp(0.0, 1.0),
                    (acc_rgba[i][1] * inv).clamp(0.0, 1.0),
                    (acc_rgba[i][2] * inv).clamp(0.0, 1.0),
                    (acc_rgba[i][3] * inv).clamp(0.0, 1.0),
                ];
                hit[i] = true;
                direct_hits += 1;
            }
        }
        if pad > 0 && direct_hits > 0 {
            let mut dist = vec![u16::MAX; n_px];
            let mut q: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
            for i in 0..n_px {
                if hit[i] { dist[i] = 0; q.push_back(i); }
            }
            while let Some(idx) = q.pop_front() {
                if dist[idx] >= pad as u16 { continue; }
                let x = (idx % wu) as isize;
                let y = (idx / wu) as isize;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let tx = x + dx; let ty = y + dy;
                    if tx < 0 || tx >= wu as isize || ty < 0 || ty >= hu as isize { continue; }
                    let ni = ty as usize * wu + tx as usize;
                    if !uv_covered[ni] && dist[ni] == u16::MAX {
                        dist[ni] = dist[idx] + 1;
                        hit[ni] = true;
                        out_rgba[ni] = out_rgba[idx];
                        q.push_back(ni);
                    }
                }
            }
        }

        let clip_data = self.clip_stack.last().map(|m| m.data().to_vec());
        let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
        let alb_data = dst.albedo.data_mut();
        let mut written = 0usize;
        for i in 0..n_px {
            if !hit[i] { continue; }
            let mut cov = op_c;
            if let Some(ref cd) = clip_data {
                cov *= cd[i] as f32 / 255.0;
                if cov <= 1e-4 { continue; }
            }
            composite_straight_rgba(alb_data, i * 4, out_rgba[i], cov, ScalarBlend::Replace);
            written += 1;
        }
        if written > 0 {
            self.dirty = true;
        }
        Ok(serde_json::json!({
            "ok": true,
            "cmd": "tex_project_multiview",
            "name": self.name,
            "views_used": views.len(),
            "projected_px": direct_hits,
            "written_px": written,
            "covered_pct": ((direct_hits as f64 / n_px.max(1) as f64) * 1000.0).round() / 10.0,
        }))
    }

    /// Rasterize a mesh's semantic vertex zone(s) into a UV-space mask (`tex_zone_mask`, Pillar 5.3)!
    /// Stores the mask into `self.zone_masks[mask_name]` (immediately usable as `zone("name")` and `zmask` in `tex_expr`!)
    /// and optionally writes it to a channel or activates it as a `tiny-skia` clip mask!
    #[allow(clippy::too_many_arguments)]
    pub fn bake_zone_mask_from_mesh(
        &mut self,
        scene: &SceneData,
        part_name: &str,
        zone_spec: &str,
        mask_name: &str,
        feather_hops: u32,
        blur_px: f32,
        padding: u32,
        write_channel: Option<&str>,
    ) -> Result<Value, String> {
        let p = scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
        if p.mesh.is_empty() || p.mesh.uvs.len() != p.mesh.positions.len() {
            return Err(format!("part '{part_name}' has no UVs — run uv_unwrap first"));
        }
        let z_weights = crate::aaa_modeling::build_zone_weight_mask(&p.mesh, zone_spec, feather_hops)?;
        let mut mesh = p.mesh.clone();
        mesh.resolve_periodic_uvs();
        let v_weights: Vec<f32> = if mesh.positions.len() == z_weights.len() {
            z_weights
        } else {
            crate::aaa_modeling::build_zone_weight_mask(&mesh, zone_spec, feather_hops)?
        };

        let wu = self.width as usize;
        let hu = self.height as usize;
        let wf = self.width as f32;
        let hf = self.height as f32;
        let n_px = wu * hu;
        let mut mask_buf = vec![0.0f32; n_px];
        let mut covered = vec![false; n_px];

        for &[ia, ib, ic] in &mesh.indices {
            let ua = mesh.uvs[ia as usize];
            let ub = mesh.uvs[ib as usize];
            let uc = mesh.uvs[ic as usize];
            if !(ua[0].is_finite() && ua[1].is_finite() && ub[0].is_finite() && ub[1].is_finite() && uc[0].is_finite() && uc[1].is_finite()) {
                continue;
            }
            let va = v_weights[ia as usize];
            let vb = v_weights[ib as usize];
            let vc = v_weights[ic as usize];
            let min_u = ua[0].min(ub[0]).min(uc[0]);
            let max_u = ua[0].max(ub[0]).max(uc[0]);
            let min_v = ua[1].min(ub[1]).min(uc[1]);
            let max_v = ua[1].max(ub[1]).max(uc[1]);
            let cu0 = min_u.floor() as i32;
            let cu1 = ((max_u - 1e-6).floor().max(min_u.floor()) as i32).min(cu0.saturating_add(4));
            let cv0 = min_v.floor() as i32;
            let cv1 = ((max_v - 1e-6).floor().max(min_v.floor()) as i32).min(cv0.saturating_add(4));
            for cv in cv0..=cv1 {
                let sv = cv as f32;
                for cu in cu0..=cu1 {
                    let su = cu as f32;
                    let ax = (ua[0] - su) * wf; let ay = (ua[1] - sv) * hf;
                    let bx = (ub[0] - su) * wf; let by = (ub[1] - sv) * hf;
                    let cx = (uc[0] - su) * wf; let cy = (uc[1] - sv) * hf;
                    let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                    if area.abs() < 1e-6 { continue; }
                    let inv_area = 1.0 / area;
                    let x0 = (ax.min(bx).min(cx).floor() as i32).max(0);
                    let x1 = (ax.max(bx).max(cx).ceil() as i32).min(wu as i32 - 1);
                    let y0 = (ay.min(by).min(cy).floor() as i32).max(0);
                    let y1 = (ay.max(by).max(cy).ceil() as i32).min(hu as i32 - 1);
                    if x0 > x1 || y0 > y1 { continue; }
                    for py in y0..=y1 {
                        let sy_p = py as f32 + 0.5;
                        let row = py as usize * wu;
                        for px in x0..=x1 {
                            let sx_p = px as f32 + 0.5;
                            let w0 = ((bx - sx_p) * (cy - sy_p) - (cx - sx_p) * (by - sy_p)) * inv_area;
                            let w1 = ((cx - sx_p) * (ay - sy_p) - (ax - sx_p) * (cy - sy_p)) * inv_area;
                            let w2 = 1.0 - w0 - w1;
                            if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 { continue; }
                            let idx = row + px as usize;
                            let ws = (w0.max(0.0) + w1.max(0.0) + w2.max(0.0)).max(1e-6);
                            let val = ((va * w0.max(0.0) + vb * w1.max(0.0) + vc * w2.max(0.0)) / ws).clamp(0.0, 1.0);
                            covered[idx] = true;
                            mask_buf[idx] = mask_buf[idx].max(val);
                        }
                    }
                }
            }
        }

        let pad = padding.min(24);
        if pad > 0 {
            let mut dist = vec![u16::MAX; n_px];
            let mut q: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
            for i in 0..n_px {
                if covered[i] { dist[i] = 0; q.push_back(i); }
            }
            while let Some(idx) = q.pop_front() {
                if dist[idx] >= pad as u16 { continue; }
                let x = (idx % wu) as isize;
                let y = (idx / wu) as isize;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let tx = x + dx; let ty = y + dy;
                    if tx < 0 || tx >= wu as isize || ty < 0 || ty >= hu as isize { continue; }
                    let ni = ty as usize * wu + tx as usize;
                    if dist[ni] == u16::MAX {
                        dist[ni] = dist[idx] + 1;
                        mask_buf[ni] = mask_buf[idx];
                        q.push_back(ni);
                    }
                }
            }
        }

        let rad = blur_px.round().clamp(0.0, 24.0) as isize;
        if rad > 0 {
            let mut tmp = vec![0.0f32; n_px];
            for _ in 0..2 {
                for y in 0..hu {
                    let row = y * wu;
                    for x in 0..wu {
                        let mut acc = 0.0f32;
                        let mut cnt = 0.0f32;
                        for dx in -rad..=rad {
                            let nx = (x as isize + dx).clamp(0, wu as isize - 1) as usize;
                            acc += mask_buf[row + nx];
                            cnt += 1.0;
                        }
                        tmp[row + x] = acc / cnt;
                    }
                }
                for y in 0..hu {
                    for x in 0..wu {
                        let mut acc = 0.0f32;
                        let mut cnt = 0.0f32;
                        for dy in -rad..=rad {
                            let ny = (y as isize + dy).clamp(0, hu as isize - 1) as usize;
                            acc += tmp[ny * wu + x];
                            cnt += 1.0;
                        }
                        mask_buf[y * wu + x] = acc / cnt;
                    }
                }
            }
        }

        let nz_px = mask_buf.iter().filter(|&&v| v > 0.02).count();
        self.zone_masks.insert(mask_name.to_string(), mask_buf.clone());
        self.active_zone_mask = mask_name.to_string();

        if let Some(ch) = write_channel {
            let chl = ch.trim().to_ascii_lowercase();
            match chl.as_str() {
                "" | "mask" => {}
                "clip" => {
                    let mut m = Mask::new(self.width, self.height).ok_or("failed to create clip mask")?;
                    for (dst_b, &v) in m.data_mut().iter_mut().zip(mask_buf.iter()) {
                        *dst_b = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                    self.clip_stack.push(m);
                }
                "albedo" | "color" => {
                    let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
                    let d = dst.albedo.data_mut();
                    for (i, &v) in mask_buf.iter().enumerate() {
                        let u = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                        d[i * 4] = u; d[i * 4 + 1] = u; d[i * 4 + 2] = u; d[i * 4 + 3] = 255;
                    }
                    self.dirty = true;
                }
                "height" => {
                    let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
                    dst.height.copy_from_slice(&mask_buf);
                    dst.h_mask.fill(1.0);
                    self.has_external_normal = false;
                    self.dirty = true;
                }
                "rough" | "roughness" => {
                    let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
                    dst.rough.copy_from_slice(&mask_buf);
                    dst.r_mask.fill(1.0);
                    self.dirty = true;
                }
                "metallic" | "metal" => {
                    let dst = if let Some(top) = self.layer_stack.last_mut() { top } else { &mut self.base };
                    dst.metallic.copy_from_slice(&mask_buf);
                    dst.m_mask.fill(1.0);
                    self.dirty = true;
                }
                other => return Err(format!("unknown tex_zone_mask channel '{other}'; valid: mask, clip, albedo, height, rough, metallic")),
            }
        }
        Ok(serde_json::json!({
            "ok": true,
            "cmd": "tex_zone_mask",
            "name": self.name,
            "part": part_name,
            "zone": zone_spec,
            "mask_name": mask_name,
            "active_px": nz_px,
            "covered_pct": ((nz_px as f64 / n_px.max(1) as f64) * 1000.0).round() / 10.0,
            "expr_usage": format!("zone(\"{mask_name}\") or zmask"),
        }))
    }

    /// Render live 3D Blinn-Phong + AO + specular preview (optionally continuous 2x2 tiled!).
    pub fn render_lit_preview(&mut self, preset: &str, light_pos: [f32; 3], spec_mul: f32, tile_2x2: bool) -> Vec<u8> {
        self.ensure_baked();
        let (l_col, amb, fill_col, att_k) = match preset.trim().to_ascii_lowercase().as_str() {
            "torch" | "fire" => ([1.0f32, 0.74, 0.42], [0.12, 0.16, 0.22], [0.18, 0.24, 0.34], 1.05e-5),
            "moon" | "night" => ([0.56, 0.78, 1.0], [0.10, 0.15, 0.24], [0.24, 0.18, 0.12], 7.5e-6),
            "magic" | "neon" => ([0.82, 0.45, 1.0], [0.10, 0.16, 0.25], [0.18, 0.76, 0.82], 9.0e-6),
            _ => ([1.0, 0.92, 0.74], [0.22, 0.27, 0.35], [0.24, 0.31, 0.42], 3.8e-6),
        };
        let w = self.width as usize;
        let h = self.height as usize;
        let lx0 = light_pos[0] * w as f32;
        let ly0 = light_pos[1] * h as f32;
        let lz = (light_pos[2] * w.max(h) as f32).max(24.0);
        let soft_clip = |v: f32| -> f32 {
            if v <= 188.0 { v } else { 188.0 + 67.0 * ((v - 188.0) / ((v - 188.0) + 85.0)) }
        };

        let mut out = vec![255u8; w * h * 4];
        let threads = tex_threads(w, h);
        let rows_per = (h + threads - 1) / threads;
        let nrm_ref: &[[f32; 3]] = &self.baked_normal_xyz;
        let alb_ref: &[u8] = &self.baked_albedo;
        let ao_ref: &[f32] = &self.baked_ao;
        let rough_ref: &[f32] = &self.base.rough;
        let metal_ref: &[f32] = &self.base.metallic;
        let em_ref: &[[f32; 3]] = &self.base.emissive;
        let att_scale = att_k * (512.0 / w.max(1) as f32).powi(2);

        std::thread::scope(|sc| {
            for (band_i, band) in out.chunks_mut(rows_per * w * 4).enumerate() {
                let y0 = band_i * rows_per;
                let band_h = band.len() / (w * 4);
                sc.spawn(move || {
                    for ly in 0..band_h {
                        let py = y0 + ly;
                        let dy = ly0 - py as f32;
                        let dy2 = dy * dy;
                        let sy = if tile_2x2 { (py * 2) % h } else { py };
                        let l_row = ly * w;
                        for px in 0..w {
                            let sx = if tile_2x2 { (px * 2) % w } else { px };
                            let s_idx = sy * w + sx;
                            let o = s_idx * 4;
                            let d_o = (l_row + px) * 4;
                            let [nx, ny, nz] = nrm_ref[s_idx];
                            let dx = lx0 - px as f32;
                            let dist2 = dx * dx + dy2 + lz * lz;
                            let inv_d = 1.0 / dist2.sqrt();
                            let lx = dx * inv_d;
                            let ly_v = dy * inv_d;
                            let lzn = lz * inv_d;
                            let ndotl = (nx * lx + ny * ly_v + nz * lzn).max(0.0);
                            let atten = 1.32 / (1.0 + dist2 * att_scale);

                            let hx = lx;
                            let hy = ly_v;
                            let hz = lzn + 1.0;
                            let inv_h = 1.0 / (hx * hx + hy * hy + hz * hz).sqrt();
                            let ndoth = ((nx * hx + ny * hy + nz * hz) * inv_h).max(0.0);
                            let rough = rough_ref[s_idx].clamp(0.05, 0.99);
                            let metal = metal_ref[s_idx].clamp(0.0, 1.0);
                            let spec_p = 10.0 + (1.0 - rough) * (1.0 - rough) * 72.0;
                            let spec = spec_mul * (1.02 - rough) * (1.0 + metal * 1.4) * ndoth.powf(spec_p) * atten;

                            let ao = (0.30 + 0.70 * ao_ref[s_idx]).clamp(0.2, 1.0);
                            let fill = (nx * -0.5 + ny * 0.65 + nz * 0.55).max(0.0) * 0.25 * ao;
                            let diff = ndotl * atten * (0.38 + 0.62 * ao) * (1.0 - metal * 0.65);

                            let ar = alb_ref[o] as f32;
                            let ag = alb_ref[o + 1] as f32;
                            let ab = alb_ref[o + 2] as f32;
                            let aa = alb_ref[o + 3] as f32 / 255.0;
                            let sr = ar * metal + 255.0 * (1.0 - metal);
                            let sg = ag * metal + 255.0 * (1.0 - metal);
                            let sb = ab * metal + 255.0 * (1.0 - metal);
                            let em = em_ref[s_idx];

                            let r = soft_clip(ar * (amb[0] * ao + l_col[0] * diff + fill_col[0] * fill) + sr * l_col[0] * spec + em[0] * 255.0);
                            let g = soft_clip(ag * (amb[1] * ao + l_col[1] * diff + fill_col[1] * fill) + sg * l_col[1] * spec + em[1] * 255.0);
                            let b = soft_clip(ab * (amb[2] * ao + l_col[2] * diff + fill_col[2] * fill) + sb * l_col[2] * spec + em[2] * 255.0);
                            let chk = if ((px >> 4) + (py >> 4)) & 1 == 0 { 42.0f32 } else { 58.0f32 };
                            band[d_o] = (r * aa + chk * (1.0 - aa)).clamp(0.0, 255.0) as u8;
                            band[d_o + 1] = (g * aa + chk * (1.0 - aa)).clamp(0.0, 255.0) as u8;
                            band[d_o + 2] = (b * aa + chk * (1.0 - aa)).clamp(0.0, 255.0) as u8;
                            band[d_o + 3] = 255;
                        }
                    }
                });
            }
        });
        out
    }

    pub fn channel_rgba(&mut self, map_name: &str, format_override: Option<NormalFormat>) -> Result<Vec<u8>, String> {
        self.ensure_baked();
        let n = (self.width as usize) * (self.height as usize);
        match map_name.trim().to_ascii_lowercase().as_str() {
            "albedo" | "color" | "base_color" => Ok(self.baked_albedo.clone()),
            "normal" | "nrm" => {
                let target = format_override.unwrap_or(self.normal_format);
                if target != self.normal_format {
                    Ok(flip_normal_y(&self.baked_normal))
                } else {
                    Ok(self.baked_normal.clone())
                }
            }
            "height" | "bump" => {
                let mut out = vec![255u8; n * 4];
                for i in 0..n {
                    let v = (self.baked_height[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[i * 4] = v; out[i * 4 + 1] = v; out[i * 4 + 2] = v;
                }
                Ok(out)
            }
            "rough" | "roughness" => {
                let mut out = vec![255u8; n * 4];
                for i in 0..n {
                    let v = (self.base.rough[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[i * 4] = v; out[i * 4 + 1] = v; out[i * 4 + 2] = v;
                }
                Ok(out)
            }
            "metallic" | "metal" => {
                let mut out = vec![255u8; n * 4];
                for i in 0..n {
                    let v = (self.base.metallic[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[i * 4] = v; out[i * 4 + 1] = v; out[i * 4 + 2] = v;
                }
                Ok(out)
            }
            "ao" | "occlusion" => {
                let mut out = vec![255u8; n * 4];
                for i in 0..n {
                    let v = (self.baked_ao[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    out[i * 4] = v; out[i * 4 + 1] = v; out[i * 4 + 2] = v;
                }
                Ok(out)
            }
            "orm" | "mr" | "metallic_roughness" => Ok(self.baked_orm.clone()),
            "emissive" => Ok(self.baked_emissive.clone()),
            other => Err(format!("unknown map '{other}' (use albedo|normal|height|roughness|metallic|ao|orm|emissive)")),
        }
    }

    /// Generate diagnostic visual inspection PNG (4-panel sheet OR single map).
    pub fn render_inspect(&mut self, view: &str, tile_2x2: bool, preset: &str, light_pos: [f32; 3], spec_mul: f32, panel_size: u32) -> Result<(u32, u32, Vec<u8>), String> {
        self.ensure_baked();
        let vw = view.trim().to_ascii_lowercase();
        let ps = panel_size.clamp(128, 1024);
        let tile_rgba = |src: &[u8], w: u32, h: u32, t2: bool, checker_bg: bool| -> Vec<u8> {
            let wu = w as usize;
            let hu = h as usize;
            let mut out = vec![255u8; wu * hu * 4];
            for py in 0..hu {
                let sy = if t2 { (py * 2) % hu } else { py };
                for px in 0..wu {
                    let sx = if t2 { (px * 2) % wu } else { px };
                    let si = (sy * wu + sx) * 4;
                    let di = (py * wu + px) * 4;
                    if checker_bg {
                        let a = src[si + 3] as f32 / 255.0;
                        let chk = if ((px >> 4) + (py >> 4)) & 1 == 0 { 42.0f32 } else { 58.0f32 };
                        out[di] = (src[si] as f32 * a + chk * (1.0 - a)) as u8;
                        out[di + 1] = (src[si + 1] as f32 * a + chk * (1.0 - a)) as u8;
                        out[di + 2] = (src[si + 2] as f32 * a + chk * (1.0 - a)) as u8;
                    } else {
                        out[di..di + 4].copy_from_slice(&src[si..si + 4]);
                    }
                }
            }
            out
        };

        if vw != "sheet" && !vw.is_empty() {
            let raw = if vw == "lit" {
                self.render_lit_preview(preset, light_pos, spec_mul, tile_2x2)
            } else {
                let ch = self.channel_rgba(&vw, None)?;
                tile_rgba(&ch, self.width, self.height, tile_2x2, vw == "albedo")
            };
            let resized = if self.width != ps || self.height != ps {
                resize_rgba_bilinear(&raw, self.width, self.height, ps, ps)
            } else {
                raw
            };
            return Ok((ps, ps, resized));
        }

        // 4-panel sheet: [ALBEDO] [NORMAL] / [HEIGHT | ROUGH] [3D LIT]
        let gap = 4u32;
        let hdr = 22u32;
        let sw = ps * 2 + gap * 3;
        let sh = (ps + hdr) * 2 + gap * 3;
        let mut sheet = vec![24u8; (sw * sh * 4) as usize];
        for i in 0..(sw * sh) as usize {
            sheet[i * 4] = 18; sheet[i * 4 + 1] = 21; sheet[i * 4 + 2] = 28; sheet[i * 4 + 3] = 255;
        }

        let p_alb = resize_rgba_bilinear(&tile_rgba(&self.baked_albedo, self.width, self.height, tile_2x2, true), self.width, self.height, ps, ps);
        let p_nrm = resize_rgba_bilinear(&tile_rgba(&self.baked_normal, self.width, self.height, tile_2x2, false), self.width, self.height, ps, ps);
        let h_raw = self.channel_rgba("height", None)?;
        let r_raw = self.channel_rgba("roughness", None)?;
        let p_h = resize_rgba_bilinear(&h_raw, self.width, self.height, ps, ps);
        let p_r = resize_rgba_bilinear(&r_raw, self.width, self.height, ps, ps);
        let mut p_hr = vec![255u8; (ps * ps * 4) as usize];
        for py in 0..ps as usize {
            for px in 0..ps as usize {
                let i = (py * ps as usize + px) * 4;
                if px < (ps as usize) / 2 {
                    p_hr[i..i + 4].copy_from_slice(&p_h[i..i + 4]);
                } else if px == (ps as usize) / 2 {
                    p_hr[i] = 220; p_hr[i + 1] = 180; p_hr[i + 2] = 90; p_hr[i + 3] = 255;
                } else {
                    p_hr[i..i + 4].copy_from_slice(&p_r[i..i + 4]);
                }
            }
        }
        let lit_raw = self.render_lit_preview(preset, light_pos, spec_mul, tile_2x2);
        let p_lit = resize_rgba_bilinear(&lit_raw, self.width, self.height, ps, ps);

        let blit = |dst: &mut [u8], dx: u32, dy: u32, src: &[u8], title: &str| {
            // Header bar
            for hy in dy..(dy + hdr) {
                for hx in dx..(dx + ps) {
                    let o = ((hy * sw + hx) * 4) as usize;
                    dst[o] = 26; dst[o + 1] = 31; dst[o + 2] = 42; dst[o + 3] = 255;
                }
            }
            draw_mini_label(dst, sw, sh, dx + 8, dy + 6, title, [226, 232, 244]);
            for py in 0..ps {
                let dst_row = (((dy + hdr + py) * sw + dx) * 4) as usize;
                let src_row = ((py * ps) * 4) as usize;
                dst[dst_row..dst_row + (ps as usize * 4)].copy_from_slice(&src[src_row..src_row + (ps as usize * 4)]);
            }
        };

        let alb_title = if tile_2x2 { "ALBEDO (2X2 TILE)" } else { "ALBEDO" };
        let nrm_title = match self.normal_format {
            NormalFormat::OpenGL => "NORMAL (OPENGL +Y)",
            NormalFormat::DirectX => "NORMAL (DIRECTX -Y)",
        };
        let lit_title = if tile_2x2 {
            format!("3D LIT 2X2 ({})", preset.to_ascii_uppercase())
        } else {
            format!("3D LIT ({})", preset.to_ascii_uppercase())
        };
        blit(&mut sheet, gap, gap, &p_alb, alb_title);
        blit(&mut sheet, gap * 2 + ps, gap, &p_nrm, nrm_title);
        blit(&mut sheet, gap, gap * 2 + ps + hdr, &p_hr, "HEIGHT (L) | ROUGH (R)");
        blit(&mut sheet, gap * 2 + ps, gap * 2 + ps + hdr, &p_lit, &lit_title);
        Ok((sw, sh, sheet))
    }

    pub fn export_resolved_pairs(
        &mut self,
        pairs: &[(String, PathBuf)],
        out_size: Option<u32>,
        format_override: Option<NormalFormat>,
    ) -> Result<Vec<String>, String> {
        self.ensure_baked();
        let target_sz = out_size.map(|s| s.clamp(MIN_TEX_SIZE, MAX_TEX_SIZE));
        let mut written = Vec::with_capacity(pairs.len());
        for (m, p) in pairs {
            let rgba = self.channel_rgba(m, format_override)?;
            let (fw, fh, buf) = if let Some(ts) = target_sz {
                if ts != self.width || ts != self.height {
                    (ts, ts, resize_rgba_bilinear(&rgba, self.width, self.height, ts, ts))
                } else { (self.width, self.height, rgba) }
            } else { (self.width, self.height, rgba) };
            let png = encode_png_bytes(fw, fh, &buf)?;
            std::fs::write(p, png).map_err(|e| format!("write '{}' failed: {e}", p.display()))?;
            written.push(p.display().to_string());
        }
        Ok(written)
    }
}

// ============================================================================
// 8. GEOMETRY, ALPHA-BLEED DILATION, RESIZING, MINI-LABEL & UV GUIDE HELPERS
// ============================================================================

#[inline]
fn tex_threads(w: usize, h: usize) -> usize {
    if w * h < 65_536 || h < 16 {
        1
    } else {
        crate::math::worker_threads().min(16).min(h)
    }
}

/// Fast BFS-frontier height dilation from interior opaque pixels (`alpha >= 240`, falling back to `>= 16`
/// for soft translucent decals) across antialiased border & transparent pixels. Eliminates false 90-degree
/// Scharr normal rims and AO halos along foliage cutout boundaries in O(border * passes) time!
fn dilate_height_into_alpha(h_buf: &mut [f32], src_rgba: &[u8], w: usize, h: usize, tile: bool, passes: u32) {
    let n = w * h;
    let mut state = vec![0u8; n]; // 0 = empty, 1 = queued in frontier, 2 = valid
    let mut valid_cnt = 0usize;
    let thresh = if src_rgba.chunks_exact(4).any(|px| px[3] >= 240) { 240u8 } else { 16u8 };
    for i in 0..n {
        if src_rgba[i * 4 + 3] >= thresh {
            state[i] = 2;
            valid_cnt += 1;
        }
    }
    if valid_cnt == 0 || valid_cnt == n {
        return;
    }
    const OFFSETS: [(isize, isize, f32); 8] = [
        (-1, 0, 2.0), (1, 0, 2.0), (0, -1, 2.0), (0, 1, 2.0),
        (-1, -1, 1.0), (1, -1, 1.0), (-1, 1, 1.0), (1, 1, 1.0),
    ];
    let mut frontier: Vec<usize> = Vec::with_capacity((w + h) * 4);
    for py in 0..h {
        let row = py * w;
        for px in 0..w {
            let i = row + px;
            if state[i] != 2 { continue; }
            for &(dx, dy, _) in &OFFSETS {
                let nx = px as isize + dx;
                let ny = py as isize + dy;
                if !tile && (nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize) { continue; }
                let ni = sample_idx(ny, h, tile) * w + sample_idx(nx, w, tile);
                if state[ni] == 0 {
                    state[ni] = 1;
                    frontier.push(ni);
                }
            }
        }
    }
    let mut updates: Vec<(usize, f32)> = Vec::new();
    let mut next_frontier: Vec<usize> = Vec::new();
    for _ in 0..passes.min(32) {
        if frontier.is_empty() { break; }
        updates.clear();
        next_frontier.clear();
        for &i in &frontier {
            let px = i % w;
            let py = i / w;
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for &(dx, dy, wt) in &OFFSETS {
                let nx = px as isize + dx;
                let ny = py as isize + dy;
                if !tile && (nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize) { continue; }
                let ni = sample_idx(ny, h, tile) * w + sample_idx(nx, w, tile);
                if state[ni] == 2 {
                    sum += h_buf[ni] * wt;
                    wsum += wt;
                }
            }
            if wsum > 0.0 {
                updates.push((i, sum / wsum));
            }
        }
        for &(i, v) in &updates {
            h_buf[i] = v;
            state[i] = 2;
        }
        for &(i, _) in &updates {
            let px = i % w;
            let py = i / w;
            for &(dx, dy, _) in &OFFSETS {
                let nx = px as isize + dx;
                let ny = py as isize + dy;
                if !tile && (nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize) { continue; }
                let ni = sample_idx(ny, h, tile) * w + sample_idx(nx, w, tile);
                if state[ni] == 0 {
                    state[ni] = 1;
                    next_frontier.push(ni);
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
}

/// Fast BFS-frontier RGB edge bleeding from interior opaque pixels (`alpha >= 200`, falling back to `>= 16`)
/// into transparent & AA border pixels while preserving original alpha intact! Eliminates dark bilinear/mipmap halos.
fn dilate_rgb_into_alpha(rgba: &mut [u8], w: usize, h: usize, tile: bool, passes: u32) {
    let n = w * h;
    let mut state = vec![0u8; n];
    let mut valid_cnt = 0usize;
    let thresh = if rgba.chunks_exact(4).any(|px| px[3] >= 200) { 200u8 } else { 16u8 };
    for i in 0..n {
        if rgba[i * 4 + 3] >= thresh {
            state[i] = 2;
            valid_cnt += 1;
        }
    }
    if valid_cnt == 0 || valid_cnt == n {
        return;
    }
    const OFFSETS: [(isize, isize, f32); 8] = [
        (-1, 0, 2.0), (1, 0, 2.0), (0, -1, 2.0), (0, 1, 2.0),
        (-1, -1, 1.0), (1, -1, 1.0), (-1, 1, 1.0), (1, 1, 1.0),
    ];
    let mut frontier: Vec<usize> = Vec::with_capacity((w + h) * 4);
    for py in 0..h {
        let row = py * w;
        for px in 0..w {
            let i = row + px;
            if state[i] != 2 { continue; }
            for &(dx, dy, _) in &OFFSETS {
                let nx = px as isize + dx;
                let ny = py as isize + dy;
                if !tile && (nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize) { continue; }
                let ni = sample_idx(ny, h, tile) * w + sample_idx(nx, w, tile);
                if state[ni] == 0 {
                    state[ni] = 1;
                    frontier.push(ni);
                }
            }
        }
    }
    let mut updates: Vec<(usize, [u8; 3])> = Vec::new();
    let mut next_frontier: Vec<usize> = Vec::new();
    for _ in 0..passes.min(32) {
        if frontier.is_empty() { break; }
        updates.clear();
        next_frontier.clear();
        for &i in &frontier {
            let px = i % w;
            let py = i / w;
            let mut sr = 0.0f32;
            let mut sg = 0.0f32;
            let mut sb = 0.0f32;
            let mut wsum = 0.0f32;
            for &(dx, dy, wt) in &OFFSETS {
                let nx = px as isize + dx;
                let ny = py as isize + dy;
                if !tile && (nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize) { continue; }
                let ni = sample_idx(ny, h, tile) * w + sample_idx(nx, w, tile);
                if state[ni] == 2 {
                    let no = ni * 4;
                    sr += rgba[no] as f32 * wt;
                    sg += rgba[no + 1] as f32 * wt;
                    sb += rgba[no + 2] as f32 * wt;
                    wsum += wt;
                }
            }
            if wsum > 0.0 {
                updates.push((i, [
                    (sr / wsum).round().clamp(0.0, 255.0) as u8,
                    (sg / wsum).round().clamp(0.0, 255.0) as u8,
                    (sb / wsum).round().clamp(0.0, 255.0) as u8,
                ]));
            }
        }
        for &(i, rgb) in &updates {
            let o = i * 4;
            rgba[o] = rgb[0];
            rgba[o + 1] = rgb[1];
            rgba[o + 2] = rgb[2];
            state[i] = 2;
        }
        for &(i, _) in &updates {
            let px = i % w;
            let py = i / w;
            for &(dx, dy, _) in &OFFSETS {
                let nx = px as isize + dx;
                let ny = py as isize + dy;
                if !tile && (nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize) { continue; }
                let ni = sample_idx(ny, h, tile) * w + sample_idx(nx, w, tile);
                if state[ni] == 0 {
                    state[ni] = 1;
                    next_frontier.push(ni);
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
}

pub fn poly_to_path(pts: &[[f32; 2]]) -> Result<SkPath, String> {
    if pts.len() < 3 {
        return Err("polygon requires at least 3 points".into());
    }
    let mut pb = PathBuilder::new();
    pb.move_to(pts[0][0], pts[0][1]);
    for p in &pts[1..] {
        pb.line_to(p[0], p[1]);
    }
    pb.close();
    pb.finish().ok_or_else(|| "degenerate polygon".into())
}

pub fn shrink_poly(pts: &[[f32; 2]], cx: f32, cy: f32, dist: f32) -> Vec<[f32; 2]> {
    pts.iter()
        .map(|&[px, py]| {
            let dx = px - cx;
            let dy = py - cy;
            let d = dx.hypot(dy).max(1e-4);
            let t = (dist / d).min(0.45);
            [px - dx * t, py - dy * t]
        })
        .collect()
}

pub fn circle_path(cx: f32, cy: f32, r: f32) -> Option<SkPath> {
    ellipse_path(cx, cy, r, r)
}

pub fn ellipse_path(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<SkPath> {
    let rx = rx.max(0.25);
    let ry = ry.max(0.25);
    const K: f32 = 0.5522848;
    let kx = rx * K;
    let ky = ry * K;
    let mut pb = PathBuilder::new();
    pb.move_to(cx + rx, cy);
    pb.cubic_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry);
    pb.cubic_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy);
    pb.close();
    pb.finish()
}

pub fn round_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<SkPath> {
    let r = r.max(0.0).min(w.abs() * 0.5).min(h.abs() * 0.5);
    if r <= 0.1 {
        let mut pb = PathBuilder::new();
        pb.move_to(x, y);
        pb.line_to(x + w, y);
        pb.line_to(x + w, y + h);
        pb.line_to(x, y + h);
        pb.close();
        return pb.finish();
    }
    const K: f32 = 0.5522848;
    let kr = r * K;
    let x1 = x + w;
    let y1 = y + h;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x1 - r, y);
    pb.cubic_to(x1 - r + kr, y, x1, y + r - kr, x1, y + r);
    pb.line_to(x1, y1 - r);
    pb.cubic_to(x1, y1 - r + kr, x1 - r + kr, y1, x1 - r, y1);
    pb.line_to(x + r, y1);
    pb.cubic_to(x + r - kr, y1, x, y1 - r + kr, x, y1 - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - kr, x + r - kr, y, x + r, y);
    pb.close();
    pb.finish()
}

pub fn arc_path(cx: f32, cy: f32, r: f32, start_deg: f32, end_deg: f32, closed_pie: bool) -> Option<SkPath> {
    let r = r.max(0.5);
    let a0 = start_deg.to_radians();
    let a1 = end_deg.to_radians();
    let segs = (((a1 - a0).abs() / (std::f32::consts::PI / 18.0)).ceil() as usize).clamp(4, 128);
    let mut pb = PathBuilder::new();
    if closed_pie {
        pb.move_to(cx, cy);
        pb.line_to(cx + a0.cos() * r, cy + a0.sin() * r);
    } else {
        pb.move_to(cx + a0.cos() * r, cy + a0.sin() * r);
    }
    for i in 1..=segs {
        let t = i as f32 / segs as f32;
        let a = a0 + (a1 - a0) * t;
        pb.line_to(cx + a.cos() * r, cy + a.sin() * r);
    }
    if closed_pie {
        pb.close();
    }
    pb.finish()
}

pub fn flip_normal_y(src: &[u8]) -> Vec<u8> {
    let mut out = src.to_vec();
    for px in out.chunks_exact_mut(4) {
        px[1] = 255u8.saturating_sub(px[1]);
    }
    out
}

pub fn resize_rgba_bilinear(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let swu = sw.max(1) as usize;
    let shu = sh.max(1) as usize;
    let dwu = dw.max(1) as usize;
    let dhu = dh.max(1) as usize;
    let mut out = vec![0u8; dwu * dhu * 4];
    for dy in 0..dhu {
        let fy = (dy as f32 + 0.5) * (shu as f32 / dhu as f32) - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, (shu - 1) as isize) as usize;
        let y1 = (y0 + 1).min(shu - 1);
        let ty = (fy - fy.floor()).clamp(0.0, 1.0);
        for dx in 0..dwu {
            let fx = (dx as f32 + 0.5) * (swu as f32 / dwu as f32) - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, (swu - 1) as isize) as usize;
            let x1 = (x0 + 1).min(swu - 1);
            let tx = (fx - fx.floor()).clamp(0.0, 1.0);
            let i00 = (y0 * swu + x0) * 4;
            let i10 = (y0 * swu + x1) * 4;
            let i01 = (y1 * swu + x0) * 4;
            let i11 = (y1 * swu + x1) * 4;
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            let di = (dy * dwu + dx) * 4;
            for c in 0..4 {
                let v = src[i00 + c] as f32 * w00
                    + src[i10 + c] as f32 * w10
                    + src[i01 + c] as f32 * w01
                    + src[i11 + c] as f32 * w11;
                out[di + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Render crisp UV triangle wireframe guide for a 3D mesh (for UV-guided 2D painting!).
#[allow(dead_code)]
#[allow(dead_code)]
pub fn render_uv_guide(mesh: &Mesh, size: u32) -> Result<(u32, u32, Vec<u8>), String> {
    render_uv_guide_ex(mesh, size, "none", None, true)
}

/// Upgraded photographic UV guide (`tex_uv_guide`): optionally renders an AO, Curvature, Thickness,
/// Albedo, or Semantic Zones background underneath the UV wireframe + zone labels so AI sees eyes,
/// nostrils, lips, ears, and folds like a flattened photographic mold in 2D!
pub fn render_uv_guide_ex(
    mesh: &Mesh,
    size: u32,
    background: &str,
    canvas_opt: Option<&TexCanvas>,
    show_zones: bool,
) -> Result<(u32, u32, Vec<u8>), String> {
    if mesh.uvs.len() != mesh.positions.len() || mesh.uvs.is_empty() {
        return Err("part has no UVs (run uv_unwrap first)".into());
    }
    let sz = size.clamp(128, 2048);
    let bg_mode = background.trim().to_ascii_lowercase();
    if !matches!(bg_mode.as_str(), "" | "none" | "grid" | "ao" | "curv" | "curvature" | "thickness" | "thick" | "albedo" | "color" | "zones") {
        return Err(format!("unknown tex_uv_guide background '{background}'; valid: none, ao, curv, thickness, albedo, zones"));
    }
    let has_photo_bg = !matches!(bg_mode.as_str(), "" | "none" | "grid");

    let mut pm = Pixmap::new(sz, sz).ok_or("alloc uv_guide pixmap failed")?;
    pm.fill(Color::from_rgba8(20, 24, 34, 255));
    let sf = sz as f32;
    let szu = sz as usize;

    // 1) Optional photographic background in UV space (from canvas OR live-computed mesh AO/curvature/albedo/zones!)
    if has_photo_bg {
        let mut bg_rgb = vec![[20u8, 24, 34]; szu * szu];
        let mut filled_from_canvas = false;
        if let Some(c) = canvas_opt {
            let cw = c.width as usize;
            let ch = c.height as usize;
            if cw > 0 && ch > 0 {
                match bg_mode.as_str() {
                    "ao" if c.base.ao.len() == cw * ch => {
                        for y in 0..szu {
                            let sy = (y * ch / szu).min(ch - 1);
                            for x in 0..szu {
                                let sx = (x * cw / szu).min(cw - 1);
                                let v = (c.base.ao[sy * cw + sx].clamp(0.0, 1.0) * 235.0 + 18.0).min(255.0) as u8;
                                bg_rgb[y * szu + x] = [v, v, (v as f32 * 0.98) as u8];
                            }
                        }
                        filled_from_canvas = true;
                    }
                    "curv" | "curvature" if c.mesh_curvature.len() == cw * ch && c.has_mesh_bake => {
                        for y in 0..szu {
                            let sy = (y * ch / szu).min(ch - 1);
                            for x in 0..szu {
                                let sx = (x * cw / szu).min(cw - 1);
                                let cv = c.mesh_curvature[sy * cw + sx].clamp(0.0, 1.0);
                                let v = (cv * 255.0) as u8;
                                bg_rgb[y * szu + x] = [v, v, v];
                            }
                        }
                        filled_from_canvas = true;
                    }
                    "thickness" | "thick" if c.mesh_thickness.len() == cw * ch && c.has_mesh_bake => {
                        for y in 0..szu {
                            let sy = (y * ch / szu).min(ch - 1);
                            for x in 0..szu {
                                let sx = (x * cw / szu).min(cw - 1);
                                let tv = c.mesh_thickness[sy * cw + sx].clamp(0.0, 1.0);
                                // Warm subsurface tint: thin = glowing salmon-orange, thick = deep cool gray
                                let r = (255.0 * (1.0 - tv * 0.65)).clamp(0.0, 255.0) as u8;
                                let g = (145.0 * (1.0 - tv * 0.45) + 40.0).clamp(0.0, 255.0) as u8;
                                let b = (90.0 + tv * 95.0).clamp(0.0, 255.0) as u8;
                                bg_rgb[y * szu + x] = [r, g, b];
                            }
                        }
                        filled_from_canvas = true;
                    }
                    "albedo" | "color" => {
                        let alb = c.base.albedo.data();
                        for y in 0..szu {
                            let sy = (y * ch / szu).min(ch - 1);
                            for x in 0..szu {
                                let sx = (x * cw / szu).min(cw - 1);
                                let o = (sy * cw + sx) * 4;
                                let a = alb[o + 3] as f32 / 255.0;
                                if a > 0.02 {
                                    let inv = 1.0 / a;
                                    bg_rgb[y * szu + x] = [
                                        (alb[o] as f32 * inv).clamp(0.0, 255.0) as u8,
                                        (alb[o + 1] as f32 * inv).clamp(0.0, 255.0) as u8,
                                        (alb[o + 2] as f32 * inv).clamp(0.0, 255.0) as u8,
                                    ];
                                }
                            }
                        }
                        filled_from_canvas = true;
                    }
                    _ => {}
                }
            }
        }
        if !filled_from_canvas {
            // Compute instant per-vertex visual signal directly from the 3D mesh and rasterize into UV space!
            let nv = mesh.positions.len();
            let mut m_tmp = mesh.clone();
            m_tmp.ensure_normals();
            let wg = crate::aaa_modeling::WeldedGraph::build(&m_tmp);
            let ng = wg.gid_pos.len();
            let mut g_norm = vec![crate::math::Vec3::ZERO; ng];
            for (vi, &n) in m_tmp.normals.iter().enumerate() {
                g_norm[wg.vert_gid[vi]] += n;
            }
            for n in &mut g_norm { *n = n.norm_or(crate::math::Vec3::Y); }

            let mut vert_col: Vec<[f32; 3]> = vec![[0.5, 0.5, 0.5]; nv];
            match bg_mode.as_str() {
                "ao" | "curv" | "curvature" | "thickness" | "thick" => {
                    let mut g_val = vec![0.5f32; ng];
                    for g in 0..ng {
                        let nbs = &wg.adj[g];
                        if nbs.is_empty() { continue; }
                        let p0 = wg.gid_pos[g];
                        let n0 = g_norm[g];
                        let mut acc = 0.0f32;
                        for &nb in nbs {
                            let dp = wg.gid_pos[nb] - p0;
                            let len = dp.len().max(1e-6);
                            let pos_term = (-dp).dot(n0) / len;
                            let nrm_term = (g_norm[nb] - n0).dot(dp) / len;
                            acc += pos_term * 0.65 + nrm_term * 0.35;
                        }
                        let mean_s = acc / nbs.len() as f32;
                        // For "ao": darken crevices (mean_s < 0 -> low AO); for "curv": 0.5 mid-gray, >0.5 ridges, <0.5 valleys!
                        g_val[g] = if bg_mode == "ao" {
                            (0.84 + 0.52 * (mean_s * 3.0).tanh()).clamp(0.10, 1.0)
                        } else {
                            (0.5 + 0.5 * (mean_s * 3.2).tanh()).clamp(0.0, 1.0)
                        };
                    }
                    for vi in 0..nv {
                        let v = g_val[wg.vert_gid[vi]];
                        vert_col[vi] = [v, v, v];
                    }
                }
                "zones" => {
                    let palette: [[f32; 3]; 12] = [
                        [0.86, 0.42, 0.36], [0.36, 0.72, 0.86], [0.46, 0.80, 0.44], [0.88, 0.70, 0.30],
                        [0.72, 0.46, 0.86], [0.32, 0.82, 0.72], [0.90, 0.52, 0.68], [0.62, 0.78, 0.34],
                        [0.52, 0.58, 0.90], [0.88, 0.56, 0.32], [0.40, 0.68, 0.56], [0.80, 0.62, 0.76],
                    ];
                    vert_col.fill([0.24, 0.27, 0.33]);
                    for (zi, vs) in mesh.zones.values().enumerate() {
                        let col = palette[zi % palette.len()];
                        for &v in vs {
                            if (v as usize) < nv { vert_col[v as usize] = col; }
                        }
                    }
                }
                _ => {
                    // Albedo / vertex colors
                    for vi in 0..nv {
                        vert_col[vi] = mesh.colors.get(vi).copied().unwrap_or([0.75, 0.75, 0.75]);
                    }
                }
            }
            for &[ia, ib, ic] in &m_tmp.indices {
                let [a, b, c] = m_tmp.tri_uvs(ia, ib, ic);
                let ca = vert_col[ia as usize];
                let cb = vert_col[ib as usize];
                let cc = vert_col[ic as usize];
                let min_u = a[0].min(b[0]).min(c[0]).floor();
                let min_v = a[1].min(b[1]).min(c[1]).floor();
                let ta = [a[0] - min_u, a[1] - min_v];
                let tb = [b[0] - min_u, b[1] - min_v];
                let tc = [c[0] - min_u, c[1] - min_v];
                let ax = ta[0] * sf; let ay = ta[1] * sf;
                let bx = tb[0] * sf; let by = tb[1] * sf;
                let cx = tc[0] * sf; let cy = tc[1] * sf;
                let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                if area.abs() < 1e-4 { continue; }
                let inv_area = 1.0 / area;
                let x0 = (ax.min(bx).min(cx).floor() as i32).max(0);
                let x1 = (ax.max(bx).max(cx).ceil() as i32).min(sz as i32 - 1);
                let y0 = (ay.min(by).min(cy).floor() as i32).max(0);
                let y1 = (ay.max(by).max(cy).ceil() as i32).min(sz as i32 - 1);
                for py in y0..=y1 {
                    let sy_p = py as f32 + 0.5;
                    let row = py as usize * szu;
                    for px in x0..=x1 {
                        let sx_p = px as f32 + 0.5;
                        let w0 = ((bx - sx_p) * (cy - sy_p) - (cx - sx_p) * (by - sy_p)) * inv_area;
                        let w1 = ((cx - sx_p) * (ay - sy_p) - (ax - sx_p) * (cy - sy_p)) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                            let ws = (w0.max(0.0) + w1.max(0.0) + w2.max(0.0)).max(1e-6);
                            let (b0, b1, b2) = (w0.max(0.0) / ws, w1.max(0.0) / ws, w2.max(0.0) / ws);
                            bg_rgb[row + px as usize] = [
                                ((ca[0] * b0 + cb[0] * b1 + cc[0] * b2).clamp(0.0, 1.0) * 255.0) as u8,
                                ((ca[1] * b0 + cb[1] * b1 + cc[1] * b2).clamp(0.0, 1.0) * 255.0) as u8,
                                ((ca[2] * b0 + cb[2] * b1 + cc[2] * b2).clamp(0.0, 1.0) * 255.0) as u8,
                            ];
                        }
                    }
                }
            }
        }
        let pm_data = pm.data_mut();
        for i in 0..(szu * szu) {
            let o = i * 4;
            pm_data[o] = bg_rgb[i][0];
            pm_data[o + 1] = bg_rgb[i][1];
            pm_data[o + 2] = bg_rgb[i][2];
            pm_data[o + 3] = 255;
        }
    }

    // 8x8 background blueprint grid
    let mut gp = Paint::default();
    gp.anti_alias = true;
    gp.set_color_rgba8(64, 82, 108, if has_photo_bg { 90 } else { 255 });
    let gst = Stroke { width: 1.0, ..Stroke::default() };
    let mut gpb = PathBuilder::new();
    for i in 1..8 {
        let p = (i as f32 / 8.0) * sf;
        gpb.move_to(p, 0.0); gpb.line_to(p, sf);
        gpb.move_to(0.0, p); gpb.line_to(sf, p);
    }
    if let Some(p) = gpb.finish() {
        pm.stroke_path(&p, &gp, &gst, Transform::identity(), None);
    }

    // Fill triangles lightly & stroke edges crisply
    let mut fp = Paint::default();
    fp.anti_alias = true;
    fp.set_color_rgba8(72, 168, 232, if has_photo_bg { 0 } else { 42 });
    let mut ep = Paint::default();
    ep.anti_alias = true;
    ep.set_color_rgba8(
        if has_photo_bg { 38 } else { 120 },
        if has_photo_bg { 148 } else { 224 },
        if has_photo_bg { 210 } else { 255 },
        if has_photo_bg { 155 } else { 215 },
    );
    let est = Stroke { width: if has_photo_bg { 0.85 } else { 1.1 }, ..Stroke::default() };
    let mut pb = PathBuilder::new();
    for &[ia, ib, ic] in &mesh.indices {
        let [a, b, c] = mesh.tri_uvs(ia, ib, ic);
        let min_u = a[0].min(b[0]).min(c[0]).floor();
        let min_v = a[1].min(b[1]).min(c[1]).floor();
        let ta = [a[0] - min_u, a[1] - min_v];
        let tb = [b[0] - min_u, b[1] - min_v];
        let tc = [c[0] - min_u, c[1] - min_v];
        let max_u = ta[0].max(tb[0]).max(tc[0]);
        let max_v = ta[1].max(tb[1]).max(tc[1]);
        let du_end = if max_u > 1.0 { 1 } else { 0 };
        let dv_end = if max_v > 1.0 { 1 } else { 0 };
        for dv in 0..=dv_end {
            for du in 0..=du_end {
                let ou = -(du as f32);
                let ov = -(dv as f32);
                pb.move_to((ta[0] + ou) * sf, (ta[1] + ov) * sf);
                pb.line_to((tb[0] + ou) * sf, (tb[1] + ov) * sf);
                pb.line_to((tc[0] + ou) * sf, (tc[1] + ov) * sf);
                pb.close();
            }
        }
    }
    if let Some(p) = pb.finish() {
        if !has_photo_bg {
            pm.fill_path(&p, &fp, FillRule::Winding, Transform::identity(), None);
        }
        pm.stroke_path(&p, &ep, &est, Transform::identity(), None);
    }

    // Unpremultiply to straight RGBA8
    let src = pm.data();
    let mut out = vec![255u8; (sz * sz * 4) as usize];
    for i in 0..(sz * sz) as usize {
        let o = i * 4;
        let a = src[o + 3];
        if a > 0 {
            let inv = 255.0 / a as f32;
            out[o] = (src[o] as f32 * inv).min(255.0) as u8;
            out[o + 1] = (src[o + 1] as f32 * inv).min(255.0) as u8;
            out[o + 2] = (src[o + 2] as f32 * inv).min(255.0) as u8;
        }
    }
    let draw_pill = |buf: &mut [u8], w: u32, h: u32, x0: u32, y0: u32, txt: &str| {
        let tw = (txt.len() as u32 * 6).saturating_add(6);
        let px0 = x0.saturating_sub(3);
        let py0 = y0.saturating_sub(2);
        let px1 = (px0 + tw).min(w);
        let py1 = (y0 + 9).min(h);
        for py in py0..py1 {
            for px in px0..px1 {
                let o = ((py * w + px) * 4) as usize;
                buf[o] = ((buf[o] as u16 * 3 + 18 * 7) / 10) as u8;
                buf[o + 1] = ((buf[o + 1] as u16 * 3 + 22 * 7) / 10) as u8;
                buf[o + 2] = ((buf[o + 2] as u16 * 3 + 32 * 7) / 10) as u8;
            }
        }
    };
    let header = if has_photo_bg {
        format!("UV GUIDE [{}] (0,0)-(1,1)", bg_mode.to_ascii_uppercase())
    } else {
        "UV WIREFRAME (0,0)-(1,1)".to_string()
    };
    draw_pill(&mut out, sz, sz, 8, 8, &header);
    draw_mini_label(&mut out, sz, sz, 8, 8, &header, [255, 248, 210]);

    // Draw semantic zone centroid labels when show_zones=true and zones exist!
    if show_zones && !mesh.zones.is_empty() && sz >= 256 {
        let mut placed: Vec<(u32, u32)> = Vec::new();
        for (zname, vs) in &mesh.zones {
            let (mut su, mut sv, mut cnt) = (0.0f32, 0.0f32, 0usize);
            for &vi in vs {
                if let Some(&uv) = mesh.uvs.get(vi as usize) {
                    su += uv[0].rem_euclid(1.0);
                    sv += uv[1].rem_euclid(1.0);
                    cnt += 1;
                }
            }
            if cnt == 0 { continue; }
            let cx = ((su / cnt as f32) * sf).clamp(6.0, (sz - 60).max(6) as f32) as u32;
            let cy = ((sv / cnt as f32) * sf).clamp(20.0, (sz - 14).max(20) as f32) as u32;
            let collides = placed.iter().any(|&(px, py)| cx.abs_diff(px) < 42 && cy.abs_diff(py) < 12);
            if !collides {
                placed.push((cx, cy));
                draw_pill(&mut out, sz, sz, cx, cy, zname);
                draw_mini_label(&mut out, sz, sz, cx, cy, zname, [255, 232, 120]);
            }
        }
    }
    Ok((sz, sz, out))
}

/// Compact 5x7 bitmap label for contact sheet panel headers (zero external deps!).
fn draw_mini_label(buf: &mut [u8], w: u32, h: u32, mut x: u32, y: u32, text: &str, col: [u8; 3]) {
    let glyph = |c: char| -> [u8; 7] {
        match c.to_ascii_uppercase() {
            'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
            'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
            'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
            'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
            'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
            'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
            'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
            'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
            'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
            'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
            'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
            'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
            'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
            'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
            'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
            'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
            'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
            'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
            'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
            'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
            'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
            '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
            '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
            '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
            '3' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110],
            '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
            '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
            '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
            '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
            '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
            '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
            '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
            ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
            '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
            '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
            '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
            '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110],
            '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
            _ => [0; 7],
        }
    };
    for ch in text.chars() {
        let g = glyph(ch);
        for (ry, &bits) in g.iter().enumerate() {
            let py = y + ry as u32;
            if py >= h { continue; }
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    let px = x + rx;
                    if px < w {
                        let o = ((py * w + px) * 4) as usize;
                        buf[o] = col[0]; buf[o + 1] = col[1]; buf[o + 2] = col[2]; buf[o + 3] = 255;
                    }
                }
            }
        }
        x += 6;
    }
}
